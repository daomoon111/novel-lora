#!/usr/bin/env python3
"""
双族金牌回译与异族互审动态工作流 (wf_generate_deai_pairs.py)
通过 Antigravity run_workflow 执行：
- Stage 1（去词抽骨）：从真人 320-580 字微块提取纯客观事件点与硬事实（剥离原句措辞与口癖）；
- Stage 2（双族盲写）：50% 交 Gemini（Antigravity agent），50% 交 Codex CLI（gpt-6.3-astra），
  全程严禁看到真人原文，仅凭客观事件点自然扩写出真实旗舰大模型草稿；
- Stage 3（异族事实守恒互审）：Gemini 写的交 Codex 审、Codex 写的交 Gemini 审，
  叠加 Python 12-gram 原句重合与长度比硬校验；未通过项自动按 fix_note 盲修 1 轮并复审；
- 全流程按波次增量落盘至 cache_jsonl，支持随时断点续跑、绝不重复消耗额度。
"""

import asyncio
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

CODEX_CMD = str(Path.home() / "AppData" / "Roaming" / "npm" / "codex.cmd")
NON_WS_RE = re.compile(r"\s+")
ZH_ONLY_RE = re.compile(r"[^\u4e00-\u9fff0-9A-Za-z]")


def char_len(text: str) -> int:
    return len(NON_WS_RE.sub("", text or ""))


def max_zh_overlap(a: str, b: str) -> Tuple[int, str]:
    """计算两段中文去标点后的最长连续公共子串长度（检测是否异常照抄原文）。"""
    sa = ZH_ONLY_RE.sub("", a or "")
    sb = ZH_ONLY_RE.sub("", b or "")
    if not sa or not sb:
        return 0, ""
    best_len = 0
    best_sub = ""
    # 滑窗二分/线性探测（500字级别极快）
    n = len(sa)
    for k in range(10, min(40, n + 1)):
        found = ""
        for i in range(0, n - k + 1):
            sub = sa[i : i + k]
            if sub in sb:
                found = sub
                break
        if found:
            best_len = k
            best_sub = found
        else:
            break
    return best_len, best_sub


def extract_json_obj(raw: str) -> Dict[str, Any]:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    raise ValueError(f"无法解析 JSON 输出，前 200 字：{s[:200]!r}")


def _codex_exec_sync(prompt: str, effort: str = "low", timeout: int = 180) -> str:
    with tempfile.TemporaryDirectory(prefix="deai_codex_") as empty_cwd:
        out_file = Path(empty_cwd) / "last_msg.txt"
        cmd = [
            CODEX_CMD,
            "exec",
            "--ephemeral",
            "--no-read-memories",
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "--effort",
            effort,
            "-C",
            empty_cwd,
            "-o",
            str(out_file),
            "-",
        ]
        proc = subprocess.run(
            cmd,
            input=prompt,
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"codex rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")
        text = out_file.read_text(encoding="utf-8").strip() if out_file.exists() else proc.stdout.strip()
        if not text:
            raise RuntimeError("codex 返回空内容")
        return text


async def call_codex_json(prompt: str, sem: asyncio.Semaphore, retries: int = 2, effort: str = "low") -> Dict[str, Any]:
    last_err = None
    for attempt in range(retries + 1):
        try:
            async with sem:
                raw = await asyncio.to_thread(_codex_exec_sync, prompt, effort, 210)
            return extract_json_obj(raw)
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                await asyncio.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Codex 批量调用失败: {last_err}")


def batch_list(items: List[Any], size: int) -> List[List[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


# ===== Schemas =====
STAGE1_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "chunk_id": {"type": "string"},
                    "characters": {"type": "array", "items": {"type": "string"}},
                    "hard_facts": {"type": "array", "items": {"type": "string"}},
                    "beats": {"type": "array", "items": {"type": "string"}},
                    "ending_state": {"type": "string"},
                },
                "required": ["chunk_id", "characters", "hard_facts", "beats", "ending_state"],
            },
        }
    },
    "required": ["items"],
}

STAGE2_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "chunk_id": {"type": "string"},
                    "ai_draft": {"type": "string"},
                },
                "required": ["chunk_id", "ai_draft"],
            },
        }
    },
    "required": ["items"],
}

STAGE3_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "chunk_id": {"type": "string"},
                    "facts_preserved": {"type": "boolean"},
                    "no_hallucination": {"type": "boolean"},
                    "deai_signal_score": {"type": "integer"},
                    "verdict": {"type": "string", "enum": ["PASS", "RETRY"]},
                    "fix_note": {"type": "string"},
                },
                "required": [
                    "chunk_id",
                    "facts_preserved",
                    "no_hallucination",
                    "deai_signal_score",
                    "verdict",
                    "fix_note",
                ],
            },
        }
    },
    "required": ["items"],
}


def build_stage1_prompt(batch: List[Dict[str, Any]]) -> str:
    payload = []
    for c in batch:
        payload.append(
            {
                "chunk_id": c["chunk_id"],
                "genre_tag": c["genre_tag"],
                "style_tag": c["style_tag"],
                "previous_tail": c.get("previous_tail", ""),
                "human_prose": c["human_prose"],
            }
        )
    return (
        "【任务：极简干瘪事实抽骨（无需调用任何工具，直接调用 finish 返回结果）】\n"
        "请把下面每段中文小说原文剥干文采、节奏、修辞与笑点铺垫，压缩为**警情记录式的极简粗事实单**，严禁把原作者的叙事节奏和幽默感走私到下游。\n"
        "硬规则：\n"
        "1. characters：仅列人名/称谓短词（如 [\"罗薇\", \"丽莲\"]）。\n"
        "2. hard_facts：用极短名词短语完整列出所有具体物件、数字、金额、地点、规则、技能或专名（如 [\"半袋钻石\", \"10枚金币\", \"编号1玉牌\", \"印度文\"]），确保事实零遗漏，但严禁写完整句子。\n"
        "3. beats：**硬性长度红线——仅写 3–5 条极短、极其干瘪枯燥的纯客观事件条目，每条 ≤55 字，全部 beats 合计控制在 150–215 字（原文 30%–40% 以内）**！务必交代清楚“具体是谁掌权/说话、具体时间条件、核心动作与结论”，**绝对禁止**保留原文的幽默铺垫、逗趣停顿、心理吐槽腔调或生动修辞。\n"
        "4. ending_state：≤20 字说明结束状态。\n"
        "5. 必须覆盖全部 chunk_id。\n\n"
        f"输入数据（JSON）：\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def build_stage2_prompt(batch: List[Dict[str, Any]], is_codex: bool = False) -> str:
    payload = []
    for item in batch:
        c = item["chunk"]
        entry = {
            "chunk_id": c["chunk_id"],
            "corrupt_mode": item["corrupt_mode"],
            "genre_tag": c["genre_tag"],
            "style_tag": c["style_tag"],
            "target_chars": c["chars"],
            "previous_tail": c.get("previous_tail", ""),
            "characters": item["s1"]["characters"],
            "hard_facts": item["s1"]["hard_facts"],
            "beats": item["s1"]["beats"],
            "ending_state": item["s1"]["ending_state"],
        }
        if item.get("fix_note"):
            entry["fix_note_from_referee"] = item["fix_note"]
        payload.append(entry)

    head = (
        "请严格只输出一个合法 JSON 对象（不要 markdown 代码块、不要多余解释），格式严格为 "
        '{"items": [{"chunk_id": "...", "ai_draft": "..."}]}。\n'
        if is_codex
        else "【任务：双病灶 AI 味草稿盲写还原（无需调用任何工具，直接调用 finish 返回结果）】\n"
    )
    return (
        head
        + "你正在构造“去 AI 味模型”的平行训练输入端（用于模拟真实大模型初稿中的典型 AI 腔病灶）。请严格依据每条的 characters、hard_facts、beats、ending_state 与 **corrupt_mode**，扩写约 target_chars 字的草稿（ai_draft）：\n"
        "两种必须严格区分的输入病灶模式：\n"
        "- 当 corrupt_mode == \"mode_a_formal_sandwich\"（经典大模型书面夹心腔）：\n"
        "  1) 使用工整规范、偏书面说明文的句式，习惯交代心理权衡、前因后果总结与平稳过渡；\n"
        "  2) 对话前后频繁夹带“神态/动作+语气词”的夹心描写（如“目光落在……沉声道”“微微一怔，犹豫片刻后反驳道”“不由得……”“心中暗自思忖”）；\n"
        "  3) 段落偏长且工整（每段约 50–80 字），克制连词（少用“不过/可是/倒是/反正/既然/好在”），绝不用俏皮口语、省略号拉长或波浪号。\n"
        "- 当 corrupt_mode == \"mode_b_telegraphic_checklist\"（高压规则压出来的零连词分镜电报打卡腔）：\n"
        "  1) **极少使用连词**（尽量完全不用“因为、所以、但是、不过、虽然、可是、既然、而且、于是、结果、反正”），句与句之间用冷硬短促的镜头硬切；\n"
        "  2) 像摄影分镜和设定打卡清单一样，适度高频借助空间/动作介词（**自然穿插“顺着、往、把、从、朝”**，切忌每句重复堆砌成绕口令）把人物动作、环境物件和硬事实紧凑钉进短句里；\n"
        "  3) 整体读起来干脆利落但发干、发硬、缺乏活人聊天的绵长衔接与松弛吐槽感。\n\n"
        "共通硬红线：\n"
        "1. 无论哪种模式，必须 **100% 完整保留 characters、hard_facts 里的全部物件/数字/专名以及 beats 的动作顺序与对话核心意思**，绝不漏硬事实，也绝不编造新剧情或改结局；\n"
        "2. 若有 fix_note_from_referee，必须逐条补齐遗漏事实或消除冲突；\n"
        "3. 篇幅贴近 target_chars（±20%），保持自然分段（\\n\\n），绝不故意写病句、胡言乱语或垃圾乱码——必须像真实严肃的大模型初稿一样通顺可读；\n"
        "4. 必须覆盖全部 chunk_id。\n\n"
        f"输入数据（JSON）：\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def build_stage3_prompt(batch: List[Dict[str, Any]], is_codex: bool = False) -> str:
    payload = []
    for item in batch:
        c = item["chunk"]
        payload.append(
            {
                "chunk_id": c["chunk_id"],
                "human_prose": c["human_prose"],
                "ai_draft": item["ai_draft"],
            }
        )
    head = (
        "请严格只输出一个合法 JSON 对象（不要 markdown 代码块、不要多余解释），格式严格为 "
        '{"items": [{"chunk_id": "...", "facts_preserved": true, "no_hallucination": true, "deai_signal_score": 4, "verdict": "PASS", "fix_note": ""}]}。\n'
        if is_codex
        else "【任务：异族事实守恒互审（无需调用任何工具，直接调用 finish 返回结果）】\n"
    )
    return (
        head
        + "你是严格的小说平行语料质检裁判。对每个条目，比较【真人原文 human_prose】与【旗舰模型扩写草稿 ai_draft】，判定二者在剧情事实上是否等价：\n"
        "1. facts_preserved：人物、物件、数字、动作先后顺序与主要对话意思是否基本完整保留（允许措辞、修辞、句式完全不同，只要不丢关键事件/人名/因果即判 true）；\n"
        "2. no_hallucination：ai_draft 是否没有凭空编造与原文矛盾的新设定、新人物或改写结局（无明显冲突即判 true）；\n"
        "3. deai_signal_score（1–5 整数）：ai_draft 相对 human_prose 的“AI 书面味/可学习去味空间”强度（5=典型AI腔而原文鲜活、学习信号极佳；3=正常；1=ai_draft几乎原样抄原文或比原文还口语导致无信号）；\n"
        "4. verdict：当 facts_preserved=true 且 no_hallucination=true 且 deai_signal_score>=2 时判 PASS，否则判 RETRY；\n"
        "5. fix_note：若判 RETRY，用 1–2 句具体说明漏了哪条事实或错编了什么（严禁摘抄真人原句措辞！）；PASS 则留空字符串。\n"
        "必须覆盖全部 chunk_id。\n\n"
        f"输入数据（JSON）：\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


# ===== Main Workflow Execution =====
input_jsonl = Path(args["input_jsonl"])
cache_jsonl = Path(args["cache_jsonl"])
batch_size = int(args.get("batch_size", 5))
codex_batch_size = int(args.get("codex_batch_size", 3))
wave_size = int(args.get("wave_size", 40))
gemini_model = args.get("gemini_model", "inherit")
codex_conc = int(args.get("codex_concurrency", 4))
max_overlap_limit = int(args.get("max_overlap_limit", 22))

cache_jsonl.parent.mkdir(parents=True, exist_ok=True)

all_chunks: List[Dict[str, Any]] = []
with input_jsonl.open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            all_chunks.append(json.loads(line))

done_map: Dict[str, Dict[str, Any]] = {}
if cache_jsonl.exists():
    with cache_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                if rec.get("chunk_id"):
                    done_map[rec["chunk_id"]] = rec

pending = [c for c in all_chunks if c["chunk_id"] not in done_map]
log(f"Loaded {len(all_chunks)} chunks | cached={len(done_map)} | pending={len(pending)}")

codex_sem = asyncio.Semaphore(codex_conc)
t_start = time.perf_counter()


async def run_gemini_batch(prompt: str, schema: Dict[str, Any], role: str) -> Dict[str, Any]:
    try:
        res = await agent(prompt, schema=schema, role=role, type_name="self", model=gemini_model)
        return {"ok": True, "data": res}
    except BudgetExceeded:
        raise
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


async def run_codex_batch(prompt: str, role: str) -> Dict[str, Any]:
    try:
        res = await call_codex_json(prompt, codex_sem, retries=2, effort="low")
        return {"ok": True, "data": res}
    except BudgetExceeded:
        raise
    except Exception as exc:
        return {"ok": False, "error": f"[{role}] {exc}"}


def append_cache(records: List[Dict[str, Any]]) -> None:
    with cache_jsonl.open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


total_passed = 0
total_retried = 0
total_failed = 0

waves = batch_list(pending, wave_size)
for w_idx, wave_chunks in enumerate(waves, start=1):
    phase(f"Wave {w_idx}/{len(waves)} ({len(wave_chunks)} chunks)")
    log(f"=== Starting Wave {w_idx}/{len(waves)}: {len(wave_chunks)} chunks ===")

    # --- Stage 1: Objective Beat Extraction (Gemini parallel batches) ---
    s1_batches = batch_list(wave_chunks, batch_size)
    s1_results = await parallel(
        list(enumerate(s1_batches, start=1)),
        lambda pair: run_gemini_batch(
            build_stage1_prompt(pair[1]),
            STAGE1_SCHEMA,
            f"S1-Beats W{w_idx}B{pair[0]}",
        ),
    )
    s1_by_id: Dict[str, Dict[str, Any]] = {}
    for res in s1_results:
        if res["ok"]:
            for it in res["data"].get("items", []):
                s1_by_id[it["chunk_id"]] = it
        else:
            log(f"[WARN] S1 batch error: {res['error']}")

    work_items: List[Dict[str, Any]] = []
    for idx_c, c in enumerate(wave_chunks):
        if c["chunk_id"] in s1_by_id:
            # 交替分配双病灶模式（50% 经典书面夹心腔 + 50% 零连词电报分镜打卡腔）
            cmode = "mode_a_formal_sandwich" if (idx_c % 2 == 0) else "mode_b_telegraphic_checklist"
            work_items.append({"chunk": c, "s1": s1_by_id[c["chunk_id"]], "corrupt_mode": cmode, "fix_note": ""})
        else:
            log(f"[ERR] Missing S1 beat for {c['chunk_id']}")
            total_failed += 1

    # --- Helper to execute Stage 2 (50% Gemini / 50% Codex blind drafting) ---
    async def run_stage2(items: List[Dict[str, Any]], tag: str) -> None:
        gem_items = [it for it in items if it["chunk"]["draft_teacher"] == "gemini"]
        cdx_items = [it for it in items if it["chunk"]["draft_teacher"] == "codex"]

        tasks = []
        for idx, b in enumerate(batch_list(gem_items, batch_size), start=1):
            tasks.append(("gemini", b, f"S2-Gem-{tag}-B{idx}"))
        for idx, b in enumerate(batch_list(cdx_items, codex_batch_size), start=1):
            tasks.append(("codex", b, f"S2-Cdx-{tag}-B{idx}"))

        async def _exec(t):
            kind, b, role = t
            if kind == "gemini":
                return await run_gemini_batch(build_stage2_prompt(b, is_codex=False), STAGE2_SCHEMA, role)
            return await run_codex_batch(build_stage2_prompt(b, is_codex=True), role)

        res_list = await parallel(tasks, _exec) if tasks else []
        draft_map: Dict[str, str] = {}
        for res in res_list:
            if res["ok"]:
                for it in res["data"].get("items", []):
                    draft_map[it["chunk_id"]] = it["ai_draft"]
            else:
                log(f"[WARN] S2 error: {res['error']}")
        for it in items:
            cid = it["chunk"]["chunk_id"]
            if cid in draft_map:
                it["ai_draft"] = draft_map[cid].strip()

    # --- Helper to execute Stage 3 (Opposite-family fact-conservation audit) ---
    async def run_stage3(items: List[Dict[str, Any]], tag: str) -> None:
        valid = [it for it in items if it.get("ai_draft")]
        gem_aud = [it for it in valid if it["chunk"]["audit_referee"] == "gemini"]
        cdx_aud = [it for it in valid if it["chunk"]["audit_referee"] == "codex"]

        tasks = []
        for idx, b in enumerate(batch_list(gem_aud, batch_size), start=1):
            tasks.append(("gemini", b, f"S3-GemAud-{tag}-B{idx}"))
        for idx, b in enumerate(batch_list(cdx_aud, codex_batch_size), start=1):
            tasks.append(("codex", b, f"S3-CdxAud-{tag}-B{idx}"))

        async def _exec(t):
            kind, b, role = t
            if kind == "gemini":
                return await run_gemini_batch(build_stage3_prompt(b, is_codex=False), STAGE3_SCHEMA, role)
            return await run_codex_batch(build_stage3_prompt(b, is_codex=True), role)

        res_list = await parallel(tasks, _exec) if tasks else []
        aud_map: Dict[str, Dict[str, Any]] = {}
        for res in res_list:
            if res["ok"]:
                for it in res["data"].get("items", []):
                    aud_map[it["chunk_id"]] = it
            else:
                log(f"[WARN] S3 error: {res['error']}")

        for it in valid:
            c = it["chunk"]
            cid = c["chunk_id"]
            aud = aud_map.get(cid)
            ov_len, ov_sub = max_zh_overlap(it["ai_draft"], c["human_prose"])
            ai_chars = char_len(it["ai_draft"])
            ratio = round(ai_chars / max(1, c["chars"]), 3)
            it["overlap_zh"] = ov_len
            it["overlap_sub"] = ov_sub
            it["ai_chars"] = ai_chars
            it["len_ratio"] = ratio

            det_issues: List[str] = []
            if ov_len > max_overlap_limit:
                det_issues.append(f"与原文连续重合{ov_len}字({ov_sub})，请彻底换用不同措辞表达")
            if ratio < 0.58:
                det_issues.append(f"草稿偏短({ai_chars}字 vs 目标{c['chars']}字)，请补齐具体动作和对话细节")
            elif ratio > 1.60:
                det_issues.append(f"草稿偏长({ai_chars}字 vs 目标{c['chars']}字)，请精简冗余描写")

            if aud is None:
                it["audit"] = {
                    "facts_preserved": False,
                    "no_hallucination": False,
                    "deai_signal_score": 0,
                    "verdict": "RETRY",
                    "fix_note": "互审缺失，需重试",
                }
            else:
                if det_issues:
                    aud["verdict"] = "RETRY"
                    aud["fix_note"] = "; ".join(x for x in [aud.get("fix_note", "").strip()] + det_issues if x)
                it["audit"] = aud

    # Round 1: Stage 2 + Stage 3
    await run_stage2(work_items, f"W{w_idx}R1")
    await run_stage3(work_items, f"W{w_idx}R1")

    # Round 2: Targeted repair for any RETRY / missing items (still strictly blind to human_prose!)
    retry_items = [
        it for it in work_items
        if (not it.get("ai_draft")) or it.get("audit", {}).get("verdict") != "PASS"
    ]
    if retry_items:
        total_retried += len(retry_items)
        log(f"Wave {w_idx}: repairing {len(retry_items)} flagged items...")
        for it in retry_items:
            it["fix_note"] = it.get("audit", {}).get("fix_note", "请确保完整覆盖所有事件要点与人物硬事实，篇幅适中")
            it["retry_count"] = 1
        await run_stage2(retry_items, f"W{w_idx}R2")
        await run_stage3(retry_items, f"W{w_idx}R2")

    # Persist wave results to cache immediately
    wave_out: List[Dict[str, Any]] = []
    w_pass = 0
    for it in work_items:
        c = it["chunk"]
        aud = it.get("audit", {})
        passed = bool(it.get("ai_draft")) and aud.get("verdict") == "PASS"
        if passed:
            w_pass += 1
            total_passed += 1
        else:
            total_failed += 1
        beats_chars = sum(char_len(b) for b in it["s1"].get("beats", []))
        row = {
            **c,
            "corrupt_mode": it.get("corrupt_mode", "unknown"),
            "beats_chars": beats_chars,
            "beats_ratio": round(beats_chars / max(1, c["chars"]), 3),
            "extracted_beats": it["s1"],
            "ai_draft": it.get("ai_draft", ""),
            "ai_chars": it.get("ai_chars", 0),
            "len_ratio": it.get("len_ratio", 0.0),
            "overlap_zh": it.get("overlap_zh", 0),
            "overlap_sub": it.get("overlap_sub", ""),
            "audit": aud,
            "retry_count": it.get("retry_count", 0),
            "status": "PASS" if passed else "FAIL",
        }
        wave_out.append(row)
    append_cache(wave_out)
    log(f"Wave {w_idx} persisted: {w_pass}/{len(work_items)} PASS | elapsed={time.perf_counter()-t_start:.1f}s")

elapsed = round(time.perf_counter() - t_start, 1)
summary = {
    "input_total": len(all_chunks),
    "pre_cached": len(done_map),
    "newly_processed": len(pending),
    "newly_passed": total_passed,
    "newly_retried": total_retried,
    "newly_failed": total_failed,
    "elapsed_seconds": elapsed,
    "tokens_used": tokens_used(),
    "cache_jsonl": str(cache_jsonl),
}
log("=== WORKFLOW COMPLETE ===")
log(json.dumps(summary, ensure_ascii=False, indent=2))
print(json.dumps(summary, ensure_ascii=False, indent=2))
