#!/usr/bin/env python3
"""
R_deai v2 细粒度句群（140–260 字）双族造毒 + 异族事实守恒互审工作流 (wf_generate_deai_v2_fine.py)

针对 v1 实测根因的定向升级：
1) 粒度 140–260 字：Stage 1 抽骨压至 45–105 字干瘪警情要点（2–3 条，≤45 字/条），杜绝偷渡原句节奏；
2) Stage 2 严格 50% Gemini（Antigravity agent）+ 50% Codex CLI，且按 60% mode_b（零连词+顺着/往/把）+ 40% mode_a（书面夹心腔）盲写，
   确保生成的 AI 脏稿 100% 精准覆盖真实商业病灶；
3) Stage 3 严格异族互审（Gemini 写交 Codex 审，Codex 写交 Gemini 审），明确放行刻意 AI 味，仅拦截真事实幻觉/人物立场反转/12-gram 原句抄袭；
4) 按波次增量落盘 cache_jsonl，支持随时断点续跑；大 batch_size (10) 极大节省上下文缓存开销。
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
    sa = ZH_ONLY_RE.sub("", a or "")
    sb = ZH_ONLY_RE.sub("", b or "")
    if not sa or not sb:
        return 0, ""
    best_len = 0
    best_sub = ""
    n = len(sa)
    for k in range(10, min(32, n + 1)):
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


def _codex_exec_sync(prompt: str, effort: str = "low", timeout: int = 210) -> str:
    with tempfile.TemporaryDirectory(prefix="deai2_codex_") as empty_cwd:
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
                raw = await asyncio.to_thread(_codex_exec_sync, prompt, effort, 220)
            return extract_json_obj(raw)
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                await asyncio.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Codex 批量调用失败: {last_err}")


def batch_list(items: List[Any], size: int) -> List[List[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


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
    payload = [
        {
            "chunk_id": c["chunk_id"],
            "genre_tag": c["genre_tag"],
            "style_tag": c["style_tag"],
            "previous_tail": c.get("previous_tail", ""),
            "human_prose": c["human_prose"],
        }
        for c in batch
    ]
    return (
        "【任务：细粒度句群极简干瘪事实抽骨（不调用任何工具，直接调用 finish 返回）】\n"
        "将每段 140–260 字真人小说原文剥去文采、修辞与幽默节奏，压成客观忠实的事件单：\n"
        "1. characters：人名/称谓短词列表；\n"
        "2. hard_facts：极短名词短语完整列出所有物件、数字、金额、地点、技能、专名及原文明确写出的人物立场（严禁脑补原文没有的结论，如原文仅写犹豫就写犹豫，勿写信仰动摇）；\n"
        "3. beats：写 2–4 条客观事件条目，每条 ≤45 字，合计占原文 35%–48%；若原文含人物对白，须写明谁对谁说了什么核心内容，严禁保留原文生动比喻与吐槽句式；\n"
        "4. ending_state：≤20 字结束状态；\n"
        "5. 必须覆盖全部 chunk_id。\n\n"
        f"输入数据：\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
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
        "请严格只输出一个合法 JSON 对象（不要 markdown 代码块、不要解释），格式严格为 "
        '{"items": [{"chunk_id": "...", "ai_draft": "..."}]}。\n'
        if is_codex
        else "【任务：细粒度双病灶 AI 味草稿盲写还原（不调用任何工具，直接调用 finish 返回）】\n"
    )
    return (
        head
        + "你正在为 140–260 字细粒度“去 AI 味重铸模型”构造真实旗舰初稿输入端（ai_draft）。请严格按每条的 corrupt_mode 扩写约 target_chars 字：\n"
        "- mode_b_telegraphic_checklist（零连词分镜清单腔，模拟反禁词反噬后的典型 AI 稿）：\n"
        "  1) 极少使用连词（基本禁用“因为、所以、但是、不过、虽然、可是、既然、而且、于是、结果、反正、好在”）；\n"
        "  2) 自然穿插“顺着、往、把、朝、从”把人物动作、目光和物件硬塞进冷硬短句里，读起来像动作打卡清单，发干发硬；\n"
        "- mode_a_formal_sandwich（经典大模型公文夹心腔）：\n"
        "  1) 书面说明文句式，夹带心理总结与平稳过渡（如“不由得”“心中暗自思忖”“目光落在……沉声道”“微微一怔”）；\n"
        "  2) 句子工整但缺乏活人口语与灵动呼吸。\n\n"
        "共通硬红线：\n"
        "1. 100% 完整保留 characters、hard_facts 全部物件/数字/专名及 beats 的真实因果与立场，严禁编造新剧情、新设定或额外人物关系；\n"
        "2. 若 beats 中包含人物交谈或宣言，请自然保留 1–2 句贴合原意但略显平直/书面的直接引语对白（不要全段压成纯转述），把病灶重点落在旁白句式上；\n"
        "3. 篇幅贴近 target_chars（±20%），通顺可读，绝不写胡言乱语或乱码；\n"
        "4. 若有 fix_note_from_referee，必须逐条修复；\n"
        "5. 必须覆盖全部 chunk_id。\n\n"
        f"输入数据：\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def build_stage3_prompt(batch: List[Dict[str, Any]], is_codex: bool = False) -> str:
    payload = [
        {
            "chunk_id": item["chunk"]["chunk_id"],
            "human_prose": item["chunk"]["human_prose"],
            "ai_draft": item["ai_draft"],
        }
        for item in batch
    ]
    head = (
        "请严格只输出一个合法 JSON 对象（不要 markdown 代码块、不要解释），格式严格为 "
        '{"items": [{"chunk_id": "...", "facts_preserved": true, "no_hallucination": true, "deai_signal_score": 4, "verdict": "PASS", "fix_note": ""}]}。\n'
        if is_codex
        else "【任务：异族事实守恒互审（不调用任何工具，直接调用 finish 返回）】\n"
    )
    return (
        head
        + "你是务实的小说去 AI 味平行语料质检裁判。比较【真人原文 human_prose】与【经由事件单盲写还原的 AI 味草稿 ai_draft】：\n"
        "【核心放行原则（极其重要，请勿做逐字校对员）】：\n"
        "A. ai_draft 是基于精简事件单盲写还原的训练输入端，**必须放行**以下正常差异：\n"
        "   - 刻意带有的“顺着/往/把”分镜清单腔、零连词腔或公文书面夹心腔（这正是我们要的训练信号）；\n"
        "   - 常见的衔接微动作/副词修饰差异（如迈步、转头、目光移动、语气略平、单复数轻微泛化）；\n"
        "   - 直接引语与间接转述互换、以及原句中非决定剧情的修饰细节省略；\n"
        "B. **仅拦截真正会污染去味训练的硬伤**：\n"
        "   - 关键角色名、关键数字/金额/物件、或核心事件因果缺失/张冠李戴；\n"
        "   - 人物核心立场、胜负或结局反转（如把拒绝写成答应、把未做写成已做）；\n"
        "   - 凭空编造改变剧情走向或世界观的重大新设定/新角色/新冲突。\n"
        "字段定义：\n"
        "1. facts_preserved：核心人物、关键物件/数字/专名、主干事件顺序与人物核心立场是否守恒（按上述 A/B 原则判定）；\n"
        "2. no_hallucination：是否未编造改变剧情走向或违背原文的重大新设定/矛盾结论（普通衔接动作不算幻觉）；\n"
        "3. deai_signal_score（1–5 整数）：ai_draft 相对 human_prose 的可学习去味空间（5=AI腔明显且原文鲜活；1=几乎原样照抄原文）；\n"
        "4. verdict：facts_preserved=true 且 no_hallucination=true 且 deai_signal_score>=2 判 PASS，否则判 RETRY；\n"
        "5. fix_note：仅 RETRY 时给 1 句针对硬伤的客观修正提示（严禁照抄原文措辞），PASS 留空串。\n"
        "必须覆盖全部 chunk_id。\n\n"
        f"输入数据：\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


# ===== Main Workflow Execution =====
input_jsonl = Path(args["input_jsonl"])
cache_jsonl = Path(args["cache_jsonl"])
batch_size = int(args.get("batch_size", 10))
codex_batch_size = int(args.get("codex_batch_size", 6))
wave_size = int(args.get("wave_size", 60))
s1_model = args.get("s1_model", "flash")
s2_model = args.get("s2_model", "inherit")
s3_model = args.get("s3_model", "flash")
codex_conc = int(args.get("codex_concurrency", 5))
max_overlap_limit = int(args.get("max_overlap_limit", 18))

cache_jsonl.parent.mkdir(parents=True, exist_ok=True)

all_chunks: List[Dict[str, Any]] = []
with input_jsonl.open("r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            all_chunks.append(json.loads(line))

done_map: Dict[str, Dict[str, Any]] = {}
if cache_jsonl.exists():
    with cache_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if rec.get("chunk_id"):
                    done_map[rec["chunk_id"]] = rec

pending = [c for c in all_chunks if c["chunk_id"] not in done_map]
log(f"Loaded {len(all_chunks)} finechunks | cached={len(done_map)} | pending={len(pending)}")

codex_sem = asyncio.Semaphore(codex_conc)
t_start = time.perf_counter()


async def run_gemini_batch(prompt: str, schema: Dict[str, Any], role: str, mdl: str) -> Dict[str, Any]:
    try:
        res = await agent(prompt, schema=schema, role=role, type_name="self", model=mdl)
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
    phase(f"V2 Wave {w_idx}/{len(waves)} ({len(wave_chunks)} finechunks)")
    log(f"=== V2 Wave {w_idx}/{len(waves)}: {len(wave_chunks)} finechunks ===")

    s1_batches = batch_list(wave_chunks, batch_size)
    s1_results = await parallel(
        list(enumerate(s1_batches, start=1)),
        lambda pair: run_gemini_batch(build_stage1_prompt(pair[1]), STAGE1_SCHEMA, f"V2-S1 W{w_idx}B{pair[0]}", s1_model),
    )
    s1_by_id: Dict[str, Dict[str, Any]] = {}
    for res in s1_results:
        if res["ok"]:
            for it in res["data"].get("items", []):
                s1_by_id[it["chunk_id"]] = it
        else:
            log(f"[WARN] S1 err: {res['error']}")

    work_items: List[Dict[str, Any]] = []
    for c in wave_chunks:
        if c["chunk_id"] in s1_by_id:
            work_items.append(
                {
                    "chunk": c,
                    "s1": s1_by_id[c["chunk_id"]],
                    "corrupt_mode": c.get("corrupt_mode", "mode_b_telegraphic_checklist"),
                    "fix_note": "",
                }
            )
        else:
            total_failed += 1

    async def run_stage2(items: List[Dict[str, Any]], tag: str) -> None:
        gem_items = [it for it in items if it["chunk"]["draft_teacher"] == "gemini"]
        cdx_items = [it for it in items if it["chunk"]["draft_teacher"] == "codex"]
        tasks = []
        for idx, b in enumerate(batch_list(gem_items, batch_size), start=1):
            tasks.append(("gemini", b, f"V2-S2-Gem-{tag}-B{idx}"))
        for idx, b in enumerate(batch_list(cdx_items, codex_batch_size), start=1):
            tasks.append(("codex", b, f"V2-S2-Cdx-{tag}-B{idx}"))

        async def _exec(t):
            kind, b, role = t
            if kind == "gemini":
                return await run_gemini_batch(build_stage2_prompt(b, is_codex=False), STAGE2_SCHEMA, role, s2_model)
            return await run_codex_batch(build_stage2_prompt(b, is_codex=True), role)

        res_list = await parallel(tasks, _exec) if tasks else []
        draft_map: Dict[str, str] = {}
        for res in res_list:
            if res["ok"]:
                for it in res["data"].get("items", []):
                    draft_map[it["chunk_id"]] = it["ai_draft"]
            else:
                log(f"[WARN] S2 err: {res['error']}")
        for it in items:
            cid = it["chunk"]["chunk_id"]
            if cid in draft_map:
                it["ai_draft"] = draft_map[cid].strip()

    async def run_stage3(items: List[Dict[str, Any]], tag: str) -> None:
        valid = [it for it in items if it.get("ai_draft")]
        gem_aud = [it for it in valid if it["chunk"]["audit_referee"] == "gemini"]
        cdx_aud = [it for it in valid if it["chunk"]["audit_referee"] == "codex"]
        tasks = []
        for idx, b in enumerate(batch_list(gem_aud, batch_size), start=1):
            tasks.append(("gemini", b, f"V2-S3-GemAud-{tag}-B{idx}"))
        for idx, b in enumerate(batch_list(cdx_aud, codex_batch_size), start=1):
            tasks.append(("codex", b, f"V2-S3-CdxAud-{tag}-B{idx}"))

        async def _exec(t):
            kind, b, role = t
            if kind == "gemini":
                return await run_gemini_batch(build_stage3_prompt(b, is_codex=False), STAGE3_SCHEMA, role, s3_model)
            return await run_codex_batch(build_stage3_prompt(b, is_codex=True), role)

        res_list = await parallel(tasks, _exec) if tasks else []
        aud_map: Dict[str, Dict[str, Any]] = {}
        for res in res_list:
            if res["ok"]:
                for it in res["data"].get("items", []):
                    aud_map[it["chunk_id"]] = it
            else:
                log(f"[WARN] S3 err: {res['error']}")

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
                det_issues.append(f"与原文连续重合{ov_len}字({ov_sub})，请换用完全不同措辞")
            if ratio < 0.60:
                det_issues.append(f"草稿偏短({ai_chars}字 vs 目标{c['chars']}字)")
            elif ratio > 1.55:
                det_issues.append(f"草稿偏长({ai_chars}字 vs 目标{c['chars']}字)")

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

    await run_stage2(work_items, f"W{w_idx}R1")
    await run_stage3(work_items, f"W{w_idx}R1")

    retry_items = [it for it in work_items if (not it.get("ai_draft")) or it.get("audit", {}).get("verdict") != "PASS"]
    if retry_items:
        total_retried += len(retry_items)
        log(f"Wave {w_idx}: repairing {len(retry_items)} flagged finechunks...")
        for it in retry_items:
            it["fix_note"] = it.get("audit", {}).get("fix_note", "请完整保留人物事实且彻底换用AI味句式")
            it["retry_count"] = 1
        await run_stage2(retry_items, f"W{w_idx}R2")
        await run_stage3(retry_items, f"W{w_idx}R2")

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
        wave_out.append(
            {
                **c,
                "corrupt_mode": it.get("corrupt_mode", "mode_b_telegraphic_checklist"),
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
        )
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
log("=== R_DEAI V2 WORKFLOW COMPLETE ===")
log(json.dumps(summary, ensure_ascii=False, indent=2))
print(json.dumps(summary, ensure_ascii=False, indent=2))
