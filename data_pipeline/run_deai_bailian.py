#!/usr/bin/env python3
"""
阿里云百炼多模型跨审 `R_deai` 双病灶回译生产器 (run_deai_bailian.py)

零谷歌 AI 额度 / 零 Codex 额度，直连阿里云百炼 DashScope（使用 300 元学生券 / 免费新模型额度）：
- Stage 1（极简干瘪抽骨，150–215 字）：qwen3.7-plus
- Stage 2（双病灶盲写 AI 味草稿，50% 经典书面夹心腔 + 50% 零连词电报分镜打卡腔）：
    交替使用 qwen3.8-max 与 qwen4-35b-a3b（双架构多教师源，防止千问过拟合单一模型口癖）
- Stage 3（跨模型事实守恒互审）：
    qwen3.8-max 写的交 qwen4-35b-a3b 审，qwen4-35b-a3b 写的交 qwen3.8-max 审，
    叠加 Python 12-gram 原句重合与长度比硬校验；未通过项自动按 fix_note 盲修 1 轮并复审；
- 支持跳过已有 PASS 缓存（无缝衔接此前 Gemini+Codex 跑好的 47 条），每完成一条即线程安全增量落盘。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
NON_WS_RE = re.compile(r"\s+")
ZH_ONLY_RE = re.compile(r"[^\u4e00-\u9fff0-9A-Za-z]")


def load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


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


def parse_json_obj(raw: str) -> Dict[str, Any]:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, flags=re.S)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"非合法 JSON: {s[:200]!r}")


def call_dashscope_json(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.3,
    direct: bool = True,
    timeout: int = 120,
    max_retries: int = 3,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    url = DASHSCOPE_BASE_URL + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "enable_thinking": False,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if direct else urllib.request.build_opener()
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        try:
            with opener.open(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            usage = body.get("usage") or {}
            tok = {
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
            }
            return parse_json_obj(content), tok
        except urllib.error.HTTPError as exc:
            err_txt = exc.read().decode("utf-8", errors="replace")[:400]
            if exc.code in (401, 403, 404):
                raise RuntimeError(f"FATAL_HTTP_{exc.code} [{model}]: {err_txt}") from exc
            last_err = RuntimeError(f"HTTP_{exc.code} [{model}]: {err_txt}")
        except Exception as exc:
            last_err = exc
        if attempt < max_retries:
            time.sleep(1.5 * attempt)
    assert last_err is not None
    raise last_err


S1_SYS = """你是严谨的中文小说平行语料抽骨工具。把给定真人小说微块剥干文采、修辞、喜剧停顿与口癖，压成警情记录式极简粗事实 JSON。
严格输出合法 JSON：
{
  "characters": ["人名或称谓短词"],
  "hard_facts": ["所有不可丢失的物件/数字/金额/地点/规则/专名/关键时间条件短语（绝不写长句）"],
  "beats": ["4-5条极短、干瘪枯燥的纯客观事件条目，每条<=55字，全部beats合计160-235字（原文32%-42%），必须准确标明‘谁是动作执行者/谁掌权、角色的真实态度或立场（如怕死/嘴硬/敷衍/嘲讽/怀疑，防止写反人设）、哪句是说出口的台词、哪句仅是心里想的、关键时间条件与结局’，严禁保留幽默铺垫与原文金句"],
  "ending_state": "<=25字说明结束状态"
}"""

S2_SYS = """你正在构造“去 AI 味模型”的平行训练输入端（模拟大模型初稿中的典型 AI 腔病灶）。只输出合法 JSON：{"ai_draft": "..."}。
必须严格按输入中的 corrupt_mode 扩写：
- 当 corrupt_mode == "mode_a_formal_sandwich"（经典大模型书面夹心腔）：
  1) 用工整规范、偏书面说明文的句式，习惯交代心理权衡、前因后果总结与平稳过渡；
  2) 对话前后频繁夹带“神态/动作+语气词”的夹心描写（如“目光落在……沉声道”“微微一怔，犹豫片刻后反驳道”“不由得……”“心中暗自思忖”）；
  3) 段落偏长且工整（约50-80字/段），少用口语连词（少用“不过/可是/倒是/反正/既然/好在”），不用波浪号或俏皮口语。
- 当 corrupt_mode == "mode_b_telegraphic_checklist"（高压规则压出来的零连词分镜电报打卡腔）：
  1) 极少使用连词（尽量完全不用“因为、所以、但是、不过、虽然、可是、既然、而且、于是、结果、反正”），句与句之间冷硬短促分镜硬切；
  2) 像摄影分镜和设定打卡清单一样，适度高频穿插空间/动作介词（自然多用“顺着、往、把、从、朝”，切忌每句重复成绕口令），把人物动作、物件和硬事实紧凑钉进短句里；
  3) 整体干脆发硬、缺少活人聊天的绵长衔接与松弛吐槽感。

共通红线：
1. 100% 完整保留全部 characters、hard_facts 与 beats 的动作顺序、人物权责、时间条件与对话核心意思，绝不遗漏，也不编造新剧情；
2. 如有 fix_note_from_referee，必须逐条修正；
3. 篇幅必须达到 target_chars 的 75%–115%（尤其是 mode_b 电报体，宁可多写清每个动作与对话轮次，绝不写成不足 300 字的超短摘要），用 \\n\\n 正常分段，文字必须通顺严肃如真实大模型初稿，绝不故意写病句。"""

S3_SYS = """你是中文小说“去 AI 味平行语料”的事实守恒裁判。
【核心前提（务必牢记）】：输入的 ai_draft 是**故意用来模拟大模型常见 AI 书面腔/动作夹心/电报分镜腔**的训练负例，目标端才是真人原文！
因此，**绝对禁止**因为 ai_draft 带有“书面总结腔、微微一怔、心中暗自思忖、顺着望去、缺少原文微表情神态、多了一两句普通眼神/动作过渡”而判 RETRY——那些正是我们需要保留的 AI 味学习信号！

你只需要严格拦截会教坏模型产生事实幻觉的**实质硬伤**：
1. facts_preserved：核心人物、谁执行了动作/掌权、关键物件与数字、主要因果先后与对话大意是否覆盖了约 80% 以上（允许漏掉细微表情、次要修饰或改换句式）；
2. no_hallucination：是否没有凭空编造与原文直接冲突的新设定、篡改关键归属/权责、或把结局方向写反（普通过渡眼神/动作不算编造）；
3. deai_signal_score（1-5整数）：ai_draft 相对原文的 AI 书面/电报味强度（5=AI腔很明显且原文鲜活；1=过于口语或照抄原文）；
4. verdict：当 facts_preserved=true 且 no_hallucination=true 且 deai_signal_score>=3 时判 PASS，否则判 RETRY；
5. fix_note：若判 RETRY，仅列出 1–2 条最关键的**实质事实漏错**（严禁要求消除 AI 腔，严禁摘抄真人原句措辞）；PASS 则留空字符串。

只输出合法 JSON：
{"facts_preserved": true, "no_hallucination": true, "deai_signal_score": 4, "verdict": "PASS", "fix_note": ""}"""


def process_one(
    chunk: Dict[str, Any],
    idx: int,
    api_key: str,
    s1_model: str,
    model_a: str,
    model_b: str,
    max_overlap: int,
    direct: bool,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, int]]]:
    usage_by_model: Dict[str, Dict[str, int]] = {}

    def add_usage(m: str, u: Dict[str, int]) -> None:
        cur = usage_by_model.setdefault(m, {"prompt_tokens": 0, "completion_tokens": 0})
        cur["prompt_tokens"] += u["prompt_tokens"]
        cur["completion_tokens"] += u["completion_tokens"]

    # 交替分配双模型与双病灶（4 种组合完全均衡）
    draft_model = model_a if (idx % 2 == 0) else model_b
    referee_model = model_b if (idx % 2 == 0) else model_a
    corrupt_mode = "mode_a_formal_sandwich" if ((idx // 2) % 2 == 0) else "mode_b_telegraphic_checklist"

    # Stage 1: Coarse beats
    s1_in = {
        "genre_tag": chunk["genre_tag"],
        "style_tag": chunk["style_tag"],
        "previous_tail": chunk.get("previous_tail", ""),
        "human_prose": chunk["human_prose"],
    }
    s1_data, u1 = call_dashscope_json(
        api_key, s1_model, S1_SYS, json.dumps(s1_in, ensure_ascii=False), temperature=0.15, direct=direct
    )
    add_usage(s1_model, u1)
    beats = s1_data.get("beats") or []
    beats_chars = sum(char_len(str(b)) for b in beats)

    ai_draft = ""
    audit: Dict[str, Any] = {}
    ov_len, ov_sub = 0, ""
    ai_chars, ratio = 0, 0.0
    retry_count = 0
    fix_note = ""

    for attempt in range(3):
        s2_in: Dict[str, Any] = {
            "corrupt_mode": corrupt_mode,
            "genre_tag": chunk["genre_tag"],
            "style_tag": chunk["style_tag"],
            "target_chars": chunk["chars"],
            "previous_tail": chunk.get("previous_tail", ""),
            "characters": s1_data.get("characters", []),
            "hard_facts": s1_data.get("hard_facts", []),
            "beats": beats,
            "ending_state": s1_data.get("ending_state", ""),
        }
        if fix_note:
            s2_in["fix_note_from_referee"] = fix_note
        s2_data, u2 = call_dashscope_json(
            api_key, draft_model, S2_SYS, json.dumps(s2_in, ensure_ascii=False), temperature=0.65, direct=direct
        )
        add_usage(draft_model, u2)
        ai_draft = str(s2_data.get("ai_draft", "")).strip()

        ov_len, ov_sub = max_zh_overlap(ai_draft, chunk["human_prose"])
        ai_chars = char_len(ai_draft)
        ratio = round(ai_chars / max(1, chunk["chars"]), 3)

        s3_in = {"human_prose": chunk["human_prose"], "ai_draft": ai_draft}
        audit, u3 = call_dashscope_json(
            api_key, referee_model, S3_SYS, json.dumps(s3_in, ensure_ascii=False), temperature=0.1, direct=direct
        )
        add_usage(referee_model, u3)

        det_issues: List[str] = []
        if ov_len > max_overlap:
            det_issues.append(f"与原文连续重合{ov_len}字({ov_sub})，请彻底换用不同措辞")
        if ratio < 0.52:
            det_issues.append(f"草稿偏短({ai_chars}字 vs 目标{chunk['chars']}字)，请完整展开所有动作与对话轮次至至少{int(chunk['chars']*0.75)}字")
        elif ratio > 1.65:
            det_issues.append(f"草稿偏长({ai_chars}字 vs 目标{chunk['chars']}字)，请精简冗余")
        if det_issues:
            audit["verdict"] = "RETRY"
            audit["fix_note"] = "; ".join(x for x in [str(audit.get("fix_note", "")).strip()] + det_issues if x)

        if audit.get("verdict") == "PASS" and ai_draft:
            break
        if attempt < 2:
            retry_count = attempt + 1
            fix_note = str(audit.get("fix_note", "请核对全部硬事实、角色态度立场、主语权责与时间条件，并贴近目标病灶腔调"))

    passed = bool(ai_draft) and audit.get("verdict") == "PASS"
    row = {
        **chunk,
        "draft_teacher": f"bailian:{draft_model}",
        "audit_referee": f"bailian:{referee_model}",
        "corrupt_mode": corrupt_mode,
        "beats_chars": beats_chars,
        "beats_ratio": round(beats_chars / max(1, chunk["chars"]), 3),
        "extracted_beats": s1_data,
        "ai_draft": ai_draft,
        "ai_chars": ai_chars,
        "len_ratio": ratio,
        "overlap_zh": ov_len,
        "overlap_sub": ov_sub,
        "audit": audit,
        "retry_count": retry_count,
        "status": "PASS" if passed else "FAIL",
    }
    return row, usage_by_model


def load_pass_ids(paths: List[Path]) -> Set[str]:
    done: Set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") == "PASS" and r.get("chunk_id"):
                done.add(r["chunk_id"])
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="阿里云百炼多模型跨审 R_deai 回译生产脚本")
    parser.add_argument("--input", required=True, help="待处理 microchunks JSONL")
    parser.add_argument("--out-cache", required=True, help="输出缓存 JSONL（增量追加）")
    parser.add_argument("--skip-caches", nargs="*", default=[], help="额外跳过其中已 PASS 的缓存文件")
    parser.add_argument("--s1-model", default="qwen3.7-plus")
    parser.add_argument("--model-a", default="qwen3.8-max")
    parser.add_argument("--model-b", default="qwen3.7-plus")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="仅跑前 N 条未完成样本（0=全量）")
    parser.add_argument("--max-overlap", type=int, default=22)
    parser.add_argument("--direct", action="store_true", help="直连百炼绕过本机代理")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("缺少 DASHSCOPE_API_KEY（请检查项目根目录 .env）")

    all_chunks = [json.loads(l) for l in Path(args.input).read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    out_path = Path(args.out_cache)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    skip_paths = [out_path] + [Path(p) for p in args.skip_caches]
    done_ids = load_pass_ids(skip_paths)
    pending = [c for c in all_chunks if c["chunk_id"] not in done_ids]
    if args.limit > 0:
        pending = pending[: args.limit]

    print(
        f"Loaded {len(all_chunks)} | skip_pass={len(done_ids)} | to_run={len(pending)} "
        f"| models: S1={args.s1_model}, S2/S3={args.model_a}<->{args.model_b} | workers={args.workers}",
        flush=True,
    )
    if not pending:
        print("Nothing to run.")
        return

    lock = threading.Lock()
    tot_usage: Dict[str, Dict[str, int]] = {}
    stats = Counter()
    t0 = time.perf_counter()

    def _run(pair: Tuple[int, Dict[str, Any]]) -> None:
        idx, ch = pair
        try:
            row, u = process_one(
                ch, idx, api_key, args.s1_model, args.model_a, args.model_b, args.max_overlap, args.direct
            )
            with lock:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                for m, d in u.items():
                    cur = tot_usage.setdefault(m, {"prompt_tokens": 0, "completion_tokens": 0})
                    cur["prompt_tokens"] += d["prompt_tokens"]
                    cur["completion_tokens"] += d["completion_tokens"]
                stats[row["status"]] += 1
                stats["retried"] += row["retry_count"]
                done_n = stats["PASS"] + stats["FAIL"] + stats["ERR"]
                print(
                    f"[{done_n}/{len(pending)}] {row['chunk_id']} | {row['status']} | {row['draft_teacher']} "
                    f"| {row['corrupt_mode'][:6]} | ov={row['overlap_zh']} | sig={row['audit'].get('deai_signal_score')} "
                    f"| retry={row['retry_count']}",
                    flush=True,
                )
        except Exception as exc:
            with lock:
                stats["ERR"] += 1
                print(f"[ERR] {ch['chunk_id']}: {exc}", flush=True)
                if "FATAL_HTTP_" in str(exc):
                    raise

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run, pair) for pair in enumerate(pending)]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    elapsed = round(time.perf_counter() - t0, 1)
    print("\n=== BAILIAN RUN COMPLETE ===")
    print(
        json.dumps(
            {
                "processed": len(pending),
                "stats": dict(stats),
                "elapsed_sec": elapsed,
                "usage_by_model": tot_usage,
                "out_cache": str(out_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
