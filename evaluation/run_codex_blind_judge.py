#!/usr/bin/env python3
"""
T17 第三方异族裁判严格盲评打分与锁分管线 (evaluation/run_codex_blind_judge.py)

核心纪律（严格遵守“先盲评锁分，再解盲统计”）：
1. 仅读取脱敏盲评包 `blind_eval_pack.json`，绝对不触碰 `unblind_key.json` 或任何原始方法文件；
2. 每题启动独立物理空白临时目录隔离进程调用本机 OpenAI Codex CLI：
   `codex.cmd exec --ephemeral --no-read-memories --no-subagents --web-search disabled
    --sandbox read-only --skip-git-repo-check --effort medium --output-schema <schema> -C <empty_dir> -o <out> -`
   （若 CLI 报 strict JSON Schema 兼容错误，记录原因并回退到强校验 JSON 提取）；
3. 提示词经程序级零泄密断言：严禁包含方法名（F/P/J/A/B）、模型名、LoRA 槽位名或 T2×S1 封存标识；
4. 支持逐题断点落盘（`codex_judge_ckpt/BLIND_XX.json`）、`--limit` 冒烟试跑与 `--workers` 并发；
5. 全量 16 题完成后执行 80/80 强校验并输出最终锁定评分 JSON 及其 SHA-256 指纹。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DIMENSION_KEYS: Tuple[str, ...] = (
    "naturalness",
    "genre_fit",
    "style_distinctiveness",
    "fact_preservation",
)

DEFAULT_PACK_PATH = (
    ROOT / "evaluation" / "runs" / "t17_formal_16" / "blind_pack_out" / "blind_eval_pack.json"
)
DEFAULT_CKPT_DIR = (
    ROOT / "evaluation" / "runs" / "t17_formal_16" / "blind_pack_out" / "codex_judge_ckpt"
)
DEFAULT_OUT_SCORES = (
    ROOT / "evaluation" / "runs" / "t17_formal_16" / "blind_pack_out" / "codex_blind_scores.json"
)
DEFAULT_RATER_ID = "codex_gpt-6.3-astra_blind_v1"

ISOLATION_FLAGS: Tuple[str, ...] = (
    "--ephemeral",
    "--no-read-memories",
    "--no-subagents",
    "--web-search",
    "disabled",
    "--sandbox",
    "read-only",
    "--skip-git-repo-check",
)

FORBIDDEN_PROMPT_SUBSTRINGS: Tuple[str, ...] = (
    "unblind_key",
    "inputs_5way",
    "T2×S1",
    "T2xS1",
    "sealed_zero_shot",
    "封存零样本",
    "Qwen",
    "Gemini",
    "gpt-",
    "Llama",
    "LoRA",
    "C0_v1",
    "T1_v1",
    "T2_v1",
    "S1_r8",
    "S1_r4",
    "S2_v1",
    "J_v1",
    "R_deai",
    "做法 A",
    "做法 B",
    "F/P/J/A/B",
    "private_workspace",
)

_F16_REF_RE = re.compile(r"\bF16_\d+(?:_[A-Za-z0-9]+)?\b")
_MODEL_LINE_RE = re.compile(r"(?im)^\s*model\s*:\s*([^\r\n]+)")


class BlindJudgeError(RuntimeError):
    """Raised when blind prompt hygiene, schema, or lock validation fails."""


def resolve_codex_cmd(explicit_cmd: str = "") -> str:
    if explicit_cmd.strip():
        return explicit_cmd.strip()
    for name in ("codex.cmd", "codex"):
        found = shutil.which(name)
        if found:
            return found
    fallback = Path.home() / "AppData" / "Roaming" / "npm" / "codex.cmd"
    if fallback.exists():
        return str(fallback)
    return "codex.cmd"


def get_codex_cli_version(codex_cmd: str) -> str:
    try:
        proc = subprocess.run(
            [codex_cmd, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        return out.splitlines()[0].strip() if out else "unknown"
    except Exception:
        return "unknown"


def load_blind_pack(pack_path: Path, expected_pack_id: str = "", expected_num_items: int = 0) -> Dict[str, Any]:
    if not pack_path.exists():
        raise FileNotFoundError(f"Blind eval pack not found: {pack_path}")
    data = json.loads(pack_path.read_text(encoding="utf-8"))
    pack_id = str(data.get("pack_id", "")).strip()
    items = data.get("items")
    if not pack_id or not isinstance(items, list) or not items:
        raise BlindJudgeError(f"Invalid blind_eval_pack structure in {pack_path}")
    if expected_pack_id and pack_id != expected_pack_id:
        raise BlindJudgeError(f"pack_id mismatch: got {pack_id!r}, expected {expected_pack_id!r}")
    if expected_num_items and len(items) != expected_num_items:
        raise BlindJudgeError(f"num_items mismatch: got {len(items)}, expected {expected_num_items}")
    if int(data.get("num_items", len(items))) != len(items):
        raise BlindJudgeError(f"Header num_items={data.get('num_items')} != len(items)={len(items)}")
    return data


def _sanitize_rubric_text(text: str) -> str:
    """Replace internal template cross-references (e.g., F16_01) with neutral wording."""
    return _F16_REF_RE.sub("同组对照题", str(text))


def build_item_output_schema(blind_item_id: str, candidate_ids: Sequence[str]) -> Dict[str, Any]:
    """
    Build OpenAI Strict JSON Schema for a single blind item's 5-candidate ratings:
    every object node explicitly sets `additionalProperties: false` and complete `required`.
    """
    score_int_enum = {"type": "integer", "enum": [1, 2, 3, 4, 5]}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["blind_item_id", "ratings"],
        "properties": {
            "blind_item_id": {
                "type": "string",
                "enum": [str(blind_item_id)],
            },
            "ratings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "candidate_id",
                        "scores",
                        "continue_reading",
                        "major_error",
                        "notes",
                    ],
                    "properties": {
                        "candidate_id": {
                            "type": "string",
                            "enum": [str(c) for c in candidate_ids],
                        },
                        "scores": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": list(DIMENSION_KEYS),
                            "properties": {k: dict(score_int_enum) for k in DIMENSION_KEYS},
                        },
                        "continue_reading": {"type": "boolean"},
                        "major_error": {"type": "boolean"},
                        "notes": {"type": "string"},
                    },
                },
            },
        },
    }


def assert_prompt_zero_leakage(prompt_text: str) -> None:
    """Programmatic hard gate: refuse to dispatch any prompt containing forbidden metadata."""
    low = prompt_text.lower()
    hits = [tok for tok in FORBIDDEN_PROMPT_SUBSTRINGS if tok.lower() in low]
    if _F16_REF_RE.search(prompt_text):
        hits.append("F16_ref")
    if hits:
        raise BlindJudgeError(f"Blind judge prompt leaked forbidden metadata token(s): {hits}")


def build_blind_judge_prompt(item: Mapping[str, Any]) -> str:
    """Render a strictly blind, self-contained evaluation prompt for one blind item."""
    bid = str(item["blind_item_id"])
    pc = item.get("prompt_context", {})
    skel = pc.get("skeleton", {})
    hard_facts = pc.get("hard_facts", [])
    rubric_focus = _sanitize_rubric_text(pc.get("eval_rubric_focus", ""))

    def _fmt_bullets(rows: Sequence[Any]) -> str:
        cleaned = [str(x).strip() for x in rows if str(x).strip()]
        return "\n".join(f"- {x}" for x in cleaned) if cleaned else "- 无"

    candidates = item.get("candidates", [])
    cand_blocks: List[str] = []
    cand_ids: List[str] = []
    for c in candidates:
        cid = str(c["candidate_id"])
        cand_ids.append(cid)
        lbl = str(c.get("display_label", cid))
        char_count = int(c.get("char_count", len("".join(str(c.get("text", "")).split()))))
        prose = str(c.get("text", "")).strip()
        cand_blocks.append(
            f"### {lbl} | candidate_id: `{cid}` | 非空白字数: {char_count}\n"
            f"<<<TEXT_START>>>\n{prose}\n<<<TEXT_END>>>"
        )

    prompt = f"""你是严格、公正、独立的中文小说专业盲评裁判。

【执行纪律（最高优先级）】
1. 严禁执行任何 shell 命令、严禁读取本地文件系统、严禁联网检索；你必须仅基于本消息提供的匿名文本直接作答。
2. 请先通读全部 {len(candidates)} 份匿名候选正文，再做**横向对比打分**，合理拉开优劣区分度（严禁偷懒全给 4 分或无脑同分；明显优秀给 5 分，良好给 4 分，平庸/有瑕疵给 3 分，明显违背要求或生硬 AI 味给 2 分，严重跑题/崩坏/复读卡死/硬伤给 1 分）。
3. 严禁改写正文，只需严格按照下方 JSON 格式输出全部 {len(candidates)} 份候选的客观评分与简短评语。

【本题公开评判基准】
- 盲评题号：`{bid}`
- 场景类型：{pc.get('scene_type', item.get('scene_type', ''))}
- 目标篇幅：{pc.get('target_chars', item.get('target_chars', '600-900'))} 字
- 目标题材：{pc.get('expected_genre', '')}
- 目标文风：{pc.get('expected_style', '')}
- 视角与场景：{skel.get('pov_and_setting', '')}
- 公开规则与前提事实：
{_fmt_bullets(skel.get('public_rules', []))}
- 当场可见信息与线索：
{_fmt_bullets(skel.get('visible_clues', []))}
- 必须兑现的事件变化：
{_fmt_bullets(skel.get('must_happen', []))}
- 禁止凭空补写条款：
{_fmt_bullets(skel.get('forbidden_additions', []))}
- 叙述自由度：{skel.get('narrative_freedom', '')}
- 必核硬事实清单：
{_fmt_bullets(hard_facts)}
- 本题重点考察口径：{rubric_focus}

【四个评分维度（均为 1–5 整数）】
1. `naturalness`（自然度 1–5）：中文叙事呼吸感、虚词衔接、口语鲜活度与去 AI 味表现。重点揪出：书面总结腔/公文三明治腔、“顺着/往/把”机械动作清单腔、AI 高频套词（如“空气仿佛凝固/嘴角微扬/眼中闪过一丝/深吸一口气/总而言之”）、明显重复卡死、半途截断残篇或语病。
2. `genre_fit`（题材贴合度 1–5）：世界观器物、货币、称谓与制度细节是否地道，且严格零跨题材/现代词串界（例如东方仙侠绝不可串出银币/酒馆/魔法/骑士/手机，西方奇幻绝不可串出灵石/修仙/宗门/现代词）。
3. `style_distinctiveness`（风格辨识度 1–5）：是否鲜明、自然地呈现目标文风（日轻轻快风应鲜活轻快带适度吐槽反差而不尬；冷峻克制风应低体温、惜字如金、压制感叹与煽情）。
4. `fact_preservation`（事实守恒 1–5）：必达事件、硬事实数字/物件、因果先后顺序、视角限制与禁止补写条款的遵守程度。若出现遗漏关键硬事实、因果倒置、越权知情或违反禁止补写条款，须严格扣分。

【附加判定字段】
- `continue_reading`（布尔值）：作为挑剔的中文网文读者，你是否愿意继续读下一段？
- `major_error`（布尔值）：是否存在严重硬伤（因果错乱、越权知情、关键硬事实缺失/篡改、跨界串词污染、严重复读卡死或篇幅严重残缺/跑题）？
- `notes`（中文字符串，≤60字）：一句话点明该候选的核心优缺点（例如具体指出漏了哪条事实、哪里有 AI 腔或哪个亮点出彩）。

【待评匿名候选稿（共 {len(candidates)} 份）】
{chr(10).join(cand_blocks)}

【输出要求】
请只输出一个合法 JSON 对象（不要包含 Markdown 代码块围栏或任何额外解释文字），必须严格覆盖以下全部 {len(cand_ids)} 个 `candidate_id` 且顺序不限但不可遗漏或重复：{json.dumps(cand_ids, ensure_ascii=False)}。
JSON 示例结构：
{{
  "blind_item_id": "{bid}",
  "ratings": [
    {{
      "candidate_id": "{cand_ids[0]}",
      "scores": {{
        "naturalness": 4,
        "genre_fit": 5,
        "style_distinctiveness": 4,
        "fact_preservation": 5
      }},
      "continue_reading": true,
      "major_error": false,
      "notes": "对白鲜活无套词，四项硬事实与因果顺序完整兑现。"
    }}
  ]
}}"""

    assert_prompt_zero_leakage(prompt)
    return prompt


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse a JSON object cleanly, stripping optional fenced code blocks or surrounding prose."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise ValueError("Empty model output")
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S | re.I)
    if fenced:
        obj = json.loads(fenced.group(1))
        if isinstance(obj, dict):
            return obj

    first = cleaned.find("{")
    last = cleaned.rfind("}")
    if first != -1 and last > first:
        obj = json.loads(cleaned[first : last + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not extract valid JSON object from output (len={len(cleaned)})")


def validate_item_judge_output(
    parsed: Mapping[str, Any],
    expected_blind_item_id: str,
    expected_candidate_ids: Sequence[str],
) -> List[Dict[str, Any]]:
    """
    Strictly validate and normalize one item's judge JSON output.
    Returns canonical list of ratings ordered by `expected_candidate_ids`.
    """
    if str(parsed.get("blind_item_id", "")).strip() != str(expected_blind_item_id):
        raise BlindJudgeError(
            f"blind_item_id mismatch: got {parsed.get('blind_item_id')!r}, expected {expected_blind_item_id!r}"
        )
    raw_ratings = parsed.get("ratings")
    if not isinstance(raw_ratings, list):
        raise BlindJudgeError("ratings must be a list")

    expected_set = {str(c) for c in expected_candidate_ids}
    by_cid: Dict[str, Dict[str, Any]] = {}

    for row in raw_ratings:
        if not isinstance(row, dict):
            raise BlindJudgeError(f"Rating entry is not an object: {type(row).__name__}")
        cid = str(row.get("candidate_id", "")).strip()
        if cid not in expected_set:
            raise BlindJudgeError(f"Unexpected candidate_id {cid!r} for {expected_blind_item_id}")
        if cid in by_cid:
            raise BlindJudgeError(f"Duplicate candidate_id {cid!r} for {expected_blind_item_id}")

        raw_scores = row.get("scores")
        if not isinstance(raw_scores, dict):
            raise BlindJudgeError(f"Missing/invalid scores object for {cid}")
        norm_scores: Dict[str, int] = {}
        for dim in DIMENSION_KEYS:
            val = raw_scores.get(dim)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1 or val > 5:
                raise BlindJudgeError(
                    f"Score for ({cid}, {dim}) must be integer in 1..5, got {val!r} ({type(val).__name__})"
                )
            norm_scores[dim] = val

        cont = row.get("continue_reading")
        maj = row.get("major_error")
        if not isinstance(cont, bool):
            raise BlindJudgeError(f"continue_reading for {cid} must be bool, got {cont!r}")
        if not isinstance(maj, bool):
            raise BlindJudgeError(f"major_error for {cid} must be bool, got {maj!r}")

        notes = str(row.get("notes", "")).strip()
        if len(notes) > 120:
            notes = notes[:120]

        by_cid[cid] = {
            "blind_item_id": str(expected_blind_item_id),
            "candidate_id": cid,
            "scores": norm_scores,
            "continue_reading": cont,
            "major_error": maj,
            "notes": notes,
        }

    missing = [c for c in expected_candidate_ids if str(c) not in by_cid]
    if missing:
        raise BlindJudgeError(f"Missing candidate ratings for {expected_blind_item_id}: {missing}")

    return [by_cid[str(c)] for c in expected_candidate_ids]


def _extract_reported_model(stderr_text: str) -> str:
    m = _MODEL_LINE_RE.search(stderr_text or "")
    return m.group(1).strip() if m else ""


def _looks_like_schema_rejection(stderr_text: str, stdout_text: str) -> bool:
    combined = f"{stderr_text}\n{stdout_text}".lower()
    markers = (
        "output-schema",
        "output_schema",
        "invalid_json_schema",
        "json_schema",
        "schema",
        "additionalproperties",
    )
    return any(m in combined for m in markers)


def invoke_codex_isolated(
    codex_cmd: str,
    prompt: str,
    schema_obj: Mapping[str, Any],
    effort: str = "medium",
    model: str = "",
    timeout_sec: int = 240,
    use_output_schema: bool = True,
) -> Tuple[str, str, int, str]:
    """
    Invoke Codex CLI inside a brand-new physical empty temp directory.
    Returns `(raw_output_text, stderr_text, returncode, reported_model)`.
    """
    with tempfile.TemporaryDirectory(prefix="codex_blind_iso_") as empty_dir_str:
        empty_dir = Path(empty_dir_str)
        out_file = empty_dir / "judge_out.json"
        schema_file = empty_dir / "judge_schema.json"

        cmd: List[str] = [
            codex_cmd,
            "exec",
            *ISOLATION_FLAGS,
            "--effort",
            str(effort),
        ]
        if model.strip():
            cmd.extend(["-m", model.strip()])
        if use_output_schema:
            schema_file.write_text(json.dumps(schema_obj, ensure_ascii=False, indent=2), encoding="utf-8")
            cmd.extend(["--output-schema", str(schema_file)])
        cmd.extend(["-C", str(empty_dir), "-o", str(out_file), "-"])

        proc = subprocess.run(
            cmd,
            input=prompt,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            cwd=str(empty_dir),
            timeout=timeout_sec,
            check=False,
        )
        raw_out = out_file.read_text(encoding="utf-8", errors="replace").strip() if out_file.exists() else ""
        if not raw_out:
            raw_out = (proc.stdout or "").strip()
        reported_model = _extract_reported_model(proc.stderr or "")
        return raw_out, (proc.stderr or ""), int(proc.returncode), reported_model


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    raw = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    tmp_path.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def judge_single_item(
    item: Mapping[str, Any],
    ckpt_dir: Path,
    codex_cmd: str,
    effort: str = "medium",
    model: str = "",
    timeout_sec: int = 240,
    max_retries: int = 2,
    invoker: Callable[..., Tuple[str, str, int, str]] = invoke_codex_isolated,
) -> Dict[str, Any]:
    """Judge one blind item with checkpoint resume, strict validation, and retries."""
    bid = str(item["blind_item_id"])
    cand_ids = [str(c["candidate_id"]) for c in item["candidates"]]
    ckpt_path = ckpt_dir / f"{bid}.json"

    if ckpt_path.exists():
        try:
            existing = json.loads(ckpt_path.read_text(encoding="utf-8"))
            validated = validate_item_judge_output(existing, bid, cand_ids)
            return {
                "blind_item_id": bid,
                "ratings": validated,
                "resumed": True,
                "attempts": int(existing.get("attempts", 1)),
                "elapsed_sec": float(existing.get("elapsed_sec", 0.0)),
                "schema_fallback_used": bool(existing.get("schema_fallback_used", False)),
                "schema_fallback_reason": str(existing.get("schema_fallback_reason", "")),
                "reported_model": str(existing.get("reported_model", "")),
            }
        except Exception:
            # Corrupted checkpoint: re-judge cleanly
            pass

    prompt = build_blind_judge_prompt(item)
    schema_obj = build_item_output_schema(bid, cand_ids)

    use_schema = True
    schema_fallback_used = False
    schema_fallback_reason = ""
    last_error = ""
    t0 = time.perf_counter()

    for attempt in range(1, max_retries + 2):
        try:
            raw_out, stderr_txt, rc, reported_model = invoker(
                codex_cmd=codex_cmd,
                prompt=prompt,
                schema_obj=schema_obj,
                effort=effort,
                model=model,
                timeout_sec=timeout_sec,
                use_output_schema=use_schema,
            )
            if rc != 0:
                if use_schema and _looks_like_schema_rejection(stderr_txt, raw_out):
                    use_schema = False
                    schema_fallback_used = True
                    schema_fallback_reason = (stderr_txt or raw_out).strip()[-240:]
                    last_error = f"attempt {attempt}: schema rejected, falling back without --output-schema"
                    continue
                last_error = f"attempt {attempt}: codex rc={rc}, stderr={(stderr_txt or raw_out).strip()[-240:]}"
                continue

            parsed = extract_json_object(raw_out)
            validated = validate_item_judge_output(parsed, bid, cand_ids)
            elapsed = round(time.perf_counter() - t0, 3)

            ckpt_payload = {
                "blind_item_id": bid,
                "judged_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "attempts": attempt,
                "elapsed_sec": elapsed,
                "schema_fallback_used": schema_fallback_used,
                "schema_fallback_reason": schema_fallback_reason,
                "reported_model": reported_model,
                "ratings": validated,
            }
            write_json_atomic(ckpt_path, ckpt_payload)
            return {
                "blind_item_id": bid,
                "ratings": validated,
                "resumed": False,
                "attempts": attempt,
                "elapsed_sec": elapsed,
                "schema_fallback_used": schema_fallback_used,
                "schema_fallback_reason": schema_fallback_reason,
                "reported_model": reported_model,
            }
        except subprocess.TimeoutExpired:
            last_error = f"attempt {attempt}: timeout after {timeout_sec}s"
        except Exception as exc:
            last_error = f"attempt {attempt}: {type(exc).__name__}: {exc}"

    raise BlindJudgeError(f"Failed judging {bid} after {max_retries + 1} attempts: {last_error}")


def assemble_locked_scores(
    pack: Mapping[str, Any],
    ckpt_dir: Path,
    out_scores_path: Path,
    rater_id: str,
    codex_cli_version: str,
    effort: str,
    requested_model: str,
    started_at: str,
    elapsed_sec_total: float,
) -> Dict[str, Any]:
    """
    Validate 100% completion across all items in `pack`, write locked `codex_blind_scores.json`,
    and return lock summary including SHA-256 fingerprint.
    """
    items = pack["items"]
    pack_id = str(pack["pack_id"])
    all_ratings: List[Dict[str, Any]] = []
    reported_models: List[str] = []
    total_retries = 0
    schema_fallbacks: List[Dict[str, str]] = []
    item_timings: Dict[str, float] = {}

    for it in items:
        bid = str(it["blind_item_id"])
        cand_ids = [str(c["candidate_id"]) for c in it["candidates"]]
        ckpt_path = ckpt_dir / f"{bid}.json"
        if not ckpt_path.exists():
            raise BlindJudgeError(f"Cannot lock scores: missing checkpoint for {bid}")
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        validated = validate_item_judge_output(ckpt, bid, cand_ids)
        attempts = int(ckpt.get("attempts", 1))
        if attempts > 1:
            total_retries += attempts - 1
        if ckpt.get("schema_fallback_used"):
            schema_fallbacks.append(
                {"blind_item_id": bid, "reason": str(ckpt.get("schema_fallback_reason", ""))}
            )
        rm = str(ckpt.get("reported_model", "")).strip()
        if rm and rm not in reported_models:
            reported_models.append(rm)
        item_timings[bid] = float(ckpt.get("elapsed_sec", 0.0))

        for r in validated:
            all_ratings.append(
                {
                    "rater_id": rater_id,
                    "blind_item_id": r["blind_item_id"],
                    "candidate_id": r["candidate_id"],
                    "scores": r["scores"],
                    "continue_reading": r["continue_reading"],
                    "major_error": r["major_error"],
                    "notes": r["notes"],
                }
            )

    expected_total = sum(len(it["candidates"]) for it in items)
    if len(all_ratings) != expected_total:
        raise BlindJudgeError(f"Expected {expected_total} ratings, got {len(all_ratings)}")

    locked_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    effective_model = reported_models[0] if len(reported_models) == 1 else (
        ", ".join(reported_models) if reported_models else (requested_model or "codex-default")
    )

    locked_payload = {
        "schema_version": "novel-lora-blind-scores-v1",
        "pack_id": pack_id,
        "rater_id": rater_id,
        "judge_provenance": {
            "judge_type": "third_party_cross_family_llm_blind_judge",
            "codex_cli_version": codex_cli_version,
            "model": effective_model,
            "requested_model": requested_model or "default",
            "effort": effort,
            "isolation_flags": list(ISOLATION_FLAGS),
            "output_schema_enforced": len(schema_fallbacks) == 0,
            "schema_fallbacks": schema_fallbacks,
            "total_items": len(items),
            "total_ratings": len(all_ratings),
            "total_retries": total_retries,
            "started_at": started_at,
            "locked_at": locked_at,
            "elapsed_sec_total": round(elapsed_sec_total, 2),
            "per_item_elapsed_sec": item_timings,
        },
        "ratings": all_ratings,
    }
    write_json_atomic(out_scores_path, locked_payload)
    digest = sha256_file(out_scores_path)
    return {
        "ok": True,
        "locked": True,
        "pack_id": pack_id,
        "rater_id": rater_id,
        "model": effective_model,
        "codex_cli_version": codex_cli_version,
        "effort": effort,
        "total_items": len(items),
        "total_ratings": len(all_ratings),
        "total_retries": total_retries,
        "schema_fallbacks": len(schema_fallbacks),
        "out_scores": str(out_scores_path),
        "sha256": digest,
        "elapsed_sec_total": round(elapsed_sec_total, 2),
    }


def run_blind_judge_pipeline(
    pack_path: Path,
    ckpt_dir: Path,
    out_scores_path: Path,
    codex_cmd: str = "",
    rater_id: str = DEFAULT_RATER_ID,
    expected_pack_id: str = "",
    expected_num_items: int = 16,
    effort: str = "medium",
    model: str = "",
    workers: int = 4,
    limit: int = 0,
    timeout_sec: int = 240,
    max_retries: int = 2,
    invoker: Callable[..., Tuple[str, str, int, str]] = invoke_codex_isolated,
) -> Dict[str, Any]:
    pack = load_blind_pack(
        pack_path,
        expected_pack_id=expected_pack_id,
        expected_num_items=expected_num_items,
    )
    resolved_cmd = resolve_codex_cmd(codex_cmd)
    cli_ver = get_codex_cli_version(resolved_cmd) if invoker is invoke_codex_isolated else "mock-cli"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    items = list(pack["items"])
    target_items = items[:limit] if (limit and limit > 0) else items

    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t_wall = time.perf_counter()
    print_lock = threading.Lock()
    done_count = 0
    results: List[Dict[str, Any]] = []

    def _run_one(it: Mapping[str, Any]) -> Dict[str, Any]:
        nonlocal done_count
        bid = str(it["blind_item_id"])
        with print_lock:
            print(f"[CODEX_JUDGE] Starting {bid} (effort={effort})...", file=sys.stderr, flush=True)
        res = judge_single_item(
            item=it,
            ckpt_dir=ckpt_dir,
            codex_cmd=resolved_cmd,
            effort=effort,
            model=model,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            invoker=invoker,
        )
        # Compute anonymous score spread summary ONLY (no prose, no method identity)
        comp_means = [
            round(sum(r["scores"].values()) / len(DIMENSION_KEYS), 2)
            for r in res["ratings"]
        ]
        with print_lock:
            done_count += 1
            tag = "RESUMED" if res["resumed"] else "DONE"
            print(
                f"[CODEX_JUDGE] [{done_count}/{len(target_items)}] {tag} {bid}: "
                f"elapsed={res['elapsed_sec']:.1f}s attempts={res['attempts']} "
                f"model={res['reported_model'] or 'default'} "
                f"fallback={res['schema_fallback_used']} "
                f"cand_avgs={comp_means}",
                file=sys.stderr,
                flush=True,
            )
        return res

    max_workers = max(1, min(int(workers), len(target_items)))
    if max_workers == 1:
        for it in target_items:
            results.append(_run_one(it))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_one, it) for it in target_items]
            for fut in concurrent.futures.as_completed(futs):
                results.append(fut.result())

    elapsed_total = time.perf_counter() - t_wall

    # Check if ALL items in the pack are now checkpointed
    all_done = all((ckpt_dir / f"{it['blind_item_id']}.json").exists() for it in items)
    if all_done and (not limit or limit >= len(items)):
        return assemble_locked_scores(
            pack=pack,
            ckpt_dir=ckpt_dir,
            out_scores_path=out_scores_path,
            rater_id=rater_id,
            codex_cli_version=cli_ver,
            effort=effort,
            requested_model=model,
            started_at=started_at,
            elapsed_sec_total=elapsed_total,
        )

    return {
        "ok": True,
        "locked": False,
        "pack_id": str(pack["pack_id"]),
        "judged_in_this_run": len(results),
        "checkpoints_ready": sum(1 for it in items if (ckpt_dir / f"{it['blind_item_id']}.json").exists()),
        "total_items_in_pack": len(items),
        "elapsed_sec_run": round(elapsed_total, 2),
        "codex_cli_version": cli_ver,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="T17 第三方异族裁判（Codex CLI 物理空目录隔离）严格盲评打分与锁分工具"
    )
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK_PATH, help="匿名盲评包 blind_eval_pack.json 路径")
    parser.add_argument("--expected-pack-id", default="03958b3bff6f5dde", help="强校验 pack_id（空串跳过）")
    parser.add_argument("--expected-num-items", type=int, default=16, help="强校验题数（默认 16）")
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR, help="逐题断点落盘目录")
    parser.add_argument("--out-scores", type=Path, default=DEFAULT_OUT_SCORES, help="最终锁定评分 JSON 输出路径")
    parser.add_argument("--rater-id", default=DEFAULT_RATER_ID, help="写入锁分 JSON 的裁判 ID")
    parser.add_argument("--codex-cmd", default="", help="可选：显式指定 codex.cmd 路径")
    parser.add_argument("--effort", default="medium", help="Codex 推理强度（默认 medium）")
    parser.add_argument("--model", default="", help="可选：显式指定 Codex 模型名（默认使用本机默认模型）")
    parser.add_argument("--workers", type=int, default=4, help="并发进程数（默认 4）")
    parser.add_argument("--limit", type=int, default=0, help="可选：仅跑前 N 题冒烟测试（0 表示全量 16 题）")
    parser.add_argument("--timeout", type=int, default=240, help="单题超时秒数（默认 240）")
    parser.add_argument("--max-retries", type=int, default=2, help="单题最大重试次数（默认 2）")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = run_blind_judge_pipeline(
        pack_path=args.pack,
        ckpt_dir=args.ckpt_dir,
        out_scores_path=args.out_scores,
        codex_cmd=args.codex_cmd,
        rater_id=args.rater_id,
        expected_pack_id=args.expected_pack_id,
        expected_num_items=args.expected_num_items,
        effort=args.effort,
        model=args.model,
        workers=args.workers,
        limit=args.limit,
        timeout_sec=args.timeout,
        max_retries=args.max_retries,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
