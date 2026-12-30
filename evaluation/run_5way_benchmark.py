#!/usr/bin/env python3
"""
T15–T17 五路 16 题统一基准生成与校验驱动 (evaluation/run_5way_benchmark.py)

覆盖五路消融方法（F / P / J / A / B）与 `evaluation/final_16_benchmark_template.json` 的严格对齐：
- **F（旗舰 Prompt 基线）**：支持 `--arm F --export-prompts` 导出锁定系统/用户提示包 JSONL、
  `--arm F --import-responses` 导入并校验旗舰返回，以及可选环境变量凭证的 OpenAI 兼容 API 调用；
- **P / J / A（本地 RTX 4060 `llama-server b13792`）**：纯 Python 标准库（零 torch/requests/pyyaml 依赖），
  启动前强校验 `GET /lora-adapters` 精确文件名、每次生成前全量显式 `POST /lora-adapters`（未用槽位显式置 `0.0`）、
  强制非 C0 倍率上限（双轴 `T+S <= 1.2`，含去味轴 `<= 1.8`）与互斥约束，并在 `finally` 中全槽位归零复位；
- **B（做法 B 逐词 Logits 融合，云端 A10 24GB 推荐）**：延迟加载 `hotswap_engine/logits_fusion_engine.py`
  （`delta_residual` + `per_branch_isolated`），先过 `manifest_validator.validate_adapter_stack` 硬门禁再推理；
- **硬封存门禁（`T2×S1`）**：默认跳过全部 4 题封存零样本组合（`sealed_zero_shot=true` / `T2×S1`），
  且仅当**同时**显式传入 `--allow-unseen-t2-s1` 与 `--formal-t17-unseal` 双参数时方允许开封；
  未开封前若显式点名 `T2×S1` 题号、只传单边参数，或试图共挂 `T2` 与 `S1*`，一律硬报错阻断；
- **断点续跑与下游无缝对接**：逐题追加并 `flush + fsync` 写入 UTF-8 JSONL（含 `case_id`、`method`、`text`、`meta`），
  可直接传入 `evaluation/ablation_runner.py --inputs <dir> --pack-blind`。
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.prompt_template import TEMPLATE_VERSION, render_writer_prompt  # noqa: E402
from evaluation.blind_eval_pipeline import load_benchmark_map, load_generation_records  # noqa: E402
from hotswap_engine.manifest_validator import load_manifest, validate_adapter_stack  # noqa: E402


# ---------------------------------------------------------------------------
# Constants & Locked Spec Defaults (Mirrored from configs/inference_spec.yaml)
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "novel-lora-5way-gen-v1"
PROMPT_PACK_SCHEMA_VERSION = "novel-lora-arm-f-prompts-v1"

DEFAULT_BENCHMARK_PATH = ROOT / "evaluation" / "final_16_benchmark_template.json"
DEFAULT_INFERENCE_SPEC_PATH = ROOT / "configs" / "inference_spec.yaml"

SUPPORTED_ARMS = ("F", "P", "J", "A", "B")
LOCAL_LLAMA_ARMS = ("P", "J", "A")
SEALED_MARKER_TEXT = "【封存零样本组合 T2×S1】"

# Exact GGUF filenames expected in local gguf_loras directory (overrideable via --slot-file-map)
DEFAULT_SLOT_FILENAMES: Dict[str, str] = {
    "C0": "C0_v1.gguf",
    "T1": "T1_v1.gguf",
    "T2": "T2_v1.gguf",
    "S1": "S1_r8_v1.gguf",
    "S2": "S2_v1.gguf",
    "J": "J_v1.gguf",
    "R_deai": "R_deai_v2_orpo.gguf",
}

# Recommended default scales:
# - Arm A (GGUF weight-space): T(0.45) + S(0.35) = 0.80 (<= 1.2 cap; sweet spot 0.7-0.8)
# - Arm B (Logits delta_residual): T(0.60) + S(0.55) = 1.15 (<= 1.2 cap; aligned to logits_fusion_engine.py)
# - Arm J (Joint single adapter on frozen C0): J(1.00) (<= 1.2 cap)
DEFAULT_ARM_A_SCALES: Dict[str, float] = {
    "C0": 1.0,
    "T1": 0.45,
    "T2": 0.45,
    "S1": 0.35,
    "S2": 0.35,
    "R_deai": 0.0,
}

DEFAULT_ARM_B_SCALES: Dict[str, float] = {
    "C0": 1.0,
    "T1": 0.60,
    "T2": 0.60,
    "S1": 0.55,
    "S2": 0.55,
    "R_deai": 0.0,
}

DEFAULT_ARM_J_SCALE = 1.0
MAX_SINGLE_SLOT_SCALE = 1.5
MAX_NON_C0_SUM_NO_DEAI = 1.2
MAX_NON_C0_SUM_WITH_DEAI = 1.8

FLAGSHIP_SYSTEM_PROMPT = (
    "你是一位经验丰富的中文商业网文作家。请严格按照用户提供的公开设定、可见线索与必须兑现的事件骨架，"
    "按指定题材与文风撰写一段自然连贯的中文小说正文。\n"
    "硬性要求：\n"
    "1. 100% 遵守全部硬事实（人名/身份、物件、数字、规条与先后因果顺序），严禁越权知情或违反禁止补写条款；\n"
    "2. 严格保持题材词域纯净（西幻不串仙侠/现代词，仙侠不串西幻/现代词）；\n"
    "3. 避免“空气仿佛凝固”“嘴角微扬”“眼中闪过一丝”“总而言之”等机械 AI 套词，写出自然中文呼吸与鲜活对白；\n"
    "4. 严格控制篇幅在目标字数区间内，只输出小说正文，不要附加标题、说明、点评或 Markdown 代码块。"
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class SealGateError(RuntimeError):
    """Raised whenever sealed T2×S1 rules are violated or partially bypassed."""


class AdapterGuardrailError(RuntimeError):
    """Raised when llama-server adapter verification or scale caps fail."""


# ---------------------------------------------------------------------------
# Inference Spec Loader (Stdlib-Only YAML Subset Parser)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class InferenceSpec:
    spec_version: str = "2.2-t02-v1"
    template_version: str = TEMPLATE_VERSION
    response_separator: str = "\n\n### 正文开始\n"
    base_model_hf_id: str = "Qwen/Qwen3-8B-Base"
    base_revision_sha: str = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
    eos_token_id: int = 151643
    do_sample: bool = True
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    repetition_penalty: float = 1.08
    max_new_tokens: int = 900
    seed_base: int = 42
    stop_strings: Tuple[str, ...] = ("### 骨架", "【控制条件】")

    def to_decoding_dict(self, seed: int) -> Dict[str, Any]:
        return {
            "do_sample": self.do_sample,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
            "max_new_tokens": self.max_new_tokens,
            "seed": seed,
            "stop_strings": list(self.stop_strings),
            "eos_token_id": self.eos_token_id,
        }


def _strip_yaml_comment(raw: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    out_chars: List[str] = []
    for ch in raw:
        if escaped:
            out_chars.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_double:
            out_chars.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            out_chars.append(ch)
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            out_chars.append(ch)
            continue
        if ch == "#" and not in_single and not in_double:
            break
        out_chars.append(ch)
    return "".join(out_chars).strip()


def _parse_yaml_scalar(raw: str) -> Any:
    val = _strip_yaml_comment(raw)
    if not val:
        return ""
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        if val.startswith('"'):
            return json.loads(val)
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if val.startswith("[") and val.endswith("]"):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            inner = val[1:-1].strip()
            return [_parse_yaml_scalar(x) for x in inner.split(",") if x.strip()]
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def load_inference_spec(spec_path: Path = DEFAULT_INFERENCE_SPEC_PATH) -> InferenceSpec:
    """
    Parse `configs/inference_spec.yaml` using Python stdlib only (no PyYAML required).
    Falls back to locked defaults only if file is absent.
    """
    if not spec_path.exists():
        return InferenceSpec()

    parsed: Dict[str, Any] = {}
    current_section: Optional[str] = None
    current_list_key: Optional[Tuple[Optional[str], str]] = None

    for raw_line in spec_path.read_text(encoding="utf-8-sig").splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        stripped = raw_line.strip()

        if stripped.startswith("- "):
            if current_list_key is not None:
                sec, key = current_list_key
                item_val = _parse_yaml_scalar(stripped[2:])
                target = parsed.setdefault(sec, {}) if sec else parsed
                target.setdefault(key, []).append(item_val)
            continue

        if ":" not in stripped:
            continue
        key_part, val_part = stripped.split(":", 1)
        key_name = key_part.strip()
        val_clean = _strip_yaml_comment(val_part)

        if indent == 0:
            if not val_clean:
                current_section = key_name
                current_list_key = None
                parsed.setdefault(current_section, {})
            else:
                current_section = None
                current_list_key = None
                parsed[key_name] = _parse_yaml_scalar(val_part)
        else:
            if not val_clean:
                current_list_key = (current_section, key_name)
                if current_section:
                    parsed.setdefault(current_section, {}).setdefault(key_name, [])
                else:
                    parsed.setdefault(key_name, [])
            else:
                current_list_key = None
                if current_section:
                    parsed.setdefault(current_section, {})[key_name] = _parse_yaml_scalar(val_part)
                else:
                    parsed[key_name] = _parse_yaml_scalar(val_part)

    base = parsed.get("base_model", {})
    dec = parsed.get("decoding_defaults", {})
    raw_stops = dec.get("stop_strings", ["### 骨架", "【控制条件】"])
    stops = tuple(str(s) for s in raw_stops if str(s))

    return InferenceSpec(
        spec_version=str(parsed.get("spec_version", InferenceSpec.spec_version)),
        template_version=str(parsed.get("template_version", TEMPLATE_VERSION)),
        response_separator=str(parsed.get("response_separator", InferenceSpec.response_separator)),
        base_model_hf_id=str(base.get("hf_id", InferenceSpec.base_model_hf_id)),
        base_revision_sha=str(base.get("revision_sha", InferenceSpec.base_revision_sha)),
        eos_token_id=int(base.get("eos_token_id", InferenceSpec.eos_token_id)),
        do_sample=bool(dec.get("do_sample", True)),
        temperature=float(dec.get("temperature", 0.7)),
        top_p=float(dec.get("top_p", 0.9)),
        top_k=int(dec.get("top_k", 40)),
        repetition_penalty=float(dec.get("repetition_penalty", 1.08)),
        max_new_tokens=int(dec.get("max_new_tokens", 900)),
        seed_base=int(dec.get("seed_base", 42)),
        stop_strings=stops,
    )


# ---------------------------------------------------------------------------
# Hard T2×S1 Dual-Flag Seal Gate & Case Selection
# ---------------------------------------------------------------------------

def is_sealed_t2_s1_case(case: Mapping[str, Any]) -> bool:
    if bool(case.get("sealed_zero_shot", False)):
        return True
    quad = str(case.get("quadrant", "")).strip()
    if quad in {"T2×S1", "T2xS1"}:
        return True
    genre = str(case.get("genre_code", "")).strip()
    style = str(case.get("style_code", "")).strip()
    if genre == "T2" and style.startswith("S1"):
        return True
    return False


def check_unseal_authorization(allow_unseen_t2_s1: bool, formal_t17_unseal: bool) -> bool:
    """
    Enforce dual-flag T2×S1 unseal gate:
    - False + False -> sealed (returns False)
    - True  + True  -> authorized formal T17 unseal (returns True)
    - Partial flag  -> hard error (SealGateError)
    """
    if allow_unseen_t2_s1 and formal_t17_unseal:
        return True
    if allow_unseen_t2_s1 != formal_t17_unseal:
        raise SealGateError(
            "T2×S1 封存门禁拦截：开封必须同时显式传入 `--allow-unseen-t2-s1` 与 `--formal-t17-unseal` 两个参数，"
            "禁止单边解封。"
        )
    return False


def assert_no_sealed_t2_s1_coactivation(
    slot_scales: Mapping[str, float],
    unseal_authorized: bool,
    context: str = "",
) -> None:
    """Adapter-level second barrier: forbid T2>0 and S1*>0 co-activation whenever sealed."""
    t2_active = any(k.startswith("T2") and float(v) > 0.0 for k, v in slot_scales.items())
    s1_active = any(k.startswith("S1") and float(v) > 0.0 for k, v in slot_scales.items())
    if t2_active and s1_active and not unseal_authorized:
        ctx = f" ({context})" if context else ""
        raise SealGateError(
            f"T2×S1 封存门禁拦截{ctx}：禁止在未正式开封前同时激活 T2 与 S1* 适配器（scales={dict(slot_scales)}）。"
        )


def load_ordered_benchmark_cases(benchmark_path: Path = DEFAULT_BENCHMARK_PATH) -> List[Dict[str, Any]]:
    data = json.loads(benchmark_path.read_text(encoding="utf-8"))
    cases = list(data.get("cases", []))
    if not cases:
        raise ValueError(f"Benchmark template has no cases: {benchmark_path}")
    return cases


def select_benchmark_cases(
    cases: Sequence[Dict[str, Any]],
    allow_unseen_t2_s1: bool = False,
    formal_t17_unseal: bool = False,
    requested_case_ids: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Return `(selected_cases, skipped_sealed_cases)`.
    - If sealed and `requested_case_ids` explicitly names any sealed T2×S1 case -> raise SealGateError.
    - If sealed and no sealed case was explicitly named -> strictly skip all sealed T2×S1 cases.
    """
    unseal_ok = check_unseal_authorization(allow_unseen_t2_s1, formal_t17_unseal)
    case_map = {str(c["case_id"]): c for c in cases}

    if requested_case_ids:
        unknown = [cid for cid in requested_case_ids if cid not in case_map]
        if unknown:
            raise ValueError(f"Unknown case_id(s): {unknown}")
        req_set = set(requested_case_ids)
        target_cases = [c for c in cases if str(c["case_id"]) in req_set]
        if not unseal_ok:
            blocked = [str(c["case_id"]) for c in target_cases if is_sealed_t2_s1_case(c)]
            if blocked:
                raise SealGateError(
                    f"T2×S1 封存门禁拦截：显式请求了封存零样本题目 {blocked}，但未同时传入 "
                    "`--allow-unseen-t2-s1 --formal-t17-unseal`。"
                )
        return target_cases, []

    selected: List[Dict[str, Any]] = []
    skipped_sealed: List[Dict[str, Any]] = []
    for c in cases:
        if is_sealed_t2_s1_case(c) and not unseal_ok:
            skipped_sealed.append(c)
        else:
            selected.append(c)
    return selected, skipped_sealed


# ---------------------------------------------------------------------------
# Prompt Rendering & Deterministic Case Seeds
# ---------------------------------------------------------------------------

def sanitize_skeleton_for_prompt(skeleton: Mapping[str, Any]) -> Dict[str, Any]:
    """Strip internal evaluation seal annotation from narrative_freedom so prompt distribution stays clean."""
    cleaned = dict(skeleton)
    if "narrative_freedom" in cleaned:
        cleaned["narrative_freedom"] = (
            str(cleaned["narrative_freedom"]).replace(SEALED_MARKER_TEXT, "").strip()
        )
    return cleaned


def build_case_prompt(
    case: Mapping[str, Any],
    spec: InferenceSpec,
    include_separator: bool = True,
) -> str:
    """
    Render exact `v2.2-neutral-skeleton-1.0` writer prompt using `data_pipeline/prompt_template.py`.
    When `include_separator=True` (Arms P/J/A/B), appends locked `spec.response_separator`.
    """
    skel = sanitize_skeleton_for_prompt(case["skeleton"])
    base_prompt = render_writer_prompt(
        skeleton=skel,
        genre_label=str(case.get("genre_tag", "")),
        style_label=str(case.get("style_tag", "")),
        target_chars=str(case.get("target_chars", "600-900")),
    )
    if include_separator:
        return base_prompt.rstrip() + spec.response_separator
    return base_prompt


def build_case_seed_map(cases: Sequence[Mapping[str, Any]], seed_base: int) -> Dict[str, int]:
    """
    Derive deterministic, case-aligned seeds (`seed_base + canonical_index`) so Arms P, J, A, B
    receive the exact same RNG seed for each `case_id` regardless of filtering or resume order.
    """
    ordered_ids = sorted(str(c["case_id"]) for c in cases)
    return {cid: int(seed_base) + idx for idx, cid in enumerate(ordered_ids)}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def count_non_ws_chars(text: str) -> int:
    return len("".join(text.split()))


# ---------------------------------------------------------------------------
# Scale Parsing, Mutual Exclusivity & Cap Guardrails
# ---------------------------------------------------------------------------

def parse_kv_map(raw: str) -> Dict[str, str]:
    result: Dict[str, str] = {}
    raw = raw.strip()
    if not raw:
        return result
    if raw.startswith("{"):
        parsed = json.loads(raw)
        return {str(k).strip(): str(v).strip() for k, v in parsed.items()}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid key=value entry: {item!r}")
        k, v = item.split("=", 1)
        result[k.strip()] = v.strip()
    return result


def parse_scales_override(raw: str) -> Dict[str, float]:
    return {k: float(v) for k, v in parse_kv_map(raw).items()}


def validate_slot_scales(
    slot_scales: Mapping[str, float],
    unseal_authorized: bool,
    context: str = "",
) -> None:
    """
    Enforce single-slot bounds, mutual exclusivity, T2×S1 seal gate, and non-C0 sum caps:
    - Each slot in [0.0, 1.5]
    - Never T1>0 & T2>0, never S1>0 & S2>0, never J>0 with any T/S/R_deai > 0
    - Non-C0 sum <= 1.2 (2-axis T+S or J) or <= 1.8 (when R_deai > 0)
    """
    ctx = f" ({context})" if context else ""
    active_non_c0: Dict[str, float] = {}
    for slot, raw_val in slot_scales.items():
        val = float(raw_val)
        if val < 0.0 or val > MAX_SINGLE_SLOT_SCALE:
            raise AdapterGuardrailError(
                f"槽位倍率越界{ctx}：{slot}={val}，合法区间为 [0.0, {MAX_SINGLE_SLOT_SCALE}]。"
            )
        if slot != "C0" and val > 0.0:
            active_non_c0[slot] = val

    assert_no_sealed_t2_s1_coactivation(slot_scales, unseal_authorized=unseal_authorized, context=context)

    has_t1 = any(k.startswith("T1") for k in active_non_c0)
    has_t2 = any(k.startswith("T2") for k in active_non_c0)
    has_s1 = any(k.startswith("S1") for k in active_non_c0)
    has_s2 = any(k.startswith("S2") for k in active_non_c0)
    has_j = "J" in active_non_c0
    has_deai = any(k.startswith("R_deai") for k in active_non_c0)

    if has_t1 and has_t2:
        raise AdapterGuardrailError(f"互斥槽位冲突{ctx}：禁止同时激活 T1 与 T2 ({active_non_c0})。")
    if has_s1 and has_s2:
        raise AdapterGuardrailError(f"互斥槽位冲突{ctx}：禁止同时激活 S1 与 S2 ({active_non_c0})。")
    if has_j and len(active_non_c0) > 1:
        raise AdapterGuardrailError(f"互斥槽位冲突{ctx}：J 不可与其他专项分支同时激活 ({active_non_c0})。")

    non_c0_sum = sum(active_non_c0.values())
    cap = MAX_NON_C0_SUM_WITH_DEAI if has_deai else MAX_NON_C0_SUM_NO_DEAI
    if non_c0_sum > cap + 1e-9:
        raise AdapterGuardrailError(
            f"非 C0 倍率之和超限{ctx}：sum={non_c0_sum:.4f} > {cap:.2f}（active={active_non_c0}）。"
        )


def resolve_case_logical_scales(
    arm: str,
    case: Mapping[str, Any],
    scale_overrides: Optional[Mapping[str, float]] = None,
    enable_deai: bool = False,
) -> Dict[str, float]:
    """Compute desired logical slot scales for a given (arm, case)."""
    overrides = dict(scale_overrides or {})
    if arm == "P":
        return {"C0": float(overrides.get("C0", 1.0))}
    if arm == "J":
        return {
            "C0": float(overrides.get("C0", 1.0)),
            "J": float(overrides.get("J", DEFAULT_ARM_J_SCALE)),
        }
    if arm in ("A", "B"):
        defaults = dict(DEFAULT_ARM_A_SCALES if arm == "A" else DEFAULT_ARM_B_SCALES)
        for k, v in overrides.items():
            defaults[k] = float(v)
        genre_slot = str(case["genre_code"]).strip()  # "T1" or "T2"
        style_slot = str(case["style_code"]).strip()  # "S1" or "S2"
        active: Dict[str, float] = {
            "C0": float(defaults.get("C0", 1.0)),
            genre_slot: float(defaults[genre_slot]),
            style_slot: float(defaults[style_slot]),
        }
        deai_scale = float(defaults.get("R_deai", 0.0))
        if enable_deai or deai_scale > 0.0:
            if deai_scale <= 0.0:
                deai_scale = 0.75 if arm == "A" else 0.60
            active["R_deai"] = deai_scale
        return active
    raise ValueError(f"resolve_case_logical_scales does not apply to arm={arm!r}")


# ---------------------------------------------------------------------------
# Resume-Safe JSONL Storage
# ---------------------------------------------------------------------------

def load_existing_jsonl_keys(out_path: Path, expected_method: str) -> Dict[str, Dict[str, Any]]:
    """Load already-completed case records from an existing output JSONL for safe resume."""
    if not out_path.exists():
        return {}
    existing: Dict[str, Dict[str, Any]] = {}
    for line_no, raw in enumerate(out_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupted JSONL line {line_no} in {out_path}: {exc}") from exc
        if "case_id" not in row or "method" not in row or "text" not in row:
            raise ValueError(f"Malformed record on line {line_no} in {out_path}: missing required keys")
        if str(row["method"]) != expected_method:
            raise ValueError(
                f"Method mismatch in resume file {out_path} line {line_no}: "
                f"found {row['method']!r}, expected {expected_method!r}"
            )
        cid = str(row["case_id"])
        if str(row["text"]).strip():
            existing[cid] = row
    return existing


def append_jsonl_record_durable(out_path: Path, record: Mapping[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def make_generation_record(
    case: Mapping[str, Any],
    method: str,
    text: str,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "case_id": str(case["case_id"]),
        "method": str(method),
        "text": str(text).strip(),
        "quadrant": str(case.get("quadrant", "")),
        "story_group": str(case.get("story_group", "")),
        "scene_type": str(case.get("scene_type", "")),
        "sealed_zero_shot": is_sealed_t2_s1_case(case),
        "meta": meta,
    }


# ---------------------------------------------------------------------------
# Local llama-server (b13792) Client & Guardrails (Arms P / J / A)
# ---------------------------------------------------------------------------

class LlamaServerClient:
    """
    Stdlib-only client for local `llama-server` (b13792) enforcing:
    1. Exact filename verification from `GET /lora-adapters`;
    2. Explicit full-slot `POST /lora-adapters` (inactive slots set to `0.0`) before every generation;
    3. Locked `configs/inference_spec.yaml` decoding parameters & `cache_prompt: false`;
    4. Mandatory full-slot zero-reset helper for `finally:` blocks.
    """

    def __init__(self, base_url: str, timeout: int = 240) -> None:
        self.base_url = re.sub(r"/(completion|lora-adapters|v1/completions)/?$", "", base_url.rstrip("/"))
        self.timeout = int(timeout)

    def _http_json(self, path: str, method: str = "GET", payload: Any = None) -> Any:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")[:300]
            finally:
                exc.close()
            raise RuntimeError(f"llama-server {method} {url} HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"llama-server {method} {url} connection error: {exc}") from exc

    def get_lora_adapters(self) -> List[Dict[str, Any]]:
        data = self._http_json("/lora-adapters", method="GET")
        if not isinstance(data, list):
            raise AdapterGuardrailError(f"GET /lora-adapters 返回非列表：{type(data).__name__}")
        adapters: List[Dict[str, Any]] = []
        for entry in data:
            if not isinstance(entry, dict) or "id" not in entry or "path" not in entry:
                raise AdapterGuardrailError(f"GET /lora-adapters 条目缺少 id/path：{entry!r}")
            adapters.append(
                {
                    "id": int(entry["id"]),
                    "path": str(entry["path"]),
                    "filename": Path(str(entry["path"]).replace("\\", "/")).name,
                    "scale": float(entry.get("scale", 0.0)),
                }
            )
        adapters.sort(key=lambda x: x["id"])
        return adapters

    def post_lora_adapters(self, slot_payload: List[Dict[str, Any]]) -> Any:
        return self._http_json("/lora-adapters", method="POST", payload=slot_payload)

    def complete(
        self,
        prompt: str,
        spec: InferenceSpec,
        seed: int,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        stops = list(dict.fromkeys([*spec.stop_strings, "<|endoftext|>", "<|im_end|>"]))
        payload: Dict[str, Any] = {
            "prompt": prompt,
            "n_predict": int(max_tokens if max_tokens is not None else spec.max_new_tokens),
            "temperature": float(spec.temperature if spec.do_sample else 0.0),
            "top_p": float(spec.top_p),
            "top_k": int(spec.top_k),
            "repeat_penalty": float(spec.repetition_penalty),
            "seed": int(seed),
            "cache_prompt": False,
            "stop": stops,
        }
        data = self._http_json("/completion", method="POST", payload=payload)
        if "content" not in data:
            raise RuntimeError(f"POST /completion 缺少 content 字段：keys={list(data.keys())}")
        return data


def map_server_adapters_to_slots(
    loaded_adapters: Sequence[Mapping[str, Any]],
    slot_filenames: Mapping[str, str],
    required_slots: Iterable[str],
) -> Tuple[Dict[str, Dict[str, Any]], List[int]]:
    """
    Verify exact GGUF filenames reported by `GET /lora-adapters`.
    Returns `(slot_to_adapter_info, all_loaded_ids_sorted)`.
    """
    by_filename: Dict[str, List[Dict[str, Any]]] = {}
    all_ids: List[int] = []
    for item in loaded_adapters:
        fname = str(item["filename"])
        by_filename.setdefault(fname, []).append(dict(item))
        all_ids.append(int(item["id"]))

    if len(set(all_ids)) != len(all_ids):
        raise AdapterGuardrailError(f"GET /lora-adapters 存在重复槽位 id：{all_ids}")
    all_ids.sort()

    slot_to_info: Dict[str, Dict[str, Any]] = {}
    for slot, expected_fname in slot_filenames.items():
        matches = by_filename.get(expected_fname, [])
        if len(matches) > 1:
            raise AdapterGuardrailError(
                f"llama-server 重复挂载同名适配器 {expected_fname!r}（slot={slot}）：ids={[m['id'] for m in matches]}"
            )
        if len(matches) == 1:
            slot_to_info[slot] = matches[0]

    missing: List[str] = []
    for req_slot in sorted(set(required_slots)):
        if req_slot not in slot_to_info:
            expected_fname = slot_filenames.get(req_slot, f"<unmapped:{req_slot}>")
            missing.append(f"{req_slot} (expected {expected_fname})")
    if missing:
        loaded_names = [a["filename"] for a in loaded_adapters]
        raise AdapterGuardrailError(
            f"llama-server 缺少必需适配器文件：{', '.join(missing)}；当前已加载：{loaded_names}"
        )

    return slot_to_info, all_ids


def build_full_slot_post_payload(
    all_loaded_ids: Sequence[int],
    slot_to_info: Mapping[str, Mapping[str, Any]],
    active_logical_scales: Mapping[str, float],
) -> List[Dict[str, Any]]:
    """
    Build `POST /lora-adapters` array explicitly covering ALL loaded adapter IDs,
    setting every inactive slot to `0.0`.
    """
    id_to_scale: Dict[int, float] = {int(aid): 0.0 for aid in all_loaded_ids}
    for slot, scale in active_logical_scales.items():
        sc = float(scale)
        if sc == 0.0:
            continue
        if slot not in slot_to_info:
            raise AdapterGuardrailError(f"尝试激活未在 llama-server 中加载的槽位：{slot}")
        aid = int(slot_to_info[slot]["id"])
        id_to_scale[aid] = round(sc, 6)
    return [{"id": aid, "scale": id_to_scale[aid]} for aid in sorted(all_loaded_ids)]


def run_local_llama_arm(
    arm: str,
    cases: Sequence[Dict[str, Any]],
    all_cases_for_seed: Sequence[Dict[str, Any]],
    spec: InferenceSpec,
    out_path: Path,
    client: LlamaServerClient,
    slot_filenames: Mapping[str, str],
    scale_overrides: Optional[Mapping[str, float]] = None,
    enable_deai: bool = False,
    unseal_authorized: bool = False,
    resume: bool = True,
    max_tokens_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Run Arm P, J, or A on a single local `llama-server` process with full guardrails."""
    if arm not in LOCAL_LLAMA_ARMS:
        raise ValueError(f"run_local_llama_arm expects arm in {LOCAL_LLAMA_ARMS}, got {arm!r}")

    seed_map = build_case_seed_map(all_cases_for_seed, spec.seed_base)
    completed = load_existing_jsonl_keys(out_path, expected_method=arm) if resume else {}
    pending_cases = [c for c in cases if str(c["case_id"]) not in completed]

    # Pre-compute and validate every case's scales & required slots BEFORE touching the server
    per_case_scales: Dict[str, Dict[str, float]] = {}
    required_slots: Set[str] = {"C0"}
    for c in cases:
        cid = str(c["case_id"])
        if is_sealed_t2_s1_case(c) and not unseal_authorized:
            raise SealGateError(f"T2×S1 封存门禁拦截：尝试在未开封状态下运行 {cid}")
        scales = resolve_case_logical_scales(arm, c, scale_overrides=scale_overrides, enable_deai=enable_deai)
        validate_slot_scales(scales, unseal_authorized=unseal_authorized, context=f"arm={arm}, case={cid}")
        per_case_scales[cid] = scales
        for sl, sc in scales.items():
            if sc > 0.0:
                required_slots.add(sl)

    loaded_adapters = client.get_lora_adapters()
    slot_to_info, all_loaded_ids = map_server_adapters_to_slots(
        loaded_adapters=loaded_adapters,
        slot_filenames=slot_filenames,
        required_slots=required_slots,
    )

    zero_reset_payload = [{"id": aid, "scale": 0.0} for aid in all_loaded_ids]
    generated_count = 0
    skipped_resume_count = len(cases) - len(pending_cases)

    # Explicit initial full-slot zeroing before first inference + guaranteed finally zero-reset
    try:
        client.post_lora_adapters(zero_reset_payload)
        for c in pending_cases:
            cid = str(c["case_id"])
            scales = per_case_scales[cid]
            validate_slot_scales(scales, unseal_authorized=unseal_authorized, context=f"pre-post arm={arm} {cid}")
            post_payload = build_full_slot_post_payload(all_loaded_ids, slot_to_info, scales)
            client.post_lora_adapters(post_payload)

            prompt = build_case_prompt(c, spec=spec, include_separator=True)
            case_seed = seed_map[cid]
            t0 = time.perf_counter()
            resp = client.complete(
                prompt=prompt,
                spec=spec,
                seed=case_seed,
                max_tokens=max_tokens_override,
            )
            elapsed = max(1e-6, time.perf_counter() - t0)
            text = str(resp.get("content", "")).strip()
            chars = count_non_ws_chars(text)
            tokens_pred = resp.get("tokens_predicted")

            meta = {
                "schema_version": SCHEMA_VERSION,
                "arm": arm,
                "backend": "llama_server",
                "endpoint": client.base_url,
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "template_version": spec.template_version,
                "prompt_sha256": sha256_text(prompt),
                "decoding": spec.to_decoding_dict(seed=case_seed),
                "logical_scales": {k: round(float(v), 6) for k, v in scales.items()},
                "server_lora_payload": post_payload,
                "loaded_adapter_files": {
                    sl: slot_to_info[sl]["filename"] for sl in sorted(slot_to_info.keys())
                },
                "latency_sec": round(elapsed, 4),
                "tokens_predicted": tokens_pred,
                "tokens_per_sec": round(float(tokens_pred) / elapsed, 2) if tokens_pred else None,
                "non_ws_chars": chars,
                "sec_per_1k_chars": round(elapsed * 1000.0 / chars, 2) if chars > 0 else None,
            }
            record = make_generation_record(c, method=arm, text=text, meta=meta)
            append_jsonl_record_durable(out_path, record)
            generated_count += 1
    finally:
        client.post_lora_adapters(zero_reset_payload)

    return {
        "arm": arm,
        "out_path": str(out_path),
        "total_target_cases": len(cases),
        "generated_now": generated_count,
        "skipped_already_completed": skipped_resume_count,
        "loaded_slots": len(all_loaded_ids),
    }


# ---------------------------------------------------------------------------
# Arm F (Flagship Prompt Baseline): Export, Import & Optional OpenAI-Compat API
# ---------------------------------------------------------------------------

def export_arm_f_prompts(
    cases: Sequence[Dict[str, Any]],
    all_cases_for_seed: Sequence[Dict[str, Any]],
    spec: InferenceSpec,
    out_path: Path,
    system_prompt: str = FLAGSHIP_SYSTEM_PROMPT,
    unseal_authorized: bool = False,
) -> Dict[str, Any]:
    seed_map = build_case_seed_map(all_cases_for_seed, spec.seed_base)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for c in cases:
        cid = str(c["case_id"])
        if is_sealed_t2_s1_case(c) and not unseal_authorized:
            raise SealGateError(f"T2×S1 封存门禁拦截：禁止导出封存题目 {cid} 的 Arm F 提示词。")
        user_prompt = build_case_prompt(c, spec=spec, include_separator=False)
        full_prompt = f"{system_prompt.strip()}\n\n{user_prompt}"
        rows.append(
            {
                "schema_version": PROMPT_PACK_SCHEMA_VERSION,
                "case_id": cid,
                "method": "F",
                "quadrant": str(c.get("quadrant", "")),
                "story_group": str(c.get("story_group", "")),
                "scene_type": str(c.get("scene_type", "")),
                "genre_tag": str(c.get("genre_tag", "")),
                "style_tag": str(c.get("style_tag", "")),
                "target_chars": str(c.get("target_chars", "600-900")),
                "sealed_zero_shot": is_sealed_t2_s1_case(c),
                "template_version": spec.template_version,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "full_prompt": full_prompt,
                "prompt_sha256": sha256_text(user_prompt),
                "decoding_reference": spec.to_decoding_dict(seed=seed_map[cid]),
            }
        )

    out_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    return {"arm": "F", "exported_prompts": len(rows), "out_path": str(out_path)}


def _extract_response_text(row: Mapping[str, Any]) -> str:
    for key in ("text", "response", "content", "output", "generated_text"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    raise ValueError(f"Arm F response row missing non-empty text field: keys={list(row.keys())}")


def import_arm_f_responses(
    raw_path: Path,
    benchmark_cases: Mapping[str, Dict[str, Any]],
    spec: InferenceSpec,
    out_path: Path,
    model_label: str = "flagship_external",
    unseal_authorized: bool = False,
    overwrite: bool = False,
) -> Dict[str, Any]:
    raw_text = raw_path.read_text(encoding="utf-8-sig").strip()
    if not raw_text:
        raise ValueError(f"Empty Arm F responses file: {raw_path}")

    items: List[Dict[str, Any]] = []
    if raw_path.suffix.lower() == ".jsonl":
        for line_no, line in enumerate(raw_text.splitlines(), start=1):
            s = line.strip()
            if s:
                try:
                    items.append(json.loads(s))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_no} of {raw_path}: {exc}") from exc
    else:
        parsed = json.loads(raw_text)
        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, dict):
            if "records" in parsed and isinstance(parsed["records"], list):
                items = parsed["records"]
            elif "responses" in parsed and isinstance(parsed["responses"], list):
                items = parsed["responses"]
            else:
                # Support {"F16_01_T1S1_G1": "prose...", ...}
                for k, v in parsed.items():
                    if isinstance(v, str):
                        items.append({"case_id": k, "text": v})
                    elif isinstance(v, dict):
                        entry = dict(v)
                        entry.setdefault("case_id", k)
                        items.append(entry)
        else:
            raise ValueError(f"Unsupported Arm F JSON format in {raw_path}")

    if overwrite and out_path.exists():
        out_path.unlink()
    existing = load_existing_jsonl_keys(out_path, expected_method="F") if not overwrite else {}

    seen_in_import: Set[str] = set()
    imported_count = 0
    skipped_existing = 0

    for row in items:
        cid = str(row.get("case_id", "")).strip()
        if not cid or cid not in benchmark_cases:
            raise ValueError(f"Unknown or missing case_id in Arm F import: {cid!r}")
        if cid in seen_in_import:
            raise ValueError(f"Duplicate case_id in Arm F import file: {cid}")
        seen_in_import.add(cid)

        case = benchmark_cases[cid]
        if is_sealed_t2_s1_case(case) and not unseal_authorized:
            raise SealGateError(
                f"T2×S1 封存门禁拦截：导入文件包含封存零样本题目 {cid}，但未同时传入 "
                "`--allow-unseen-t2-s1 --formal-t17-unseal`。"
            )
        if cid in existing:
            skipped_existing += 1
            continue

        text = _extract_response_text(row)
        user_prompt = build_case_prompt(case, spec=spec, include_separator=False)
        meta = {
            "schema_version": SCHEMA_VERSION,
            "arm": "F",
            "backend": "flagship_import",
            "model_label": str(row.get("model_label", row.get("model", model_label))),
            "imported_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "template_version": spec.template_version,
            "prompt_sha256": sha256_text(user_prompt),
            "non_ws_chars": count_non_ws_chars(text),
        }
        if isinstance(row.get("meta"), dict):
            meta["source_meta"] = row["meta"]

        rec = make_generation_record(case, method="F", text=text, meta=meta)
        append_jsonl_record_durable(out_path, rec)
        imported_count += 1

    return {
        "arm": "F",
        "out_path": str(out_path),
        "imported_now": imported_count,
        "skipped_existing": skipped_existing,
        "total_in_file": len(existing) + imported_count,
    }


def call_openai_compatible_flagship(
    api_base_url: str,
    model_name: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    spec: InferenceSpec,
    timeout: int = 180,
) -> Tuple[str, Dict[str, Any]]:
    """Optional stdlib OpenAI-compatible chat-completions adapter hook for Arm F."""
    base = api_base_url.rstrip("/")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": float(spec.temperature),
        "top_p": float(spec.top_p),
        "max_tokens": int(spec.max_new_tokens),
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"Flagship API returned empty choices: {list(data.keys())}")
    msg = choices[0].get("message", {})
    text = str(msg.get("content", "")).strip()
    if not text:
        raise RuntimeError("Flagship API returned empty message content.")
    return text, {"usage": data.get("usage"), "finish_reason": choices[0].get("finish_reason")}


def run_arm_f_api(
    cases: Sequence[Dict[str, Any]],
    all_cases_for_seed: Sequence[Dict[str, Any]],
    spec: InferenceSpec,
    out_path: Path,
    api_base_url: str,
    api_model: str,
    api_key_env: str,
    system_prompt: str = FLAGSHIP_SYSTEM_PROMPT,
    unseal_authorized: bool = False,
    resume: bool = True,
    api_caller: Callable[..., Tuple[str, Dict[str, Any]]] = call_openai_compatible_flagship,
) -> Dict[str, Any]:
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(
            f"Arm F API 环境变量 {api_key_env!r} 未设置或为空（严禁在代码或命令参数中硬编码密钥）。"
        )
    seed_map = build_case_seed_map(all_cases_for_seed, spec.seed_base)
    completed = load_existing_jsonl_keys(out_path, expected_method="F") if resume else {}
    pending = [c for c in cases if str(c["case_id"]) not in completed]

    generated_now = 0
    for c in pending:
        cid = str(c["case_id"])
        if is_sealed_t2_s1_case(c) and not unseal_authorized:
            raise SealGateError(f"T2×S1 封存门禁拦截：禁止在未开封状态下调用 Arm F API 生成 {cid}")
        user_prompt = build_case_prompt(c, spec=spec, include_separator=False)
        t0 = time.perf_counter()
        text, api_info = api_caller(
            api_base_url=api_base_url,
            model_name=api_model,
            api_key=api_key,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            spec=spec,
        )
        elapsed = max(1e-6, time.perf_counter() - t0)
        chars = count_non_ws_chars(text)
        meta = {
            "schema_version": SCHEMA_VERSION,
            "arm": "F",
            "backend": "openai_compat_api",
            "model_label": api_model,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "template_version": spec.template_version,
            "prompt_sha256": sha256_text(user_prompt),
            "decoding_reference": spec.to_decoding_dict(seed=seed_map[cid]),
            "latency_sec": round(elapsed, 4),
            "non_ws_chars": chars,
            "sec_per_1k_chars": round(elapsed * 1000.0 / chars, 2) if chars > 0 else None,
            "api_info": api_info,
        }
        append_jsonl_record_durable(out_path, make_generation_record(c, method="F", text=text, meta=meta))
        generated_now += 1

    return {
        "arm": "F",
        "out_path": str(out_path),
        "total_target_cases": len(cases),
        "generated_now": generated_now,
        "skipped_already_completed": len(cases) - len(pending),
    }


# ---------------------------------------------------------------------------
# Arm B (Method B Token-Level Logits Fusion — Cloud A10 / Injectable Engine)
# ---------------------------------------------------------------------------

def resolve_manifest_paths_map(
    manifests_map_str: str = "",
    manifests_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """
    Resolve logical slot -> manifest path (file or dir).
    Supports either `--manifests-map C0=/stage/C0_v1,T1=/stage/T1_v1,...`
    or `--manifests-dir /stage_root` containing slot-named subdirectories.
    """
    resolved: Dict[str, Path] = {}
    if manifests_dir is not None:
        if not manifests_dir.is_dir():
            raise FileNotFoundError(f"Manifests directory not found: {manifests_dir}")
        slot_dir_candidates = {
            "C0": ("C0", "C0_v1"),
            "T1": ("T1", "T1_v1"),
            "T2": ("T2", "T2_v1"),
            "S1": ("S1", "S1_r8_v1", "S1_r8", "S1_r4_v1", "S1_r4"),
            "S2": ("S2", "S2_v1"),
            "R_deai": ("R_deai", "R_deai_v2_orpo", "R_deai_v2_sft", "R_deai_v1"),
        }
        for logical_slot, names in slot_dir_candidates.items():
            for cand_name in names:
                cand_path = manifests_dir / cand_name
                if (cand_path / "lora_manifest.json").exists():
                    resolved[logical_slot] = cand_path
                    break

    if manifests_map_str.strip():
        for slot, p_str in parse_kv_map(manifests_map_str).items():
            resolved[slot] = Path(p_str)
    return resolved


def run_arm_b_logits_fusion(
    cases: Sequence[Dict[str, Any]],
    all_cases_for_seed: Sequence[Dict[str, Any]],
    spec: InferenceSpec,
    out_path: Path,
    manifest_paths_by_slot: Mapping[str, Path],
    scale_overrides: Optional[Mapping[str, float]] = None,
    enable_deai: bool = False,
    fusion_mode: str = "delta_residual",
    kv_cache_mode: str = "per_branch_isolated",
    offload_kv_to_cpu: bool = False,
    load_in_4bit: bool = True,
    dynamic_schedule: bool = True,
    trace_dir: Optional[Path] = None,
    unseal_authorized: bool = False,
    resume: bool = True,
    max_tokens_override: Optional[int] = None,
    backend_factory: Optional[Callable[[List[Dict[str, Any]], Dict[str, Path], str, str], Any]] = None,
) -> Dict[str, Any]:
    """
    Run Arm B (Method B token-level logits fusion) grouped by quadrant.
    - Enforces dual-flag T2×S1 seal gate & non-C0 scale caps BEFORE any model load;
    - Validates every active quadrant stack through `manifest_validator.validate_adapter_stack`;
    - Lazily imports `hotswap_engine.logits_fusion_engine` so local Python 3.14 remains torch-free.
    """
    from hotswap_engine.logits_fusion_engine import (  # noqa: E402
        DecodingConfig,
        DialogueNarrationWeightScheduler,
        LogitsFusionEngine,
        ManifestGateError,
        PeftMultiBranchLogitsBackend,
        StaticWeightScheduler,
    )

    seed_map = build_case_seed_map(all_cases_for_seed, spec.seed_base)
    completed = load_existing_jsonl_keys(out_path, expected_method="B") if resume else {}
    pending_cases = [c for c in cases if str(c["case_id"]) not in completed]

    # Group cases by quadrant & pre-validate ALL manifest stacks BEFORE loading GPU weights
    by_quadrant: Dict[str, List[Dict[str, Any]]] = {}
    for c in pending_cases:
        cid = str(c["case_id"])
        if is_sealed_t2_s1_case(c) and not unseal_authorized:
            raise SealGateError(f"T2×S1 封存门禁拦截：禁止在未开封状态下运行 Arm B 题目 {cid}")
        q = str(c["quadrant"])
        by_quadrant.setdefault(q, []).append(c)

    quadrant_plans: List[Dict[str, Any]] = []
    for quad, q_cases in by_quadrant.items():
        sample_case = q_cases[0]
        logical_scales = resolve_case_logical_scales(
            "B", sample_case, scale_overrides=scale_overrides, enable_deai=enable_deai
        )
        validate_slot_scales(logical_scales, unseal_authorized=unseal_authorized, context=f"arm=B quad={quad}")

        active_logical_slots = [sl for sl, sc in logical_scales.items() if sl == "C0" or sc > 0.0]
        missing_paths = [sl for sl in active_logical_slots if sl not in manifest_paths_by_slot]
        if missing_paths:
            raise FileNotFoundError(
                f"Arm B 象限 {quad} 缺少适配器清单路径：{missing_paths}（已有：{sorted(manifest_paths_by_slot.keys())}）"
            )

        q_manifests: List[Dict[str, Any]] = []
        q_adapter_paths: Dict[str, Path] = {}
        q_actual_weights: Dict[str, float] = {}
        for logical_slot in active_logical_slots:
            m_path = Path(manifest_paths_by_slot[logical_slot])
            manifest = load_manifest(m_path)
            actual_slot = str(manifest.get("slot", logical_slot))
            q_manifests.append(manifest)
            q_adapter_paths[actual_slot] = m_path if m_path.is_dir() else m_path.parent
            q_actual_weights[actual_slot] = float(logical_scales[logical_slot])

        # Hard manifest pre-check BEFORE touching any GPU backend
        pre_report = validate_adapter_stack(
            manifests=q_manifests,
            expected_base_model=spec.base_model_hf_id,
            expected_base_revision=spec.base_revision_sha,
            expected_template_version=spec.template_version,
            scales=q_actual_weights,
            allow_unseen_t2_s1_semantic=unseal_authorized,
        )
        if not pre_report.get("ok", False):
            raise ManifestGateError(
                f"Arm B 象限 {quad} 清单硬门禁拦截：{'; '.join(pre_report.get('diffs', []))}",
                validation_report=pre_report,
            )

        branch_manifests = [m for m in q_manifests if m.get("slot") != "C0"]
        inferred_parent_mode = (
            str(branch_manifests[0].get("parent_mode", "base_plus_frozen_c0"))
            if branch_manifests
            else "base_plus_frozen_c0"
        )
        quadrant_plans.append(
            {
                "quadrant": quad,
                "cases": q_cases,
                "manifests": q_manifests,
                "adapter_paths": q_adapter_paths,
                "weights": q_actual_weights,
                "parent_mode": inferred_parent_mode,
            }
        )

    scheduler = DialogueNarrationWeightScheduler() if dynamic_schedule else StaticWeightScheduler()
    generated_count = 0
    total_pending = len(pending_cases)

    for plan_idx, plan in enumerate(quadrant_plans, start=1):
        quad = plan["quadrant"]
        print(
            f"[ARM_B] Quadrant {plan_idx}/{len(quadrant_plans)} {quad}: "
            f"loading {len(plan['adapter_paths'])} adapters ({list(plan['weights'].keys())}) "
            f"for {len(plan['cases'])} case(s)...",
            file=sys.stderr,
            flush=True,
        )
        if backend_factory is not None:
            backend = backend_factory(
                plan["manifests"],
                plan["adapter_paths"],
                plan["parent_mode"],
                quad,
            )
        else:
            backend = PeftMultiBranchLogitsBackend(
                base_model_id=spec.base_model_hf_id,
                adapter_paths=plan["adapter_paths"],
                parent_mode=plan["parent_mode"],
                base_revision=spec.base_revision_sha,
                load_in_4bit=load_in_4bit,
                kv_cache_mode=kv_cache_mode,
                offload_branch_kv_to_cpu=offload_kv_to_cpu,
                auto_load=True,
            )

        engine = LogitsFusionEngine(
            backend=backend,
            manifests=plan["manifests"],
            base_weights=plan["weights"],
            fusion_mode=fusion_mode,
            scheduler=scheduler,
            expected_base_model=spec.base_model_hf_id,
            expected_base_revision=spec.base_revision_sha,
            expected_template_version=spec.template_version,
            allow_unseen_t2_s1_semantic=unseal_authorized,
        )

        for c in plan["cases"]:
            cid = str(c["case_id"])
            prompt = build_case_prompt(c, spec=spec, include_separator=True)
            case_seed = seed_map[cid]
            print(
                f"[ARM_B] [{generated_count + 1}/{total_pending}] Generating {cid} "
                f"({quad}, seed={case_seed})...",
                file=sys.stderr,
                flush=True,
            )
            dec_cfg = DecodingConfig(
                do_sample=spec.do_sample,
                temperature=spec.temperature if spec.do_sample else 0.0,
                top_p=spec.top_p,
                top_k=spec.top_k,
                repetition_penalty=spec.repetition_penalty,
                max_new_tokens=int(max_tokens_override if max_tokens_override is not None else spec.max_new_tokens),
                seed=case_seed,
                stop_strings=spec.stop_strings,
                eos_token_id=spec.eos_token_id,
            )
            trace = engine.generate(prompt=prompt, decoding_config=dec_cfg)
            trace_file_str: Optional[str] = None
            if trace_dir is not None:
                t_path = trace_dir / f"{cid}_B_trace.json"
                engine.export_trace(trace, t_path)
                trace_file_str = str(t_path)

            text = str(trace["generated_text"]).strip()
            summary = trace["summary"]
            chars = count_non_ws_chars(text)
            elapsed = float(summary.get("elapsed_sec", 0.0))

            meta = {
                "schema_version": SCHEMA_VERSION,
                "arm": "B",
                "backend": trace.get("engine_mode", "PeftMultiBranchLogitsBackend"),
                "fusion_mode": fusion_mode,
                "kv_cache_mode": kv_cache_mode,
                "dynamic_schedule": dynamic_schedule,
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "template_version": spec.template_version,
                "prompt_sha256": sha256_text(prompt),
                "decoding": dec_cfg.to_dict(),
                "adapter_weights": dict(plan["weights"]),
                "latency_sec": round(elapsed, 4),
                "total_steps": summary.get("total_steps"),
                "tokens_per_sec": summary.get("tokens_per_sec"),
                "non_ws_chars": chars,
                "sec_per_1k_chars": round(elapsed * 1000.0 / chars, 2) if chars > 0 else None,
                "dominant_module_counts": summary.get("dominant_module_counts"),
                "trace_file": trace_file_str,
            }
            append_jsonl_record_durable(out_path, make_generation_record(c, method="B", text=text, meta=meta))
            generated_count += 1
            print(
                f"[ARM_B] [{generated_count}/{total_pending}] Done {cid}: "
                f"{summary.get('total_steps')} steps, {chars} chars, "
                f"{elapsed:.1f}s ({summary.get('tokens_per_sec')} tok/s)",
                file=sys.stderr,
                flush=True,
            )

        # Release GPU references cleanly between quadrants on Cloud A10
        del engine
        del backend
        if "torch" in sys.modules:
            import gc

            gc.collect()
            torch_mod = sys.modules["torch"]
            if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()

    return {
        "arm": "B",
        "out_path": str(out_path),
        "total_target_cases": len(cases),
        "generated_now": generated_count,
        "skipped_already_completed": len(cases) - len(pending_cases),
        "quadrants_run": [p["quadrant"] for p in quadrant_plans],
    }


# ---------------------------------------------------------------------------
# Output Validation (Direct Compatibility Check for evaluation/ablation_runner.py)
# ---------------------------------------------------------------------------

def validate_generated_outputs(
    input_paths: Sequence[str],
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    expected_arm: Optional[str] = None,
    allow_unseen_t2_s1: bool = False,
    formal_t17_unseal: bool = False,
) -> Dict[str, Any]:
    """
    Validate generated JSONL/JSON outputs using the exact loader of `ablation_runner.py`
    (`evaluation.blind_eval_pipeline.load_generation_records`).
    """
    unseal_ok = check_unseal_authorization(allow_unseen_t2_s1, formal_t17_unseal)
    bench_map = load_benchmark_map(benchmark_path)
    records = load_generation_records(input_paths)

    errors: List[str] = []
    by_method: Dict[str, Set[str]] = {}
    seen_pairs: Set[Tuple[str, str]] = set()

    for rec in records:
        cid = str(rec["case_id"])
        method = str(rec["method"]).strip()
        text = str(rec["text"]).strip()

        if cid not in bench_map:
            errors.append(f"Unknown case_id: {cid}")
            continue
        if expected_arm and method != expected_arm:
            errors.append(f"Method mismatch for {cid}: found {method!r}, expected {expected_arm!r}")
        if not text:
            errors.append(f"Empty text for ({cid}, {method})")
        if (cid, method) in seen_pairs:
            errors.append(f"Duplicate record for ({cid}, {method})")
        seen_pairs.add((cid, method))

        if is_sealed_t2_s1_case(bench_map[cid]) and not unseal_ok:
            errors.append(
                f"Sealed T2×S1 leakage detected for ({cid}, {method}) without dual-flag unseal authorization"
            )
        by_method.setdefault(method, set()).add(cid)

    expected_cases = {
        cid for cid, c in bench_map.items() if unseal_ok or not is_sealed_t2_s1_case(c)
    }
    coverage: Dict[str, Dict[str, Any]] = {}
    for method, cids in sorted(by_method.items()):
        missing = sorted(expected_cases - cids)
        coverage[method] = {
            "count": len(cids),
            "expected": len(expected_cases),
            "complete": len(missing) == 0,
            "missing_case_ids": missing,
        }
        if missing:
            errors.append(f"Method {method} missing {len(missing)} case(s): {missing}")

    if not records:
        errors.append("No generation records found.")

    return {
        "ok": len(errors) == 0,
        "unseal_authorized": unseal_ok,
        "total_records": len(records),
        "methods": sorted(by_method.keys()),
        "coverage": coverage,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="T15–T17 五路 16 题基准生成与校验驱动（F/P/J/A/B；硬门禁封存 T2×S1）"
    )
    parser.add_argument(
        "--arm",
        choices=SUPPORTED_ARMS,
        default=None,
        help="待执行的消融路：F（旗舰基线）/ P（C0+Prompt）/ J（合训对照）/ A（本地 GGUF 热切）/ B（做法 B 逐词融合）",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_BENCHMARK_PATH,
        help="16 题终测卷模板路径（默认 evaluation/final_16_benchmark_template.json）",
    )
    parser.add_argument(
        "--spec",
        type=Path,
        default=DEFAULT_INFERENCE_SPEC_PATH,
        help="统一解码规范 YAML 路径（默认 configs/inference_spec.yaml）",
    )
    parser.add_argument("--out", type=Path, default=None, help="输出 JSONL 文件路径")
    parser.add_argument(
        "--case-ids",
        nargs="+",
        default=None,
        help="可选：仅运行指定 case_id 列表（未双标开封时禁止点名 T2×S1 题目）",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已有输出文件而非断点续跑（默认开启断点续跑）",
    )
    parser.add_argument("--max-tokens", type=int, default=None, help="可选：覆盖默认 max_new_tokens（默认遵循 inference_spec.yaml）")

    # Dual-flag T2xS1 hard seal gate
    parser.add_argument(
        "--allow-unseen-t2-s1",
        action="store_true",
        help="【封存双锁 1/2】仅在 T17 正式终测开封时与 --formal-t17-unseal 同时启用",
    )
    parser.add_argument(
        "--formal-t17-unseal",
        action="store_true",
        help="【封存双锁 2/2】仅在 T17 正式终测开封时与 --allow-unseen-t2-s1 同时启用",
    )

    # Validation / dry-plan inspection
    parser.add_argument(
        "--validate",
        nargs="+",
        default=None,
        help="校验已生成的 JSONL/JSON 文件或目录是否与 evaluation/ablation_runner.py 完全兼容",
    )
    parser.add_argument(
        "--dry-plan",
        action="store_true",
        help="只打印选定题目、封存门禁状态与槽位倍率计划，不发起任何网络请求或加载模型",
    )

    # Local llama-server options (Arms P / J / A)
    parser.add_argument(
        "--endpoint",
        default="http://127.0.0.1:8080",
        help="本地 llama-server 基础地址（Arms P/J/A，默认 http://127.0.0.1:8080）",
    )
    parser.add_argument("--timeout", type=int, default=240, help="HTTP 请求超时秒数（默认 240）")
    parser.add_argument(
        "--slot-file-map",
        default="",
        help="可选覆盖 GGUF 文件名映射，如 S1=S1_r8_v1.gguf,R_deai=R_deai_v2_orpo.gguf",
    )
    parser.add_argument(
        "--scales",
        default="",
        help="可选覆盖各槽位倍率，如 T1=0.45,T2=0.45,S1=0.35,S2=0.35 或 J=1.0",
    )
    parser.add_argument(
        "--enable-deai",
        action="store_true",
        help="在 Arm A/B 中额外激活 R_deai 槽位（启用后非 C0 总倍率上限为 1.8，否则为 1.2）",
    )

    # Arm F options
    parser.add_argument(
        "--export-prompts",
        action="store_true",
        help="Arm F：导出锁定系统/用户提示词 JSONL（供旗舰大模型批跑）",
    )
    parser.add_argument(
        "--import-responses",
        type=Path,
        default=None,
        help="Arm F：导入外部旗舰模型返回的 JSONL/JSON 并转换为标准评测 JSONL",
    )
    parser.add_argument("--model-label", default="flagship_external", help="Arm F：记录在 meta 中的旗舰模型标识")
    parser.add_argument("--api-base-url", default="", help="Arm F 可选：OpenAI 兼容 API 基础地址")
    parser.add_argument("--api-model", default="", help="Arm F 可选：OpenAI 兼容 API 模型名")
    parser.add_argument(
        "--api-key-env",
        default="FLAGSHIP_API_KEY",
        help="Arm F 可选：读取 API Key 的环境变量名（禁止硬编码密钥）",
    )

    # Arm B options (Cloud A10)
    parser.add_argument(
        "--manifests-map",
        default="",
        help="Arm B：各槽位 PEFT 清单目录映射，如 C0=/stage/C0_v1,T1=/stage/T1_v1,S1=/stage/S1_r8_v1",
    )
    parser.add_argument(
        "--manifests-dir",
        type=Path,
        default=None,
        help="Arm B：包含按槽位命名子目录（含 lora_manifest.json）的隔离运行目录",
    )
    parser.add_argument(
        "--fusion-mode",
        choices=("delta_residual", "convex_linear"),
        default="delta_residual",
        help="Arm B：Logits 融合公式（默认 delta_residual）",
    )
    parser.add_argument(
        "--kv-cache-mode",
        choices=("per_branch_isolated", "shared_c0_prefix_approx", "no_cache_full_prefix"),
        default="per_branch_isolated",
        help="Arm B：KV Cache 策略（默认 per_branch_isolated）",
    )
    parser.add_argument("--offload-kv-to-cpu", action="store_true", help="Arm B：将非当前分支 KV 卸载至 CPU RAM")
    parser.add_argument("--no-4bit", action="store_true", help="Arm B：禁用 4-bit NF4 量化（如 A10 bf16）")
    parser.add_argument("--no-dynamic-schedule", action="store_true", help="Arm B：禁用对白/叙述动态调度，使用静态倍率")
    parser.add_argument("--trace-dir", type=Path, default=None, help="Arm B：可选导出逐题 v2.3-token-trace-1.0 JSON 目录")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    spec = load_inference_spec(args.spec)
    unseal_authorized = check_unseal_authorization(args.allow_unseen_t2_s1, args.formal_t17_unseal)

    # Mode 1: Validation mode
    if args.validate:
        report = validate_generated_outputs(
            input_paths=args.validate,
            benchmark_path=args.benchmark,
            expected_arm=args.arm,
            allow_unseen_t2_s1=args.allow_unseen_t2_s1,
            formal_t17_unseal=args.formal_t17_unseal,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 2

    if not args.arm:
        parser.error("必须指定 --arm (F/P/J/A/B) 或 --validate <paths>。")

    all_cases = load_ordered_benchmark_cases(args.benchmark)
    selected_cases, skipped_sealed = select_benchmark_cases(
        all_cases,
        allow_unseen_t2_s1=args.allow_unseen_t2_s1,
        formal_t17_unseal=args.formal_t17_unseal,
        requested_case_ids=args.case_ids,
    )
    if skipped_sealed:
        print(
            f"[SEAL_GATE] T2×S1 封存生效：已跳过 {len(skipped_sealed)} 题 "
            f"{[c['case_id'] for c in skipped_sealed]}；本次运行 {len(selected_cases)} 题。",
            file=sys.stderr,
        )

    scale_overrides = parse_scales_override(args.scales) if args.scales else {}

    # Mode 2: Pure dry-plan (zero I/O side effects, zero network/GPU)
    if args.dry_plan:
        seed_map = build_case_seed_map(all_cases, spec.seed_base)
        plan_rows = []
        for c in selected_cases:
            cid = str(c["case_id"])
            row: Dict[str, Any] = {
                "case_id": cid,
                "quadrant": c["quadrant"],
                "sealed_zero_shot": is_sealed_t2_s1_case(c),
                "seed": seed_map[cid],
            }
            if args.arm in ("P", "J", "A", "B"):
                scales = resolve_case_logical_scales(
                    args.arm, c, scale_overrides=scale_overrides, enable_deai=args.enable_deai
                )
                validate_slot_scales(scales, unseal_authorized=unseal_authorized, context=f"dry-plan {cid}")
                row["scales"] = scales
            plan_rows.append(row)
        print(
            json.dumps(
                {
                    "arm": args.arm,
                    "unseal_authorized": unseal_authorized,
                    "selected_count": len(selected_cases),
                    "skipped_sealed_count": len(skipped_sealed),
                    "spec_version": spec.spec_version,
                    "template_version": spec.template_version,
                    "decoding": spec.to_decoding_dict(seed=spec.seed_base),
                    "cases": plan_rows,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if not args.out:
        parser.error("执行生成/导出/导入模式时必须指定 --out <path.jsonl>。")

    if args.overwrite and args.out.exists() and not args.export_prompts:
        args.out.unlink()

    # Mode 3: Arm F
    if args.arm == "F":
        if args.export_prompts:
            res = export_arm_f_prompts(
                cases=selected_cases,
                all_cases_for_seed=all_cases,
                spec=spec,
                out_path=args.out,
                unseal_authorized=unseal_authorized,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        if args.import_responses:
            bench_map = {str(c["case_id"]): c for c in all_cases}
            res = import_arm_f_responses(
                raw_path=args.import_responses,
                benchmark_cases=bench_map,
                spec=spec,
                out_path=args.out,
                model_label=args.model_label,
                unseal_authorized=unseal_authorized,
                overwrite=args.overwrite,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        if args.api_base_url and args.api_model:
            res = run_arm_f_api(
                cases=selected_cases,
                all_cases_for_seed=all_cases,
                spec=spec,
                out_path=args.out,
                api_base_url=args.api_base_url,
                api_model=args.api_model,
                api_key_env=args.api_key_env,
                unseal_authorized=unseal_authorized,
                resume=not args.overwrite,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        parser.error("Arm F 必须指定 --export-prompts、--import-responses <path>，或 --api-base-url + --api-model。")

    # Mode 4: Local llama-server Arms (P / J / A)
    if args.arm in LOCAL_LLAMA_ARMS:
        slot_filenames = dict(DEFAULT_SLOT_FILENAMES)
        if args.slot_file_map:
            slot_filenames.update(parse_kv_map(args.slot_file_map))
        client = LlamaServerClient(base_url=args.endpoint, timeout=args.timeout)
        res = run_local_llama_arm(
            arm=args.arm,
            cases=selected_cases,
            all_cases_for_seed=all_cases,
            spec=spec,
            out_path=args.out,
            client=client,
            slot_filenames=slot_filenames,
            scale_overrides=scale_overrides,
            enable_deai=args.enable_deai,
            unseal_authorized=unseal_authorized,
            resume=not args.overwrite,
            max_tokens_override=args.max_tokens,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    # Mode 5: Cloud A10 Arm B (Method B Logits Fusion)
    if args.arm == "B":
        m_paths = resolve_manifest_paths_map(
            manifests_map_str=args.manifests_map,
            manifests_dir=args.manifests_dir,
        )
        res = run_arm_b_logits_fusion(
            cases=selected_cases,
            all_cases_for_seed=all_cases,
            spec=spec,
            out_path=args.out,
            manifest_paths_by_slot=m_paths,
            scale_overrides=scale_overrides,
            enable_deai=args.enable_deai,
            fusion_mode=args.fusion_mode,
            kv_cache_mode=args.kv_cache_mode,
            offload_kv_to_cpu=args.offload_kv_to_cpu,
            load_in_4bit=not args.no_4bit,
            dynamic_schedule=not args.no_dynamic_schedule,
            trace_dir=args.trace_dir,
            unseal_authorized=unseal_authorized,
            resume=not args.overwrite,
            max_tokens_override=args.max_tokens,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SealGateError as exc:
        print(f"[SEAL_GATE_BLOCKED] {exc}", file=sys.stderr)
        raise SystemExit(2)
    except AdapterGuardrailError as exc:
        print(f"[GUARDRAIL_BLOCKED] {exc}", file=sys.stderr)
        raise SystemExit(2)
