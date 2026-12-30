#!/usr/bin/env python3
"""
T17 真盲评乱序打包、解盲与纯标准库非参数统计检验管线 (blind_eval_pipeline.py)

核心功能：
1. `pack` 子命令：
   - 接收 5 路方法（F/P/J/A/B 或任意子集）的生成结果 JSONL/JSON；
   - 使用固定 seed 对每题内各方法候选独立随机打乱，彻底剥离方法名、模型名、适配器名与封存标识等一切可泄密元数据；
   - 输出兼容 `web_demo/` 盲评打分台导入的 `blind_eval_pack.json` 与仅用于评审结束后解盲的 `unblind_key.json`。
2. `score` 子命令：
   - 接收人工盲评或异族裁判打分 JSON + `unblind_key.json`，强校验 `pack_id` 后自动精确解盲；
   - 纯 Python 标准库（math/random）实现 Bootstrap 95% CI（默认 2000 次）、精确 DP / 连续性+并列秩校正配对 Wilcoxon 符号秩检验、Cliff's delta、匹配对秩双列相关 r_rb 与两两 Win/Tie/Loss 胜率表；
   - 单独拆出 `T2×S1` 封存零样本组合专项表，并按 v2.2 §5.4 补报按 `story_group` 聚类的独立故事级统计；
   - 输出结构化 JSON 报告与可读 Markdown 终审报告。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


PACK_SCHEMA_VERSION = "novel-lora-blind-pack-v1"
KEY_SCHEMA_VERSION = "novel-lora-unblind-key-v1"
REPORT_SCHEMA_VERSION = "novel-lora-blind-score-report-v1"

DEFAULT_METHOD_ORDER = ["F", "P", "J", "A", "B"]
DEFAULT_KEY_PAIRS: List[Tuple[str, str]] = [
    ("A", "J"),
    ("B", "A"),
    ("A", "P"),
    ("B", "F"),
    ("B", "J"),
    ("A", "F"),
]

DIMENSIONS: List[Dict[str, Any]] = [
    {
        "key": "naturalness",
        "label": "自然度",
        "scale": [1, 5],
        "description": "中文叙事呼吸感、虚词衔接、口语鲜活度与去 AI 书面腔表现",
    },
    {
        "key": "genre_fit",
        "label": "题材贴合度",
        "scale": [1, 5],
        "description": "世界观器物制度细节是否地道且零跨题材词域串界",
    },
    {
        "key": "style_distinctiveness",
        "label": "风格辨识度",
        "scale": [1, 5],
        "description": "目标文风（S1 日轻轻快 / S2 冷峻克制）是否鲜明可辨且不尴尬",
    },
    {
        "key": "fact_preservation",
        "label": "事实守恒",
        "scale": [1, 5],
        "description": "必达事件、硬事实数字/物件、因果先后顺序与禁止补写条款的遵守程度",
    },
]

DIMENSION_KEYS: List[str] = [d["key"] for d in DIMENSIONS]
DIMENSION_LABELS: Dict[str, str] = {d["key"]: d["label"] for d in DIMENSIONS}
DIMENSION_LABELS["composite"] = "四维综合均分"

DIMENSION_ALIASES: Dict[str, str] = {
    "naturalness": "naturalness",
    "自然度": "naturalness",
    "genre_fit": "genre_fit",
    "题材贴合度": "genre_fit",
    "题材贴合": "genre_fit",
    "style_distinctiveness": "style_distinctiveness",
    "风格辨识度": "style_distinctiveness",
    "风格辨识": "style_distinctiveness",
    "fact_preservation": "fact_preservation",
    "事实守恒": "fact_preservation",
    "事实留存": "fact_preservation",
}


# ---------------------------------------------------------------------------
# Pure-Python Non-Parametric Statistics Engine (Zero scipy/numpy dependency)
# ---------------------------------------------------------------------------

def linear_quantile(sorted_vals: Sequence[float], q: float) -> float:
    """线性插值分位数（与 metrics_dashboard/analyzer.py 口径一致）。"""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] * (hi - pos) + sorted_vals[hi] * (pos - lo))


def sample_median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return linear_quantile(sorted(float(v) for v in values), 0.5)


def sample_mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sum(float(v) for v in values) / len(values)


def sample_std(values: Sequence[float], ddof: int = 1) -> float:
    n = len(values)
    if n <= ddof:
        return 0.0
    mu = sample_mean(values)
    var = sum((float(v) - mu) ** 2 for v in values) / (n - ddof)
    return math.sqrt(max(var, 0.0))


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    stat: str = "mean",
) -> Dict[str, Any]:
    """
    纯标准库非参数百分位 Bootstrap 置信区间（默认 2000 次重采样，95% CI）。
    """
    xs = [float(v) for v in values]
    n = len(xs)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "std": None,
            "ci95_low": None,
            "ci95_high": None,
            "n_resamples": n_resamples,
            "stat": stat,
        }

    mu = sample_mean(xs)
    med = sample_median(xs)
    sd = sample_std(xs, ddof=1) if n > 1 else 0.0

    if n == 1:
        val = xs[0]
        return {
            "n": 1,
            "mean": round(val, 4),
            "median": round(val, 4),
            "std": 0.0,
            "ci95_low": round(val, 4),
            "ci95_high": round(val, 4),
            "n_resamples": n_resamples,
            "stat": stat,
        }

    rng = random.Random(seed)
    boot_stats: List[float] = []
    if stat == "median":
        for _ in range(n_resamples):
            draw = [xs[rng.randrange(n)] for _ in range(n)]
            boot_stats.append(sample_median(draw))
    else:
        for _ in range(n_resamples):
            total = 0.0
            for _ in range(n):
                total += xs[rng.randrange(n)]
            boot_stats.append(total / n)

    boot_stats.sort()
    ci_lo = linear_quantile(boot_stats, alpha / 2.0)
    ci_hi = linear_quantile(boot_stats, 1.0 - alpha / 2.0)

    return {
        "n": n,
        "mean": round(mu, 4),
        "median": round(med, 4),
        "std": round(sd, 4),
        "ci95_low": round(ci_lo, 4),
        "ci95_high": round(ci_hi, 4),
        "n_resamples": n_resamples,
        "stat": stat,
    }


def _rank_abs_with_ties(abs_vals: Sequence[float], tie_tol: float = 1e-12) -> Tuple[List[float], List[int]]:
    """计算绝对值的 1-based 平均秩（midranks），并返回并列组大小列表（用于方差修正）。"""
    indexed = sorted(enumerate(abs_vals), key=lambda kv: kv[1])
    n = len(indexed)
    ranks = [0.0] * n
    tie_sizes: List[int] = []

    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(indexed[j][1] - indexed[i][1]) <= tie_tol:
            j += 1
        # Positions i..j-1 correspond to 1-based ranks (i+1)..j
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        group_size = j - i
        if group_size > 1:
            tie_sizes.append(group_size)
        i = j

    return ranks, tie_sizes


def _exact_wilcoxon_two_sided_p(ranks: Sequence[float], w_min: float) -> float:
    """
    通过整数动态规划计算配对 Wilcoxon 符号秩检验的精确双侧 p 值（含并列平均秩亦精确）。
    因所有 midrank 必为 0.5 的整数倍，乘以 2 得精确整数 R_i = round(2 * r_i)。
    在 H0 下每个非零对的符号独立等概率为 +/-1，总情况数 2^n。
    """
    n = len(ranks)
    if n == 0:
        return 1.0
    scaled_ranks = [int(round(2.0 * r)) for r in ranks]
    obs_min_scaled = int(round(2.0 * w_min))

    dp: Dict[int, int] = {0: 1}
    for r2 in scaled_ranks:
        nxt: Dict[int, int] = {}
        for s, cnt in dp.items():
            nxt[s] = nxt.get(s, 0) + cnt
            nxt[s + r2] = nxt.get(s + r2, 0) + cnt
        dp = nxt

    tail_count = sum(cnt for s, cnt in dp.items() if s <= obs_min_scaled)
    total_outcomes = 1 << n
    p_two_sided = min(1.0, (2.0 * tail_count) / total_outcomes)
    return p_two_sided


def wilcoxon_signed_rank_test(
    x: Sequence[float],
    y: Sequence[float],
    exact_threshold: int = 25,
    zero_tol: float = 1e-12,
) -> Dict[str, Any]:
    """
    配对 Wilcoxon 符号秩检验（双侧）：
    - 自动剔除零差对（经典 Wilcoxon 口径），报告非零对数 n_nonzero；
    - n_nonzero <= exact_threshold（默认 25，完整覆盖 16 题终测）采用精确符号翻转 DP；
    - n_nonzero > exact_threshold 采用含并列秩方差修正与 0.5 连续性校正的正态近似（math.erfc）；
    - 同时输出匹配对秩双列相关系数 rank_biserial_r = (W+ - W-) / (W+ + W-)。
    """
    if len(x) != len(y):
        raise ValueError(f"Paired samples must have equal length, got {len(x)} vs {len(y)}")

    m = len(x)
    diffs = [float(a) - float(b) for a, b in zip(x, y)]
    nonzero_diffs = [d for d in diffs if abs(d) > zero_tol]
    n = len(nonzero_diffs)

    mean_diff = sample_mean(diffs) if m > 0 else 0.0
    median_diff = sample_median(diffs) if m > 0 else 0.0

    if n == 0:
        return {
            "n_pairs": m,
            "n_nonzero": 0,
            "n_zero": m,
            "w_plus": 0.0,
            "w_minus": 0.0,
            "statistic": 0.0,
            "p_value": 1.0,
            "p_value_method": "all_zero_diffs",
            "z_approx": 0.0,
            "p_normal_approx": 1.0,
            "rank_biserial_r": 0.0,
            "mean_diff": round(mean_diff, 4),
            "median_diff": round(median_diff, 4),
            "significant_005": False,
        }

    abs_vals = [abs(d) for d in nonzero_diffs]
    ranks, tie_sizes = _rank_abs_with_ties(abs_vals)

    w_plus = sum(r for d, r in zip(nonzero_diffs, ranks) if d > 0)
    w_minus = sum(r for d, r in zip(nonzero_diffs, ranks) if d < 0)
    w_min = min(w_plus, w_minus)
    total_rank_sum = w_plus + w_minus
    rank_biserial_r = (w_plus - w_minus) / total_rank_sum if total_rank_sum > 0 else 0.0

    # Normal approximation with tie correction & continuity correction
    mu_w = n * (n + 1) / 4.0
    tie_term = sum(t * t * t - t for t in tie_sizes)
    var_w = (n * (n + 1) * (2 * n + 1)) / 24.0 - tie_term / 48.0
    if var_w > 0:
        sigma_w = math.sqrt(var_w)
        z_abs = max(0.0, abs(w_plus - mu_w) - 0.5) / sigma_w
        z_signed = (w_plus - mu_w) / sigma_w
        p_norm = min(1.0, math.erfc(z_abs / math.sqrt(2.0)))
    else:
        z_signed = 0.0
        p_norm = 1.0

    if n <= exact_threshold:
        p_val = _exact_wilcoxon_two_sided_p(ranks, w_min)
        method_used = "exact_dp"
    else:
        p_val = p_norm
        method_used = "normal_approx"

    return {
        "n_pairs": m,
        "n_nonzero": n,
        "n_zero": m - n,
        "w_plus": round(w_plus, 4),
        "w_minus": round(w_minus, 4),
        "statistic": round(w_min, 4),
        "p_value": round(p_val, 6),
        "p_value_method": method_used,
        "z_approx": round(z_signed, 4),
        "p_normal_approx": round(p_norm, 6),
        "rank_biserial_r": round(rank_biserial_r, 4),
        "mean_diff": round(mean_diff, 4),
        "median_diff": round(median_diff, 4),
        "significant_005": p_val < 0.05,
    }


def cliffs_delta(x: Sequence[float], y: Sequence[float], tol: float = 1e-12) -> Dict[str, Any]:
    """
    计算 Cliff's delta 非参数效应量（范围 [-1, 1]）及 Romano (2006) 效应量分级。
    """
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return {"delta": None, "magnitude": "insufficient_data", "gt_pairs": 0, "lt_pairs": 0, "total_pairs": 0}

    gt = 0
    lt = 0
    for a in x:
        fa = float(a)
        for b in y:
            fb = float(b)
            if fa > fb + tol:
                gt += 1
            elif fa < fb - tol:
                lt += 1
    total = nx * ny
    delta = (gt - lt) / total
    ad = abs(delta)
    if ad < 0.147:
        mag = "negligible"
    elif ad < 0.33:
        mag = "small"
    elif ad < 0.474:
        mag = "medium"
    else:
        mag = "large"
    return {
        "delta": round(delta, 4),
        "magnitude": mag,
        "gt_pairs": gt,
        "lt_pairs": lt,
        "total_pairs": total,
    }


def paired_win_tie_loss(x: Sequence[float], y: Sequence[float], tol: float = 1e-9) -> Dict[str, Any]:
    """计算配对逐题胜/平/负统计与胜率。"""
    if len(x) != len(y):
        raise ValueError(f"Paired samples must have equal length, got {len(x)} vs {len(y)}")
    m = len(x)
    if m == 0:
        return {
            "n_pairs": 0,
            "wins": 0,
            "ties": 0,
            "losses": 0,
            "win_rate": 0.0,
            "tie_rate": 0.0,
            "loss_rate": 0.0,
            "non_loss_rate": 0.0,
            "strict_win_rate_excl_ties": None,
        }
    wins = ties = losses = 0
    for a, b in zip(x, y):
        diff = float(a) - float(b)
        if diff > tol:
            wins += 1
        elif diff < -tol:
            losses += 1
        else:
            ties += 1
    decisive = wins + losses
    return {
        "n_pairs": m,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate": round(wins / m, 4),
        "tie_rate": round(ties / m, 4),
        "loss_rate": round(losses / m, 4),
        "non_loss_rate": round((wins + ties) / m, 4),
        "strict_win_rate_excl_ties": round(wins / decisive, 4) if decisive > 0 else None,
    }


# ---------------------------------------------------------------------------
# I/O Helpers
# ---------------------------------------------------------------------------

def load_benchmark_map(benchmark_path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if benchmark_path is None:
        return {}
    data = json.loads(benchmark_path.read_text(encoding="utf-8"))
    cases = data.get("cases", data.get("prompts", []))
    return {c["case_id"]: c for c in cases if "case_id" in c}


def load_generation_records(input_specs: Sequence[str]) -> List[Dict[str, Any]]:
    """
    支持以下输入形式：
    1) `METHOD=path/to/file.jsonl`（显式指定方法标签，如 `A=out_a.jsonl`）
    2) `path/to/file.jsonl` 或 `path/to/file.json`（每条记录自带 `method` 字段）
    3) 目录路径（自动读取目录下 `*.jsonl` / `*.json`）
    """
    records: List[Dict[str, Any]] = []

    def _read_single_file(path: Path, forced_method: Optional[str] = None) -> None:
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            return
        items: List[Dict[str, Any]] = []
        if path.suffix.lower() == ".jsonl":
            for line in raw.splitlines():
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        else:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                items.extend(parsed)
            elif isinstance(parsed, dict):
                if "records" in parsed and isinstance(parsed["records"], list):
                    items.extend(parsed["records"])
                elif "outputs" in parsed and isinstance(parsed["outputs"], list):
                    items.extend(parsed["outputs"])
                else:
                    # Support {"F": [{"case_id": ..., "text": ...}], ...}
                    for k, v in parsed.items():
                        if isinstance(v, list):
                            for row in v:
                                if isinstance(row, dict):
                                    row_copy = dict(row)
                                    row_copy.setdefault("method", k)
                                    items.append(row_copy)

        for row in items:
            rec = dict(row)
            if forced_method is not None:
                rec["method"] = forced_method
            if "case_id" not in rec or "method" not in rec or "text" not in rec:
                raise ValueError(
                    f"Record in {path} missing required fields ('case_id', 'method', 'text'): keys={list(rec.keys())}"
                )
            records.append(rec)

    for spec in input_specs:
        forced_method: Optional[str] = None
        path_str = spec
        # Handle Windows drive letter e.g. C:\... vs METHOD=C:\...
        if "=" in spec:
            left, right = spec.split("=", 1)
            if left and ":" not in left and "\\" not in left and "/" not in left:
                forced_method = left.strip()
                path_str = right.strip()
        p = Path(path_str)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in {".jsonl", ".json"}:
                    inferred = child.stem.upper() if child.stem.upper() in DEFAULT_METHOD_ORDER else None
                    _read_single_file(child, forced_method=forced_method or inferred)
        else:
            _read_single_file(p, forced_method=forced_method)

    return records


def _count_non_ws(text: str) -> int:
    return len("".join(text.split()))


def _canonical_method_sort_key(method: str) -> Tuple[int, str]:
    if method in DEFAULT_METHOD_ORDER:
        return (DEFAULT_METHOD_ORDER.index(method), method)
    return (len(DEFAULT_METHOD_ORDER), method)


# ---------------------------------------------------------------------------
# Subcommand 1: pack
# ---------------------------------------------------------------------------

def pack_blind_eval(
    records: Sequence[Dict[str, Any]],
    benchmark_cases: Optional[Dict[str, Dict[str, Any]]] = None,
    seed: int = 20261229,
    shuffle_items: bool = True,
    hide_target_tags: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    将多路方法生成结果打包为完全脱敏的盲评包 `blind_eval_pack` 与独立解盲钥匙 `unblind_key`。
    严格保证：
    - 每题内候选顺序独立随机打乱；
    - 候选 ID 与展示标签仅使用 `BLIND_XX_OPT_1` / `候选 1`，绝不出现 `F/P/J/A/B` 或模型名；
    - `blind_eval_pack` 中彻底剔除 `method`、`model_name`、`adapter`、`case_id`、`quadrant`、`sealed_zero_shot` 等一切可泄露信息。
    """
    if not records:
        raise ValueError("Cannot pack blind evaluation from empty records.")

    benchmark_cases = benchmark_cases or {}
    grouped: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    all_methods_set = set()

    for rec in records:
        cid = str(rec["case_id"])
        method = str(rec["method"]).strip()
        if method in grouped[cid]:
            raise ValueError(f"Duplicate generation for case_id={cid}, method={method}")
        grouped[cid][method] = dict(rec)
        all_methods_set.add(method)

    all_methods = sorted(all_methods_set, key=_canonical_method_sort_key)
    ordered_case_ids = sorted(grouped.keys())

    rng = random.Random(seed)
    if shuffle_items:
        rng.shuffle(ordered_case_ids)

    blind_items: List[Dict[str, Any]] = []
    unblind_items: Dict[str, Dict[str, Any]] = {}

    for idx, case_id in enumerate(ordered_case_ids, start=1):
        blind_item_id = f"BLIND_{idx:02d}"
        case_meta = benchmark_cases.get(case_id, {})

        # Sort deterministically by canonical method before shuffling so RNG sequence is input-order-invariant
        case_methods = sorted(grouped[case_id].keys(), key=_canonical_method_sort_key)
        shuffled_methods = list(case_methods)
        rng.shuffle(shuffled_methods)

        blind_candidates: List[Dict[str, Any]] = []
        candidate_map: Dict[str, Dict[str, Any]] = {}

        for opt_idx, method in enumerate(shuffled_methods, start=1):
            cand_id = f"{blind_item_id}_OPT_{opt_idx}"
            display_label = f"候选 {opt_idx}"
            raw_rec = grouped[case_id][method]
            text = str(raw_rec["text"])

            # Strict whitelist for blind_eval_pack: ONLY opaque id, label, prose text, char count
            blind_candidates.append(
                {
                    "candidate_id": cand_id,
                    "display_label": display_label,
                    "text": text,
                    "char_count": _count_non_ws(text),
                }
            )

            # Store stripped source metadata ONLY inside unblind_key.json
            extra_meta = {
                k: v for k, v in raw_rec.items() if k not in {"case_id", "method", "text"}
            }
            candidate_map[cand_id] = {
                "method": method,
                "display_label": display_label,
                "position_index": opt_idx,
                "source_metadata": extra_meta,
            }

        # Build safe prompt context for the human/LLM blind rater (never leaks method, case_id, or sealed flag)
        prompt_context: Dict[str, Any] = {}
        if case_meta:
            prompt_context["scene_type"] = case_meta.get("scene_type", "")
            prompt_context["target_chars"] = case_meta.get("target_chars", "600-900")
            if not hide_target_tags:
                # Present human-readable genre/style targets without exposing internal quadrant/T2xS1 seal flags
                genre_tag = str(case_meta.get("genre_tag", ""))
                style_tag = str(case_meta.get("style_tag", ""))
                prompt_context["expected_genre"] = genre_tag.split("_", 1)[-1] if "_" in genre_tag else genre_tag
                prompt_context["expected_style"] = style_tag.split("_", 1)[-1] if "_" in style_tag else style_tag
            if "skeleton" in case_meta:
                safe_skeleton = dict(case_meta["skeleton"])
                if "narrative_freedom" in safe_skeleton:
                    safe_skeleton["narrative_freedom"] = (
                        str(safe_skeleton["narrative_freedom"])
                        .replace("【封存零样本组合 T2×S1】", "")
                        .strip()
                    )
                prompt_context["skeleton"] = safe_skeleton
            if "hard_facts" in case_meta:
                prompt_context["hard_facts"] = [
                    hf["statement"] if isinstance(hf, dict) and "statement" in hf else str(hf)
                    for hf in case_meta["hard_facts"]
                ]
            if "eval_rubric_focus" in case_meta:
                # Strip explicit sealed tag hints from rubric focus so raters stay blind
                focus_text = str(case_meta["eval_rubric_focus"])
                focus_text = focus_text.replace("【封存零样本组合 T2×S1】", "").replace("【零样本组合核心考题】", "")
                focus_text = focus_text.replace("【零样本组合动作考题】", "").replace("【零样本组合日常考题】", "")
                focus_text = focus_text.replace("【零样本组合悬疑考题】", "").strip()
                prompt_context["eval_rubric_focus"] = focus_text

        blind_items.append(
            {
                "blind_item_id": blind_item_id,
                "display_title": f"盲评题 #{idx:02d}",
                "scene_type": prompt_context.get("scene_type", ""),
                "target_chars": prompt_context.get("target_chars", "600-900"),
                "prompt_context": prompt_context,
                "candidates": blind_candidates,
            }
        )

        # Infer quadrant / sealed_zero_shot from benchmark_cases or record metadata
        first_rec = next(iter(grouped[case_id].values()))
        quadrant = case_meta.get("quadrant", first_rec.get("quadrant", "UNKNOWN"))
        sealed = bool(case_meta.get("sealed_zero_shot", first_rec.get("sealed_zero_shot", quadrant in {"T2×S1", "T2xS1"})))
        unblind_items[blind_item_id] = {
            "case_id": case_id,
            "story_group": case_meta.get("story_group", first_rec.get("story_group", "UNKNOWN")),
            "quadrant": quadrant,
            "genre_tag": case_meta.get("genre_tag", first_rec.get("genre_tag", "")),
            "style_tag": case_meta.get("style_tag", first_rec.get("style_tag", "")),
            "scene_type": case_meta.get("scene_type", first_rec.get("scene_type", "")),
            "sealed_zero_shot": sealed,
            "candidate_map": candidate_map,
        }

    # Compute deterministic pack_id binding blind_eval_pack and unblind_key
    fingerprint_payload = json.dumps(blind_items, ensure_ascii=False, sort_keys=True).encode("utf-8")
    pack_id = hashlib.sha256(fingerprint_payload).hexdigest()[:16]
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    blind_pack = {
        "schema_version": PACK_SCHEMA_VERSION,
        "pack_id": pack_id,
        "created_at": created_at,
        "blind_policy": "严格盲评：所有候选已按题独立随机打乱，剥离方法名、模型名、权重名及封存标识。",
        "num_items": len(blind_items),
        "dimensions": DIMENSIONS,
        "web_demo_rating_export_format": {
            "pack_id": pack_id,
            "ratings": [
                {
                    "rater_id": "rater_1",
                    "blind_item_id": "BLIND_01",
                    "candidate_id": "BLIND_01_OPT_1",
                    "scores": {
                        "naturalness": 4,
                        "genre_fit": 4,
                        "style_distinctiveness": 4,
                        "fact_preservation": 5,
                    },
                    "continue_reading": True,
                    "major_error": False,
                    "notes": "",
                }
            ],
        },
        "items": blind_items,
    }

    unblind_key = {
        "schema_version": KEY_SCHEMA_VERSION,
        "pack_id": pack_id,
        "created_at": created_at,
        "seed": seed,
        "shuffle_items": shuffle_items,
        "methods": all_methods,
        "num_items": len(blind_items),
        "items": unblind_items,
    }

    return blind_pack, unblind_key


# ---------------------------------------------------------------------------
# Subcommand 2: score (unblind + non-parametric statistics + report)
# ---------------------------------------------------------------------------

def _normalize_score_dict(raw_scores: Dict[str, Any]) -> Dict[str, float]:
    norm: Dict[str, float] = {}
    for k, v in raw_scores.items():
        canonical = DIMENSION_ALIASES.get(str(k).strip())
        if canonical is not None and v is not None:
            norm[canonical] = float(v)
    missing = [d for d in DIMENSION_KEYS if d not in norm]
    if missing:
        raise ValueError(f"Rating missing required dimension scores: {missing}; got keys={list(raw_scores.keys())}")
    return norm


def _parse_ratings_payload(payload: Any) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """
    兼容多种盲评打分输入格式：
    1) {"pack_id": "...", "ratings": [{"rater_id", "blind_item_id", "candidate_id", "scores": {...}}, ...]}
    2) {"pack_id": "...", "items": [{"blind_item_id": "...", "candidates": [{"candidate_id": "...", "scores": {...}}]}]}
    3) 纯列表 [{"blind_item_id", "candidate_id", "scores": {...}}, ...]
    """
    pack_id: Optional[str] = None
    flat_rows: List[Dict[str, Any]] = []

    if isinstance(payload, list):
        raw_list = payload
    elif isinstance(payload, dict):
        pack_id = payload.get("pack_id")
        if "ratings" in payload and isinstance(payload["ratings"], list):
            raw_list = payload["ratings"]
        elif "items" in payload and isinstance(payload["items"], list):
            raw_list = []
            default_rater = str(payload.get("rater_id", "rater_1"))
            for item in payload["items"]:
                bid = item["blind_item_id"]
                for cand in item.get("candidates", []):
                    row = dict(cand)
                    row.setdefault("blind_item_id", bid)
                    row.setdefault("rater_id", item.get("rater_id", default_rater))
                    raw_list.append(row)
        else:
            raise ValueError("Unsupported ratings JSON structure: expected 'ratings' list or 'items' list.")
    else:
        raise ValueError("Ratings payload must be a JSON object or list.")

    for row in raw_list:
        if "blind_item_id" not in row or "candidate_id" not in row:
            raise ValueError(f"Rating entry missing blind_item_id or candidate_id: {row}")
        if "scores" in row and isinstance(row["scores"], dict):
            scores = _normalize_score_dict(row["scores"])
        else:
            scores = _normalize_score_dict(row)
        flat_rows.append(
            {
                "rater_id": str(row.get("rater_id", "rater_1")),
                "blind_item_id": str(row["blind_item_id"]),
                "candidate_id": str(row["candidate_id"]),
                "scores": scores,
                "continue_reading": row.get("continue_reading"),
                "major_error": row.get("major_error"),
                "notes": str(row.get("notes", "")),
            }
        )
    return pack_id, flat_rows


def _build_method_summary(
    case_records: Sequence[Dict[str, Any]],
    methods: Sequence[str],
    bootstrap_iters: int,
    seed: int,
) -> Dict[str, Dict[str, Any]]:
    by_method: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in case_records:
        by_method[r["method"]].append(r)

    summary: Dict[str, Dict[str, Any]] = {}
    for m_idx, method in enumerate(methods):
        rows = sorted(by_method.get(method, []), key=lambda x: x["case_id"])
        dim_stats: Dict[str, Any] = {}
        for d_idx, dim in enumerate(DIMENSION_KEYS + ["composite"]):
            vals = [row["scores"][dim] for row in rows]
            dim_stats[dim] = bootstrap_ci(
                vals,
                n_resamples=bootstrap_iters,
                seed=seed + m_idx * 97 + d_idx * 13,
            )

        major_flags = [row["major_error_rate"] for row in rows if row.get("major_error_rate") is not None]
        cont_flags = [row["continue_reading_rate"] for row in rows if row.get("continue_reading_rate") is not None]

        summary[method] = {
            "n_cases": len(rows),
            "dimensions": dim_stats,
            "major_error_rate": round(sample_mean(major_flags), 4) if major_flags else None,
            "continue_reading_rate": round(sample_mean(cont_flags), 4) if cont_flags else None,
        }
    return summary


def _build_pairwise_comparisons(
    case_records: Sequence[Dict[str, Any]],
    pairs: Sequence[Tuple[str, str]],
    bootstrap_iters: int,
    seed: int,
) -> List[Dict[str, Any]]:
    # Index by (case_id, method)
    index: Dict[Tuple[str, str], Dict[str, Any]] = {
        (r["case_id"], r["method"]): r for r in case_records
    }
    case_ids = sorted({r["case_id"] for r in case_records})

    results: List[Dict[str, Any]] = []
    for p_idx, (m1, m2) in enumerate(pairs):
        shared_cases = [cid for cid in case_ids if (cid, m1) in index and (cid, m2) in index]
        if not shared_cases:
            continue

        dim_comparisons: Dict[str, Any] = {}
        for d_idx, dim in enumerate(DIMENSION_KEYS + ["composite"]):
            xs = [index[(cid, m1)]["scores"][dim] for cid in shared_cases]
            ys = [index[(cid, m2)]["scores"][dim] for cid in shared_cases]
            diffs = [a - b for a, b in zip(xs, ys)]
            dim_comparisons[dim] = {
                "wilcoxon": wilcoxon_signed_rank_test(xs, ys),
                "win_tie_loss": paired_win_tie_loss(xs, ys),
                "cliffs_delta": cliffs_delta(xs, ys),
                "diff_bootstrap_ci95": bootstrap_ci(
                    diffs,
                    n_resamples=bootstrap_iters,
                    seed=seed + 10000 + p_idx * 131 + d_idx * 17,
                ),
            }

        results.append(
            {
                "pair": f"{m1} vs {m2}",
                "method_a": m1,
                "method_b": m2,
                "n_shared_cases": len(shared_cases),
                "metrics": dim_comparisons,
            }
        )
    return results


def _build_story_group_summary(
    case_records: Sequence[Dict[str, Any]],
    methods: Sequence[str],
    pairs: Sequence[Tuple[str, str]],
) -> Dict[str, Any]:
    """按 v2.2 §5.4 统计口径，额外按独立 story_group（4 组）聚合，避免把同故事 4 变体误当成 16 个独立故事。"""
    groups = sorted({r["story_group"] for r in case_records})
    by_group_method: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for r in case_records:
        by_group_method[(r["story_group"], r["method"])].append(r["scores"]["composite"])

    group_table: Dict[str, Dict[str, Optional[float]]] = {}
    for g in groups:
        group_table[g] = {}
        for m in methods:
            vals = by_group_method.get((g, m), [])
            group_table[g][m] = round(sample_mean(vals), 4) if vals else None

    pair_group_wins: Dict[str, Dict[str, Any]] = {}
    for m1, m2 in pairs:
        xs, ys = [], []
        for g in groups:
            v1 = group_table[g].get(m1)
            v2 = group_table[g].get(m2)
            if v1 is not None and v2 is not None:
                xs.append(v1)
                ys.append(v2)
        if xs:
            pair_group_wins[f"{m1} vs {m2}"] = paired_win_tie_loss(xs, ys)

    return {
        "n_independent_story_groups": len(groups),
        "story_groups": groups,
        "composite_mean_by_group": group_table,
        "pairwise_story_group_win_tie_loss": pair_group_wins,
    }


def score_blind_eval(
    ratings_payload: Any,
    unblind_key: Dict[str, Any],
    bootstrap_iters: int = 2000,
    seed: int = 42,
    pairs: Optional[Sequence[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    """
    依据 unblind_key.json 精确解盲并计算全量统计分析报告（含总体、象限、T2×S1 封存零样本专项、故事组聚类）。
    """
    rating_pack_id, flat_ratings = _parse_ratings_payload(ratings_payload)
    key_pack_id = unblind_key.get("pack_id")
    if rating_pack_id and key_pack_id and rating_pack_id != key_pack_id:
        raise ValueError(
            f"pack_id mismatch: ratings pack_id='{rating_pack_id}' != unblind_key pack_id='{key_pack_id}'. "
            "Refusing to unblind with mismatched key."
        )

    key_items = unblind_key.get("items", {})
    # Aggregate ratings by (case_id, method) to prevent rater pseudoreplication
    bucket: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    meta_by_case: Dict[str, Dict[str, Any]] = {}
    raters_seen = set()

    for entry in flat_ratings:
        bid = entry["blind_item_id"]
        cid_opt = entry["candidate_id"]
        if bid not in key_items:
            raise ValueError(f"Unknown blind_item_id '{bid}' not found in unblind_key.")
        item_key = key_items[bid]
        cand_map = item_key.get("candidate_map", {})
        if cid_opt not in cand_map:
            raise ValueError(f"Unknown candidate_id '{cid_opt}' under '{bid}' in unblind_key.")

        case_id = item_key["case_id"]
        method = cand_map[cid_opt]["method"]
        raters_seen.add(entry["rater_id"])
        meta_by_case[case_id] = {
            "case_id": case_id,
            "blind_item_id": bid,
            "story_group": item_key.get("story_group", "UNKNOWN"),
            "quadrant": item_key.get("quadrant", "UNKNOWN"),
            "genre_tag": item_key.get("genre_tag", ""),
            "style_tag": item_key.get("style_tag", ""),
            "scene_type": item_key.get("scene_type", ""),
            "sealed_zero_shot": bool(item_key.get("sealed_zero_shot", False)),
        }
        bucket[(case_id, method)].append(entry)

    unblinded_case_records: List[Dict[str, Any]] = []
    methods_present_set = set()
    for (case_id, method), entries in sorted(bucket.items()):
        methods_present_set.add(method)
        avg_scores: Dict[str, float] = {}
        for dim in DIMENSION_KEYS:
            avg_scores[dim] = round(sample_mean([e["scores"][dim] for e in entries]), 6)
        avg_scores["composite"] = round(sample_mean([avg_scores[d] for d in DIMENSION_KEYS]), 6)

        major_vals = [1.0 if e["major_error"] else 0.0 for e in entries if e.get("major_error") is not None]
        cont_vals = [1.0 if e["continue_reading"] else 0.0 for e in entries if e.get("continue_reading") is not None]

        rec = dict(meta_by_case[case_id])
        rec.update(
            {
                "method": method,
                "n_raters": len({e["rater_id"] for e in entries}),
                "n_raw_ratings": len(entries),
                "scores": avg_scores,
                "major_error_rate": round(sample_mean(major_vals), 4) if major_vals else None,
                "continue_reading_rate": round(sample_mean(cont_vals), 4) if cont_vals else None,
            }
        )
        unblinded_case_records.append(rec)

    methods = sorted(methods_present_set, key=_canonical_method_sort_key)

    # Determine active comparison pairs
    if pairs is not None:
        active_pairs = [(a, b) for a, b in pairs if a in methods_present_set and b in methods_present_set]
    else:
        active_pairs = [(a, b) for a, b in DEFAULT_KEY_PAIRS if a in methods_present_set and b in methods_present_set]
        if not active_pairs and len(methods) >= 2:
            active_pairs = list(combinations(methods, 2))

    overall_methods = _build_method_summary(unblinded_case_records, methods, bootstrap_iters, seed)
    overall_pairs = _build_pairwise_comparisons(unblinded_case_records, active_pairs, bootstrap_iters, seed)

    # Quadrant breakdown
    quadrants = sorted({r["quadrant"] for r in unblinded_case_records})
    quadrant_breakdown: Dict[str, Any] = {}
    for q_idx, q in enumerate(quadrants):
        q_rows = [r for r in unblinded_case_records if r["quadrant"] == q]
        quadrant_breakdown[q] = {
            "n_cases": len({r["case_id"] for r in q_rows}),
            "sealed_zero_shot": any(r["sealed_zero_shot"] for r in q_rows),
            "methods": _build_method_summary(q_rows, methods, bootstrap_iters, seed + 2000 + q_idx * 53),
        }

    # Dedicated T2xS1 sealed zero-shot section
    zero_shot_rows = [
        r for r in unblinded_case_records if r["sealed_zero_shot"] or r["quadrant"] in {"T2×S1", "T2xS1"}
    ]
    zero_shot_cases = sorted({r["case_id"] for r in zero_shot_rows})
    sealed_t2s1_section = {
        "quadrant": "T2×S1",
        "n_cases": len(zero_shot_cases),
        "case_ids": zero_shot_cases,
        "statistical_note": (
            f"T2×S1 为唯一封存零样本组合（当前有效题数 n={len(zero_shot_cases)}）。"
            "依项目计划书 v2.2 §5.4，小样本下双向 Wilcoxon 精确检验最低理论 p 值为 2 / 2^n"
            f"（n=4 时最低 p=0.125），请结合 Bootstrap 95% CI、Cliff's delta 与逐题胜率综合判读，切忌过度外推。"
        ),
        "methods": _build_method_summary(zero_shot_rows, methods, bootstrap_iters, seed + 5000),
        "pairwise_comparisons": _build_pairwise_comparisons(zero_shot_rows, active_pairs, bootstrap_iters, seed + 6000),
    }

    # Story-group clustered summary (n=4 independent stories)
    story_group_summary = _build_story_group_summary(unblinded_case_records, methods, active_pairs)

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "pack_id": key_pack_id,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bootstrap_iters": bootstrap_iters,
        "seed": seed,
        "n_cases_scored": len({r["case_id"] for r in unblinded_case_records}),
        "n_raters": len(raters_seen),
        "raters": sorted(raters_seen),
        "methods": methods,
        "overall_methods": overall_methods,
        "pairwise_comparisons": overall_pairs,
        "quadrant_breakdown": quadrant_breakdown,
        "sealed_zero_shot_t2s1": sealed_t2s1_section,
        "story_group_summary": story_group_summary,
        "unblinded_case_records": unblinded_case_records,
    }


def _fmt_stat_cell(st: Dict[str, Any]) -> str:
    if not st or st.get("mean") is None:
        return "—"
    return f"{st['mean']:.2f} (中位 {st['median']:.2f}) [{st['ci95_low']:.2f}, {st['ci95_high']:.2f}]"


def _fmt_p(p: Optional[float]) -> str:
    if p is None:
        return "—"
    if p < 0.001:
        return f"{p:.6f}***"
    if p < 0.01:
        return f"{p:.4f}**"
    if p < 0.05:
        return f"{p:.4f}*"
    return f"{p:.4f}"


def render_score_report_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# T17 真盲评解盲与非参数统计终审报告",
        "",
        f"- **Pack ID**：`{report.get('pack_id')}`",
        f"- **有效评测题数**：`{report['n_cases_scored']}` 题（独立故事组：`{report['story_group_summary']['n_independent_story_groups']}` 组）",
        f"- **参与评分员/裁判数**：`{report['n_raters']}`（`{', '.join(report['raters'])}`；同题多评已先按 `(case_id, method)` 均值聚合，杜绝伪重复）",
        f"- **Bootstrap 重采样次数**：`{report['bootstrap_iters']}` 次（95% 百分位置信区间）",
        "- **配对检验口径**：纯 Python 精确符号翻转 DP 配对 Wilcoxon 符号秩检验（n≤25）+ Cliff's delta 非参数效应量 + 逐题 Win/Tie/Loss 胜率",
        "",
        "## 一、全量终测 4 维度均值 / 中位数与 Bootstrap 95% CI",
        "",
        "| 方法 | 题数 | 自然度 | 题材贴合度 | 风格辨识度 | 事实守恒 | 四维综合均分 | 重大错误率 | 续读意愿率 |",
        "|---|---:|---|---|---|---|---|---:|---:|",
    ]

    for m in report["methods"]:
        ms = report["overall_methods"][m]
        dims = ms["dimensions"]
        err_s = f"{ms['major_error_rate']*100:.1f}%" if ms["major_error_rate"] is not None else "—"
        cont_s = f"{ms['continue_reading_rate']*100:.1f}%" if ms["continue_reading_rate"] is not None else "—"
        lines.append(
            f"| **{m}** | {ms['n_cases']} | "
            f"{_fmt_stat_cell(dims['naturalness'])} | "
            f"{_fmt_stat_cell(dims['genre_fit'])} | "
            f"{_fmt_stat_cell(dims['style_distinctiveness'])} | "
            f"{_fmt_stat_cell(dims['fact_preservation'])} | "
            f"**{_fmt_stat_cell(dims['composite'])}** | "
            f"{err_s} | {cont_s} |"
        )

    lines.extend([
        "",
        "## 二、关键配对非参数检验与两两胜率表（全量综合均分）",
        "",
        "| 对比组 | 配对数 | 均值差 [95% CI] | Wilcoxon W+ / W- | 双侧 p 值 | 检验法 | Cliff's δ (量级) | Win / Tie / Loss | 胜率 (不败率) |",
        "|---|---:|---|---|---:|---|---|---|---|",
    ])
    for pc in report["pairwise_comparisons"]:
        cm = pc["metrics"]["composite"]
        w = cm["wilcoxon"]
        wtl = cm["win_tie_loss"]
        cd = cm["cliffs_delta"]
        dci = cm["diff_bootstrap_ci95"]
        lines.append(
            f"| **{pc['pair']}** | {pc['n_shared_cases']} | "
            f"{w['mean_diff']:+.3f} [{dci['ci95_low']:+.2f}, {dci['ci95_high']:+.2f}] | "
            f"{w['w_plus']:.1f} / {w['w_minus']:.1f} | "
            f"{_fmt_p(w['p_value'])} | `{w['p_value_method']}` | "
            f"{cd['delta']:+.3f} ({cd['magnitude']}) | "
            f"{wtl['wins']}W / {wtl['ties']}T / {wtl['losses']}L | "
            f"{wtl['win_rate']*100:.1f}% ({wtl['non_loss_rate']*100:.1f}%) |"
        )

    # Detailed per-dimension p-value & win rate summary for key pairs
    lines.extend([
        "",
        "### 2.1 分维度关键配对检验明细（均值差 / Wilcoxon p 值 / 胜率）",
        "",
        "| 对比组 | 自然度 | 题材贴合度 | 风格辨识度 | 事实守恒 |",
        "|---|---|---|---|---|",
    ])
    for pc in report["pairwise_comparisons"]:
        cells = []
        for dim in DIMENSION_KEYS:
            dm = pc["metrics"][dim]
            w = dm["wilcoxon"]
            wtl = dm["win_tie_loss"]
            cells.append(f"{w['mean_diff']:+.2f} (p={_fmt_p(w['p_value'])}, {wtl['wins']}W/{wtl['ties']}T/{wtl['losses']}L)")
        lines.append(f"| **{pc['pair']}** | " + " | ".join(cells) + " |")

    # Dedicated T2xS1 Sealed Zero-Shot Section
    t2s1 = report["sealed_zero_shot_t2s1"]
    lines.extend([
        "",
        "## 三、封存未见零样本组合专项表：`T2×S1`（日轻仙侠）",
        "",
        f"> **统计说明**：{t2s1['statistical_note']}",
        "",
        "| 方法 | 题数 | 自然度 | 题材贴合度 | 风格辨识度 | 事实守恒 | 四维综合均分 |",
        "|---|---:|---|---|---|---|---|",
    ])
    for m in report["methods"]:
        ms = t2s1["methods"].get(m)
        if not ms:
            continue
        dims = ms["dimensions"]
        lines.append(
            f"| **{m}** | {ms['n_cases']} | "
            f"{_fmt_stat_cell(dims['naturalness'])} | "
            f"{_fmt_stat_cell(dims['genre_fit'])} | "
            f"{_fmt_stat_cell(dims['style_distinctiveness'])} | "
            f"{_fmt_stat_cell(dims['fact_preservation'])} | "
            f"**{_fmt_stat_cell(dims['composite'])}** |"
        )

    if t2s1["pairwise_comparisons"]:
        lines.extend([
            "",
            "### 3.1 `T2×S1` 零样本关键配对胜率与效应量（综合均分）",
            "",
            "| 对比组 | 配对数 | 均值差 | Wilcoxon 双侧 p 值 | Cliff's δ (量级) | Win / Tie / Loss | 胜率 |",
            "|---|---:|---:|---:|---|---|---:|",
        ])
        for pc in t2s1["pairwise_comparisons"]:
            cm = pc["metrics"]["composite"]
            w = cm["wilcoxon"]
            wtl = cm["win_tie_loss"]
            cd = cm["cliffs_delta"]
            lines.append(
                f"| **{pc['pair']}** | {pc['n_shared_cases']} | {w['mean_diff']:+.3f} | "
                f"{_fmt_p(w['p_value'])} | {cd['delta']:+.3f} ({cd['magnitude']}) | "
                f"{wtl['wins']}W / {wtl['ties']}T / {wtl['losses']}L | {wtl['win_rate']*100:.1f}% |"
            )

    # Quadrant overview
    lines.extend([
        "",
        "## 四、四象限综合均分总览",
        "",
        "| 象限 | 封存零样本 | 题数 | " + " | ".join(report["methods"]) + " |",
        "|---|---|---:|" + "---:|" * len(report["methods"]),
    ])
    for q, qdata in report["quadrant_breakdown"].items():
        vals = []
        for m in report["methods"]:
            st = qdata["methods"].get(m, {}).get("dimensions", {}).get("composite", {})
            vals.append(f"{st['mean']:.2f}" if st and st.get("mean") is not None else "—")
        seal_str = "✅ 是" if qdata["sealed_zero_shot"] else "否"
        lines.append(f"| `{q}` | {seal_str} | {qdata['n_cases']} | " + " | ".join(vals) + " |")

    # Story-group clustered summary
    sg = report["story_group_summary"]
    lines.extend([
        "",
        f"## 五、独立故事组聚类核查（v2.2 §5.4 口径，共 {sg['n_independent_story_groups']} 个独立情节组）",
        "",
        "| 故事组 | " + " | ".join(report["methods"]) + " |",
        "|---|" + "---:|" * len(report["methods"]),
    ])
    for g in sg["story_groups"]:
        row_vals = [
            f"{sg['composite_mean_by_group'][g][m]:.2f}"
            if sg["composite_mean_by_group"][g].get(m) is not None
            else "—"
            for m in report["methods"]
        ]
        lines.append(f"| `{g}` | " + " | ".join(row_vals) + " |")

    lines.append("")
    lines.append("*注：`*` 表示 p < 0.05，`**` 表示 p < 0.01，`***` 表示 p < 0.001。*")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _parse_pair_args(pair_strs: Optional[Sequence[str]]) -> Optional[List[Tuple[str, str]]]:
    if not pair_strs:
        return None
    out: List[Tuple[str, str]] = []
    for s in pair_strs:
        cleaned = s.replace("VS", "vs").replace(":", "vs")
        parts = [p.strip() for p in cleaned.split("vs") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"Invalid pair specification '{s}'. Expected format like 'A vs J' or 'B:A'.")
        out.append((parts[0], parts[1]))
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Novel-LoRA 真盲评乱序打包、解盲与纯标准库非参数统计检验管线 (T17)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pack = sub.add_parser("pack", help="独立乱序打包生成 blind_eval_pack.json 与 unblind_key.json")
    p_pack.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="生成结果 JSONL/JSON 路径或目录，支持 `METHOD=path.jsonl` 语法",
    )
    p_pack.add_argument(
        "--benchmark",
        type=Path,
        default=Path(__file__).resolve().parent / "final_16_benchmark_template.json",
        help="终测题模板路径（默认同目录 final_16_benchmark_template.json）",
    )
    p_pack.add_argument("--seed", type=int, default=20261229, help="固定随机种子（默认 20261229）")
    p_pack.add_argument("--no-shuffle-items", action="store_true", help="仅打乱每题内方法顺序，不打乱题目顺序")
    p_pack.add_argument(
        "--hide-target-tags",
        action="store_true",
        help="同时在盲评包中隐藏目标题材/风味提示（用于纯盲辨识实验）",
    )
    p_pack.add_argument("--out-pack", type=Path, required=True, help="输出 blind_eval_pack.json 路径")
    p_pack.add_argument("--out-key", type=Path, required=True, help="输出 unblind_key.json 路径（评审结束前封存）")

    p_score = sub.add_parser("score", help="解盲人工/异族裁判盲评打分并执行非参数统计检验")
    p_score.add_argument("--scores", type=Path, required=True, help="盲评打分 JSON 文件路径")
    p_score.add_argument("--key", type=Path, required=True, help="对应 unblind_key.json 路径")
    p_score.add_argument("--bootstrap-iters", type=int, default=2000, help="Bootstrap 重采样次数（默认 2000）")
    p_score.add_argument("--seed", type=int, default=42, help="Bootstrap 随机种子（默认 42）")
    p_score.add_argument(
        "--pairs",
        nargs="*",
        default=None,
        help="自定义关键配对，如 'A vs J' 'B vs A' 'A vs P' 'B vs F'",
    )
    p_score.add_argument("--out-json", type=Path, required=True, help="输出结构化统计报告 JSON 路径")
    p_score.add_argument("--out-md", type=Path, required=True, help="输出可读 Markdown 终审报告路径")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "pack":
        records = load_generation_records(args.inputs)
        bench_map = load_benchmark_map(args.benchmark) if args.benchmark and args.benchmark.exists() else {}
        blind_pack, unblind_key = pack_blind_eval(
            records=records,
            benchmark_cases=bench_map,
            seed=args.seed,
            shuffle_items=not args.no_shuffle_items,
            hide_target_tags=args.hide_target_tags,
        )
        args.out_pack.parent.mkdir(parents=True, exist_ok=True)
        args.out_key.parent.mkdir(parents=True, exist_ok=True)
        args.out_pack.write_text(json.dumps(blind_pack, ensure_ascii=False, indent=2), encoding="utf-8")
        args.out_key.write_text(json.dumps(unblind_key, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[PACK_OK] pack_id={blind_pack['pack_id']} items={blind_pack['num_items']} "
            f"methods={unblind_key['methods']} -> {args.out_pack}"
        )
        return 0

    if args.command == "score":
        ratings_payload = json.loads(args.scores.read_text(encoding="utf-8"))
        unblind_key = json.loads(args.key.read_text(encoding="utf-8"))
        custom_pairs = _parse_pair_args(args.pairs)
        report = score_blind_eval(
            ratings_payload=ratings_payload,
            unblind_key=unblind_key,
            bootstrap_iters=args.bootstrap_iters,
            seed=args.seed,
            pairs=custom_pairs,
        )
        md_text = render_score_report_markdown(report)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        args.out_md.write_text(md_text, encoding="utf-8")
        print(
            f"[SCORE_OK] pack_id={report['pack_id']} cases={report['n_cases_scored']} "
            f"methods={report['methods']} t2s1_cases={report['sealed_zero_shot_t2s1']['n_cases']} -> {args.out_md}"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
