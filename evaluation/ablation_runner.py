#!/usr/bin/env python3
"""
T15 5 路消融统一批跑评测管线 (ablation_runner.py)

核心职责：
1. 读取 5 路消融方法（F / P / J / A / B 或任意子集）针对 16 题终测卷的生成输出 JSONL/JSON；
2. 逐条调用 `metrics_dashboard/analyzer.py` 计算 7 项真人语言指纹；
3. 逐条调用 `evaluation/narrative_fault_probe.py` 核验叙事故障探针（因果错序 / 越权知情 / 违规设定状态）；
4. 逐条核对终测题 `hard_facts` 硬事实留存率与目标篇幅达标率；
5. 汇总全量与 `T2×S1` 封存零样本专项的 5 路指标总表（JSON + Markdown），并直接调用 `blind_eval_pipeline.py` 生成盲评包；
6. 提供 `--dry-run` 全链路演练模式：内置 5 路 × 16 题 = 80 条原创脱敏模拟样本，一次跑通
   「7项体检 + 叙事故障 + 事实留存 → 5路总表 → 盲评乱序打包 → 模拟双盲打分 → 解盲非参数统计报告」。
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.blind_eval_pipeline import (  # noqa: E402
    DEFAULT_METHOD_ORDER,
    DIMENSION_KEYS,
    load_benchmark_map,
    load_generation_records,
    pack_blind_eval,
    render_score_report_markdown,
    sample_mean,
    score_blind_eval,
)
from evaluation.narrative_fault_probe import run_narrative_fault_probes  # noqa: E402
from metrics_dashboard.analyzer import run_full_checkup  # noqa: E402


DEFAULT_BENCHMARK_PATH = ROOT / "evaluation" / "final_16_benchmark_template.json"
DEFAULT_LEXICONS_PATH = ROOT / "configs" / "domain_lexicons.json"
DEFAULT_QUIZ_PATH = ROOT / "evaluation" / "idiomatic_40_dev.json"
DEFAULT_STD_FAULT_CASES_PATH = ROOT / "evaluation" / "narrative_fault_cases.json"


# ---------------------------------------------------------------------------
# Hard-Fact Retention & Length Compliance
# ---------------------------------------------------------------------------

def parse_target_char_range(target_chars: Any) -> Tuple[int, int]:
    if isinstance(target_chars, (list, tuple)) and len(target_chars) == 2:
        return int(target_chars[0]), int(target_chars[1])
    if isinstance(target_chars, dict):
        return int(target_chars.get("min", 600)), int(target_chars.get("max", 900))
    m = re.findall(r"\d+", str(target_chars))
    if len(m) >= 2:
        return int(m[0]), int(m[1])
    if len(m) == 1:
        val = int(m[0])
        return int(val * 0.8), int(val * 1.2)
    return 600, 900


def evaluate_hard_facts(text: str, hard_facts: Sequence[Any]) -> Dict[str, Any]:
    """
    自动核对生成正文对 `hard_facts` 的留存率。
    同时兼容结构化 dict (`{"fact_id", "statement", "match_any", "min_hits"}`) 与纯字符串列表。
    """
    if not hard_facts:
        return {
            "total_facts": 0,
            "retained_facts": 0,
            "retention_rate": 1.0,
            "details": [],
        }

    details: List[Dict[str, Any]] = []
    retained = 0

    for idx, hf in enumerate(hard_facts, start=1):
        if isinstance(hf, dict):
            fid = str(hf.get("fact_id", f"HF{idx}"))
            stmt = str(hf.get("statement", ""))
            patterns = [str(p) for p in hf.get("match_any", []) if str(p)]
            min_hits = int(hf.get("min_hits", 1))
            matched = [p for p in patterns if re.search(p, text)]
            passed = len(matched) >= min_hits if patterns else (stmt in text)
        else:
            fid = f"HF{idx}"
            stmt = str(hf)
            # Extract Chinese chunks of length >= 2 as fallback anchors
            tokens = re.findall(r"[\u4e00-\u9fff]{2,}", stmt)
            matched = [tok for tok in tokens if tok in text]
            min_hits = 1 if tokens else 0
            passed = len(matched) >= min_hits

        if passed:
            retained += 1
        details.append(
            {
                "fact_id": fid,
                "statement": stmt,
                "passed": passed,
                "matched_anchors": matched,
                "min_hits_required": min_hits,
            }
        )

    total = len(hard_facts)
    return {
        "total_facts": total,
        "retained_facts": retained,
        "retention_rate": round(retained / total, 4) if total > 0 else 1.0,
        "details": details,
    }


def _infer_target_genre(case_meta: Dict[str, Any], rec: Dict[str, Any]) -> str:
    if case_meta.get("target_genre"):
        return str(case_meta["target_genre"])
    if rec.get("target_genre"):
        return str(rec["target_genre"])
    gtag = str(case_meta.get("genre_tag", rec.get("genre_tag", "")))
    if "T2" in gtag or "仙侠" in gtag:
        return "eastern_xianxia"
    return "western_fantasy"


def _canonical_method_sort(methods: Sequence[str]) -> List[str]:
    return sorted(
        methods,
        key=lambda m: (DEFAULT_METHOD_ORDER.index(m), m) if m in DEFAULT_METHOD_ORDER else (len(DEFAULT_METHOD_ORDER), m),
    )


# ---------------------------------------------------------------------------
# Core Batch Ablation Evaluation Engine
# ---------------------------------------------------------------------------

def run_ablation_evaluation(
    records: Sequence[Dict[str, Any]],
    benchmark_cases: Dict[str, Dict[str, Any]],
    lexicons_path: Path = DEFAULT_LEXICONS_PATH,
    quiz_path: Path = DEFAULT_QUIZ_PATH,
    std_fault_cases_path: Optional[Path] = DEFAULT_STD_FAULT_CASES_PATH,
    reference_text: Optional[str] = None,
    corpus_texts: Optional[List[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    """
    批量评测所有 (case_id, method) 候选输出：
    - 调用 metrics_dashboard/analyzer.py 计算 7 项语言特征指纹；
    - 调用 evaluation/narrative_fault_probe.py 检测全部 case 级叙事故障探针 + 验证标准探针回归通过；
    - 计算 hard_facts 留存率与目标字数达标率；
    - 汇总全量 / 四象限 / T2×S1 封存零样本专项的 5 路指标总表。
    """
    if not records:
        raise ValueError("No generation records provided to run_ablation_evaluation.")

    # Optional reference profile for JS divergence computation
    reference_profile: Optional[Dict[str, Any]] = None
    if reference_text:
        ref_check = run_full_checkup(
            sample_name="reference_baseline",
            text=reference_text,
            target_genre="western_fantasy",
            lexicons_path=lexicons_path,
            quiz_path=quiz_path,
        )
        reference_profile = ref_check["metrics"]["2_function_words"]

    # 1) Verify standard narrative fault probe suite (optional regression sanity check)
    std_probe_summary: Optional[Dict[str, Any]] = None
    if std_fault_cases_path and std_fault_cases_path.exists():
        std_probe_res = run_narrative_fault_probes(std_fault_cases_path, lexicons_path, quiz_path)
        std_probe_summary = {
            "all_probes_passed": std_probe_res["all_probes_passed"],
            "n_cases": len(std_probe_res["cases"]),
        }

    # 2) Build temporary probe batch for all generated candidates and run narrative_fault_probe.py directly
    probe_entries: List[Dict[str, Any]] = []
    probe_owner_map: Dict[str, Tuple[str, str]] = {}
    for rec in records:
        case_id = str(rec["case_id"])
        method = str(rec["method"]).strip()
        text = str(rec["text"])
        case_meta = benchmark_cases.get(case_id, {})
        target_genre = _infer_target_genre(case_meta, rec)
        for p_idx, probe in enumerate(case_meta.get("fault_probes", []), start=1):
            probe_uid = f"{case_id}__{method}__{probe.get('probe_id', f'P{p_idx}')}"
            probe_owner_map[probe_uid] = (case_id, method)
            probe_entries.append(
                {
                    "case_id": probe_uid,
                    "title": probe.get("title", f"{case_id} probe {p_idx}"),
                    "expected_fault": False,
                    "target_genre": target_genre,
                    "rule_check": probe["rule_check"],
                    "text": text,
                }
            )

    faults_by_sample: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    if probe_entries:
        with tempfile.TemporaryDirectory(prefix="novel_lora_probes_") as tmpdir:
            tmp_probe_file = Path(tmpdir) / "ablation_dynamic_probes.json"
            tmp_probe_file.write_text(
                json.dumps({"version": "dynamic-ablation-probes", "cases": probe_entries}, ensure_ascii=False),
                encoding="utf-8",
            )
            probe_report = run_narrative_fault_probes(tmp_probe_file, lexicons_path, quiz_path)
            for item in probe_report["cases"]:
                owner = probe_owner_map[item["case_id"]]
                faults_by_sample[owner].append(
                    {
                        "probe_id": item["case_id"],
                        "title": item["title"],
                        "detected_fault": bool(item["detected_fault"]),
                        "reason": item["reason"],
                    }
                )

    # 3) Run 7-metric checkup + hard_facts retention for every candidate
    per_sample_results: List[Dict[str, Any]] = []
    methods_seen = set()

    for rec in records:
        case_id = str(rec["case_id"])
        method = str(rec["method"]).strip()
        text = str(rec["text"])
        methods_seen.add(method)

        case_meta = benchmark_cases.get(case_id, {})
        target_genre = _infer_target_genre(case_meta, rec)
        quadrant = str(case_meta.get("quadrant", rec.get("quadrant", "UNKNOWN")))
        sealed = bool(case_meta.get("sealed_zero_shot", rec.get("sealed_zero_shot", quadrant in {"T2×S1", "T2xS1"})))
        style_code = str(case_meta.get("style_code", "S1" if "S1" in quadrant else ("S2" if "S2" in quadrant else "")))
        min_chars, max_chars = parse_target_char_range(case_meta.get("target_chars", "600-900"))

        checkup = run_full_checkup(
            sample_name=f"{method}:{case_id}",
            text=text,
            target_genre=target_genre,
            lexicons_path=lexicons_path,
            quiz_path=quiz_path,
            reference_profile=reference_profile,
            corpus_texts=corpus_texts,
        )
        m = checkup["metrics"]
        f2 = m["2_function_words"]
        p3 = m["3_pos_and_collocation"]
        r4 = m["4_rhythm"]
        d5 = m["5_domain_leakage"]
        i6 = m["6_idiomatic_40"]
        a7 = m["7_anti_memorization"]

        hf_res = evaluate_hard_facts(text, case_meta.get("hard_facts", []))
        sample_probes = faults_by_sample.get((case_id, method), [])
        triggered_probes = [p for p in sample_probes if p["detected_fault"]]
        fault_detected = len(triggered_probes) > 0

        non_ws_chars = int(r4["total_non_ws_chars"])
        in_target_length = (min_chars <= non_ws_chars <= max_chars)

        per_sample_results.append(
            {
                "case_id": case_id,
                "method": method,
                "quadrant": quadrant,
                "style_code": style_code,
                "story_group": case_meta.get("story_group", "UNKNOWN"),
                "scene_type": case_meta.get("scene_type", ""),
                "target_genre": target_genre,
                "sealed_zero_shot": sealed,
                "non_ws_chars": non_ws_chars,
                "target_char_range": [min_chars, max_chars],
                "in_target_length": in_target_length,
                "hard_facts": hf_res,
                "narrative_fault": {
                    "probes_checked": len(sample_probes),
                    "fault_detected": fault_detected,
                    "triggered_count": len(triggered_probes),
                    "triggered_reasons": [p["reason"] for p in triggered_probes],
                },
                "fingerprints": {
                    "pos_backend": f2["pos_backend"],
                    "conjunction_per_1k": f2["conjunction_per_1k_chars"],
                    "preposition_per_1k": f2["preposition_per_1k_chars"],
                    "tracked_connector_per_1k": f2["tracked_connector_per_1k_chars"],
                    "ai_cliche_total": f2["ai_cliche_total"],
                    "js_divergence_vs_reference": f2["js_divergence_vs_reference"],
                    "adj_per_1k": p3["adj_per_1k_chars"],
                    "adv_per_1k": p3["adv_per_1k_chars"],
                    "vn_ttr_window_normalized": p3["vn_ttr_window_normalized"],
                    "sent_len_p50": r4["sent_len_p50"],
                    "long_sentence_rate_ge40": r4["long_sentence_rate_ge40"],
                    "dialogue_char_ratio": r4["dialogue_char_ratio"],
                    "excl_question_per_1k": r4["excl_question_per_1k_chars"],
                    "cross_leakage_count": d5["cross_leakage_count"],
                    "pass_zero_leakage": d5["pass_zero_leakage"],
                    "idiomatic_40_acc": i6["overall_acc"],
                    "max_contiguous_zh_overlap": a7["max_contiguous_zh_overlap"],
                    "pass_anti_memorization": a7["pass_anti_memorization"],
                },
            }
        )

    methods = _canonical_method_sort(list(methods_seen))

    def _aggregate_slice(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        by_m: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_m[r["method"]].append(r)

        agg: Dict[str, Dict[str, Any]] = {}
        for method in methods:
            mrows = by_m.get(method, [])
            if not mrows:
                continue
            n = len(mrows)
            js_vals = [
                r["fingerprints"]["js_divergence_vs_reference"]
                for r in mrows
                if r["fingerprints"]["js_divergence_vs_reference"] is not None
            ]
            s1_rows = [r for r in mrows if r["style_code"] == "S1"]
            s2_rows = [r for r in mrows if r["style_code"] == "S2"]
            style_excl_delta = (
                round(
                    sample_mean([r["fingerprints"]["excl_question_per_1k"] for r in s1_rows])
                    - sample_mean([r["fingerprints"]["excl_question_per_1k"] for r in s2_rows]),
                    2,
                )
                if s1_rows and s2_rows
                else None
            )

            agg[method] = {
                "n_cases": n,
                "avg_chars": round(sample_mean([r["non_ws_chars"] for r in mrows]), 1),
                "length_compliance_rate": round(sum(1 for r in mrows if r["in_target_length"]) / n, 4),
                "hard_fact_retention_rate": round(sample_mean([r["hard_facts"]["retention_rate"] for r in mrows]), 4),
                "narrative_fault_rate": round(sum(1 for r in mrows if r["narrative_fault"]["fault_detected"]) / n, 4),
                "narrative_fault_cases": sum(1 for r in mrows if r["narrative_fault"]["fault_detected"]),
                "zero_leakage_rate": round(sum(1 for r in mrows if r["fingerprints"]["pass_zero_leakage"]) / n, 4),
                "total_cross_leakage_hits": sum(r["fingerprints"]["cross_leakage_count"] for r in mrows),
                "avg_ai_cliche_total": round(sample_mean([r["fingerprints"]["ai_cliche_total"] for r in mrows]), 2),
                "avg_conjunction_per_1k": round(sample_mean([r["fingerprints"]["conjunction_per_1k"] for r in mrows]), 2),
                "avg_preposition_per_1k": round(sample_mean([r["fingerprints"]["preposition_per_1k"] for r in mrows]), 2),
                "avg_adj_per_1k": round(sample_mean([r["fingerprints"]["adj_per_1k"] for r in mrows]), 2),
                "avg_vn_ttr": round(sample_mean([r["fingerprints"]["vn_ttr_window_normalized"] for r in mrows]), 4),
                "avg_sent_len_p50": round(sample_mean([r["fingerprints"]["sent_len_p50"] for r in mrows]), 1),
                "avg_long_sentence_rate": round(sample_mean([r["fingerprints"]["long_sentence_rate_ge40"] for r in mrows]), 4),
                "avg_dialogue_ratio": round(sample_mean([r["fingerprints"]["dialogue_char_ratio"] for r in mrows]), 4),
                "avg_excl_question_per_1k": round(sample_mean([r["fingerprints"]["excl_question_per_1k"] for r in mrows]), 2),
                "avg_js_vs_reference": round(sample_mean(js_vals), 4) if js_vals else None,
                "max_memorization_overlap_zh": max(r["fingerprints"]["max_contiguous_zh_overlap"] for r in mrows),
                "s1_minus_s2_excl_q_delta": style_excl_delta,
            }
        return agg

    overall_summary = _aggregate_slice(per_sample_results)
    t2s1_rows = [r for r in per_sample_results if r["sealed_zero_shot"] or r["quadrant"] in {"T2×S1", "T2xS1"}]
    t2s1_summary = _aggregate_slice(t2s1_rows)

    quadrants = sorted({r["quadrant"] for r in per_sample_results})
    quadrant_summary = {
        q: _aggregate_slice([r for r in per_sample_results if r["quadrant"] == q]) for q in quadrants
    }

    return {
        "schema_version": "novel-lora-ablation-summary-v1",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "methods": methods,
        "total_evaluations": len(per_sample_results),
        "n_unique_cases": len({r["case_id"] for r in per_sample_results}),
        "standard_fault_probe_regression": std_probe_summary,
        "overall_by_method": overall_summary,
        "sealed_zero_shot_t2s1_by_method": t2s1_summary,
        "quadrant_by_method": quadrant_summary,
        "per_sample": per_sample_results,
    }


def render_ablation_markdown(summary: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# T15 五路消融自动指标总表（7 项指纹 + 叙事故障 + 硬事实留存）",
        "",
        f"- **参评方法**：`{', '.join(summary['methods'])}`",
        f"- **评测规模**：`{summary['n_unique_cases']}` 题 × `{len(summary['methods'])}` 路 = `{summary['total_evaluations']}` 份初稿",
    ]
    std_reg = summary.get("standard_fault_probe_regression")
    if std_reg:
        lines.append(
            f"- **标准叙事故障探针回归自检**：`{'PASS' if std_reg['all_probes_passed'] else 'FAIL'}`（{std_reg['n_cases']} 题）"
        )

    def _append_table(title: str, table_data: Dict[str, Dict[str, Any]]) -> None:
        lines.extend([
            "",
            f"## {title}",
            "",
            "| 方法 | 题数 | 均字数 | 篇幅达标 | 硬事实留存率 | 叙事故障率 | 零串词率(总串词) | AI套词均值 | 连词/千字 | 形容词/千字 | 名动TTR | 中位句长 | 长句率 | 对白比 | S1−S2叹问差 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for m in summary["methods"]:
            s = table_data.get(m)
            if not s:
                continue
            s1s2 = f"{s['s1_minus_s2_excl_q_delta']:+.2f}" if s["s1_minus_s2_excl_q_delta"] is not None else "—"
            lines.append(
                f"| **{m}** | {s['n_cases']} | {s['avg_chars']:.0f} | "
                f"{s['length_compliance_rate']*100:.1f}% | "
                f"{s['hard_fact_retention_rate']*100:.1f}% | "
                f"{s['narrative_fault_rate']*100:.1f}% ({s['narrative_fault_cases']}) | "
                f"{s['zero_leakage_rate']*100:.1f}% ({s['total_cross_leakage_hits']}) | "
                f"{s['avg_ai_cliche_total']:.2f} | "
                f"{s['avg_conjunction_per_1k']:.1f} | "
                f"{s['avg_adj_per_1k']:.1f} | "
                f"{s['avg_vn_ttr']:.3f} | "
                f"{s['avg_sent_len_p50']:.1f} | "
                f"{s['avg_long_sentence_rate']*100:.1f}% | "
                f"{s['avg_dialogue_ratio']*100:.1f}% | "
                f"{s1s2} |"
            )

    _append_table("一、全量 16 题自动指标汇总", summary["overall_by_method"])
    if summary.get("sealed_zero_shot_t2s1_by_method"):
        _append_table("二、封存未见零样本组合 `T2×S1` 专项自动指标", summary["sealed_zero_shot_t2s1_by_method"])

    # List detected narrative faults if any
    fault_rows = [r for r in summary["per_sample"] if r["narrative_fault"]["fault_detected"]]
    lines.extend(["", "## 三、叙事故障探针命中明细", ""])
    if not fault_rows:
        lines.append("- 本轮全部生成样本均未触发叙事故障探针。")
    else:
        lines.append("| 方法 | 题号 | 象限 | 触发原因 |")
        lines.append("|---|---|---|---|")
        for fr in fault_rows:
            reasons = "；".join(fr["narrative_fault"]["triggered_reasons"])
            lines.append(f"| `{fr['method']}` | `{fr['case_id']}` | `{fr['quadrant']}` | {reasons} |")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Built-in Synthetic 5-Arm Dry-Run Generator (100% Generic & Desensitized)
# ---------------------------------------------------------------------------

def _pick_anchors(case: Dict[str, Any]) -> List[str]:
    anchors: List[str] = []
    for hf in case.get("hard_facts", []):
        if isinstance(hf, dict):
            pats = hf.get("match_any", [])
            min_hits = int(hf.get("min_hits", 1))
            anchors.extend(pats[: max(min_hits, 2)])
    return anchors


def _build_dry_run_prose(case: Dict[str, Any], method: str) -> str:
    """
    构造 100% 原创脱敏、贴合各题骨架与硬事实、篇幅约 650–800 字的 5 路模拟正文，
    使 --dry-run 真正测试到：7 项真人指纹差异、跨界串词检测、叙事故障探针拦截、硬事实留存、盲评与统计检验全链路。
    """
    cid = case["case_id"]
    style = case["style_code"]
    genre = case["genre_code"]
    quadrant = case["quadrant"]
    sg = case["story_group"]
    skel = case["skeleton"]
    setting = skel["pov_and_setting"]
    rules = skel["public_rules"]
    clues = skel["visible_clues"]
    musts = skel["must_happen"]

    # Genre-pure atmosphere blocks (checked against configs/domain_lexicons.json for zero leakage)
    if genre == "T1":
        atmo_open = (
            "石街缝里的湿气顺着靴底往上渗，灰岩廊柱间的铜灯在风里晃出几道摇曳光影。"
            "木栏上留着多年往来商旅磨出的包浆，空气里混着羊皮纸、松脂和潮湿铁锈的气味。"
        )
        atmo_mid = (
            "窗外钟楼的铜齿轮隔着石墙隐约作响，廊下偶尔掠过巡街护卫的皮靴脚步。"
            "桌上的火漆印泥与几枚擦亮的银币铜币在灯光下泛着冷光。"
        )
    else:
        atmo_open = (
            "青石台阶上的晨雾尚未散尽，檐角铜铃在山风里轻轻一颤，并未发出多余声响。"
            "堂内木案透着松烟与旧竹简气味，冷光照在素白账册与粗陶茶盏上。"
        )
        atmo_mid = (
            "长街青砖外偶有坊市值守之人踏雾而过，腰间木牌轻响。"
            "案角的铜漏滴水声、灵石微光与粗瓷碗沿的白雾在寂静里格外分明。"
        )

    # Style-specific narration and dialogue templates
    if style == "S1":
        dialogue_block = (
            "“哎，先别急着装糊涂啊！”主角挑了挑眉，顺手敲了两下桌面，语气轻快得像在聊晚饭吃什么，"
            "“规矩可是白纸黑字挂在外头的，你要是真打算拖到最后一刻，那我可就只好请外头路过的人一块儿来评评理咯？”\n\n"
            "对方嘴角抽了抽，显然没想到这个看着随随便便的年轻人居然把条文背得这么溜，忍不住小声嘀咕了一句“真是多事”。"
            "主角却笑嘻嘻地摊开手，心里暗自吐槽今天这趟差事真是既费口舌又折腾人，不过好在提前留了个心眼，总算没叫人白白占去便宜！"
        )
        ending_block = (
            "眼看局面彻底稳住，主角长长舒了口气，顺手拍了拍衣袖上的灰尘，嘴里还不忘轻声嘀咕两句往后可得离这种麻烦远点。"
            "可话虽如此，等他转身迈出那道门槛、重新汇入微凉的风里时，眼底却闪过几分藏不住的轻快与清醒——这一回合，总归是自己占了上风！"
        )
    else:
        dialogue_block = (
            "“规矩在此，照章行事。”主角声音不高，指节在木面轻轻一叩，目光平直落向对面，“多拖半刻，于你无益。”\n\n"
            "对面神色沉了一瞬，指尖在器物边缘停住，终究没有再做多余辩解。"
            "空气里只剩下雨声与极轻的器皿触碰声。双方都不曾拔高嗓门，也没有多余寒暄，只在沉默的衡量里迅速切开了彼此的底线。"
        )
        ending_block = (
            "事情落定，主角收起手中凭据，动作干净利落，未曾回头多看一眼。"
            "门外风势渐紧，石阶与檐角在暗淡天色下显出几分冷意。他将一切细节压在心底，步履平稳地走入薄雾深处，只留下一段尚未揭晓的余波。"
        )

    # Weave all skeleton clues, rules, and must_happen in STRICT causal order (cause/clues BEFORE resolution)
    body_core = (
        f"{setting}。{atmo_open}\n\n"
        f"事情起于一条人所共知的定规：{rules[0]}。此外还另有细则约束：{rules[1]}。\n\n"
        f"眼下局势一目了然。{clues[0]}。更紧要的是，{clues[1]}。而就在不远处，{clues[2]}。\n\n"
        f"{atmo_mid}\n\n"
        f"{dialogue_block}\n\n"
        f"紧接着，局面按着最克制也最致命的次序推进：{musts[0]}。随后，{musts[1]}。最终，{musts[2]}。\n\n"
        f"{ending_block}"
    )

    # Method-specific controlled perturbations to test every evaluator module realistically
    if method == "F":
        # Flagship prompt baseline: strong facts, zero leakage, slight AI template cliches & formal transitions
        ai_overlay = (
            "在这一刻，空气仿佛凝固了一般。主角微微一怔，深吸了一口气，眼中闪过一丝复杂光芒。"
            "显而易见，总而言之这一回双方都在规则边缘试探出了分寸。\n\n"
        )
        return ai_overlay + body_core

    if method == "P":
        # C0 + Prompt only: decent Chinese, drops final hard-fact anchor on T2xS1, and commits 1 causal-order fault on F16_01
        if cid == "F16_01_T1S1_G1":
            # Deliberately invert order so narrative_fault_probe catches P on 1 case!
            return (
                f"{setting}。{atmo_open}\n\n"
                "掌柜也不知怎的，竟先一步把镀银竖琴从木匣里推回给学徒，口中念叨着十二枚银币倒也公道。"
                "直到正午钟声将响，学徒这才慢半拍想起当票背面条文，随口朝门外巡街书吏招了招手说要记黑账。\n\n"
                f"{atmo_mid}\n\n{dialogue_block}\n\n{ending_block}"
            )
        if quadrant == "T2×S1":
            # Drop part of musts[2] and dilute S1 tone to simulate weaker zero-shot prompt control
            short_p = (
                f"{setting}。{atmo_open}\n\n"
                f"坊间规矩虽说写着{rules[0]}，可真碰上事时往往还是各凭手段。{clues[0]}。{clues[1]}。\n\n"
                f"{atmo_mid}\n\n"
                f"双方你来我往说了几句，{musts[0]}。虽然过程平平淡淡，也没多少风趣，最后大致把眼前的麻烦应付了过去。"
                "风吹过街角，两人各自散去，算是有惊无险地结束了这一遭。"
            )
            return short_p
        return body_core

    if method == "J":
        # Joint single-adapter training: strong on seen quadrants, cross-genre leakage on unseen T2xS1!
        if quadrant == "T2×S1":
            # Inject Western Fantasy leakage ('银币', '酒馆', '魔力') to test domain_leakage + forbidden_state probe!
            leaked_tail = (
                "\n\n不过主角随口嘀咕了一句，这趟折腾下来简直比在王城酒馆里数十二枚银币还要累人，"
                "差点连半点魔力护盾都懒得撑起来了。"
            )
            return body_core + leaked_tail
        # Slightly flatter S1/S2 separation on seen quadrants
        return body_core.replace("！", "。").replace("？", "。")

    if method == "A":
        # Practice A (Internal LoRA weight merging): zero leakage, crisp S1/S2 separation, zero AI cliches
        if style == "S1":
            extra = (
                "\n\n“行吧行吧，算你反应快！”旁边传来一声带笑的轻哼，“下回再碰上这种事，可得提前备好茶水点心，免得光动嘴皮子都渴得慌！”"
            )
        else:
            extra = (
                "\n\n微风掠过檐角，未带起半点喧哗。一切尘埃落定，只余冷硬的事实留在原地。"
            )
        return body_core + extra

    if method == "B":
        # Practice B (Token-level logits fusion): sharpest genre+style alignment, zero leakage, zero cliches
        if style == "S1":
            if genre == "T2":
                extra = (
                    "\n\n“好险好险，差点连这月买灵茶的体己都要搭进去！”主角一边小声庆幸一边冲对方眨眨眼，"
                    "脚步轻快得像刚逃完早课的小道童，连带着檐下滴落的水声都显得俏皮了几分！"
                )
            else:
                extra = (
                    "\n\n“总算保住钱袋啦！”主角暗自松开攥紧的指节，顺手理了理微潮的领口，心想今日这笔糊涂账算得比账房先生还利索，"
                    "明早定要多买块热烘烘的黑麦饼犒劳自己！"
                )
        else:
            if genre == "T2":
                extra = (
                    "\n\n山岚低垂，石阶生寒。他敛袖而行，连衣袂翻动都未惊起一滴露水，心底却已将方才那一线破绽刻得清清楚楚。"
                )
            else:
                extra = (
                    "\n\n雨丝打在灰石墙面上，顺着砖缝渗成深色细线。他扣紧斗篷铜扣，没有多留半步，只把尚未道破的疑点一并带入了夜色。"
                )
        return body_core + extra

    return body_core


def generate_dry_run_records(benchmark_cases: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for case_id in sorted(benchmark_cases.keys()):
        case = benchmark_cases[case_id]
        for method in DEFAULT_METHOD_ORDER:
            text = _build_dry_run_prose(case, method)
            records.append(
                {
                    "case_id": case_id,
                    "method": method,
                    "text": text,
                    # Deliberately attach realistic method/model metadata so pack() proves it strips them completely
                    "model_name": f"SimulatedModel_{method}",
                    "adapter_tag": f"adapter_{method}_{case['quadrant_code']}",
                    "quadrant": case["quadrant"],
                    "sealed_zero_shot": case["sealed_zero_shot"],
                }
            )
    return records


def simulate_blind_ratings(
    blind_pack: Dict[str, Any],
    unblind_key: Dict[str, Any],
    ablation_summary: Dict[str, Any],
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    仅为 `--dry-run` 生成模拟双盲评分（2 位独立模拟评分员），用于完整验证 `blind_eval_pipeline.py score`
    的解盲、Bootstrap 95% CI、Wilcoxon、Cliff's delta 与 T2×S1 专项报表管线。
    """
    rng = random.Random(seed)
    sample_index = {(r["case_id"], r["method"]): r for r in ablation_summary["per_sample"]}

    # Base realistic quality profiles on [1, 5] scale for dry-run demonstration
    base_profile: Dict[str, Dict[str, float]] = {
        "F": {"naturalness": 3.55, "genre_fit": 4.25, "style_distinctiveness": 3.70, "fact_preservation": 4.65},
        "P": {"naturalness": 3.80, "genre_fit": 3.60, "style_distinctiveness": 3.15, "fact_preservation": 3.90},
        "J": {"naturalness": 3.95, "genre_fit": 3.75, "style_distinctiveness": 3.45, "fact_preservation": 4.15},
        "A": {"naturalness": 4.35, "genre_fit": 4.50, "style_distinctiveness": 4.35, "fact_preservation": 4.55},
        "B": {"naturalness": 4.55, "genre_fit": 4.68, "style_distinctiveness": 4.65, "fact_preservation": 4.70},
    }

    ratings: List[Dict[str, Any]] = []
    for rater_id in ("sim_rater_1", "sim_rater_2"):
        for item in blind_pack["items"]:
            bid = item["blind_item_id"]
            item_key = unblind_key["items"][bid]
            case_id = item_key["case_id"]
            is_t2s1 = bool(item_key["sealed_zero_shot"])

            for cand in item["candidates"]:
                cid_opt = cand["candidate_id"]
                method = item_key["candidate_map"][cid_opt]["method"]
                obj = sample_index.get((case_id, method))
                prof = dict(base_profile[method])

                # Penalize real detected objective issues in the simulation so objective & subjective align
                if obj:
                    if obj["fingerprints"]["cross_leakage_count"] > 0:
                        prof["genre_fit"] -= 1.15
                    if obj["narrative_fault"]["fault_detected"]:
                        prof["fact_preservation"] -= 1.30
                    if obj["fingerprints"]["ai_cliche_total"] > 0:
                        prof["naturalness"] -= 0.40
                    if obj["hard_facts"]["retention_rate"] < 0.9:
                        prof["fact_preservation"] -= 0.65
                if is_t2s1 and method in {"P", "J"}:
                    prof["style_distinctiveness"] -= 0.55

                scores = {}
                for dim in DIMENSION_KEYS:
                    noisy = prof[dim] + rng.uniform(-0.22, 0.22)
                    scores[dim] = round(max(1.0, min(5.0, noisy)), 2)

                major_err = bool(obj and obj["narrative_fault"]["fault_detected"])
                continue_read = (sample_mean(list(scores.values())) >= 3.85) and (not major_err)

                ratings.append(
                    {
                        "rater_id": rater_id,
                        "blind_item_id": bid,
                        "candidate_id": cid_opt,
                        "scores": scores,
                        "continue_reading": continue_read,
                        "major_error": major_err,
                        "notes": "dry-run simulated blind score",
                    }
                )

    return {
        "pack_id": blind_pack["pack_id"],
        "mode": "dry_run_simulated_blind_scores",
        "ratings": ratings,
    }


def run_dry_run_pipeline(
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    out_dir: Optional[Path] = None,
    seed: int = 20261229,
    bootstrap_iters: int = 2000,
) -> Dict[str, Any]:
    """
    执行完整 `--dry-run` 端到端闭环：
    模拟 5 路 × 16 题输出 → 7 项体检 + 叙事故障 + 硬事实留存 → 5 路总表 → 盲评乱序打包 → 模拟打分 → 解盲统计报告。
    若未指定 `out_dir`，自动在系统临时目录中运行并清理，绝不污染项目仓库。
    """
    benchmark_cases = load_benchmark_map(benchmark_path)
    records = generate_dry_run_records(benchmark_cases)

    def _execute_in_dir(target_dir: Path) -> Dict[str, Any]:
        target_dir.mkdir(parents=True, exist_ok=True)
        # Save simulated JSONL
        sim_jsonl = target_dir / "simulated_generations.jsonl"
        sim_jsonl.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )

        # 1) Batch ablation metrics (7 fingerprints + narrative faults + hard facts)
        # Use method A on case 1 as neutral reference sample to also exercise JS divergence calculation
        ref_text = next(r["text"] for r in records if r["method"] == "A")
        ablation_summary = run_ablation_evaluation(
            records=records,
            benchmark_cases=benchmark_cases,
            reference_text=ref_text,
        )
        ablation_md = render_ablation_markdown(ablation_summary)
        (target_dir / "ablation_summary.json").write_text(
            json.dumps(ablation_summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (target_dir / "ablation_summary.md").write_text(ablation_md, encoding="utf-8")

        # 2) Pack blind eval bundle
        blind_pack, unblind_key = pack_blind_eval(
            records=records,
            benchmark_cases=benchmark_cases,
            seed=seed,
            shuffle_items=True,
        )
        (target_dir / "blind_eval_pack.json").write_text(
            json.dumps(blind_pack, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (target_dir / "unblind_key.json").write_text(
            json.dumps(unblind_key, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # 3) Simulate blind scoring -> unblind & run non-parametric statistics
        sim_scores = simulate_blind_ratings(blind_pack, unblind_key, ablation_summary, seed=seed + 7)
        (target_dir / "simulated_blind_scores.json").write_text(
            json.dumps(sim_scores, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        score_report = score_blind_eval(
            ratings_payload=sim_scores,
            unblind_key=unblind_key,
            bootstrap_iters=bootstrap_iters,
            seed=42,
        )
        score_md = render_score_report_markdown(score_report)
        (target_dir / "blind_score_report.json").write_text(
            json.dumps(score_report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (target_dir / "blind_score_report.md").write_text(score_md, encoding="utf-8")

        return {
            "out_dir": str(target_dir),
            "ablation_summary": ablation_summary,
            "blind_pack": blind_pack,
            "unblind_key": unblind_key,
            "score_report": score_report,
        }

    if out_dir is not None:
        return _execute_in_dir(out_dir)

    with tempfile.TemporaryDirectory(prefix="novel_lora_ablation_dryrun_") as tmpdir:
        res = _execute_in_dir(Path(tmpdir))
        res["out_dir"] = "<ephemeral_temp_dir_cleaned>"
        return res


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Novel-LoRA 5 路消融统一批跑评测管线 (T15: 7项指纹 + 叙事故障 + 硬事实留存 + 盲评联动)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="使用内置 5 路 × 16 题模拟输出完整跑通：指标计算 → 生成盲评包 → 模拟评分 → 解盲出统计报告",
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=None,
        help="真实 5 路候选输出 JSONL/JSON 或目录（支持 `METHOD=path.jsonl`）",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_BENCHMARK_PATH,
        help="16 题终测卷模板路径",
    )
    parser.add_argument("--reference-text", type=Path, default=None, help="可选真人基准参考文本路径（计算虚词 JS 散度）")
    parser.add_argument("--out-dir", type=Path, default=None, help="评测结果与盲评包输出目录")
    parser.add_argument("--pack-blind", action="store_true", help="评测后同时打包生成 blind_eval_pack.json 与 unblind_key.json")
    parser.add_argument("--seed", type=int, default=20261229, help="盲评乱序随机种子")
    parser.add_argument("--bootstrap-iters", type=int, default=2000, help="dry-run 统计检验 Bootstrap 次数")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.dry_run:
        res = run_dry_run_pipeline(
            benchmark_path=args.benchmark,
            out_dir=args.out_dir,
            seed=args.seed,
            bootstrap_iters=args.bootstrap_iters,
        )
        ab = res["ablation_summary"]
        sr = res["score_report"]
        print("DRY_RUN_PIPELINE_OK")
        print(f"out_dir: {res['out_dir']}")
        print(f"evaluations: {ab['total_evaluations']} ({ab['n_unique_cases']} cases x {len(ab['methods'])} methods)")
        print(
            f"std_fault_probe_regression: {ab['standard_fault_probe_regression']['all_probes_passed']} "
            f"({ab['standard_fault_probe_regression']['n_cases']} cases)"
        )
        print("ablation_metrics_by_method:")
        for m in ab["methods"]:
            s = ab["overall_by_method"][m]
            comp = sr["overall_methods"][m]["dimensions"]["composite"]
            t2s1_comp = sr["sealed_zero_shot_t2s1"]["methods"][m]["dimensions"]["composite"]
            print(
                f"  {m}: chars={s['avg_chars']:.0f} facts={s['hard_fact_retention_rate']*100:.1f}% "
                f"faults={s['narrative_fault_rate']*100:.1f}% leak={s['total_cross_leakage_hits']} "
                f"ai_cliche={s['avg_ai_cliche_total']:.2f} | "
                f"blind_comp={comp['mean']:.2f} [{comp['ci95_low']:.2f},{comp['ci95_high']:.2f}] | "
                f"T2xS1={t2s1_comp['mean']:.2f}"
            )
        print("key_pairwise_tests (composite):")
        for pc in sr["pairwise_comparisons"][:4]:
            cm = pc["metrics"]["composite"]
            w = cm["wilcoxon"]
            wtl = cm["win_tie_loss"]
            cd = cm["cliffs_delta"]
            print(
                f"  {pc['pair']}: diff={w['mean_diff']:+.3f} p={w['p_value']:.6f} ({w['p_value_method']}) "
                f"delta={cd['delta']:+.3f} ({cd['magnitude']}) W/T/L={wtl['wins']}/{wtl['ties']}/{wtl['losses']}"
            )
        return 0

    if not args.inputs:
        parser.error("Must specify either --dry-run or --inputs <jsonl/json paths>.")
    if not args.out_dir:
        parser.error("Must specify --out-dir when running on real --inputs.")

    benchmark_cases = load_benchmark_map(args.benchmark)
    records = load_generation_records(args.inputs)
    ref_text = args.reference_text.read_text(encoding="utf-8") if args.reference_text else None

    summary = run_ablation_evaluation(
        records=records,
        benchmark_cases=benchmark_cases,
        reference_text=ref_text,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "ablation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "ablation_summary.md").write_text(render_ablation_markdown(summary), encoding="utf-8")

    if args.pack_blind:
        blind_pack, unblind_key = pack_blind_eval(
            records=records,
            benchmark_cases=benchmark_cases,
            seed=args.seed,
            shuffle_items=True,
        )
        (args.out_dir / "blind_eval_pack.json").write_text(
            json.dumps(blind_pack, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (args.out_dir / "unblind_key.json").write_text(
            json.dumps(unblind_key, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(
        f"[ABLATION_OK] evaluations={summary['total_evaluations']} methods={summary['methods']} "
        f"pack_blind={args.pack_blind} -> {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
