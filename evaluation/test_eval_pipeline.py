#!/usr/bin/env python3
"""
T15/T16/T17 评测与统计管线全链路自动化验证套件 (test_eval_pipeline.py)

验证项：
1. 16 题终测卷模板结构完整性（4×4 象限与场景均衡、4 题 T2×S1 封存零样本标记、零重复 ID、骨架渲染兼容、零撞车 dev_prompts_5、零跨界污染）；
2. 真盲评乱序打包不可泄露任何方法名/模型名/适配器名/封存标记，且每题独立打乱；
3. 解盲 100% 精确还原（含多评分员均值聚合防伪重复、中文维度别名兼容、pack_id 防误解盲校验）；
4. 纯标准库非参数统计检验数值正确性（精确 Wilcoxon DP、大样本正态近似、Bootstrap 95% CI、Cliff's delta、Win/Tie/Loss：显著差异 p < 0.05，同分布样本 p > 0.3）；
5. `blind_eval_pipeline.py`（pack/score）与 `ablation_runner.py --dry-run` 端到端 CLI 全链路通过。
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.prompt_template import render_writer_prompt  # noqa: E402
from evaluation.ablation_runner import (  # noqa: E402
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_LEXICONS_PATH,
    evaluate_hard_facts,
    generate_dry_run_records,
    run_ablation_evaluation,
)
from evaluation.blind_eval_pipeline import (  # noqa: E402
    DEFAULT_METHOD_ORDER,
    DIMENSION_KEYS,
    bootstrap_ci,
    cliffs_delta,
    load_benchmark_map,
    pack_blind_eval,
    paired_win_tie_loss,
    score_blind_eval,
    wilcoxon_signed_rank_test,
)
from metrics_dashboard.analyzer import compute_domain_leakage, load_json  # noqa: E402


class TestFinal16BenchmarkTemplate(unittest.TestCase):
    def setUp(self) -> None:
        self.data = json.loads(DEFAULT_BENCHMARK_PATH.read_text(encoding="utf-8"))
        self.cases = self.data["cases"]
        self.dev_data = json.loads((ROOT / "evaluation" / "dev_prompts_5.json").read_text(encoding="utf-8"))
        self.lexicons = load_json(DEFAULT_LEXICONS_PATH)

    def test_16_cases_balanced_4x4_and_unique_ids(self) -> None:
        self.assertEqual(len(self.cases), 16)
        case_ids = [c["case_id"] for c in self.cases]
        self.assertEqual(len(set(case_ids)), 16, "case_id 存在重复")

        quad_counts = Counter(c["quadrant"] for c in self.cases)
        self.assertEqual(
            dict(quad_counts),
            {"T1×S1": 4, "T1×S2": 4, "T2×S2": 4, "T2×S1": 4},
        )

        scene_counts = Counter(c["scene_type"] for c in self.cases)
        self.assertEqual(
            dict(scene_counts),
            {"对话交锋": 4, "动作危机": 4, "日常吐槽": 4, "悬疑铺垫": 4},
        )

        # Every quadrant must cover all 4 scene types once
        for quad in ("T1×S1", "T1×S2", "T2×S2", "T2×S1"):
            quad_scenes = Counter(c["scene_type"] for c in self.cases if c["quadrant"] == quad)
            self.assertEqual(
                dict(quad_scenes),
                {"对话交锋": 1, "动作危机": 1, "日常吐槽": 1, "悬疑铺垫": 1},
                f"象限 {quad} 的场景类型分布不均衡",
            )

        # 4 independent story groups x 4 quadrants
        group_counts = Counter(c["story_group"] for c in self.cases)
        self.assertEqual(len(group_counts), 4)
        self.assertTrue(all(v == 4 for v in group_counts.values()))

    def test_t2s1_sealed_zero_shot_strictly_4_cases(self) -> None:
        sealed_cases = [c for c in self.cases if c["sealed_zero_shot"] is True]
        unsealed_cases = [c for c in self.cases if c["sealed_zero_shot"] is False]
        self.assertEqual(len(sealed_cases), 4)
        self.assertEqual(len(unsealed_cases), 12)
        for c in sealed_cases:
            self.assertEqual(c["quadrant"], "T2×S1")
            self.assertEqual(c["genre_code"], "T2")
            self.assertEqual(c["style_code"], "S1")
        for c in unsealed_cases:
            self.assertNotEqual(c["quadrant"], "T2×S1")

    def test_required_fields_and_prompt_template_compatibility(self) -> None:
        required_top = {
            "case_id",
            "quadrant",
            "genre_tag",
            "style_tag",
            "scene_type",
            "sealed_zero_shot",
            "skeleton",
            "hard_facts",
            "target_chars",
            "eval_rubric_focus",
        }
        required_skel = {
            "pov_and_setting",
            "public_rules",
            "visible_clues",
            "must_happen",
            "forbidden_additions",
            "narrative_freedom",
        }
        for c in self.cases:
            self.assertTrue(required_top.issubset(c.keys()), f"{c['case_id']} 缺少字段")
            self.assertEqual(c["target_chars"], "600-900")
            self.assertGreaterEqual(len(c["hard_facts"]), 4)
            self.assertTrue(str(c["eval_rubric_focus"]).strip())
            self.assertTrue(required_skel.issubset(c["skeleton"].keys()))

            rendered = render_writer_prompt(
                skeleton=c["skeleton"],
                genre_label=c["genre_tag"],
                style_label=c["style_tag"],
                target_chars=c["target_chars"],
            )
            self.assertIn("【视角与场景】", rendered)
            self.assertIn("【必须兑现的事件变化】", rendered)
            self.assertIn("600-900", rendered)

            # Check positive skeleton sections have zero accidental cross-genre leakage
            positive_skel_text = "\n".join(
                [c["skeleton"]["pov_and_setting"]]
                + list(c["skeleton"]["public_rules"])
                + list(c["skeleton"]["visible_clues"])
                + list(c["skeleton"]["must_happen"])
            )
            leak = compute_domain_leakage(positive_skel_text, c["target_genre"], self.lexicons)
            self.assertEqual(
                leak["cross_leakage_count"],
                0,
                f"{c['case_id']} 骨架自身存在跨题材词污染: {leak['leakage_examples']}",
            )

    def test_no_collision_with_dev_prompts_or_private_content(self) -> None:
        dev_ids = {p["prompt_id"] for p in self.dev_data["prompts"]}
        final_ids = {c["case_id"] for c in self.cases}
        self.assertTrue(dev_ids.isdisjoint(final_ids))

        raw_text = DEFAULT_BENCHMARK_PATH.read_text(encoding="utf-8")
        # Distinctive dev_prompts_5 plot anchors & private workspace strings must never appear
        for forbidden in ("运尸车", "薄荷糖浆", "青松柴", "金锚商行", "海锚火漆", "private_workspace", "raw_books"):
            self.assertNotIn(forbidden, raw_text, f"终测卷不应包含撞车或私有词: {forbidden}")


class TestBlindEvalPackingAndUnblinding(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = load_benchmark_map(DEFAULT_BENCHMARK_PATH)
        self.records = generate_dry_run_records(self.bench)
        # Inject explicit secret sentinels into source records to prove pack() strips them 100%
        for rec in self.records:
            rec["secret_model_name"] = f"SECRET_MODEL_NAME_{rec['method']}_QWEN8B"
            rec["secret_adapter_path"] = f"/private/adapters/LORA_{rec['method']}_v99"
            rec["latency_ms"] = 1234.5

    def test_pack_strips_all_method_and_model_metadata(self) -> None:
        pack, key = pack_blind_eval(self.records, self.bench, seed=20261229, shuffle_items=True)
        pack_str = json.dumps(pack, ensure_ascii=False)

        self.assertEqual(pack["num_items"], 16)
        self.assertEqual(len(pack["items"]), 16)
        self.assertEqual(len(pack["dimensions"]), 4)
        self.assertEqual(pack["pack_id"], key["pack_id"])

        # Sentinel metadata must NOT appear anywhere in blind_eval_pack.json
        for sentinel in (
            "SECRET_MODEL_NAME",
            "secret_adapter_path",
            "SimulatedModel_",
            "adapter_tag",
            "F16_01_T1S1_G1",
            "F16_04_T2S1_G1",
            "sealed_zero_shot",
            "封存零样本组合",
            "latency_ms",
        ):
            self.assertNotIn(sentinel, pack_str, f"盲评包泄露敏感元数据: {sentinel}")

        # Candidate objects must strictly expose ONLY opaque fields, never method IDs F/P/J/A/B
        allowed_cand_keys = {"candidate_id", "display_label", "text", "char_count"}
        for item in pack["items"]:
            self.assertEqual(len(item["candidates"]), 5)
            for idx, cand in enumerate(item["candidates"], start=1):
                self.assertEqual(set(cand.keys()), allowed_cand_keys)
                self.assertEqual(cand["display_label"], f"候选 {idx}")
                self.assertNotIn(cand["display_label"], DEFAULT_METHOD_ORDER)

    def test_independent_per_case_shuffling_and_seed_determinism(self) -> None:
        pack1, key1 = pack_blind_eval(self.records, self.bench, seed=777, shuffle_items=True)
        pack2, key2 = pack_blind_eval(self.records, self.bench, seed=777, shuffle_items=True)
        _, key3 = pack_blind_eval(self.records, self.bench, seed=888, shuffle_items=True)

        # Same seed -> identical pack_id and identical candidate mapping
        self.assertEqual(pack1["pack_id"], pack2["pack_id"])
        self.assertEqual(key1["items"], key2["items"])

        # Different seed -> different orderings
        orders_1 = [
            tuple(v["method"] for v in item["candidate_map"].values())
            for item in key1["items"].values()
        ]
        orders_3 = [
            tuple(v["method"] for v in item["candidate_map"].values())
            for item in key3["items"].values()
        ]
        self.assertNotEqual(orders_1, orders_3)
        # Across 16 items, per-item independent shuffling must produce multiple distinct permutations
        self.assertGreater(len(set(orders_1)), 5)

    def test_exact_100pct_unblinding_and_multi_rater_averaging(self) -> None:
        pack, key = pack_blind_eval(self.records, self.bench, seed=12345, shuffle_items=True)

        # Assign unique deterministic ground-truth score for every (case_id, method, dim)
        method_base = {"F": 1.2, "P": 2.1, "J": 3.0, "A": 3.9, "B": 4.7}
        case_offset = {cid: idx * 0.01 for idx, cid in enumerate(sorted(self.bench.keys()), start=1)}
        dim_offset = {
            "naturalness": 0.001,
            "genre_fit": 0.002,
            "style_distinctiveness": 0.003,
            "fact_preservation": 0.004,
        }

        ground_truth = {}
        ratings_list = []
        for item in pack["items"]:
            bid = item["blind_item_id"]
            ik = key["items"][bid]
            cid = ik["case_id"]
            for cand in item["candidates"]:
                opt_id = cand["candidate_id"]
                method = ik["candidate_map"][opt_id]["method"]
                true_scores = {
                    dim: round(method_base[method] + case_offset[cid] + dim_offset[dim], 6)
                    for dim in DIMENSION_KEYS
                }
                ground_truth[(cid, method)] = true_scores

                # Two raters with +0.2 / -0.2 symmetric offsets -> exact average equals true_scores!
                ratings_list.append(
                    {
                        "rater_id": "rater_alpha",
                        "blind_item_id": bid,
                        "candidate_id": opt_id,
                        "scores": {dim: round(val + 0.2, 6) for dim, val in true_scores.items()},
                    }
                )
                # Second rater uses Chinese dimension aliases to verify alias support too!
                ratings_list.append(
                    {
                        "rater_id": "rater_beta",
                        "blind_item_id": bid,
                        "candidate_id": opt_id,
                        "scores": {
                            "自然度": round(true_scores["naturalness"] - 0.2, 6),
                            "题材贴合度": round(true_scores["genre_fit"] - 0.2, 6),
                            "风格辨识度": round(true_scores["style_distinctiveness"] - 0.2, 6),
                            "事实守恒": round(true_scores["fact_preservation"] - 0.2, 6),
                        },
                    }
                )

        report = score_blind_eval(
            ratings_payload={"pack_id": pack["pack_id"], "ratings": ratings_list},
            unblind_key=key,
            bootstrap_iters=500,
            seed=42,
        )

        # Must NOT inflate sample size to 32 from 2 raters
        self.assertEqual(report["n_cases_scored"], 16)
        self.assertEqual(report["n_raters"], 2)
        self.assertEqual(report["sealed_zero_shot_t2s1"]["n_cases"], 4)

        # Verify 100% exact restoration on all 80 (case_id, method) records
        self.assertEqual(len(report["unblinded_case_records"]), 80)
        for rec in report["unblinded_case_records"]:
            gt = ground_truth[(rec["case_id"], rec["method"])]
            for dim in DIMENSION_KEYS:
                self.assertAlmostEqual(rec["scores"][dim], gt[dim], places=5)

        # Verify mismatched pack_id raises ValueError
        with self.assertRaises(ValueError):
            score_blind_eval(
                ratings_payload={"pack_id": "WRONG_PACK_ID", "ratings": ratings_list},
                unblind_key=key,
            )


class TestNonParametricStatistics(unittest.TestCase):
    def test_wilcoxon_exact_textbook_values(self) -> None:
        # n=6, all positive diffs -> W-=0, exact two-sided p = 2 / 2^6 = 0.03125
        res6 = wilcoxon_signed_rank_test([2, 4, 6, 8, 10, 12], [1, 2, 3, 4, 5, 6])
        self.assertEqual(res6["p_value_method"], "exact_dp")
        self.assertEqual(res6["statistic"], 0.0)
        self.assertAlmostEqual(res6["p_value"], 2.0 / 64.0, places=6)
        self.assertTrue(res6["significant_005"])

        # n=5, all positive diffs -> exact two-sided p = 2 / 2^5 = 0.0625
        res5 = wilcoxon_signed_rank_test([2, 3, 4, 5, 6], [1, 1, 1, 1, 1])
        self.assertAlmostEqual(res5["p_value"], 2.0 / 32.0, places=6)
        self.assertFalse(res5["significant_005"])

        # Ties handling: n=8, all diffs equal to +1 -> exact p = 2 / 256 = 0.0078125
        res_ties = wilcoxon_signed_rank_test([2.0] * 8, [1.0] * 8)
        self.assertAlmostEqual(res_ties["p_value"], 2.0 / 256.0, places=6)
        self.assertEqual(res_ties["rank_biserial_r"], 1.0)

        # All-zero differences -> p = 1.0
        res_zero = wilcoxon_signed_rank_test([3.0] * 10, [3.0] * 10)
        self.assertEqual(res_zero["p_value"], 1.0)
        self.assertEqual(res_zero["n_nonzero"], 0)

    def test_wilcoxon_significant_vs_same_distribution(self) -> None:
        # 16 paired items with clear positive shift -> p < 0.05
        x_high = [4.5, 4.7, 4.4, 4.6, 4.8, 4.5, 4.6, 4.7, 4.4, 4.6, 4.8, 4.5, 4.7, 4.6, 4.5, 4.8]
        y_low = [3.2, 3.4, 3.3, 3.5, 3.1, 3.4, 3.2, 3.5, 3.3, 3.1, 3.6, 3.4, 3.3, 3.2, 3.5, 3.4]
        sig = wilcoxon_signed_rank_test(x_high, y_low)
        self.assertLess(sig["p_value"], 0.05)
        self.assertLess(sig["p_value"], 0.001)

        cd_sig = cliffs_delta(x_high, y_low)
        self.assertEqual(cd_sig["delta"], 1.0)
        self.assertEqual(cd_sig["magnitude"], "large")

        wtl_sig = paired_win_tie_loss(x_high, y_low)
        self.assertEqual(wtl_sig["wins"], 16)
        self.assertEqual(wtl_sig["win_rate"], 1.0)

        # Same-distribution / balanced noisy pairs -> p > 0.3
        x_same = [4.1, 3.8, 4.2, 3.9, 4.0, 3.7, 4.3, 3.8, 4.1, 3.9, 4.0, 4.2, 3.8, 4.1, 3.9, 4.0]
        y_same = [3.9, 4.0, 4.1, 4.1, 4.0, 3.9, 4.1, 4.0, 4.2, 3.8, 4.1, 4.0, 3.9, 4.2, 3.8, 4.0]
        ns = wilcoxon_signed_rank_test(x_same, y_same)
        self.assertGreater(ns["p_value"], 0.3)
        self.assertFalse(ns["significant_005"])

        cd_same = cliffs_delta(x_same, y_same)
        self.assertLess(abs(cd_same["delta"]), 0.25)

    def test_wilcoxon_large_sample_normal_approx(self) -> None:
        # n=30 > 25 triggers normal_approx branch
        x_big = [4.2 + (i % 5) * 0.1 for i in range(30)]
        y_big = [3.4 + (i % 5) * 0.1 for i in range(30)]
        res = wilcoxon_signed_rank_test(x_big, y_big)
        self.assertEqual(res["p_value_method"], "normal_approx")
        self.assertLess(res["p_value"], 0.001)

        # Balanced n=30 -> p > 0.5
        y_bal = [x + (0.2 if i % 2 == 0 else -0.2) for i, x in enumerate(x_big)]
        res_bal = wilcoxon_signed_rank_test(x_big, y_bal)
        self.assertEqual(res_bal["p_value_method"], "normal_approx")
        self.assertGreater(res_bal["p_value"], 0.5)

    def test_bootstrap_ci_properties(self) -> None:
        vals_narrow = [4.0, 4.1, 3.9, 4.0, 4.1, 4.0, 3.9, 4.0]
        vals_wide = [2.0, 5.0, 3.0, 5.0, 2.5, 4.5, 3.0, 5.0]
        ci1 = bootstrap_ci(vals_narrow, n_resamples=2000, seed=42)
        ci1_repeat = bootstrap_ci(vals_narrow, n_resamples=2000, seed=42)
        ci2 = bootstrap_ci(vals_wide, n_resamples=2000, seed=42)

        self.assertEqual(ci1, ci1_repeat)
        self.assertLessEqual(ci1["ci95_low"], ci1["mean"])
        self.assertLessEqual(ci1["mean"], ci1["ci95_high"])
        self.assertGreater(ci2["ci95_high"] - ci2["ci95_low"], ci1["ci95_high"] - ci1["ci95_low"])

        ci_const = bootstrap_ci([3.5] * 6, n_resamples=500, seed=42)
        self.assertEqual(ci_const["ci95_low"], 3.5)
        self.assertEqual(ci_const["ci95_high"], 3.5)


class TestHardFactsAndEndToEndPipeline(unittest.TestCase):
    def test_hard_facts_evaluator_dict_and_str(self) -> None:
        facts = [
            {"fact_id": "HF1", "statement": "镀银竖琴", "match_any": ["镀银竖琴", "竖琴"], "min_hits": 1},
            {"fact_id": "HF2", "statement": "十二枚银币", "match_any": ["十二枚银币", "12枚银币"], "min_hits": 1},
            "巡街书吏见证",
        ]
        res_full = evaluate_hard_facts("学徒掏出十二枚银币，请巡街书吏见证，赎回镀银竖琴。", facts)
        self.assertEqual(res_full["retention_rate"], 1.0)
        res_partial = evaluate_hard_facts("学徒赎回镀银竖琴。", facts)
        self.assertAlmostEqual(res_partial["retention_rate"], 1.0 / 3.0, places=4)

    def test_ablation_runner_dry_run_and_blind_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory(prefix="novel_lora_eval_test_") as tmpdir:
            out_dir = Path(tmpdir) / "dryrun_out"
            cmd = [
                sys.executable,
                str(ROOT / "evaluation" / "ablation_runner.py"),
                "--dry-run",
                "--out-dir",
                str(out_dir),
                "--bootstrap-iters",
                "1000",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
            self.assertEqual(proc.returncode, 0, f"dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn("DRY_RUN_PIPELINE_OK", proc.stdout)

            expected_files = [
                "simulated_generations.jsonl",
                "ablation_summary.json",
                "ablation_summary.md",
                "blind_eval_pack.json",
                "unblind_key.json",
                "simulated_blind_scores.json",
                "blind_score_report.json",
                "blind_score_report.md",
            ]
            for fname in expected_files:
                self.assertTrue((out_dir / fname).exists(), f"缺少产出文件: {fname}")

            ab = json.loads((out_dir / "ablation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(ab["methods"], ["F", "P", "J", "A", "B"])
            self.assertEqual(ab["total_evaluations"], 80)
            self.assertTrue(ab["standard_fault_probe_regression"]["all_probes_passed"])
            # P & J have controlled dry-run defects caught by narrative_fault_probe & domain_leakage; A & B are clean
            self.assertGreater(ab["overall_by_method"]["P"]["narrative_fault_cases"], 0)
            self.assertGreater(ab["overall_by_method"]["J"]["total_cross_leakage_hits"], 0)
            self.assertEqual(ab["overall_by_method"]["A"]["narrative_fault_cases"], 0)
            self.assertEqual(ab["overall_by_method"]["A"]["total_cross_leakage_hits"], 0)
            self.assertEqual(ab["overall_by_method"]["B"]["narrative_fault_cases"], 0)
            self.assertEqual(ab["overall_by_method"]["B"]["total_cross_leakage_hits"], 0)

            sr = json.loads((out_dir / "blind_score_report.json").read_text(encoding="utf-8"))
            self.assertEqual(sr["n_cases_scored"], 16)
            self.assertEqual(sr["sealed_zero_shot_t2s1"]["n_cases"], 4)
            self.assertEqual(sr["story_group_summary"]["n_independent_story_groups"], 4)
            pair_names = [p["pair"] for p in sr["pairwise_comparisons"]]
            for required_pair in ("A vs J", "B vs A", "A vs P", "B vs F"):
                self.assertIn(required_pair, pair_names)

            # Also test blind_eval_pipeline.py pack + score CLI subcommands directly
            cli_dir = Path(tmpdir) / "cli_check"
            pack_cmd = [
                sys.executable,
                str(ROOT / "evaluation" / "blind_eval_pipeline.py"),
                "pack",
                "--inputs",
                str(out_dir / "simulated_generations.jsonl"),
                "--seed",
                "20261229",
                "--out-pack",
                str(cli_dir / "pack.json"),
                "--out-key",
                str(cli_dir / "key.json"),
            ]
            p_pack = subprocess.run(pack_cmd, capture_output=True, text=True, encoding="utf-8", check=False)
            self.assertEqual(p_pack.returncode, 0, f"CLI pack failed:\n{p_pack.stderr}")
            self.assertIn("[PACK_OK]", p_pack.stdout)

            score_cmd = [
                sys.executable,
                str(ROOT / "evaluation" / "blind_eval_pipeline.py"),
                "score",
                "--scores",
                str(out_dir / "simulated_blind_scores.json"),
                "--key",
                str(cli_dir / "key.json"),
                "--bootstrap-iters",
                "1000",
                "--out-json",
                str(cli_dir / "report.json"),
                "--out-md",
                str(cli_dir / "report.md"),
            ]
            p_score = subprocess.run(score_cmd, capture_output=True, text=True, encoding="utf-8", check=False)
            self.assertEqual(p_score.returncode, 0, f"CLI score failed:\n{p_score.stderr}")
            self.assertIn("[SCORE_OK]", p_score.stdout)
            md_content = (cli_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("T2×S1", md_content)
            self.assertIn("Bootstrap 95% CI", md_content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
