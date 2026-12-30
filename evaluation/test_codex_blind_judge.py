#!/usr/bin/env python3
"""
T17 Codex CLI 严格盲评裁判管线最小单元测试 (evaluation/test_codex_blind_judge.py)

纯 CPU 离线验证（零外部网络调用、绝不触碰 unblind_key.json）：
1. 盲评提示词零泄密校验（剥离内部模板题号引用、阻断任何方法/模型/LoRA/T2×S1 字样）；
2. OpenAI Strict JSON Schema 合规性（所有 object 均设 additionalProperties=False 且 required 完备）；
3. 评分强校验（四维 1..5 整数、bool 类型、候选 ID 完备且无重复）；
4. 逐题断点续跑、Schema 降级重试与最终锁分 JSON（含 SHA-256 与 blind_eval_pipeline.py score 兼容性）。
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.blind_eval_pipeline import score_blind_eval  # noqa: E402
from evaluation.run_codex_blind_judge import (  # noqa: E402
    BlindJudgeError,
    DIMENSION_KEYS,
    assert_prompt_zero_leakage,
    build_blind_judge_prompt,
    build_item_output_schema,
    run_blind_judge_pipeline,
    validate_item_judge_output,
)


def _make_sample_blind_pack() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    items = []
    key_items = {}
    methods = ["F", "P", "J", "A", "B"]
    for idx in (1, 2):
        bid = f"BLIND_{idx:02d}"
        cands = []
        cmap = {}
        for opt in range(1, 6):
            cid = f"{bid}_OPT_{opt}"
            cands.append(
                {
                    "candidate_id": cid,
                    "display_label": f"候选 {opt}",
                    "text": f"青石街雨雾渐浓，主角按住木匣与管事交锋第 {idx}-{opt} 段示例正文。",
                    "char_count": 32,
                }
            )
            cmap[cid] = {"method": methods[opt - 1], "display_label": f"候选 {opt}", "position_index": opt}
        items.append(
            {
                "blind_item_id": bid,
                "display_title": f"盲评题 #{idx:02d}",
                "scene_type": "对话交锋",
                "target_chars": "600-900",
                "prompt_context": {
                    "scene_type": "对话交锋",
                    "target_chars": "600-900",
                    "expected_genre": "西方奇幻",
                    "expected_style": "冷峻克制",
                    "skeleton": {
                        "pov_and_setting": "边陲典契石台前",
                        "public_rules": ["逾午钟未赎自动充公"],
                        "visible_clues": ["十二枚银币按在铜秤盘上"],
                        "must_happen": ["凭契末铅印条款在午钟前赎回短剑"],
                        "forbidden_additions": ["不得拔剑威胁"],
                        "narrative_freedom": "压低修饰词与感叹号密度",
                    },
                    "hard_facts": ["抵押物为精钢短剑", "赎金为十二枚银币"],
                    "eval_rubric_focus": "重点考察：(1)与 F16_01 的风格正交对照；(2)事实守恒。",
                },
                "candidates": cands,
            }
        )
        key_items[bid] = {
            "case_id": f"MOCK_CASE_{idx:02d}",
            "story_group": f"G{idx}",
            "quadrant": "T1×S2" if idx == 1 else "T2×S1",
            "sealed_zero_shot": idx == 2,
            "candidate_map": cmap,
        }

    pack = {"schema_version": "novel-lora-blind-pack-v1", "pack_id": "testpack12345678", "num_items": 2, "items": items}
    unblind_key = {"schema_version": "novel-lora-unblind-key-v1", "pack_id": "testpack12345678", "items": key_items}
    return pack, unblind_key


def _assert_openai_strict_schema_recursive(node: Any) -> None:
    if isinstance(node, dict):
        if node.get("type") == "object":
            assert node.get("additionalProperties") is False, f"Missing additionalProperties=False: {node}"
            props = node.get("properties", {})
            req = set(node.get("required", []))
            assert req == set(props.keys()), f"required {req} != properties {set(props.keys())}"
        for val in node.values():
            _assert_openai_strict_schema_recursive(val)
    elif isinstance(node, list):
        for elem in node:
            _assert_openai_strict_schema_recursive(elem)


class TestCodexBlindJudge(unittest.TestCase):
    def test_prompt_zero_leakage_and_rubric_sanitization(self) -> None:
        pack, _ = _make_sample_blind_pack()
        prompt = build_blind_judge_prompt(pack["items"][0])
        assert_prompt_zero_leakage(prompt)
        self.assertNotIn("F16_01", prompt)
        self.assertIn("同组对照题", prompt)
        self.assertIn("BLIND_01_OPT_1", prompt)
        self.assertIn("naturalness", prompt)

        # Explicitly verify leakage guard catches forbidden tokens
        for bad in ("模型为 Qwen3-8B", "属于 T2×S1 封存", "对比 F/P/J/A/B", "C0_v1"):
            with self.assertRaises(BlindJudgeError):
                assert_prompt_zero_leakage(prompt + "\n" + bad)

    def test_strict_openai_json_schema_structure(self) -> None:
        cids = [f"BLIND_01_OPT_{i}" for i in range(1, 6)]
        schema = build_item_output_schema("BLIND_01", cids)
        _assert_openai_strict_schema_recursive(schema)
        self.assertEqual(schema["properties"]["blind_item_id"]["enum"], ["BLIND_01"])
        item_props = schema["properties"]["ratings"]["items"]["properties"]
        self.assertEqual(item_props["candidate_id"]["enum"], cids)
        for dim in DIMENSION_KEYS:
            self.assertEqual(item_props["scores"]["properties"][dim]["enum"], [1, 2, 3, 4, 5])

    def test_item_output_validation_rejects_bad_types_or_missing_candidates(self) -> None:
        cids = [f"BLIND_01_OPT_{i}" for i in range(1, 6)]
        valid = {
            "blind_item_id": "BLIND_01",
            "ratings": [
                {
                    "candidate_id": cid,
                    "scores": {k: min(5, idx) for k in DIMENSION_KEYS},
                    "continue_reading": idx >= 3,
                    "major_error": idx == 1,
                    "notes": f"候选 {idx} 评语",
                }
                for idx, cid in enumerate(cids, start=1)
            ],
        }
        norm = validate_item_judge_output(valid, "BLIND_01", cids)
        self.assertEqual(len(norm), 5)

        # Float score must be rejected (must be integer 1..5)
        bad_float = json.loads(json.dumps(valid))
        bad_float["ratings"][0]["scores"]["naturalness"] = 4.5
        with self.assertRaises(BlindJudgeError):
            validate_item_judge_output(bad_float, "BLIND_01", cids)

        # Missing candidate must be rejected
        bad_missing = json.loads(json.dumps(valid))
        bad_missing["ratings"].pop()
        with self.assertRaises(BlindJudgeError):
            validate_item_judge_output(bad_missing, "BLIND_01", cids)

    def test_checkpoint_resume_schema_fallback_and_lock_pipeline_e2e(self) -> None:
        pack, unblind_key = _make_sample_blind_pack()
        calls: List[Tuple[str, bool]] = []

        def _mock_invoker(
            codex_cmd: str,
            prompt: str,
            schema_obj: Mapping[str, Any],
            effort: str,
            model: str,
            timeout_sec: int,
            use_output_schema: bool,
        ) -> Tuple[str, str, int, str]:
            bid = schema_obj["properties"]["blind_item_id"]["enum"][0]
            cids = schema_obj["properties"]["ratings"]["items"]["properties"]["candidate_id"]["enum"]
            calls.append((bid, use_output_schema))
            # Simulate schema rejection once on BLIND_02 to test clean fallback
            if bid == "BLIND_02" and use_output_schema:
                return "", "400 invalid_json_schema rejected", 1, "gpt-6.3-astra"
            payload = {
                "blind_item_id": bid,
                "ratings": [
                    {
                        "candidate_id": cid,
                        "scores": {
                            "naturalness": i,
                            "genre_fit": min(5, i + 1),
                            "style_distinctiveness": i,
                            "fact_preservation": 5 if i >= 3 else 3,
                        },
                        "continue_reading": i >= 3,
                        "major_error": i == 1,
                        "notes": f"测试盲评 {bid} 第 {i} 项",
                    }
                    for i, cid in enumerate(cids, start=1)
                ],
            }
            return json.dumps(payload, ensure_ascii=False), "model: gpt-6.3-astra\n", 0, "gpt-6.3-astra"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pack_path = tmp_path / "blind_eval_pack.json"
            ckpt_dir = tmp_path / "ckpt"
            out_scores = tmp_path / "codex_blind_scores.json"
            pack_path.write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")

            # Pass 1: --limit 1 (runs ONLY BLIND_01, does not lock yet)
            res1 = run_blind_judge_pipeline(
                pack_path=pack_path,
                ckpt_dir=ckpt_dir,
                out_scores_path=out_scores,
                expected_pack_id="testpack12345678",
                expected_num_items=2,
                workers=1,
                limit=1,
                invoker=_mock_invoker,
            )
            self.assertFalse(res1["locked"])
            self.assertEqual(res1["checkpoints_ready"], 1)
            self.assertFalse(out_scores.exists())
            self.assertEqual(calls, [("BLIND_01", True)])

            # Pass 2: full run resumes BLIND_01 from ckpt and judges BLIND_02 (with schema fallback) -> locks!
            res2 = run_blind_judge_pipeline(
                pack_path=pack_path,
                ckpt_dir=ckpt_dir,
                out_scores_path=out_scores,
                expected_pack_id="testpack12345678",
                expected_num_items=2,
                workers=2,
                limit=0,
                invoker=_mock_invoker,
            )
            self.assertTrue(res2["locked"])
            self.assertEqual(res2["total_ratings"], 10)
            self.assertEqual(res2["schema_fallbacks"], 1)
            self.assertEqual(len(res2["sha256"]), 64)
            # BLIND_01 was NOT re-invoked!
            self.assertEqual(calls, [("BLIND_01", True), ("BLIND_02", True), ("BLIND_02", False)])

            # Directly consumable by evaluation/blind_eval_pipeline.py score
            locked_payload = json.loads(out_scores.read_text(encoding="utf-8"))
            report = score_blind_eval(locked_payload, unblind_key, bootstrap_iters=200, seed=42)
            self.assertEqual(report["n_cases_scored"], 2)
            self.assertEqual(report["n_raters"], 1)
            self.assertEqual(report["raters"], ["codex_gpt-6.3-astra_blind_v1"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
