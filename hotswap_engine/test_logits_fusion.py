#!/usr/bin/env python3
"""
T13 做法 B 逐词 Logits 融合与每字模块贡献度追踪引擎单元测试 (hotswap_engine/test_logits_fusion.py)

覆盖范围（纯标准库 unittest，零外部依赖，可在本地 Python 3.14 `.venv` 直接跑通）：
1. `delta_residual` 与 `convex_linear` 融合公式的数学精确性、子集组合、单路恒等与常数平移不变性（v2.2 §4.4）；
2. 鸭子类型张量与 `array.array` / `tuple` / `list` 无缝适配；
3. 温度缩放、top-k、top-p 核截断、repetition_penalty（正负 logit）与随机种子确定性；
4. 所有分支权重归零时，两种融合模式均严格退化为纯 `C0`（文本、token_id、概率与主导模块全一致）；
5. 对白 / 叙述动态倍率调度器状态切换、倍率调节与安全钳位；
6. 挂载前硬门禁（复用 `manifest_validator.validate_adapter_stack`）：
   拦截重复 `C0`、`merged_c0_base` 双挂 `C0`、`C0` 哈希失配、`c0_frozen_verified=False`、
   底座模型/修订号不一致、互斥槽位（`T1+T2` / `S1+S2` / `J+T1`）、越界倍率，以及 `T2×S1` 封存警告；
7. `v2.3-token-trace-1.0` Trace JSON Schema 完整性与逐词归因数学自洽校验（含留一法 `prob_without_module`）；
8. `PeftMultiBranchLogitsBackend` 缺省依赖优雅报错（不影响纯核心与 Mock 后端）；
9. CLI `--mock-demo` 与 `--export-trace` 端到端命令行实测与确定性复现。
"""

from __future__ import annotations

import array
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import logits_fusion_engine as lfe  # noqa: E402


class _FakeTensor:
    """最小鸭子类型张量，用于在不安装 torch 的环境下验证张量算术分支。"""

    def __init__(self, data: List[float]) -> None:
        self._data = [float(x) for x in data]
        self.shape = (len(self._data),)

    def clone(self) -> "_FakeTensor":
        return _FakeTensor(list(self._data))

    def tolist(self) -> List[float]:
        return list(self._data)

    def __sub__(self, other: "_FakeTensor") -> "_FakeTensor":
        return _FakeTensor([a - b for a, b in zip(self._data, other._data)])

    def __add__(self, other: "_FakeTensor") -> "_FakeTensor":
        return _FakeTensor([a + b for a, b in zip(self._data, other._data)])

    def __mul__(self, scalar: float) -> "_FakeTensor":
        return _FakeTensor([a * float(scalar) for a in self._data])

    def __rmul__(self, scalar: float) -> "_FakeTensor":
        return self.__mul__(scalar)


class TestFusionFormulas(unittest.TestCase):
    """测试 `delta_residual` 与 `convex_linear` 数学精确性与不变性。"""

    def test_delta_residual_exact_multi_branch(self) -> None:
        z_c0 = [1.0, 2.0, -0.5, 4.0]
        branches = {
            "T1": [3.0, 2.0, 0.5, 2.0],
            "S1": [0.0, 4.0, -0.5, 4.0],
            "R_deai": [1.5, 1.0, 1.5, 3.0],
        }
        weights = {"C0": 1.0, "T1": 0.6, "S1": 0.5, "R_deai": 0.8}
        fused = lfe.fuse_logits_delta_residual(z_c0, branches, weights)

        # 手算验证：z_C0 + 0.6*(z_T1 - z_C0) + 0.5*(z_S1 - z_C0) + 0.8*(z_R - z_C0)
        expected = [
            1.0 + 0.6 * (3.0 - 1.0) + 0.5 * (0.0 - 1.0) + 0.8 * (1.5 - 1.0),  # 2.1
            2.0 + 0.6 * (2.0 - 2.0) + 0.5 * (4.0 - 2.0) + 0.8 * (1.0 - 2.0),  # 2.2
            -0.5 + 0.6 * (0.5 + 0.5) + 0.5 * 0.0 + 0.8 * (1.5 + 0.5),         # 1.7
            4.0 + 0.6 * (2.0 - 4.0) + 0.5 * 0.0 + 0.8 * (3.0 - 4.0),          # 2.0
        ]
        for got, exp in zip(fused, expected):
            self.assertAlmostEqual(got, exp, places=12)

    def test_delta_residual_single_branch_and_zero_identities(self) -> None:
        z_c0 = [0.2, -1.3, 3.7, 1.1]
        z_t1 = [2.4, 0.1, 1.2, 5.5]
        z_s1 = [-0.5, 3.2, 0.4, 2.0]
        branches = {"T1": z_t1, "S1": z_s1}

        # (0, 0) 精确复现 C0
        fused_zero = lfe.fuse_logits_delta_residual(z_c0, branches, {"T1": 0.0, "S1": 0.0})
        for a, b in zip(fused_zero, z_c0):
            self.assertAlmostEqual(a, b, places=12)

        # (1, 0) 精确复现 C0 + T1
        fused_t1 = lfe.fuse_logits_delta_residual(z_c0, branches, {"T1": 1.0, "S1": 0.0})
        for a, b in zip(fused_t1, z_t1):
            self.assertAlmostEqual(a, b, places=12)

        # (0, 1) 精确复现 C0 + S1
        fused_s1 = lfe.fuse_logits_delta_residual(z_c0, branches, {"T1": 0.0, "S1": 1.0})
        for a, b in zip(fused_s1, z_s1):
            self.assertAlmostEqual(a, b, places=12)

        # 空分支集合返回 C0 拷贝
        fused_empty = lfe.fuse_logits_delta_residual(z_c0, {}, {})
        self.assertEqual(fused_empty, z_c0)
        self.assertIsNot(fused_empty, z_c0)

    def test_convex_linear_exact_math(self) -> None:
        branches = {
            "C0": [1.0, 4.0, -2.0],
            "T1": [5.0, 2.0, 2.0],
            "S1": [3.0, 0.0, 4.0],
        }
        weights = {"C0": 1.0, "T1": 0.5, "S1": 0.5}
        fused = lfe.fuse_logits_convex_linear(branches, weights)
        # sum_w = 2.0
        expected = [
            (1.0 * 1.0 + 0.5 * 5.0 + 0.5 * 3.0) / 2.0,  # 2.5
            (1.0 * 4.0 + 0.5 * 2.0 + 0.5 * 0.0) / 2.0,  # 2.5
            (1.0 * -2.0 + 0.5 * 2.0 + 0.5 * 4.0) / 2.0, # 0.5
        ]
        for got, exp in zip(fused, expected):
            self.assertAlmostEqual(got, exp, places=12)

        # 统一入口 fuse_logits("convex_linear") 自动纳入 C0=1.0
        fused_via_dispatch = lfe.fuse_logits(
            z_c0=branches["C0"],
            branch_logits={"T1": branches["T1"], "S1": branches["S1"]},
            weights={"T1": 0.5, "S1": 0.5},
            mode="convex_linear",
        )
        for got, exp in zip(fused_via_dispatch, expected):
            self.assertAlmostEqual(got, exp, places=12)

    def test_constant_shift_invariance_v22_section_4_4(self) -> None:
        """v2.2 §4.4 整体平移测试：给某分支全部候选统一加 +10，概率与候选分差保持不变。"""
        z_c0 = [1.2, 3.4, -0.8, 2.1]
        z_t1 = [2.5, 1.0, 0.6, 3.9]
        z_s1 = [0.3, 4.1, 1.7, -0.2]
        z_t1_shifted = [v + 10.0 for v in z_t1]
        weights = {"C0": 1.0, "T1": 0.7, "S1": 0.4}

        for mode in ("delta_residual", "convex_linear"):
            f_orig = lfe.fuse_logits(z_c0, {"T1": z_t1, "S1": z_s1}, weights, mode=mode)
            f_shift = lfe.fuse_logits(z_c0, {"T1": z_t1_shifted, "S1": z_s1}, weights, mode=mode)

            p_orig = lfe.softmax_logits(f_orig, temperature=0.7)
            p_shift = lfe.softmax_logits(f_shift, temperature=0.7)
            for pa, pb in zip(p_orig, p_shift):
                self.assertAlmostEqual(pa, pb, places=11)

            # 任意两候选之间的相对分差保持不变
            for i in range(len(f_orig)):
                for j in range(len(f_orig)):
                    self.assertAlmostEqual(f_orig[i] - f_orig[j], f_shift[i] - f_shift[j], places=11)

    def test_array_tuple_and_duck_typed_tensor_adaptation(self) -> None:
        z_c0_arr = array.array("f", [1.0, 2.0, 3.0])
        z_t1_tup = (2.0, 2.0, 1.0)
        fused_seq = lfe.fuse_logits_delta_residual(z_c0_arr, {"T1": z_t1_tup}, {"T1": 0.5})
        self.assertIsInstance(fused_seq, list)
        self.assertAlmostEqual(fused_seq[0], 1.5, places=6)
        self.assertAlmostEqual(fused_seq[1], 2.0, places=6)
        self.assertAlmostEqual(fused_seq[2], 2.0, places=6)

        # 鸭子类型张量适配（两种公式均返回张量对象且数值一致）
        t0 = _FakeTensor([1.0, 2.0, 3.0])
        t1 = _FakeTensor([2.0, 2.0, 1.0])
        out_res = lfe.fuse_logits_delta_residual(t0, {"T1": t1}, {"T1": 0.5})
        self.assertIsInstance(out_res, _FakeTensor)
        self.assertEqual(out_res.tolist(), [1.5, 2.0, 2.0])

        out_conv = lfe.fuse_logits_convex_linear({"C0": t0, "T1": t1}, {"C0": 1.0, "T1": 1.0})
        self.assertIsInstance(out_conv, _FakeTensor)
        self.assertEqual(out_conv.tolist(), [1.5, 2.0, 2.0])

    def test_formula_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            lfe.fuse_logits_delta_residual([1.0, 2.0], {"T1": [1.0]}, {"T1": 0.5})
        with self.assertRaises(ValueError):
            lfe.fuse_logits_delta_residual([1.0, 2.0], {"T1": [1.0, 2.0]}, {"UNKNOWN": 0.5})
        with self.assertRaises(ValueError):
            lfe.fuse_logits_convex_linear({"C0": [1.0, 2.0]}, {"C0": 0.0})
        with self.assertRaises(ValueError):
            lfe.fuse_logits_convex_linear({"C0": [1.0, 2.0]}, {"C0": -0.5})
        with self.assertRaises(ValueError):
            lfe.fuse_logits([1.0, 2.0], {}, {}, mode="invalid_mode")


class TestSamplingAndDeterminism(unittest.TestCase):
    """测试温度、top-k、top-p、repetition_penalty 与确定性 seed。"""

    def test_repetition_penalty_positive_and_negative_logits(self) -> None:
        logits = [4.0, -2.0, 3.0, 0.0]
        penalized = lfe.apply_repetition_penalty(logits, seen_token_ids=[0, 1], penalty=2.0)
        # token 0 (>0): 4.0 / 2.0 = 2.0
        # token 1 (<0): -2.0 * 2.0 = -4.0
        # token 2/3 (unseen): unchanged
        self.assertAlmostEqual(penalized[0], 2.0, places=12)
        self.assertAlmostEqual(penalized[1], -4.0, places=12)
        self.assertAlmostEqual(penalized[2], 3.0, places=12)
        self.assertAlmostEqual(penalized[3], 0.0, places=12)

        # penalty=1.0 精确无改动
        self.assertEqual(lfe.apply_repetition_penalty(logits, seen_token_ids=[0, 1], penalty=1.0), logits)

    def test_temperature_entropy_monotonicity(self) -> None:
        logits = [3.0, 1.5, 0.5, -1.0]
        p_cold = lfe.softmax_logits(logits, temperature=0.3)
        p_mid = lfe.softmax_logits(logits, temperature=1.0)
        p_hot = lfe.softmax_logits(logits, temperature=2.0)
        self.assertLess(lfe.compute_entropy(p_cold), lfe.compute_entropy(p_mid))
        self.assertLess(lfe.compute_entropy(p_mid), lfe.compute_entropy(p_hot))

    def test_top_k_and_top_p_truncation(self) -> None:
        logits = [5.0, 3.0, 2.0, 1.0, 0.0, -2.0]
        p_k2 = lfe.filter_top_k_top_p(logits, top_k=2, top_p=1.0, temperature=1.0)
        self.assertGreater(p_k2[0], 0.0)
        self.assertGreater(p_k2[1], 0.0)
        self.assertEqual(p_k2[2:], [0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(sum(p_k2), 1.0, places=12)

        # 构造已知概率分布测试 top-p 核截断：token0≈0.50, token1≈0.30, token2≈0.15, token3≈0.05
        probs_target = [0.50, 0.30, 0.15, 0.05]
        logits_from_p = [math.log(p) for p in probs_target]
        p_nuc = lfe.filter_top_k_top_p(logits_from_p, top_k=0, top_p=0.9, temperature=1.0)
        # cumsum=[0.50, 0.80, 0.95, 1.00] -> 保留前 3 项，截断 token3
        self.assertGreater(p_nuc[0], 0.0)
        self.assertGreater(p_nuc[1], 0.0)
        self.assertGreater(p_nuc[2], 0.0)
        self.assertEqual(p_nuc[3], 0.0)
        self.assertAlmostEqual(sum(p_nuc), 1.0, places=12)

    def test_greedy_and_seed_determinism(self) -> None:
        logits = [2.2, 2.5, 2.4, 2.1, 1.9]
        # 贪婪永远选 argmax (index 1)
        tok, prob, _ = lfe.sample_next_token(logits, do_sample=False, temperature=0.0, repetition_penalty=1.0)
        self.assertEqual(tok, 1)
        self.assertGreater(prob, 0.0)

        # 同种子多步抽取完全可复现，且不污染全局 random 状态
        global_before = random.getstate()
        seq_a = []
        rng_a = random.Random(2026)
        for _ in range(25):
            tid, _, _ = lfe.sample_next_token(logits, do_sample=True, temperature=1.2, top_p=0.95, top_k=5, repetition_penalty=1.0, rng=rng_a)
            seq_a.append(tid)

        seq_b = []
        rng_b = random.Random(2026)
        for _ in range(25):
            tid, _, _ = lfe.sample_next_token(logits, do_sample=True, temperature=1.2, top_p=0.95, top_k=5, repetition_penalty=1.0, rng=rng_b)
            seq_b.append(tid)

        self.assertEqual(seq_a, seq_b)
        self.assertEqual(random.getstate(), global_before)
        # 高温下 25 次采样应出现多种词元（非退化常量）
        self.assertGreater(len(set(seq_a)), 1)


class TestManifestGateAndPureC0Degeneration(unittest.TestCase):
    """测试挂载前硬门禁拦截与零权重退化纯 C0。"""

    def test_gate_blocks_duplicate_c0(self) -> None:
        m = lfe.build_mock_demo_manifests(("C0", "T1"))
        dup_c0 = dict(m[0])
        dup_c0["adapter_id"] = "C0_duplicate_bad"
        bad_manifests = [m[0], dup_c0, m[1]]

        with self.assertRaises(lfe.ManifestGateError) as ctx:
            lfe.LogitsFusionEngine(
                backend=lfe.MockMultiBranchLogitsBackend(("T1",)),
                manifests=bad_manifests,
                base_weights={"C0": 1.0, "T1": 0.6},
            )
        self.assertFalse(ctx.exception.validation_report["ok"])
        self.assertTrue(any("多个 C0" in d for d in ctx.exception.diffs))

    def test_gate_blocks_merged_c0_plus_extra_c0(self) -> None:
        c0_m = lfe.build_mock_demo_manifests(("C0",))[0]
        t1_merged = lfe.build_mock_demo_manifests(("T1",), parent_mode="merged_c0_base")[0]
        with self.assertRaises(lfe.ManifestGateError) as ctx:
            lfe.LogitsFusionEngine(
                backend=lfe.MockMultiBranchLogitsBackend(("T1",)),
                manifests=[c0_m, t1_merged],
                base_weights={"C0": 1.0, "T1": 0.6},
            )
        self.assertTrue(any("重复叠加 C0" in d for d in ctx.exception.diffs))

    def test_gate_blocks_mutually_exclusive_slots(self) -> None:
        # T1 + T2 互斥
        m_t12 = lfe.build_mock_demo_manifests(("C0", "T1", "T2"))
        with self.assertRaises(lfe.ManifestGateError) as ctx1:
            lfe.LogitsFusionEngine(
                backend=lfe.MockMultiBranchLogitsBackend(("T1", "T2")),
                manifests=m_t12,
                base_weights={"C0": 1.0, "T1": 0.5, "T2": 0.5},
            )
        self.assertTrue(any("互斥" in d for d in ctx1.exception.diffs))

        # S1 + S2 互斥
        m_s12 = lfe.build_mock_demo_manifests(("C0", "S1", "S2"))
        with self.assertRaises(lfe.ManifestGateError) as ctx2:
            lfe.LogitsFusionEngine(
                backend=lfe.MockMultiBranchLogitsBackend(("S1", "S2")),
                manifests=m_s12,
                base_weights={"C0": 1.0, "S1": 0.5, "S2": 0.5},
            )
        self.assertTrue(any("互斥" in d for d in ctx2.exception.diffs))

        # J + T1 互斥
        m_jt1 = lfe.build_mock_demo_manifests(("C0", "J", "T1"))
        with self.assertRaises(lfe.ManifestGateError) as ctx3:
            lfe.LogitsFusionEngine(
                backend=lfe.MockMultiBranchLogitsBackend(("J", "T1")),
                manifests=m_jt1,
                base_weights={"C0": 1.0, "J": 0.5, "T1": 0.5},
            )
        self.assertTrue(any("互斥" in d for d in ctx3.exception.diffs))

    def test_gate_blocks_c0_sha_mismatch_and_base_drift_and_scale_overflow(self) -> None:
        # C0 指纹哈希不匹配
        m_sha = lfe.build_mock_demo_manifests(("C0", "T1"))
        m_sha[1]["c0_adapter_sha1"] = "tampered_c0_sha1_mismatch"
        with self.assertRaises(lfe.ManifestGateError) as ctx_sha:
            lfe.LogitsFusionEngine(
                backend=lfe.MockMultiBranchLogitsBackend(("T1",)),
                manifests=m_sha,
                base_weights={"C0": 1.0, "T1": 0.6},
            )
        self.assertTrue(any("哈希不匹配" in d for d in ctx_sha.exception.diffs))
        self.assertEqual(ctx_sha.exception.fallback_action, "fallback_to_clean_C0")

        # base_revision 漂移
        m_rev = lfe.build_mock_demo_manifests(("C0", "T1"), base_revision="deadbeef000000")
        with self.assertRaises(lfe.ManifestGateError) as ctx_rev:
            lfe.LogitsFusionEngine(
                backend=lfe.MockMultiBranchLogitsBackend(("T1",)),
                manifests=m_rev,
                base_weights={"C0": 1.0, "T1": 0.6},
            )
        self.assertTrue(any("base_revision" in d or "修订号" in d for d in ctx_rev.exception.diffs))

        # 倍率超安全范围 (>1.5)
        m_ok = lfe.build_mock_demo_manifests(("C0", "T1"))
        with self.assertRaises(lfe.ManifestGateError) as ctx_scale:
            lfe.LogitsFusionEngine(
                backend=lfe.MockMultiBranchLogitsBackend(("T1",)),
                manifests=m_ok,
                base_weights={"C0": 1.0, "T1": 2.2},
            )
        self.assertTrue(any("安全范围" in d for d in ctx_scale.exception.diffs))

        # base_model 漂移
        m_base = lfe.build_mock_demo_manifests(("C0", "T1"), base_model="OtherOrg/Other-8B")
        with self.assertRaises(lfe.ManifestGateError) as ctx_base:
            lfe.LogitsFusionEngine(
                backend=lfe.MockMultiBranchLogitsBackend(("T1",)),
                manifests=m_base,
                base_weights={"C0": 1.0, "T1": 0.6},
            )
        self.assertTrue(any("底座模型" in d for d in ctx_base.exception.diffs))

        # c0_frozen_verified=False 拦截
        m_unverified = lfe.build_mock_demo_manifests(("C0", "T1"))
        m_unverified[1]["c0_frozen_verified"] = False
        with self.assertRaises(lfe.ManifestGateError) as ctx_unv:
            lfe.LogitsFusionEngine(
                backend=lfe.MockMultiBranchLogitsBackend(("T1",)),
                manifests=m_unverified,
                base_weights={"C0": 1.0, "T1": 0.6},
            )
        self.assertTrue(any("c0_frozen_verified" in d for d in ctx_unv.exception.diffs))

    def test_gate_warns_unseen_t2_s1_combination(self) -> None:
        m_t2s1 = lfe.build_mock_demo_manifests(("C0", "T2", "S1"))
        eng_warn = lfe.LogitsFusionEngine(
            backend=lfe.MockMultiBranchLogitsBackend(("T2", "S1")),
            manifests=m_t2s1,
            base_weights={"C0": 1.0, "T2": 0.5, "S1": 0.4},
            allow_unseen_t2_s1_semantic=False,
        )
        self.assertTrue(eng_warn.validation_report["ok"])
        self.assertTrue(any("T2×S1" in w for w in eng_warn.validation_report["warnings"]))

        eng_open = lfe.LogitsFusionEngine(
            backend=lfe.MockMultiBranchLogitsBackend(("T2", "S1")),
            manifests=m_t2s1,
            base_weights={"C0": 1.0, "T2": 0.5, "S1": 0.4},
            allow_unseen_t2_s1_semantic=True,
        )
        self.assertFalse(any("T2×S1" in w for w in eng_open.validation_report["warnings"]))

    def test_merged_c0_base_stack_passes_without_extra_c0(self) -> None:
        manifests = lfe.build_mock_demo_manifests(("T1", "S1"), parent_mode="merged_c0_base")
        engine = lfe.LogitsFusionEngine(
            backend=lfe.MockMultiBranchLogitsBackend(("T1", "S1")),
            manifests=manifests,
            base_weights={"T1": 0.6, "S1": 0.5},
        )
        trace = engine.generate("测试提示", lfe.DecodingConfig(do_sample=False, temperature=0.0, max_new_tokens=40))
        ok, errs = lfe.validate_trace_schema(trace)
        self.assertTrue(ok, f"schema errors: {errs}")
        self.assertGreater(len(trace["steps"]), 10)

    def test_zero_weights_strictly_degenerate_to_pure_c0(self) -> None:
        """核心退化验收：全部分支权重归零时，delta_residual 与 convex_linear 均严格等于纯 C0。"""
        prompt = "【场景】测试零权重退化\n\n### 正文开始\n"
        cfg = lfe.DecodingConfig(do_sample=False, temperature=0.0, repetition_penalty=1.08, max_new_tokens=64, seed=42)

        # 纯 C0 基准引擎
        eng_c0 = lfe.LogitsFusionEngine(
            backend=lfe.MockMultiBranchLogitsBackend(()),
            manifests=lfe.build_mock_demo_manifests(("C0",)),
            base_weights={"C0": 1.0},
            fusion_mode="delta_residual",
        )
        trace_c0 = eng_c0.generate(prompt, cfg)

        # 三轴挂载但权重全 0（即使开启对白/叙述动态调度器，0 权重也必须严格保持 0）
        for mode in ("delta_residual", "convex_linear"):
            eng_zero = lfe.LogitsFusionEngine(
                backend=lfe.MockMultiBranchLogitsBackend(("T1", "S1", "R_deai")),
                manifests=lfe.build_mock_demo_manifests(("C0", "T1", "S1", "R_deai")),
                base_weights={"C0": 1.0, "T1": 0.0, "S1": 0.0, "R_deai": 0.0},
                fusion_mode=mode,
                scheduler=lfe.DialogueNarrationWeightScheduler(),
            )
            trace_zero = eng_zero.generate(prompt, cfg)

            self.assertEqual(trace_zero["generated_text"], trace_c0["generated_text"])
            self.assertEqual(len(trace_zero["steps"]), len(trace_c0["steps"]))
            for st_z, st_0 in zip(trace_zero["steps"], trace_c0["steps"]):
                self.assertEqual(st_z["token_id"], st_0["token_id"])
                self.assertAlmostEqual(st_z["chosen_prob"], st_0["chosen_prob"], places=6)
                self.assertAlmostEqual(st_z["chosen_logit_fused"], st_z["chosen_logit_c0"], places=6)
                self.assertEqual(st_z["dominant_module"], "C0")
                for br_info in st_z["module_deltas"].values():
                    self.assertEqual(br_info["weighted_delta"], 0.0)
                    self.assertEqual(br_info["contrib_share"], 0.0)
                    self.assertEqual(br_info["prob_lift"], 0.0)


class TestDynamicSchedulerAndTraceAttribution(unittest.TestCase):
    """测试动态倍率调度与逐词 Trace Schema / 归因自洽性。"""

    def test_dialogue_state_detection_and_dynamic_weights(self) -> None:
        self.assertFalse(lfe.detect_dialogue_state("雾气擦着石垛滚进来，"))
        self.assertTrue(lfe.detect_dialogue_state("学徒咧嘴笑道：“老兄，"))
        self.assertFalse(lfe.detect_dialogue_state("学徒咧嘴笑道：“老兄，法印没亮？”哨卫"))
        self.assertTrue(lfe.detect_dialogue_state("他低声说：「先别动"))
        self.assertFalse(lfe.detect_dialogue_state('He said "hi" and left.'))
        self.assertTrue(lfe.detect_dialogue_state('He said "hi'))

        sched = lfe.DialogueNarrationWeightScheduler(
            dialogue_multipliers={"S1": 1.2, "R_deai": 0.85, "T1": 1.0},
            narration_multipliers={"S1": 0.9, "R_deai": 1.15, "T1": 1.0},
            max_weight=1.5,
        )
        base_w = {"C0": 1.0, "T1": 0.6, "S1": 0.5, "R_deai": 0.7}

        st_nar, w_nar = sched.resolve(0, "海雾滚进来，", base_w)
        self.assertEqual(st_nar, "narration")
        self.assertAlmostEqual(w_nar["S1"], 0.45, places=6)
        self.assertAlmostEqual(w_nar["R_deai"], 0.805, places=6)

        st_dlg, w_dlg = sched.resolve(15, "学徒笑道：“老兄，", base_w)
        self.assertEqual(st_dlg, "dialogue")
        self.assertAlmostEqual(w_dlg["S1"], 0.60, places=6)
        self.assertAlmostEqual(w_dlg["R_deai"], 0.595, places=6)

        # 超上限钳位测试
        _, w_clamped = sched.resolve(16, "学徒笑道：“", {"C0": 1.0, "S1": 1.4})
        self.assertEqual(w_clamped["S1"], 1.5)

    def test_trace_schema_and_per_token_attribution_math(self) -> None:
        manifests = lfe.build_mock_demo_manifests(("C0", "T1", "S1", "R_deai"))
        backend = lfe.MockMultiBranchLogitsBackend(("T1", "S1", "R_deai"))
        engine = lfe.LogitsFusionEngine(
            backend=backend,
            manifests=manifests,
            base_weights={"C0": 1.0, "T1": 0.65, "S1": 0.55, "R_deai": 0.60},
            fusion_mode="delta_residual",
            scheduler=lfe.DialogueNarrationWeightScheduler(),
        )
        cfg = lfe.DecodingConfig(do_sample=False, temperature=0.0, max_new_tokens=64, seed=42)
        trace = engine.generate("【场景】雾港北门税卡\n\n### 正文开始\n", cfg)

        ok, errors = lfe.validate_trace_schema(trace)
        self.assertTrue(ok, f"Trace Schema 校验失败：{errors}")
        self.assertEqual(trace["trace_schema_version"], "v2.3-token-trace-1.0")
        self.assertEqual(trace["stopped_reason"], "eos")

        # 确认四个模块（C0 / T1 / S1 / R_deai）均在融合片段中真实出现为主导模块
        dom_counts = trace["summary"]["dominant_module_counts"]
        for slot in ("C0", "T1", "S1", "R_deai"):
            self.assertGreater(dom_counts.get(slot, 0), 0, f"期望模块 {slot} 至少主导 1 个词元，实际：{dom_counts}")

        # 确认同时覆盖了叙述与对白两种动态调度状态，且动态权重发生实际切换
        self.assertGreater(trace["summary"]["dialogue_steps"], 0)
        self.assertGreater(trace["summary"]["narration_steps"], 0)
        dlg_s1_weights = {st["effective_weights"]["S1"] for st in trace["steps"] if st["context_state"] == "dialogue"}
        nar_s1_weights = {st["effective_weights"]["S1"] for st in trace["steps"] if st["context_state"] == "narration"}
        self.assertGreater(min(dlg_s1_weights), max(nar_s1_weights))

        # 逐步验证数学守恒：
        # 1) chosen_logit_fused == chosen_logit_c0 + sum(weighted_delta)
        # 2) sum(contrib_share) == 1.0（当存在非零残差）
        # 3) top5_candidates 按 fused_prob 单调降序且包含各模块原始 prob
        # 4) char_span 拼接精确还原 generated_text
        reconstructed = ""
        for st in trace["steps"]:
            reconstructed += st["token_text"]
            start, end = st["char_span"]
            self.assertEqual(trace["generated_text"][start:end], st["token_text"])

            sum_w_delta = sum(info["weighted_delta"] for info in st["module_deltas"].values())
            self.assertAlmostEqual(st["chosen_logit_fused"], st["chosen_logit_c0"] + sum_w_delta, places=4)

            abs_sum = sum(abs(info["effective_delta"]) for info in st["module_deltas"].values())
            share_sum = sum(info["contrib_share"] for info in st["module_deltas"].values())
            if abs_sum > 1e-6:
                self.assertAlmostEqual(share_sum, 1.0, places=4)
            else:
                self.assertAlmostEqual(share_sum, 0.0, places=6)

            top5 = st["top5_candidates"]
            self.assertEqual(len(top5), 5)
            probs = [c["fused_prob"] for c in top5]
            self.assertEqual(probs, sorted(probs, reverse=True))
            for c in top5:
                self.assertEqual(set(c["module_probs"].keys()), {"C0", "T1", "S1", "R_deai"})

        self.assertEqual(reconstructed, trace["generated_text"])

        # 确认三轴融合文本确实摆脱了 C0 的 AI 味套词并融入西幻与轻快对白特征
        self.assertIn("秘银风灯", trace["generated_text"])
        self.assertIn("咧嘴笑道", trace["generated_text"])
        self.assertIn("擦着", trace["generated_text"])
        self.assertNotIn("顺着", trace["generated_text"])
        self.assertNotIn("不由得", trace["generated_text"])

    def test_convex_linear_trace_and_ablation_prob_recomputation(self) -> None:
        """验证 convex_linear 全程 Trace 数学守恒与留一法 prob_without_module 独立复算一致性。"""
        manifests = lfe.build_mock_demo_manifests(("C0", "T1", "S1", "R_deai"))
        weights = {"C0": 1.0, "T1": 0.60, "S1": 0.55, "R_deai": 0.60}
        backend = lfe.MockMultiBranchLogitsBackend(("T1", "S1", "R_deai"))
        engine = lfe.LogitsFusionEngine(
            backend=backend,
            manifests=manifests,
            base_weights=weights,
            fusion_mode="convex_linear",
            scheduler=lfe.StaticWeightScheduler(),
        )
        cfg = lfe.DecodingConfig(do_sample=False, temperature=0.0, max_new_tokens=64, seed=42)
        trace = engine.generate("测试 convex_linear", cfg)

        ok, errs = lfe.validate_trace_schema(trace)
        self.assertTrue(ok, f"convex_linear schema errors: {errs}")
        self.assertEqual(trace["fusion_mode"], "convex_linear")

        # 独立步进后端，逐词复算每个分支关停后的 prob_without_module
        probe_backend = lfe.MockMultiBranchLogitsBackend(("T1", "S1", "R_deai"))
        probe_backend.reset_and_prefill("测试 convex_linear")
        for st in trace["steps"]:
            sum_e_delta = sum(info["effective_delta"] for info in st["module_deltas"].values())
            self.assertAlmostEqual(st["chosen_logit_fused"], st["chosen_logit_c0"] + sum_e_delta, places=4)

            z_c0, br_map = probe_backend.collect_next_token_logits()
            tid = st["token_id"]
            for slot in ("T1", "S1", "R_deai"):
                w_wo = dict(weights)
                w_wo[slot] = 0.0
                z_wo = lfe.fuse_logits(z_c0, br_map, w_wo, mode="convex_linear")
                p_wo_expected = lfe.softmax_logits(z_wo, temperature=1.0)[tid]
                self.assertAlmostEqual(st["module_deltas"][slot]["prob_without_module"], p_wo_expected, places=5)
                self.assertAlmostEqual(
                    st["module_deltas"][slot]["prob_lift"],
                    st["chosen_prob"] - p_wo_expected,
                    places=5,
                )
            probe_backend.commit_token(tid)

    def test_stop_strings_and_alternative_t2_s2_subset(self) -> None:
        """验证任意子集（T2 东方仙侠 + S2 冷峻克制 + R_deai）与 stop_strings 提前截停。"""
        manifests = lfe.build_mock_demo_manifests(("C0", "T2", "S2", "R_deai"))
        engine = lfe.LogitsFusionEngine(
            backend=lfe.MockMultiBranchLogitsBackend(("T2", "S2", "R_deai")),
            manifests=manifests,
            base_weights={"C0": 1.0, "T2": 0.60, "S2": 0.55, "R_deai": 0.60},
            fusion_mode="delta_residual",
            scheduler=lfe.DialogueNarrationWeightScheduler(),
        )
        full_trace = engine.generate(
            "【场景】山门税卡\n\n### 正文开始\n",
            lfe.DecodingConfig(do_sample=False, temperature=0.0, max_new_tokens=64, seed=42),
        )
        self.assertEqual(full_trace["adapter_stack"]["validation_report"]["warnings"], [])
        self.assertIn("山门", full_trace["generated_text"])
        self.assertIn("青铜灵灯", full_trace["generated_text"])
        self.assertIn("冷声道", full_trace["generated_text"])

        # 触发 stop_strings 提前停止
        stopped_trace = engine.generate(
            "【场景】山门税卡\n\n### 正文开始\n",
            lfe.DecodingConfig(
                do_sample=False,
                temperature=0.0,
                max_new_tokens=64,
                seed=42,
                stop_strings=("冷声道",),
            ),
        )
        self.assertEqual(stopped_trace["stopped_reason"], "stop_string")
        self.assertNotIn("冷声道", stopped_trace["generated_text"])
        self.assertLess(len(stopped_trace["steps"]), len(full_trace["steps"]))


class TestPeftBackendGracefulErrorAndCliE2E(unittest.TestCase):
    """测试 PEFT 缺省依赖优雅报错以及 CLI `--mock-demo` 端到端执行。"""

    def test_peft_backend_graceful_missing_dependency_error(self) -> None:
        """当前 `.venv` 未安装 torch/peft 时，初始化真实后端应抛出带清晰指引的 MissingRuntimeDependencyError。"""
        if lfe._TORCH is not None:
            self.skipTest("当前环境已安装 torch，跳过缺依赖报错用例")
        with self.assertRaises(lfe.MissingRuntimeDependencyError) as ctx:
            lfe.PeftMultiBranchLogitsBackend(
                base_model_id=lfe.DEFAULT_BASE_MODEL,
                adapter_paths={"C0": Path("dummy_c0"), "T1": Path("dummy_t1")},
                auto_load=True,
            )
        err_text = str(ctx.exception)
        self.assertIn("torch", err_text)
        self.assertIn("--mock-demo", err_text)

        # auto_load=False 时仅检查配置校验（如非法 kv_cache_mode）不触发依赖导入
        backend_lazy = lfe.PeftMultiBranchLogitsBackend(
            base_model_id=lfe.DEFAULT_BASE_MODEL,
            adapter_paths={"C0": Path("dummy_c0"), "T1": Path("dummy_t1")},
            kv_cache_mode="per_branch_isolated",
            auto_load=False,
        )
        self.assertEqual(backend_lazy.branch_slots, ["T1"])
        with self.assertRaises(ValueError):
            lfe.PeftMultiBranchLogitsBackend(
                base_model_id=lfe.DEFAULT_BASE_MODEL,
                adapter_paths={"C0": Path("dummy_c0")},
                kv_cache_mode="invalid_cache_mode",
                auto_load=False,
            )

    def test_cli_mock_demo_end_to_end_and_deterministic_export(self) -> None:
        script_path = _THIS_DIR / "logits_fusion_engine.py"
        with tempfile.TemporaryDirectory(prefix="t13_mock_trace_") as tmp_dir:
            trace_a = Path(tmp_dir) / "trace_a.json"
            trace_b = Path(tmp_dir) / "trace_b.json"

            cmd_a = [
                sys.executable,
                str(script_path),
                "--mock-demo",
                "--seed",
                "42",
                "--export-trace",
                str(trace_a),
            ]
            cmd_b = [
                sys.executable,
                str(script_path),
                "--mock-demo",
                "--seed",
                "42",
                "--export-trace",
                str(trace_b),
            ]
            proc_a = subprocess.run(cmd_a, capture_output=True, text=True, encoding="utf-8", check=False)
            self.assertEqual(proc_a.returncode, 0, f"CLI stderr:\n{proc_a.stderr}\nstdout:\n{proc_a.stdout}")
            self.assertTrue(trace_a.exists())

            proc_b = subprocess.run(cmd_b, capture_output=True, text=True, encoding="utf-8", check=False)
            self.assertEqual(proc_b.returncode, 0, f"CLI stderr:\n{proc_b.stderr}")
            self.assertTrue(trace_b.exists())

            data_a = json.loads(trace_a.read_text(encoding="utf-8"))
            data_b = json.loads(trace_b.read_text(encoding="utf-8"))

            ok, errs = lfe.validate_trace_schema(data_a)
            self.assertTrue(ok, f"CLI 导出 Trace Schema 校验失败：{errs}")
            self.assertEqual(data_a["generated_text"], data_b["generated_text"])
            self.assertEqual(data_a["steps"], data_b["steps"])
            self.assertGreater(len(data_a["generated_text"]), 30)
            self.assertEqual(data_a["trace_schema_version"], "v2.3-token-trace-1.0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
