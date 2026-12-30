#!/usr/bin/env python3
"""
T15–T17 五路 16 题基准生成驱动单元测试套件 (evaluation/test_5way_benchmark.py)

纯 CPU 离线验证（不启动真实 llama-server、不触碰 GPU、不解封真实 T2×S1 模型）：
1. `configs/inference_spec.yaml` 无 PyYAML 精确解析、`final_16_benchmark_template.json` 加载（12 非封存 + 4 封存）与提示词渲染对齐；
2. `T2×S1` 硬双锁封存门禁（默认跳过 4 题、单边标志拒绝、显式点名拒绝、适配器共挂拦截、仅双标同时传入才放行）；
3. 本地 `llama-server`（Mock HTTP Server）在 Arms P/J/A 下的全槽位 `POST /lora-adapters`（含 0.0）、精确文件名校验、
   倍率上限与互斥拦截、锁定解码参数、异常中断 `finally` 全零复位与断点续跑防重；
4. Arm F 提示词导出、外部回复导入封存门禁与格式校验；
5. Arm B（做法 B）清单硬门禁预检、象限分组 Mock 后端生成与 Trace 导出；
6. 5 路导出 JSONL 目录直通 `evaluation/ablation_runner.py --inputs <dir> --pack-blind` 端到端兼容性。
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.prompt_template import render_writer_prompt  # noqa: E402
from evaluation.run_5way_benchmark import (  # noqa: E402
    AdapterGuardrailError,
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_INFERENCE_SPEC_PATH,
    DEFAULT_SLOT_FILENAMES,
    LlamaServerClient,
    SEALED_MARKER_TEXT,
    SealGateError,
    build_case_prompt,
    build_case_seed_map,
    check_unseal_authorization,
    export_arm_f_prompts,
    import_arm_f_responses,
    is_sealed_t2_s1_case,
    load_inference_spec,
    load_ordered_benchmark_cases,
    run_arm_b_logits_fusion,
    run_local_llama_arm,
    select_benchmark_cases,
    validate_generated_outputs,
    validate_slot_scales,
)
from hotswap_engine.logits_fusion_engine import (  # noqa: E402
    ManifestGateError,
    MockMultiBranchLogitsBackend,
    build_mock_demo_manifests,
    validate_trace_schema,
)


class _MockLlamaServer:
    """In-process stdlib ThreadingHTTPServer mimicking `llama-server b13792` HTTP endpoints."""

    def __init__(
        self,
        adapters: List[Dict[str, Any]],
        fail_on_completion_call: Optional[int] = None,
    ) -> None:
        self.adapters = [dict(a) for a in adapters]
        self.fail_on_completion_call = fail_on_completion_call
        self.get_lora_calls: int = 0
        self.post_lora_history: List[List[Dict[str, Any]]] = []
        self.completion_history: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def start(self) -> "_MockLlamaServer":
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return  # keep unit test output quiet

            def _send_json(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/lora-adapters":
                    with parent._lock:
                        parent.get_lora_calls += 1
                        payload = [dict(a) for a in parent.adapters]
                    self._send_json(200, payload)
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8") if length > 0 else ""
                parsed = json.loads(body) if body.strip() else {}

                if self.path == "/lora-adapters":
                    with parent._lock:
                        parent.post_lora_history.append(parsed)
                        scale_by_id = {int(x["id"]): float(x["scale"]) for x in parsed}
                        for a in parent.adapters:
                            if a["id"] in scale_by_id:
                                a["scale"] = scale_by_id[a["id"]]
                    self._send_json(200, {"ok": True})
                    return

                if self.path == "/completion":
                    with parent._lock:
                        call_idx = len(parent.completion_history) + 1
                        parent.completion_history.append(parsed)
                        should_fail = (
                            parent.fail_on_completion_call is not None
                            and call_idx == parent.fail_on_completion_call
                        )
                        active_snapshot = {
                            Path(a["path"].replace("\\", "/")).name: a["scale"]
                            for a in parent.adapters
                            if a["scale"] > 0.0
                        }
                    if should_fail:
                        self._send_json(500, {"error": "simulated_server_fault"})
                        return
                    prose = (
                        "青石街角的雾色渐浓，主角按住桌面木匣，目光平稳地扫过对面的管事。"
                        f"（模拟正文，激活槽位：{json.dumps(active_snapshot, ensure_ascii=False, sort_keys=True)}）"
                        "规矩写得明白，眼下时辰未过，证人就在廊外，双方几句利落交锋后当场了结，"
                        "物件与凭据一枚不少地收回怀中，未留半点拖泥带水。"
                    )
                    self._send_json(200, {"content": prose, "tokens_predicted": 96})
                    return

                self._send_json(404, {"error": "not found"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=3)


class TestSpecPromptsAndSealGate(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = load_inference_spec(DEFAULT_INFERENCE_SPEC_PATH)
        self.cases = load_ordered_benchmark_cases(DEFAULT_BENCHMARK_PATH)

    def test_inference_spec_loaded_verbatim_without_pyyaml(self) -> None:
        self.assertEqual(self.spec.template_version, "v2.2-neutral-skeleton-1.0")
        self.assertEqual(self.spec.response_separator, "\n\n### 正文开始\n")
        self.assertEqual(self.spec.base_model_hf_id, "Qwen/Qwen3-8B-Base")
        self.assertEqual(self.spec.base_revision_sha, "49e3418fbbbca6ecbdf9608b4d22e5a407081db4")
        self.assertEqual(self.spec.eos_token_id, 151643)
        self.assertTrue(self.spec.do_sample)
        self.assertAlmostEqual(self.spec.temperature, 0.7)
        self.assertAlmostEqual(self.spec.top_p, 0.9)
        self.assertEqual(self.spec.top_k, 40)
        self.assertAlmostEqual(self.spec.repetition_penalty, 1.08)
        self.assertEqual(self.spec.max_new_tokens, 900)
        self.assertEqual(self.spec.seed_base, 42)
        self.assertEqual(self.spec.stop_strings, ("### 骨架", "【控制条件】"))

    def test_benchmark_12_unsealed_vs_4_sealed_and_prompt_match(self) -> None:
        selected, skipped = select_benchmark_cases(self.cases)
        self.assertEqual(len(self.cases), 16)
        self.assertEqual(len(selected), 12)
        self.assertEqual(len(skipped), 4)
        self.assertEqual(
            [c["case_id"] for c in skipped],
            ["F16_04_T2S1_G1", "F16_08_T2S1_G2", "F16_12_T2S1_G3", "F16_16_T2S1_G4"],
        )
        self.assertTrue(all(not is_sealed_t2_s1_case(c) for c in selected))
        self.assertTrue(all(is_sealed_t2_s1_case(c) for c in skipped))

        # Exact prompt parity with data_pipeline/prompt_template.py + response_separator
        c0 = selected[0]
        expected_base = render_writer_prompt(
            skeleton=c0["skeleton"],
            genre_label=c0["genre_tag"],
            style_label=c0["style_tag"],
            target_chars=c0["target_chars"],
        )
        prompt_with_sep = build_case_prompt(c0, self.spec, include_separator=True)
        self.assertEqual(prompt_with_sep, expected_base.rstrip() + "\n\n### 正文开始\n")

        # Internal seal marker is stripped cleanly from prompt text when rendering sealed case template
        sealed_prompt = build_case_prompt(skipped[0], self.spec, include_separator=False)
        self.assertNotIn(SEALED_MARKER_TEXT, sealed_prompt)
        self.assertIn("【控制条件】T2_东方仙侠 / S1_日轻轻快风", sealed_prompt)

        # Deterministic case seeds aligned by canonical case_id
        seeds = build_case_seed_map(self.cases, seed_base=42)
        self.assertEqual(len(seeds), 16)
        self.assertEqual(seeds["F16_01_T1S1_G1"], 42)
        self.assertEqual(seeds["F16_16_T2S1_G4"], 57)

    def test_dual_flag_t2_s1_seal_gate_strict_enforcement(self) -> None:
        self.assertFalse(check_unseal_authorization(False, False))
        self.assertTrue(check_unseal_authorization(True, True))

        # Partial unseal flags MUST raise SealGateError
        with self.assertRaises(SealGateError):
            check_unseal_authorization(True, False)
        with self.assertRaises(SealGateError):
            check_unseal_authorization(False, True)

        # Explicitly requesting a sealed case_id without both flags MUST raise SealGateError
        with self.assertRaises(SealGateError):
            select_benchmark_cases(self.cases, requested_case_ids=["F16_04_T2S1_G1"])
        with self.assertRaises(SealGateError):
            select_benchmark_cases(
                self.cases,
                allow_unseen_t2_s1=True,
                formal_t17_unseal=False,
                requested_case_ids=["F16_04_T2S1_G1"],
            )

        # Only BOTH flags together return all 16 cases
        all_16, skipped_none = select_benchmark_cases(
            self.cases, allow_unseen_t2_s1=True, formal_t17_unseal=True
        )
        self.assertEqual(len(all_16), 16)
        self.assertEqual(len(skipped_none), 0)

        # Adapter-level co-activation barrier for T2 + S1 / S1_r8 / S1_r4
        for s1_key in ("S1", "S1_r8", "S1_r4"):
            with self.assertRaises(SealGateError):
                validate_slot_scales({"C0": 1.0, "T2": 0.45, s1_key: 0.35}, unseal_authorized=False)
            # With dual unseal authorized and sum <= 1.2, passes
            validate_slot_scales({"C0": 1.0, "T2": 0.45, s1_key: 0.35}, unseal_authorized=True)

        # CLI single-flag check returns exit code 2
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "evaluation" / "run_5way_benchmark.py"),
                "--arm",
                "A",
                "--dry-plan",
                "--allow-unseen-t2-s1",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 2, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("SEAL_GATE_BLOCKED", proc.stderr)

        # CLI sealed default --dry-plan succeeds with 12 selected and 4 skipped
        proc_ok = subprocess.run(
            [
                sys.executable,
                str(ROOT / "evaluation" / "run_5way_benchmark.py"),
                "--arm",
                "A",
                "--dry-plan",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc_ok.returncode, 0, f"STDOUT:\n{proc_ok.stdout}\nSTDERR:\n{proc_ok.stderr}")
        plan = json.loads(proc_ok.stdout)
        self.assertFalse(plan["unseal_authorized"])
        self.assertEqual(plan["selected_count"], 12)
        self.assertEqual(plan["skipped_sealed_count"], 4)

    def test_scale_cap_and_mutual_exclusivity_guardrails(self) -> None:
        # Valid 2-axis T+S (<= 1.2)
        validate_slot_scales({"C0": 1.0, "T1": 0.60, "S1": 0.60}, unseal_authorized=False)
        # Exceeds 1.2 without R_deai
        with self.assertRaises(AdapterGuardrailError):
            validate_slot_scales({"C0": 1.0, "T1": 0.70, "S1": 0.60}, unseal_authorized=False)
        # Valid 3-axis with R_deai (<= 1.8)
        validate_slot_scales({"C0": 1.0, "T1": 0.45, "S1": 0.35, "R_deai": 0.75}, unseal_authorized=False)
        # Exceeds 1.8 with R_deai
        with self.assertRaises(AdapterGuardrailError):
            validate_slot_scales({"C0": 1.0, "T1": 0.65, "S1": 0.55, "R_deai": 0.70}, unseal_authorized=False)
        # Single slot > 1.5
        with self.assertRaises(AdapterGuardrailError):
            validate_slot_scales({"C0": 1.0, "T1": 1.6}, unseal_authorized=False)
        # Mutually exclusive T1 + T2, S1 + S2, J + T1
        with self.assertRaises(AdapterGuardrailError):
            validate_slot_scales({"C0": 1.0, "T1": 0.4, "T2": 0.4}, unseal_authorized=False)
        with self.assertRaises(AdapterGuardrailError):
            validate_slot_scales({"C0": 1.0, "S1": 0.4, "S2": 0.4}, unseal_authorized=False)
        with self.assertRaises(AdapterGuardrailError):
            validate_slot_scales({"C0": 1.0, "J": 0.6, "T1": 0.4}, unseal_authorized=False)


class TestLocalLlamaServerArmsAndGuardrails(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = load_inference_spec(DEFAULT_INFERENCE_SPEC_PATH)
        self.all_cases = load_ordered_benchmark_cases(DEFAULT_BENCHMARK_PATH)
        self.unsealed_cases, _ = select_benchmark_cases(self.all_cases)
        self.standard_adapters = [
            {"id": 0, "path": "/models/gguf_loras/C0_v1.gguf", "scale": 1.0},
            {"id": 1, "path": "/models/gguf_loras/T1_v1.gguf", "scale": 0.0},
            {"id": 2, "path": "/models/gguf_loras/T2_v1.gguf", "scale": 0.0},
            {"id": 3, "path": "/models/gguf_loras/S1_r8_v1.gguf", "scale": 0.0},
            {"id": 4, "path": "/models/gguf_loras/S2_v1.gguf", "scale": 0.0},
            {"id": 5, "path": "/models/gguf_loras/J_v1.gguf", "scale": 0.0},
        ]

    def test_missing_adapter_filename_rejected_before_any_post(self) -> None:
        incomplete = [a for a in self.standard_adapters if "J_v1.gguf" not in a["path"]]
        srv = _MockLlamaServer(incomplete).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                client = LlamaServerClient(srv.base_url)
                with self.assertRaises(AdapterGuardrailError):
                    run_local_llama_arm(
                        arm="J",
                        cases=self.unsealed_cases[:2],
                        all_cases_for_seed=self.all_cases,
                        spec=self.spec,
                        out_path=Path(tmp) / "J.jsonl",
                        client=client,
                        slot_filenames=DEFAULT_SLOT_FILENAMES,
                    )
                self.assertEqual(srv.get_lora_calls, 1)
                self.assertEqual(len(srv.post_lora_history), 0)
                self.assertEqual(len(srv.completion_history), 0)
        finally:
            srv.stop()

    def test_arms_p_j_a_full_slot_post_decoding_and_finally_zero_reset(self) -> None:
        srv = _MockLlamaServer(self.standard_adapters).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                client = LlamaServerClient(srv.base_url)
                subset = self.unsealed_cases[:3]  # T1×S1, T1×S2, T2×S2 (covers all 3 unsealed quadrants)

                seeds_by_arm: Dict[str, List[int]] = {}
                for arm in ("P", "J", "A"):
                    srv.post_lora_history.clear()
                    srv.completion_history.clear()
                    out_file = tmp_path / f"{arm}.jsonl"
                    res = run_local_llama_arm(
                        arm=arm,
                        cases=subset,
                        all_cases_for_seed=self.all_cases,
                        spec=self.spec,
                        out_path=out_file,
                        client=client,
                        slot_filenames=DEFAULT_SLOT_FILENAMES,
                        unseal_authorized=False,
                    )
                    self.assertEqual(res["generated_now"], 3)

                    # Expected POST calls: 1 initial zero + 3 per-case + 1 finally zero = 5
                    self.assertEqual(len(srv.post_lora_history), 5)
                    # Every POST must explicitly include ALL 6 loaded adapter IDs
                    for payload in srv.post_lora_history:
                        self.assertEqual([x["id"] for x in payload], [0, 1, 2, 3, 4, 5])

                    # Initial and final POSTs must reset ALL 6 slots to 0.0
                    self.assertTrue(all(x["scale"] == 0.0 for x in srv.post_lora_history[0]))
                    self.assertTrue(all(x["scale"] == 0.0 for x in srv.post_lora_history[-1]))

                    # Never co-activate T2 (id=2) and S1_r8 (id=3) on any POST
                    for payload in srv.post_lora_history:
                        sc = {x["id"]: x["scale"] for x in payload}
                        self.assertFalse(sc[2] > 0.0 and sc[3] > 0.0)

                    # Verify exact active slots per arm
                    if arm == "P":
                        for payload in srv.post_lora_history[1:-1]:
                            sc = {x["id"]: x["scale"] for x in payload}
                            self.assertEqual(sc, {0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0})
                    elif arm == "J":
                        for payload in srv.post_lora_history[1:-1]:
                            sc = {x["id"]: x["scale"] for x in payload}
                            self.assertEqual(sc, {0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 1.0})
                    elif arm == "A":
                        # Case 0: T1×S1 (ids 0,1,3); Case 1: T1×S2 (ids 0,1,4); Case 2: T2×S2 (ids 0,2,4)
                        sc0 = {x["id"]: x["scale"] for x in srv.post_lora_history[1]}
                        sc1 = {x["id"]: x["scale"] for x in srv.post_lora_history[2]}
                        sc2 = {x["id"]: x["scale"] for x in srv.post_lora_history[3]}
                        self.assertEqual(sc0, {0: 1.0, 1: 0.45, 2: 0.0, 3: 0.35, 4: 0.0, 5: 0.0})
                        self.assertEqual(sc1, {0: 1.0, 1: 0.45, 2: 0.0, 3: 0.0, 4: 0.35, 5: 0.0})
                        self.assertEqual(sc2, {0: 1.0, 1: 0.0, 2: 0.45, 3: 0.0, 4: 0.35, 5: 0.0})

                    # Verify locked inference_spec.yaml decoding payload on every /completion
                    arm_seeds: List[int] = []
                    for comp in srv.completion_history:
                        self.assertEqual(comp["n_predict"], 900)
                        self.assertAlmostEqual(comp["temperature"], 0.7)
                        self.assertAlmostEqual(comp["top_p"], 0.9)
                        self.assertEqual(comp["top_k"], 40)
                        self.assertAlmostEqual(comp["repeat_penalty"], 1.08)
                        self.assertFalse(comp["cache_prompt"])
                        self.assertIn("### 骨架", comp["stop"])
                        self.assertIn("【控制条件】", comp["stop"])
                        self.assertTrue(comp["prompt"].endswith("\n\n### 正文开始\n"))
                        arm_seeds.append(comp["seed"])
                    seeds_by_arm[arm] = arm_seeds

                # Strict paired seed alignment across P, J, A
                self.assertEqual(seeds_by_arm["P"], seeds_by_arm["J"])
                self.assertEqual(seeds_by_arm["J"], seeds_by_arm["A"])
        finally:
            srv.stop()

    def test_finally_zero_reset_on_midrun_failure_and_resume_safety(self) -> None:
        # Fail on completion #2, confirm finally still resets all slots to 0.0, then resume completes #2 & #3
        srv_fail = _MockLlamaServer(self.standard_adapters, fail_on_completion_call=2).start()
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "A.jsonl"
            subset = self.unsealed_cases[:3]
            try:
                with self.assertRaises(RuntimeError):
                    run_local_llama_arm(
                        arm="A",
                        cases=subset,
                        all_cases_for_seed=self.all_cases,
                        spec=self.spec,
                        out_path=out_file,
                        client=LlamaServerClient(srv_fail.base_url),
                        slot_filenames=DEFAULT_SLOT_FILENAMES,
                    )
                # Final POST must be all-zero reset despite mid-run exception
                self.assertTrue(all(x["scale"] == 0.0 for x in srv_fail.post_lora_history[-1]))
                lines_after_crash = [l for l in out_file.read_text(encoding="utf-8").splitlines() if l.strip()]
                self.assertEqual(len(lines_after_crash), 1)
            finally:
                srv_fail.stop()

            # Resume cleanly against healthy server: should generate only remaining 2 cases
            srv_ok = _MockLlamaServer(self.standard_adapters).start()
            try:
                res = run_local_llama_arm(
                    arm="A",
                    cases=subset,
                    all_cases_for_seed=self.all_cases,
                    spec=self.spec,
                    out_path=out_file,
                    client=LlamaServerClient(srv_ok.base_url),
                    slot_filenames=DEFAULT_SLOT_FILENAMES,
                    resume=True,
                )
                self.assertEqual(res["skipped_already_completed"], 1)
                self.assertEqual(res["generated_now"], 2)
                self.assertEqual(len(srv_ok.completion_history), 2)
                final_rows = [json.loads(l) for l in out_file.read_text(encoding="utf-8").splitlines() if l.strip()]
                self.assertEqual([r["case_id"] for r in final_rows], [c["case_id"] for c in subset])
            finally:
                srv_ok.stop()


class TestArmFArmBAndAblationRunnerCompatibility(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = load_inference_spec(DEFAULT_INFERENCE_SPEC_PATH)
        self.all_cases = load_ordered_benchmark_cases(DEFAULT_BENCHMARK_PATH)
        self.bench_map = {c["case_id"]: c for c in self.all_cases}
        self.unsealed_cases, _ = select_benchmark_cases(self.all_cases)

    def _stage_mock_manifests(self, stage_root: Path, bad_t1_sha: bool = False) -> Dict[str, Path]:
        manifests = build_mock_demo_manifests(
            slots=("C0", "T1", "T2", "S1", "S2"),
            base_model=self.spec.base_model_hf_id,
            base_revision=self.spec.base_revision_sha,
            parent_mode="base_plus_frozen_c0",
        )
        mapping: Dict[str, Path] = {}
        for m in manifests:
            logical = m["slot"]
            m_copy = dict(m)
            # Simulate real S1_r8 manifest declaring slot="S1_r8" to verify logical->actual slot mapping
            if logical == "S1":
                m_copy["slot"] = "S1_r8"
                m_copy["adapter_id"] = "S1_r8_v1_mock"
            if bad_t1_sha and logical == "T1":
                m_copy["c0_adapter_sha1"] = "MISMATCHED_SHA1_VALUE"
            slot_dir = stage_root / logical
            slot_dir.mkdir(parents=True, exist_ok=True)
            (slot_dir / "lora_manifest.json").write_text(
                json.dumps(m_copy, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            mapping[logical] = slot_dir
        return mapping

    def test_arm_f_export_import_seal_and_validate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            prompt_file = tmp_path / "F_prompts.jsonl"
            exp = export_arm_f_prompts(
                cases=self.unsealed_cases,
                all_cases_for_seed=self.all_cases,
                spec=self.spec,
                out_path=prompt_file,
                unseal_authorized=False,
            )
            self.assertEqual(exp["exported_prompts"], 12)
            prompt_rows = [json.loads(l) for l in prompt_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(prompt_rows), 12)
            self.assertTrue(all(not r["sealed_zero_shot"] for r in prompt_rows))
            self.assertIn("硬性要求", prompt_rows[0]["system_prompt"])

            # Import containing a sealed T2×S1 case MUST be refused without dual-flag unseal
            raw_leaked = tmp_path / "raw_leaked.jsonl"
            raw_leaked.write_text(
                json.dumps({"case_id": "F16_04_T2S1_G1", "response": "偷跑封存正文"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(SealGateError):
                import_arm_f_responses(
                    raw_path=raw_leaked,
                    benchmark_cases=self.bench_map,
                    spec=self.spec,
                    out_path=tmp_path / "F_leaked.jsonl",
                    unseal_authorized=False,
                )

            # Valid 12-case import + validation
            raw_ok = tmp_path / "raw_ok.jsonl"
            raw_ok.write_text(
                "".join(
                    json.dumps(
                        {
                            "case_id": c["case_id"],
                            "response": f"这是一段符合 {c['quadrant']} 设定的旗舰基线测试正文，人物动作连贯、硬事实齐全，结尾干脆利落。",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                    for c in self.unsealed_cases
                ),
                encoding="utf-8",
            )
            out_f = tmp_path / "F.jsonl"
            imp = import_arm_f_responses(
                raw_path=raw_ok,
                benchmark_cases=self.bench_map,
                spec=self.spec,
                out_path=out_f,
                model_label="gemini_flagship_test",
                unseal_authorized=False,
            )
            self.assertEqual(imp["imported_now"], 12)

            val = validate_generated_outputs([str(out_f)], expected_arm="F")
            self.assertTrue(val["ok"], val["errors"])
            self.assertEqual(val["total_records"], 12)

    def test_arm_b_manifest_gate_and_mock_backend_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1) Mismatched C0 SHA must raise ManifestGateError BEFORE backend_factory is ever called
            bad_map = self._stage_mock_manifests(tmp_path / "stage_bad", bad_t1_sha=True)
            factory_called = False

            def _should_not_run(*args: Any, **kwargs: Any) -> Any:
                nonlocal factory_called
                factory_called = True
                return MockMultiBranchLogitsBackend()

            with self.assertRaises(ManifestGateError):
                run_arm_b_logits_fusion(
                    cases=self.unsealed_cases[:3],
                    all_cases_for_seed=self.all_cases,
                    spec=self.spec,
                    out_path=tmp_path / "B_bad.jsonl",
                    manifest_paths_by_slot=bad_map,
                    backend_factory=_should_not_run,
                )
            self.assertFalse(factory_called)

            # 2) Valid manifests + MockMultiBranchLogitsBackend runs cleanly and exports valid traces
            good_map = self._stage_mock_manifests(tmp_path / "stage_good", bad_t1_sha=False)
            trace_dir = tmp_path / "traces"
            out_b = tmp_path / "B.jsonl"

            def _mock_factory(
                q_manifests: List[Dict[str, Any]],
                q_adapter_paths: Dict[str, Path],
                parent_mode: str,
                quad: str,
            ) -> MockMultiBranchLogitsBackend:
                branch_slots = [str(m["slot"]) for m in q_manifests if m.get("slot") != "C0"]
                return MockMultiBranchLogitsBackend(branch_slots=branch_slots)

            res = run_arm_b_logits_fusion(
                cases=self.unsealed_cases,
                all_cases_for_seed=self.all_cases,
                spec=self.spec,
                out_path=out_b,
                manifest_paths_by_slot=good_map,
                trace_dir=trace_dir,
                max_tokens_override=64,
                backend_factory=_mock_factory,
            )
            self.assertEqual(res["generated_now"], 12)
            self.assertEqual(sorted(res["quadrants_run"]), ["T1×S1", "T1×S2", "T2×S2"])

            # Verify exported trace schema
            sample_trace = json.loads((trace_dir / "F16_01_T1S1_G1_B_trace.json").read_text(encoding="utf-8"))
            ok_schema, schema_errs = validate_trace_schema(sample_trace)
            self.assertTrue(ok_schema, schema_errs)

    def test_end_to_end_5way_jsonl_consumable_by_ablation_runner(self) -> None:
        adapters = [
            {"id": 0, "path": "/models/gguf_loras/C0_v1.gguf", "scale": 1.0},
            {"id": 1, "path": "/models/gguf_loras/T1_v1.gguf", "scale": 0.0},
            {"id": 2, "path": "/models/gguf_loras/T2_v1.gguf", "scale": 0.0},
            {"id": 3, "path": "/models/gguf_loras/S1_r8_v1.gguf", "scale": 0.0},
            {"id": 4, "path": "/models/gguf_loras/S2_v1.gguf", "scale": 0.0},
            {"id": 5, "path": "/models/gguf_loras/J_v1.gguf", "scale": 0.0},
        ]
        srv = _MockLlamaServer(adapters).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                inputs_dir = tmp_path / "five_way_outputs"
                inputs_dir.mkdir()

                # Arm F via import
                raw_f = tmp_path / "raw_f.jsonl"
                raw_f.write_text(
                    "".join(
                        json.dumps(
                            {
                                "case_id": c["case_id"],
                                "text": "石街湿气渗过靴底，主角取出凭据与银币按规矩当场核对，几番交锋后如约收妥物件转身离去。",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                        for c in self.unsealed_cases
                    ),
                    encoding="utf-8",
                )
                import_arm_f_responses(
                    raw_path=raw_f,
                    benchmark_cases=self.bench_map,
                    spec=self.spec,
                    out_path=inputs_dir / "F.jsonl",
                    unseal_authorized=False,
                )

                # Arms P, J, A via Mock llama-server
                client = LlamaServerClient(srv.base_url)
                for arm in ("P", "J", "A"):
                    run_local_llama_arm(
                        arm=arm,
                        cases=self.unsealed_cases,
                        all_cases_for_seed=self.all_cases,
                        spec=self.spec,
                        out_path=inputs_dir / f"{arm}.jsonl",
                        client=client,
                        slot_filenames=DEFAULT_SLOT_FILENAMES,
                        unseal_authorized=False,
                    )

                # Arm B via Mock LogitsFusionEngine backend
                good_map = self._stage_mock_manifests(tmp_path / "stage_b")
                run_arm_b_logits_fusion(
                    cases=self.unsealed_cases,
                    all_cases_for_seed=self.all_cases,
                    spec=self.spec,
                    out_path=inputs_dir / "B.jsonl",
                    manifest_paths_by_slot=good_map,
                    max_tokens_override=64,
                    backend_factory=lambda qm, _p, _pm, _q: MockMultiBranchLogitsBackend(
                        branch_slots=[str(m["slot"]) for m in qm if m.get("slot") != "C0"]
                    ),
                )

                # Validate entire 5-way directory
                val = validate_generated_outputs([str(inputs_dir)], allow_unseen_t2_s1=False, formal_t17_unseal=False)
                self.assertTrue(val["ok"], val["errors"])
                self.assertEqual(val["total_records"], 60)
                self.assertEqual(val["methods"], ["A", "B", "F", "J", "P"])

                # Feed directly into evaluation/ablation_runner.py --inputs <dir> --pack-blind
                trial_dir = tmp_path / "ablation_out"
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "evaluation" / "ablation_runner.py"),
                        "--inputs",
                        str(inputs_dir),
                        "--pack-blind",
                        "--out-dir",
                        str(trial_dir),
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
                self.assertIn("[ABLATION_OK]", proc.stdout)

                summary = json.loads((trial_dir / "ablation_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["total_evaluations"], 60)
                self.assertEqual(summary["n_unique_cases"], 12)
                self.assertEqual(summary["methods"], ["F", "P", "J", "A", "B"])

                pack = json.loads((trial_dir / "blind_eval_pack.json").read_text(encoding="utf-8"))
                key = json.loads((trial_dir / "unblind_key.json").read_text(encoding="utf-8"))
                self.assertEqual(pack["num_items"], 12)
                self.assertEqual(pack["pack_id"], key["pack_id"])
        finally:
            srv.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
