#!/usr/bin/env python3
"""
T13 做法 B：逐词 Logits 融合与每字模块贡献度追踪引擎 (hotswap_engine/logits_fusion_engine.py)

落实项目计划书 v2.2 §4.4 与 v2.3 三轴正交架构（C0 + T 题材 + S 风味 + R_deai 去 AI 味）：
1. 挂载前硬门禁：强制复用 `manifest_validator.validate_adapter_stack`，在任何融合推理前核验
   `base_model`、`base_revision`、`template_version`、`C0` 指纹哈希、双挂 C0 红线、互斥槽位、
   倍率安全边界及 `T2×S1` 封存未见组合告警；
2. 两种标准 Logits 融合公式（纯 Python 序列与 `torch.Tensor` 双向无缝适配）：
   - `delta_residual`（推荐默认，三轴正交残差叠加）：
     `z_fused = z_C0 + sum(w_k * (z_k - z_C0))`
   - `convex_linear`（传统加权平均对照）：
     `z_fused = sum(w_k * z_k) / sum(w_k)`
   支持任意分支子集与动态倍率调度（例如按对话 / 叙述状态自动调节 `w_S`、`w_R`）；
3. 逐词贡献度归因与可复核 Trace（`trace_schema_version = "v2.3-token-trace-1.0"`）：
   每步记录选中 token、全词表概率、后过滤采样概率、香农熵、次选分差、各分支加权残差与
   归一化贡献占比 `contrib_share`、留一法关停概率变化 `prob_lift`、主导模块 `dominant_module`
   及 `top5_candidates`（含融合概率与各模块原始概率），直接对接 T14 / T18 网页回放器；
4. 真实运行时后端 `PeftMultiBranchLogitsBackend`（单一 4-bit 冻结基座 + PEFT 多适配器切换 +
   独立/共享 KV Cache 策略）与零外部依赖 `MockMultiBranchLogitsBackend` / `--mock-demo`。
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
import random
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

# 兼容脚本直接运行与包导入两种路径
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    from .manifest_validator import load_manifest, validate_adapter_stack
except ImportError:  # pragma: no cover - script execution fallback
    from manifest_validator import load_manifest, validate_adapter_stack


# ---------------------------------------------------------------------------
# 全局常量与 Schema 版本
# ---------------------------------------------------------------------------

TRACE_SCHEMA_VERSION = "v2.3-token-trace-1.0"
DEFAULT_BASE_MODEL = "Qwen/Qwen3-8B-Base"
DEFAULT_BASE_REVISION = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
DEFAULT_TEMPLATE_VERSION = "v2.2-neutral-skeleton-1.0"
SUPPORTED_FUSION_MODES = ("delta_residual", "convex_linear")
SUPPORTED_KV_CACHE_MODES = (
    "per_branch_isolated",
    "shared_c0_prefix_approx",
    "no_cache_full_prefix",
)

# 槽位分类辅助常量（用于动态调度与元信息归类）
GENRE_SLOTS = ("T1", "T2")
STYLE_SLOTS = ("S1", "S1_r4", "S1_r8", "S2")
DEAI_SLOTS = ("R_deai",)

# 延迟探测 torch，确保纯 Python 环境（无 torch）零报错导入
try:  # pragma: no cover - depends on runtime environment
    import torch as _TORCH  # type: ignore[import-not-found]
except ImportError:
    _TORCH = None


# ---------------------------------------------------------------------------
# 自定义异常
# ---------------------------------------------------------------------------

class ManifestGateError(ValueError):
    """挂载前清单硬门禁拦截异常。"""

    def __init__(self, message: str, validation_report: Dict[str, Any]) -> None:
        super().__init__(message)
        self.validation_report = validation_report
        self.diffs: List[str] = list(validation_report.get("diffs", []))
        self.warnings: List[str] = list(validation_report.get("warnings", []))
        self.fallback_action: str = str(validation_report.get("fallback_action", "reject_and_stay_on_base"))


class MissingRuntimeDependencyError(ImportError):
    """缺少 PyTorch / Transformers / PEFT 真实推理依赖时的优雅报错。"""

    def __init__(self, missing_packages: Sequence[str], detail: str = "") -> None:
        self.missing_packages = tuple(missing_packages)
        pkg_str = ", ".join(self.missing_packages)
        msg = (
            f"真实多适配器后端 `PeftMultiBranchLogitsBackend` 缺少运行时依赖：{pkg_str}。"
            f"\n请在具备 GPU/PyTorch 的环境中安装：pip install torch transformers peft bitsandbytes accelerate"
            f"\n（提示：纯 Python 数值融合核心与 `--mock-demo` 无需上述依赖，可直接在当前环境运行。）"
        )
        if detail:
            msg = f"{msg}\n底层错误：{detail}"
        super().__init__(msg)


# ---------------------------------------------------------------------------
# 内部张量/序列鸭子类型工具
# ---------------------------------------------------------------------------

def _is_torch_tensor(x: Any) -> bool:
    return _TORCH is not None and isinstance(x, _TORCH.Tensor)


def _is_tensor_like(x: Any) -> bool:
    """识别 torch.Tensor 或具备基础张量协议（shape + tolist + clone/arithmetic）的对象。"""
    if _is_torch_tensor(x):
        return True
    return hasattr(x, "shape") and hasattr(x, "tolist") and not isinstance(x, (list, tuple, bytes, str))


def _to_float_list(vec: Any) -> List[float]:
    if _is_torch_tensor(vec):
        t = vec.detach().float().cpu()
        if t.ndim == 2 and t.shape[0] == 1:
            t = t[0]
        if t.ndim != 1:
            raise ValueError(f"期望一维 logits 向量（或 [1, V]），实际形状为 {tuple(t.shape)}")
        return [float(v) for v in t.tolist()]
    if _is_tensor_like(vec):
        raw = vec.tolist()
        if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], list):
            raw = raw[0]
        return [float(v) for v in raw]
    return [float(v) for v in vec]


def _check_branch_weights(branch_names: Iterable[str], weights: Mapping[str, float], allow_c0: bool = True) -> None:
    known = set(branch_names)
    if allow_c0:
        known.add("C0")
    unknown = [k for k in weights.keys() if k not in known]
    if unknown:
        raise ValueError(f"权重字典包含未挂载的分支名称：{unknown}（当前可用分支：{sorted(known)}）")


# ---------------------------------------------------------------------------
# 两种标准 Logits 融合纯数值函数（Python list/array 与 torch.Tensor 无缝适配）
# ---------------------------------------------------------------------------

def fuse_logits_delta_residual(
    z_c0: Any,
    branch_logits: Mapping[str, Any],
    weights: Mapping[str, float],
) -> Any:
    """
    做法 B 推荐默认公式（三轴正交残差叠加）：
        z_fused = z_C0 + sum_{k != C0} w_k * (z_k - z_C0)

    特性：
    - 支持 `T1/T2`、`S1/S2`、`R_deai` 任意子集；
    - 当全部非 C0 权重为 0 时，精确退化为 `z_C0`；
    - 当仅单一分支 `w_k = 1.0` 且其余为 0 时，精确等于 `z_k`；
    - 满足对任意分支常数整体平移不变性（softmax 分布与候选分差恒定）；
    - 无缝支持 `torch.Tensor`、鸭子类型张量及 Python `list` / `tuple` / `array`。
    """
    _check_branch_weights(branch_logits.keys(), weights, allow_c0=True)

    if _is_torch_tensor(z_c0):
        z0 = z_c0.float()
        fused = z0.clone()
        for name, z_k in branch_logits.items():
            if name == "C0":
                continue
            w = float(weights.get(name, 0.0))
            if w == 0.0:
                continue
            if not _is_torch_tensor(z_k):
                z_k = _TORCH.as_tensor(z_k, dtype=z0.dtype, device=z0.device)
            else:
                z_k = z_k.to(dtype=z0.dtype, device=z0.device)
            if z_k.shape != z0.shape:
                raise ValueError(f"分支 {name} logits 形状 {tuple(z_k.shape)} 与 C0 {tuple(z0.shape)} 不一致")
            fused = fused + w * (z_k - z0)
        return fused

    if _is_tensor_like(z_c0):
        fused = z_c0.clone() if hasattr(z_c0, "clone") else z_c0 * 1.0
        for name, z_k in branch_logits.items():
            if name == "C0":
                continue
            w = float(weights.get(name, 0.0))
            if w == 0.0:
                continue
            if z_k.shape != z_c0.shape:
                raise ValueError(f"分支 {name} logits 形状 {z_k.shape} 与 C0 {z_c0.shape} 不一致")
            fused = fused + (z_k - z_c0) * w
        return fused

    z0_list = _to_float_list(z_c0)
    vocab_size = len(z0_list)
    if vocab_size == 0:
        raise ValueError("z_c0 logits 不能为空")

    fused_list = list(z0_list)
    for name, z_k in branch_logits.items():
        if name == "C0":
            continue
        w = float(weights.get(name, 0.0))
        if w == 0.0:
            continue
        zk_list = _to_float_list(z_k)
        if len(zk_list) != vocab_size:
            raise ValueError(f"分支 {name} 词表维度 {len(zk_list)} 与 C0 {vocab_size} 不一致")
        for i in range(vocab_size):
            fused_list[i] += w * (zk_list[i] - z0_list[i])
    return fused_list


def fuse_logits_convex_linear(
    branch_logits: Mapping[str, Any],
    weights: Mapping[str, float],
) -> Any:
    """
    传统凸加权平均对照公式：
        z_fused = sum(w_k * z_k) / sum(w_k)

    要求：
    - 至少包含一个非零正权重，且不允许负权重；
    - 同样满足对任意分支常数平移后的 softmax 不变性；
    - 无缝支持 `torch.Tensor`、鸭子类型张量及 Python `list` / `tuple` / `array`。
    """
    if not branch_logits:
        raise ValueError("convex_linear 融合要求 branch_logits 非空")
    _check_branch_weights(branch_logits.keys(), weights, allow_c0=False)

    active_items: List[Tuple[str, Any, float]] = []
    weight_sum = 0.0
    for name, z_k in branch_logits.items():
        w = float(weights.get(name, 0.0))
        if w < 0.0:
            raise ValueError(f"convex_linear 不允许负权重：{name}={w}")
        if w > 0.0:
            active_items.append((name, z_k, w))
            weight_sum += w

    if weight_sum <= 0.0 or not active_items:
        raise ValueError("convex_linear 权重总和必须大于 0")

    first_name, first_vec, first_w = active_items[0]

    if _is_torch_tensor(first_vec):
        base_t = first_vec.float()
        acc = base_t * (first_w / weight_sum)
        for name, z_k, w in active_items[1:]:
            if not _is_torch_tensor(z_k):
                z_k = _TORCH.as_tensor(z_k, dtype=base_t.dtype, device=base_t.device)
            else:
                z_k = z_k.to(dtype=base_t.dtype, device=base_t.device)
            if z_k.shape != base_t.shape:
                raise ValueError(f"分支 {name} logits 形状 {tuple(z_k.shape)} 与 {first_name} {tuple(base_t.shape)} 不一致")
            acc = acc + z_k * (w / weight_sum)
        return acc

    if _is_tensor_like(first_vec):
        acc = first_vec * (first_w / weight_sum)
        for name, z_k, w in active_items[1:]:
            if z_k.shape != first_vec.shape:
                raise ValueError(f"分支 {name} logits 形状 {z_k.shape} 与 {first_name} {first_vec.shape} 不一致")
            acc = acc + z_k * (w / weight_sum)
        return acc

    first_list = _to_float_list(first_vec)
    vocab_size = len(first_list)
    if vocab_size == 0:
        raise ValueError("logits 向量不能为空")

    inv_sum = 1.0 / weight_sum
    acc_list = [v * first_w * inv_sum for v in first_list]
    for name, z_k, w in active_items[1:]:
        zk_list = _to_float_list(z_k)
        if len(zk_list) != vocab_size:
            raise ValueError(f"分支 {name} 词表维度 {len(zk_list)} 与 {first_name} {vocab_size} 不一致")
        scale = w * inv_sum
        for i in range(vocab_size):
            acc_list[i] += zk_list[i] * scale
    return acc_list


def fuse_logits(
    z_c0: Any,
    branch_logits: Mapping[str, Any],
    weights: Mapping[str, float],
    mode: str = "delta_residual",
) -> Any:
    """
    统一 Logits 融合入口。

    - `mode == "delta_residual"`：以 `z_c0` 为基准叠加各分支加权残差；
    - `mode == "convex_linear"`：自动将 `C0`（默认权重 `weights.get("C0", 1.0)`）
      与各分支合并后做凸加权平均，当其余分支权重全为 0 时同样严格退化为纯 `C0`。
    """
    if mode == "delta_residual":
        return fuse_logits_delta_residual(z_c0=z_c0, branch_logits=branch_logits, weights=weights)
    if mode == "convex_linear":
        all_logits: Dict[str, Any] = {"C0": z_c0}
        all_logits.update(branch_logits)
        all_weights: Dict[str, float] = {"C0": float(weights.get("C0", 1.0))}
        for k, v in weights.items():
            if k != "C0":
                all_weights[k] = float(v)
        return fuse_logits_convex_linear(branch_logits=all_logits, weights=all_weights)
    raise ValueError(f"不支持的融合模式：{mode!r}，可选：{SUPPORTED_FUSION_MODES}")


# ---------------------------------------------------------------------------
# 概率分布、熵、重复惩罚与温度/Top-K/Top-P 采样核心（纯 Python + Torch 快速路径）
# ---------------------------------------------------------------------------

def softmax_logits(logits: Any, temperature: float = 1.0) -> Any:
    """数值稳定的全词表 softmax（支持 Python list 与 torch.Tensor）。"""
    if temperature <= 0.0:
        raise ValueError(f"softmax temperature 必须大于 0，收到 {temperature}")
    if _is_torch_tensor(logits):
        t = logits.float()
        if temperature != 1.0:
            t = t / float(temperature)
        return _TORCH.softmax(t, dim=-1)

    vals = _to_float_list(logits)
    if not vals:
        raise ValueError("logits 不能为空")
    inv_t = 1.0 / float(temperature)
    scaled = [v * inv_t for v in vals]
    m = max(scaled)
    exps = [math.exp(v - m) for v in scaled]
    s = sum(exps)
    if s <= 0.0 or not math.isfinite(s):
        raise ValueError("softmax 归一化分母异常")
    return [e / s for e in exps]


def compute_entropy(probs: Any) -> float:
    """计算自然底数（nats）香农熵 H(p) = -sum(p * log(p))。"""
    if _is_torch_tensor(probs):
        p = probs.float()
        p_safe = p.clamp(min=1e-12)
        ent = -(p * _TORCH.log(p_safe)).sum(dim=-1)
        return float(ent.item())

    ent_val = 0.0
    for p in probs:
        pf = float(p)
        if pf > 1e-15:
            ent_val -= pf * math.log(pf)
    return max(0.0, ent_val)


def apply_repetition_penalty(
    logits: Any,
    seen_token_ids: Iterable[int],
    penalty: float = 1.0,
) -> Any:
    """
    标准 HuggingFace Repetition Penalty：
    对已出现过的 token_id，若 logit > 0 则除以 penalty，否则乘以 penalty。
    """
    if penalty <= 0.0:
        raise ValueError(f"repetition_penalty 必须大于 0，收到 {penalty}")
    unique_ids = set(int(tid) for tid in seen_token_ids)

    if _is_torch_tensor(logits):
        out = logits.float().clone()
        if penalty == 1.0 or not unique_ids:
            return out
        vocab_size = out.shape[-1]
        valid_ids = [tid for tid in unique_ids if 0 <= tid < vocab_size]
        if not valid_ids:
            return out
        idx = _TORCH.tensor(valid_ids, dtype=_TORCH.long, device=out.device)
        vals = out.index_select(-1, idx)
        penalized = _TORCH.where(vals > 0, vals / penalty, vals * penalty)
        out.index_copy_(-1, idx, penalized)
        return out

    out_list = _to_float_list(logits)
    if penalty == 1.0 or not unique_ids:
        return out_list
    vocab_size = len(out_list)
    for tid in unique_ids:
        if 0 <= tid < vocab_size:
            v = out_list[tid]
            out_list[tid] = (v / penalty) if v > 0.0 else (v * penalty)
    return out_list


def _filter_and_renormalize_probs_python(
    logits: List[float],
    temperature: float,
    top_k: int,
    top_p: float,
) -> List[float]:
    vocab_size = len(logits)
    if vocab_size == 0:
        raise ValueError("logits 不能为空")

    # 1. 温度缩放
    inv_t = 1.0 / float(temperature)
    scaled = [v * inv_t for v in logits]

    # 2. 按分数降序排列（稳定排序：分数相同时保持低 token_id 优先）
    ranked = sorted(range(vocab_size), key=lambda i: (-scaled[i], i))

    # 3. Top-K 截断
    if top_k and 0 < top_k < vocab_size:
        ranked = ranked[:top_k]

    # 4. 在候选集合上计算 softmax 并执行 Top-P (nucleus) 截断
    max_s = scaled[ranked[0]]
    exps = [math.exp(scaled[i] - max_s) for i in ranked]
    total_exp = sum(exps)
    ranked_probs = [e / total_exp for e in exps]

    if 0.0 < top_p < 1.0:
        keep_count = 1
        cumsum = ranked_probs[0]
        for idx in range(1, len(ranked)):
            if cumsum >= top_p:
                break
            cumsum += ranked_probs[idx]
            keep_count += 1
        ranked = ranked[:keep_count]
        ranked_probs = ranked_probs[:keep_count]
        renorm = sum(ranked_probs)
        ranked_probs = [p / renorm for p in ranked_probs]

    full_probs = [0.0] * vocab_size
    for tid, p in zip(ranked, ranked_probs):
        full_probs[tid] = p
    return full_probs


def _filter_and_renormalize_probs_torch(
    logits: Any,
    temperature: float,
    top_k: int,
    top_p: float,
) -> Any:
    t = logits.float()
    if t.ndim == 2 and t.shape[0] == 1:
        t = t[0]
    vocab_size = t.shape[-1]
    scaled = t / float(temperature)

    if top_k and 0 < top_k < vocab_size:
        top_vals, top_idx = _TORCH.topk(scaled, k=top_k, largest=True, sorted=True)
        filtered = _TORCH.full_like(scaled, float("-inf"))
        filtered.scatter_(0, top_idx, top_vals)
        scaled = filtered

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = _TORCH.sort(scaled, descending=True)
        sorted_probs = _TORCH.softmax(sorted_logits, dim=-1)
        cumulative_probs = _TORCH.cumsum(sorted_probs, dim=-1)
        remove_mask = cumulative_probs > top_p
        # 保留首个跨越 top_p 阈值的词元，且至少保留 rank-1
        remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False
        indices_to_remove = sorted_indices[remove_mask]
        scaled = scaled.clone()
        scaled[indices_to_remove] = float("-inf")

    return _TORCH.softmax(scaled, dim=-1)


def filter_top_k_top_p(
    logits: Any,
    top_k: int = 0,
    top_p: float = 1.0,
    temperature: float = 1.0,
) -> Any:
    """对 logits 执行温度缩放 + top_k + top_p 过滤并返回重归一化后的采样分布。"""
    if temperature <= 0.0:
        raise ValueError(f"temperature 必须大于 0，收到 {temperature}")
    if top_p <= 0.0 or top_p > 1.0:
        raise ValueError(f"top_p 必须落在 (0.0, 1.0]，收到 {top_p}")
    if top_k < 0:
        raise ValueError(f"top_k 不能为负，收到 {top_k}")
    if _is_torch_tensor(logits):
        return _filter_and_renormalize_probs_torch(logits, temperature, top_k, top_p)
    return _filter_and_renormalize_probs_python(_to_float_list(logits), temperature, top_k, top_p)


def sample_next_token(
    logits: Any,
    seen_token_ids: Iterable[int] = (),
    do_sample: bool = True,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 40,
    repetition_penalty: float = 1.08,
    rng: Optional[random.Random] = None,
) -> Tuple[int, float, Any]:
    """
    执行重复惩罚 + 贪婪/核采样，返回 `(token_id, sampling_prob, filtered_probs)`。

    - 使用独立 `random.Random` 实例完成随机抽取，不污染全局随机状态，确保跨运行确定性；
    - 当 `do_sample=False` 或 `temperature <= 0.0` 时严格退化为贪婪 argmax。
    """
    penalized = apply_repetition_penalty(logits, seen_token_ids, penalty=repetition_penalty)

    if (not do_sample) or temperature <= 0.0:
        pre_probs = softmax_logits(penalized, temperature=1.0)
        if _is_torch_tensor(penalized):
            t = penalized[0] if penalized.ndim == 2 else penalized
            chosen_id = int(_TORCH.argmax(t, dim=-1).item())
            p_vec = pre_probs[0] if pre_probs.ndim == 2 else pre_probs
            return chosen_id, float(p_vec[chosen_id].item()), pre_probs
        vals = _to_float_list(penalized)
        # argmax（平票时取最小 token_id）
        best_id = 0
        best_val = vals[0]
        for idx in range(1, len(vals)):
            if vals[idx] > best_val:
                best_val = vals[idx]
                best_id = idx
        return best_id, float(pre_probs[best_id]), pre_probs

    filtered_probs = filter_top_k_top_p(
        penalized,
        top_k=top_k,
        top_p=top_p,
        temperature=temperature,
    )
    gen = rng if rng is not None else random.Random(42)
    u = gen.random()

    if _is_torch_tensor(filtered_probs):
        p_t = filtered_probs[0] if filtered_probs.ndim == 2 else filtered_probs
        nz_idx = _TORCH.nonzero(p_t > 0.0, as_tuple=False).squeeze(-1)
        nz_probs = p_t.index_select(0, nz_idx).cpu().tolist()
        nz_ids = nz_idx.cpu().tolist()
        acc = 0.0
        chosen_id = int(nz_ids[-1])
        chosen_p = float(nz_probs[-1])
        for tid, prob in zip(nz_ids, nz_probs):
            acc += float(prob)
            if u <= acc:
                chosen_id = int(tid)
                chosen_p = float(prob)
                break
        return chosen_id, chosen_p, filtered_probs

    acc = 0.0
    last_nonzero_id = 0
    last_nonzero_p = 0.0
    for tid, prob in enumerate(filtered_probs):
        if prob <= 0.0:
            continue
        last_nonzero_id = tid
        last_nonzero_p = prob
        acc += prob
        if u <= acc:
            return tid, float(prob), filtered_probs
    return last_nonzero_id, float(last_nonzero_p), filtered_probs


# ---------------------------------------------------------------------------
# 解码配置与动态倍率调度器
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class DecodingConfig:
    """对齐 `configs/inference_spec.yaml` 的统一解码参数配置。"""

    do_sample: bool = True
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    repetition_penalty: float = 1.08
    max_new_tokens: int = 128
    seed: int = 42
    stop_strings: Tuple[str, ...] = ("### 骨架", "【控制条件】")
    eos_token_id: Optional[int] = 151643

    def to_dict(self) -> Dict[str, Any]:
        return {
            "do_sample": self.do_sample,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
            "max_new_tokens": self.max_new_tokens,
            "seed": self.seed,
            "stop_strings": list(self.stop_strings),
            "eos_token_id": self.eos_token_id,
        }


def detect_dialogue_state(text: str) -> bool:
    """
    增量判定当前文本光标是否处于对白引号内部（支持中文“”/「」/『』及英文双引号）。
    """
    stack: List[str] = []
    open_to_close = {"“": "”", "「": "」", "『": "』"}
    close_chars = set(open_to_close.values())
    ascii_quote_open = False

    for ch in text:
        if ch in open_to_close:
            stack.append(open_to_close[ch])
        elif ch in close_chars:
            if stack and stack[-1] == ch:
                stack.pop()
            elif ch in stack:
                # 容错：回弹至最近匹配的左引号
                while stack and stack[-1] != ch:
                    stack.pop()
                if stack:
                    stack.pop()
        elif ch == '"':
            ascii_quote_open = not ascii_quote_open

    return bool(stack) or ascii_quote_open


class BaseWeightScheduler(ABC):
    """动态倍率调度器基类：按生成步数与叙事/对白上下文返回当前步有效分支倍率。"""

    @abstractmethod
    def resolve(
        self,
        step: int,
        generated_text: str,
        base_weights: Mapping[str, float],
        prompt_text: str = "",
    ) -> Tuple[str, Dict[str, float]]:
        """返回 `(context_state, effective_weights)`。"""

    @abstractmethod
    def describe(self) -> Dict[str, Any]:
        """返回可序列化的调度器说明（写入 Trace JSON）。"""


class StaticWeightScheduler(BaseWeightScheduler):
    """固定静态倍率调度器（用于对照实验与回归验证）。"""

    def resolve(
        self,
        step: int,
        generated_text: str,
        base_weights: Mapping[str, float],
        prompt_text: str = "",
    ) -> Tuple[str, Dict[str, float]]:
        state = "dialogue" if detect_dialogue_state(generated_text) else "narration"
        return state, {k: float(v) for k, v in base_weights.items()}

    def describe(self) -> Dict[str, Any]:
        return {"type": "static"}


class DialogueNarrationWeightScheduler(BaseWeightScheduler):
    """
    对白 / 叙述状态动态倍率调度器：
    - 进入对白引号内部时，默认适度增强风格轴 `w_S`（突出声线与吐槽/冷峻口吻），略缓叙述向 `w_R`；
    - 回到叙述段落时，默认适度增强去 AI 味轴 `w_R`（压制书面过渡套词与机械介词）；
    - 可叠加自定义 `schedule_fn(step, generated_text, state, weights) -> Dict[str, float]`；
    - 所有输出权重强制钳位至安全范围 `[min_weight, max_weight]`（默认 `[0.0, 1.5]`）。
    """

    def __init__(
        self,
        dialogue_multipliers: Optional[Mapping[str, float]] = None,
        narration_multipliers: Optional[Mapping[str, float]] = None,
        min_weight: float = 0.0,
        max_weight: float = 1.5,
        schedule_fn: Optional[Callable[[int, str, str, Dict[str, float]], Dict[str, float]]] = None,
    ) -> None:
        self.dialogue_multipliers: Dict[str, float] = dict(
            dialogue_multipliers
            if dialogue_multipliers is not None
            else {"S1": 1.15, "S1_r4": 1.15, "S1_r8": 1.15, "S2": 1.15, "R_deai": 0.90, "T1": 0.95, "T2": 0.95}
        )
        self.narration_multipliers: Dict[str, float] = dict(
            narration_multipliers
            if narration_multipliers is not None
            else {"R_deai": 1.10, "T1": 1.05, "T2": 1.05, "S1": 0.95, "S1_r4": 0.95, "S1_r8": 0.95, "S2": 0.95}
        )
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.schedule_fn = schedule_fn

    def resolve(
        self,
        step: int,
        generated_text: str,
        base_weights: Mapping[str, float],
        prompt_text: str = "",
    ) -> Tuple[str, Dict[str, float]]:
        in_dialogue = detect_dialogue_state(generated_text)
        state = "dialogue" if in_dialogue else "narration"
        mult_map = self.dialogue_multipliers if in_dialogue else self.narration_multipliers

        effective: Dict[str, float] = {}
        for slot, base_w in base_weights.items():
            bw = float(base_w)
            if slot == "C0":
                effective[slot] = bw
                continue
            if bw == 0.0:
                # 零倍率槽位严格保持为 0，确保“全零退化为纯 C0”不被调度器破坏
                effective[slot] = 0.0
                continue
            scaled = bw * float(mult_map.get(slot, 1.0))
            effective[slot] = round(max(self.min_weight, min(self.max_weight, scaled)), 6)

        if self.schedule_fn is not None:
            custom = self.schedule_fn(step, generated_text, state, dict(effective))
            effective = {
                k: (
                    float(v)
                    if k == "C0"
                    else round(max(self.min_weight, min(self.max_weight, float(v))), 6)
                )
                for k, v in custom.items()
            }

        return state, effective

    def describe(self) -> Dict[str, Any]:
        return {
            "type": "dialogue_narration",
            "dialogue_multipliers": dict(self.dialogue_multipliers),
            "narration_multipliers": dict(self.narration_multipliers),
            "min_weight": self.min_weight,
            "max_weight": self.max_weight,
            "has_custom_hook": self.schedule_fn is not None,
        }


# ---------------------------------------------------------------------------
# 推理后端抽象接口
# ---------------------------------------------------------------------------

class BaseLogitsBackend(ABC):
    """做法 B 多分支下一词元 Logits 采集后端统一接口。"""

    @property
    @abstractmethod
    def branch_slots(self) -> List[str]:
        """返回不含锚点 `C0` 的活跃专项分支槽位列表（按固定顺序）。"""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """返回词表大小。"""

    @property
    @abstractmethod
    def eos_token_id(self) -> Optional[int]:
        """返回终止符 token_id。"""

    @abstractmethod
    def reset_and_prefill(self, prompt: str) -> List[int]:
        """重置内部状态并预填充 prompt，返回 prompt token_id 列表。"""

    @abstractmethod
    def collect_next_token_logits(self) -> Tuple[Any, Dict[str, Any]]:
        """
        返回当前步 `(z_c0, branch_logits_map)`：
        - `z_c0`：锚点 `C0` 的下一词元 logits（1D 序列或 1D `torch.Tensor`）；
        - `branch_logits_map`：每个专项分支（如 `T1`, `S1`, `R_deai`）对应的下一词元 logits。
        """

    @abstractmethod
    def commit_token(self, token_id: int) -> None:
        """在融合并采样出单个共享 token 后，将其同步追加到所有分支的上下文/缓存。"""

    @abstractmethod
    def decode_token(self, token_id: int) -> str:
        """将单个 token_id 反解为可读文本片段。"""

    def decode_tokens(self, token_ids: Sequence[int]) -> str:
        return "".join(self.decode_token(tid) for tid in token_ids)

    @property
    def backend_name(self) -> str:
        return self.__class__.__name__


# ---------------------------------------------------------------------------
# 真实 PyTorch / PEFT 多适配器运行时后端（单一 4-bit 冻结基座 + KV Cache 策略）
# ---------------------------------------------------------------------------

class PeftMultiBranchLogitsBackend(BaseLogitsBackend):
    """
    真实 PyTorch / Transformers / PEFT 多适配器逐词 Logits 采集后端。

    架构设计与显存/缓存策略说明（对齐 v2.2 §4.4）：
    1. **单一 4-bit 冻结基座复用**：
       全过程只在显存中加载一份 NF4 双量化冻结底座（~5.5 GB VRAM），通过 PEFT
       `load_adapter` 挂载全部 LoRA 权重（每支 r=8/16 仅 ~20–60 MB）。
    2. **两种父版本模式的精确分支激活**：
       - `merged_c0_base`：底座已内嵌 `C0`。采集 `C0` 时进入 `model.disable_adapter()`；
         采集分支 `k` 时调用 `model.set_adapter(k)`。
       - `base_plus_frozen_c0`：底座为原始 `Qwen3-8B-Base`，`C0` 作为独立冻结适配器挂载。
         采集 `C0` 时激活 `C0`；采集 `C0 + k` 分支时优先采用 PEFT 原生多活适配器
         `model.base_model.set_adapter(["C0", k])`，若旧版 PEFT 不支持列表激活，则自动在加载期
         通过 `add_weighted_adapter(["C0", k], [1.0, 1.0], combo_name, combination_type="linear")`
         合成只读组合句柄 `__c0_plus_{k}` 供单步前向。
    3. **KV Cache 策略权衡（`kv_cache_mode`）**：
       - `"per_branch_isolated"`（推荐默认，数值严格精确）：
         由于各 LoRA 分支改写了所有 Transformer 层的 `q/k/v/o` 投影，严格意义上各分支的
         `past_key_values` 彼此不同。因此每个分支维护一份独立 KV Cache；单步采样出共享
         `token_id` 后仅向各分支喂入 `[1, 1]` 新词元，与完整前缀重算误差控制在浮点容差内。
         在 8GB 显存（如 RTX 4060）上可开启 `offload_branch_kv_to_cpu=True`，仅在当前分支前向时
         将该分支 KV 移回 GPU，前向毕卸载回 pinned CPU RAM，峰值显存约等于单路推理。
       - `"shared_c0_prefix_approx"`（省显存近似策略）：
         仅用 `C0` 维护一份共享 KV Cache，各专项分支复用 `C0` 的历史 KV 并仅对当前末位词元执行
         带自身 LoRA 的前向计算。显著节省 `(N_branches - 1)` 份 KV 显存，但历史注意力键值为 `C0`
         近似值，仅适合显存极紧场景，并在 Trace 中如实标注为近似策略。
       - `"no_cache_full_prefix"`（基准核验模式）：
         每步关闭 `use_cache`，对完整序列重算各分支 logits，专用于 v2.2 §4.4 缓存一致性验收回归。
    """

    def __init__(
        self,
        base_model_id: str,
        adapter_paths: Mapping[str, Union[str, Path]],
        parent_mode: str = "base_plus_frozen_c0",
        base_revision: Optional[str] = DEFAULT_BASE_REVISION,
        load_in_4bit: bool = True,
        kv_cache_mode: str = "per_branch_isolated",
        offload_branch_kv_to_cpu: bool = False,
        device_map: str = "auto",
        torch_dtype: str = "bfloat16",
        auto_load: bool = True,
    ) -> None:
        if kv_cache_mode not in SUPPORTED_KV_CACHE_MODES:
            raise ValueError(f"不支持的 kv_cache_mode={kv_cache_mode!r}，可选：{SUPPORTED_KV_CACHE_MODES}")
        if parent_mode not in ("base_plus_frozen_c0", "merged_c0_base"):
            raise ValueError(f"不支持的 parent_mode={parent_mode!r}")

        self.base_model_id = base_model_id
        self.base_revision = base_revision
        self.adapter_paths: Dict[str, Path] = {k: Path(v) for k, v in adapter_paths.items()}
        self.parent_mode = parent_mode
        self.load_in_4bit = load_in_4bit
        self.kv_cache_mode = kv_cache_mode
        self.offload_branch_kv_to_cpu = offload_branch_kv_to_cpu
        self.device_map = device_map
        self.torch_dtype = torch_dtype

        self._branch_slots: List[str] = [k for k in self.adapter_paths.keys() if k != "C0"]
        if self.parent_mode == "base_plus_frozen_c0" and "C0" not in self.adapter_paths:
            raise ValueError("parent_mode=base_plus_frozen_c0 时必须在 adapter_paths 中提供 'C0' 路径")

        self.model: Any = None
        self.tokenizer: Any = None
        self._combo_adapter_names: Dict[str, str] = {}
        self._use_list_set_adapter: bool = False

        # 运行时生成状态
        self._token_ids: List[int] = []
        self._pending_input_ids: Any = None
        self._branch_kv_caches: Dict[str, Any] = {}
        self._shared_c0_kv: Any = None
        self._last_step_logits: Optional[Tuple[Any, Dict[str, Any]]] = None

        if auto_load:
            self.load()

    @staticmethod
    def check_runtime_dependencies(require_4bit: bool = False) -> Tuple[Any, Any, Any, Any]:
        """检查并返回 `(torch, AutoModelForCausalLM, AutoTokenizer, PeftModel)`，缺失时给出清晰报错。"""
        missing: List[str] = []
        detail_parts: List[str] = []
        torch_mod = None
        transformers_mod = None
        peft_mod = None

        try:
            import torch as _t  # type: ignore[import-not-found]
            torch_mod = _t
        except ImportError as exc:
            missing.append("torch")
            detail_parts.append(str(exc))

        try:
            import transformers as _tr  # type: ignore[import-not-found]
            transformers_mod = _tr
        except ImportError as exc:
            missing.append("transformers")
            detail_parts.append(str(exc))

        try:
            import peft as _pf  # type: ignore[import-not-found]
            peft_mod = _pf
        except ImportError as exc:
            missing.append("peft")
            detail_parts.append(str(exc))

        if require_4bit:
            try:
                import bitsandbytes  # type: ignore[import-not-found]  # noqa: F401
            except ImportError as exc:
                missing.append("bitsandbytes")
                detail_parts.append(str(exc))

        if missing:
            raise MissingRuntimeDependencyError(missing, detail="; ".join(detail_parts))

        return (
            torch_mod,
            transformers_mod.AutoModelForCausalLM,
            transformers_mod.AutoTokenizer,
            peft_mod.PeftModel,
        )

    def load(self) -> None:
        """加载单一 4-bit 冻结基座与全部 PEFT 适配器。"""
        torch_mod, AutoModelForCausalLM, AutoTokenizer, PeftModel = self.check_runtime_dependencies(
            require_4bit=self.load_in_4bit
        )
        dtype_map = {
            "bfloat16": torch_mod.bfloat16,
            "float16": torch_mod.float16,
            "float32": torch_mod.float32,
        }
        compute_dtype = dtype_map.get(self.torch_dtype, torch_mod.bfloat16)

        tok_kwargs: Dict[str, Any] = {"trust_remote_code": True}
        model_kwargs: Dict[str, Any] = {
            "device_map": self.device_map,
            "trust_remote_code": True,
        }
        if self.base_revision:
            tok_kwargs["revision"] = self.base_revision
            model_kwargs["revision"] = self.base_revision

        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig  # type: ignore[import-not-found]

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
        else:
            model_kwargs["torch_dtype"] = compute_dtype

        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_id, **tok_kwargs)
        base_model = AutoModelForCausalLM.from_pretrained(self.base_model_id, **model_kwargs)
        base_model.eval()

        # 挂载首批及后续全部 LoRA 适配器
        ordered_slots = (["C0"] if "C0" in self.adapter_paths else []) + list(self._branch_slots)
        if not ordered_slots:
            self.model = base_model
            return

        first_slot = ordered_slots[0]
        peft_model = PeftModel.from_pretrained(
            base_model,
            str(self.adapter_paths[first_slot]),
            adapter_name=first_slot,
            is_trainable=False,
        )
        for slot in ordered_slots[1:]:
            peft_model.load_adapter(
                str(self.adapter_paths[slot]),
                adapter_name=slot,
                is_trainable=False,
            )
        peft_model.eval()
        self.model = peft_model

        # 检测 base_plus_frozen_c0 下的双适配器同时激活能力
        if self.parent_mode == "base_plus_frozen_c0" and self._branch_slots:
            probe_branch = self._branch_slots[0]
            try:
                self.model.base_model.set_adapter(["C0", probe_branch])
                self._use_list_set_adapter = True
            except Exception:
                self._use_list_set_adapter = False
                for br in self._branch_slots:
                    combo_name = f"__c0_plus_{br}"
                    self.model.add_weighted_adapter(
                        adapters=["C0", br],
                        weights=[1.0, 1.0],
                        adapter_name=combo_name,
                        combination_type="linear",
                    )
                    self._combo_adapter_names[br] = combo_name

    @property
    def branch_slots(self) -> List[str]:
        return list(self._branch_slots)

    @property
    def vocab_size(self) -> int:
        if self.model is not None and hasattr(self.model, "config"):
            return int(self.model.config.vocab_size)
        if self.tokenizer is not None:
            return len(self.tokenizer)
        return 151669

    @property
    def eos_token_id(self) -> Optional[int]:
        if self.tokenizer is not None and self.tokenizer.eos_token_id is not None:
            return int(self.tokenizer.eos_token_id)
        return 151643

    def _model_device(self) -> Any:
        if hasattr(self.model, "device"):
            return self.model.device
        return next(self.model.parameters()).device

    @staticmethod
    def _move_kv_cache(kv: Any, device: Any) -> Any:
        """在 GPU 与 CPU 间迁移 legacy tuple KV Cache 或 HF DynamicCache。"""
        if kv is None:
            return None
        if hasattr(kv, "key_cache") and hasattr(kv, "value_cache"):
            # HuggingFace DynamicCache 原地搬运各层张量
            kv.key_cache = [t.to(device, non_blocking=True) for t in kv.key_cache]
            kv.value_cache = [t.to(device, non_blocking=True) for t in kv.value_cache]
            return kv
        if isinstance(kv, tuple):
            return tuple(
                tuple(t.to(device, non_blocking=True) for t in layer_kv)
                for layer_kv in kv
            )
        return kv

    def _forward_single_branch(self, slot_key: str, input_ids: Any, past_key_values: Any, use_cache: bool) -> Tuple[Any, Any]:
        torch_mod = _TORCH
        if torch_mod is None:
            raise MissingRuntimeDependencyError(["torch"])

        with torch_mod.inference_mode():
            if slot_key == "C0":
                if self.parent_mode == "merged_c0_base":
                    with self.model.disable_adapter():
                        outputs = self.model(
                            input_ids=input_ids,
                            past_key_values=past_key_values,
                            use_cache=use_cache,
                        )
                else:
                    self.model.set_adapter("C0")
                    outputs = self.model(
                        input_ids=input_ids,
                        past_key_values=past_key_values,
                        use_cache=use_cache,
                    )
            else:
                if self.parent_mode == "merged_c0_base":
                    self.model.set_adapter(slot_key)
                elif self._use_list_set_adapter:
                    self.model.base_model.set_adapter(["C0", slot_key])
                else:
                    self.model.set_adapter(self._combo_adapter_names[slot_key])
                outputs = self.model(
                    input_ids=input_ids,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                )

            next_logits = outputs.logits[0, -1, :].detach().float()
            next_kv = outputs.past_key_values if use_cache else None
            return next_logits, next_kv

    def reset_and_prefill(self, prompt: str) -> List[int]:
        if self.model is None or self.tokenizer is None:
            self.load()
        torch_mod = _TORCH
        if torch_mod is None:
            raise MissingRuntimeDependencyError(["torch"])

        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        prompt_ids_tensor = encoded["input_ids"].to(self._model_device())
        self._token_ids = [int(i) for i in prompt_ids_tensor[0].tolist()]
        self._pending_input_ids = prompt_ids_tensor
        self._branch_kv_caches = {slot: None for slot in ["C0", *self._branch_slots]}
        self._shared_c0_kv = None
        self._last_step_logits = None
        return list(self._token_ids)

    def collect_next_token_logits(self) -> Tuple[Any, Dict[str, Any]]:
        if self._last_step_logits is not None:
            return self._last_step_logits

        torch_mod = _TORCH
        if torch_mod is None:
            raise MissingRuntimeDependencyError(["torch"])

        device = self._model_device()

        if self.kv_cache_mode == "no_cache_full_prefix":
            full_ids = torch_mod.tensor([self._token_ids], dtype=torch_mod.long, device=device)
            z_c0, _ = self._forward_single_branch("C0", full_ids, None, use_cache=False)
            branch_map: Dict[str, Any] = {}
            for slot in self._branch_slots:
                z_k, _ = self._forward_single_branch(slot, full_ids, None, use_cache=False)
                branch_map[slot] = z_k
            self._last_step_logits = (z_c0, branch_map)
            return self._last_step_logits

        if self.kv_cache_mode == "shared_c0_prefix_approx":
            # 先以历史共享 KV（仅含旧前缀）供各分支近似前向当前增量 token，再更新 C0 共享 KV
            prev_kv = self._shared_c0_kv
            prev_len = (
                prev_kv.get_seq_length()
                if (prev_kv is not None and hasattr(prev_kv, "get_seq_length"))
                else None
            )
            branch_map = {}
            for slot in self._branch_slots:
                # 近似策略：分支前向不写回共享 KV；若 HF DynamicCache 发生原地写入则立即裁回 prev_len
                z_k, _ = self._forward_single_branch(slot, self._pending_input_ids, prev_kv, use_cache=False)
                if prev_len is not None and hasattr(prev_kv, "crop") and prev_kv.get_seq_length() > prev_len:
                    prev_kv.crop(prev_len)
                branch_map[slot] = z_k
            z_c0, new_c0_kv = self._forward_single_branch("C0", self._pending_input_ids, prev_kv, use_cache=True)
            self._shared_c0_kv = new_c0_kv
            self._last_step_logits = (z_c0, branch_map)
            return self._last_step_logits

        # 默认策略：per_branch_isolated（严格精确的独立分支 KV Cache）
        all_slots = ["C0", *self._branch_slots]
        collected: Dict[str, Any] = {}
        for slot in all_slots:
            kv = self._branch_kv_caches.get(slot)
            if self.offload_branch_kv_to_cpu and kv is not None:
                kv = self._move_kv_cache(kv, device)
            z_s, new_kv = self._forward_single_branch(slot, self._pending_input_ids, kv, use_cache=True)
            if self.offload_branch_kv_to_cpu and new_kv is not None:
                new_kv = self._move_kv_cache(new_kv, "cpu")
            self._branch_kv_caches[slot] = new_kv
            collected[slot] = z_s

        z_c0 = collected.pop("C0")
        self._last_step_logits = (z_c0, collected)
        return self._last_step_logits

    def commit_token(self, token_id: int) -> None:
        torch_mod = _TORCH
        if torch_mod is None:
            raise MissingRuntimeDependencyError(["torch"])
        self._token_ids.append(int(token_id))
        self._pending_input_ids = torch_mod.tensor([[int(token_id)]], dtype=torch_mod.long, device=self._model_device())
        self._last_step_logits = None

    def decode_token(self, token_id: int) -> str:
        return str(self.tokenizer.decode([int(token_id)], skip_special_tokens=False))

    def decode_tokens(self, token_ids: Sequence[int]) -> str:
        return str(self.tokenizer.decode([int(i) for i in token_ids], skip_special_tokens=False))


# ---------------------------------------------------------------------------
# 零外部依赖确定性 Mock 多分支后端（用于本地 .venv 验收与 --mock-demo）
# ---------------------------------------------------------------------------

# 100% 通用脱敏原创示范语料词表与逐步 logits 模板：雾港北门税卡过检（兼具叙述与对白）
_MOCK_EOS_ID = 0
_MOCK_VOCAB: List[str] = [
    "<|endoftext|>",  # 0
    # 公共标点与基础词
    "的", "，", "。", "：“", "？”", "。”", "学徒", "拎起", "这",  # 1..9
    # Step 0 地点
    "傍晚", "港门", "山门", "城门", "薄暮",  # 10..14
    # Step 2 雾气
    "雾气", "海雾", "灵雾", "浓雾", "寒气",  # 15..19
    # Step 3 动词（去 AI 味：压制“顺着”）
    "顺着", "擦着", "沿着", "贴着", "漫过",  # 20..24
    # Step 4 建筑
    "石墙", "石垛", "青玉阶", "墙根", "木栅",  # 25..29
    # Step 5 动态（去 AI 味：压制“蔓延”）
    "蔓延", "滚进来", "翻涌", "飘荡", "扩散",  # 30..34
    # Step 8 副词（去 AI 味：压制“不由得”）
    "不由得", "干脆", "索性", "顿时", "径直",  # 35..39
    # Step 10 道具
    "铜灯", "秘银风灯", "青铜灵灯", "提灯", "油灯",  # 40..44
    # Step 11 动作
    "照了照", "晃了晃", "微微一顿", "举了举", "递过去",  # 45..49
    # Step 13 说话（去 AI 味压制“缓缓说道”，S1 推“咧嘴笑道”，S2 推“冷声道”）
    "缓缓说道", "咧嘴笑道", "冷声道", "开口道", "轻声说道",  # 50..54
    # Step 15 称谓（对白内）
    "先生", "老兄", "阁下", "差爷", "官爷",  # 55..59
    # Step 17 核心物件（对白内）
    "这灯", "法印", "符篆", "封印", "铭文",  # 60..64
    # Step 18 状态表述（去 AI 味压制“并无异常”）
    "并无异常", "压根没亮", "毫无动静", "一点没亮", "并无问题",  # 65..69
    # Step 20 反问（对白内）
    "怎算违禁品", "算哪门子违禁品", "何来违禁之说", "哪算私货", "怎么算违禁",  # 70..74
    # Step 22 对手身份
    "守卫", "港卡哨卫", "山门执事", "税吏", "卫兵",  # 75..79
    # Step 23 神情动作（去 AI 味压制“眼中闪过一丝怀疑”）
    "眼中闪过一丝怀疑", "翻了个白眼", "冷哼一声", "眯了眯眼", "皱起眉头",  # 80..84
    # Step 25 拦车动作（去 AI 味压制“往车前探身”）
    "伸手拦住", "反手扣住", "往车前探身", "抬臂挡住", "按住",  # 85..89
    # Step 26 货车部位
    "货车", "橡木车辕", "灵木车辕", "车架", "板车",  # 90..94
    # Step 28 回应（对白内）
    "请配合检查", "少来这套", "莫废话", "别打马虎眼", "按规矩办事",  # 95..99
    # Step 30 查验指令（对白内）
    "将篷布打开", "先掀篷布", "揭开篷布", "把布掀开", "掀开看看",  # 100..104
]
_MOCK_TOK2ID: Dict[str, int] = {tok: idx for idx, tok in enumerate(_MOCK_VOCAB)}

# 每步基础 C0 与各专项分支偏好增量定义：
# 每项为 {"C0": {tok: logit}, "T1": {tok: delta}, "T2": {tok: delta}, "S1": {tok: delta}, "S2": {tok: delta}, "R_deai": {tok: delta}}
_MOCK_SCRIPT_STEPS: List[Dict[str, Dict[str, float]]] = [
    # 0: 港门 / 傍晚 / 山门
    {
        "C0": {"傍晚": 5.4, "城门": 4.2, "港门": 3.5, "山门": 3.4, "薄暮": 3.0},
        "T1": {"港门": 4.6, "傍晚": -1.2},
        "T2": {"山门": 4.7, "傍晚": -1.2},
        "S1": {"港门": 0.2},
        "S2": {"薄暮": 0.8},
        "R_deai": {"港门": 0.1},
    },
    # 1: 的 (C0 主导语法词)
    {
        "C0": {"的": 7.6, "，": 2.1, "这": 1.4},
        "T1": {"的": 0.05},
        "T2": {"的": 0.05},
        "S1": {"的": -0.02},
        "S2": {"的": -0.02},
        "R_deai": {"的": 0.04},
    },
    # 2: 海雾 / 雾气 / 灵雾
    {
        "C0": {"雾气": 5.6, "浓雾": 4.1, "海雾": 3.6, "灵雾": 3.4, "寒气": 3.1},
        "T1": {"海雾": 4.4, "雾气": -1.0},
        "T2": {"灵雾": 4.6, "雾气": -1.0},
        "S1": {"海雾": 0.1},
        "S2": {"寒气": 0.7},
        "R_deai": {"雾气": -0.2, "海雾": 0.2},
    },
    # 3: 擦着 / 顺着 (R_deai 强压 AI 高频介词“顺着”)
    {
        "C0": {"顺着": 5.8, "沿着": 4.4, "贴着": 3.7, "擦着": 3.6, "漫过": 3.2},
        "T1": {"擦着": 0.3},
        "T2": {"漫过": 0.5},
        "S1": {"擦着": 0.3},
        "S2": {"贴着": 0.4},
        "R_deai": {"顺着": -4.6, "沿着": -2.2, "擦着": 4.5},
    },
    # 4: 石垛 / 石墙 / 青玉阶
    {
        "C0": {"石墙": 5.5, "墙根": 4.2, "石垛": 3.5, "青玉阶": 3.3, "木栅": 3.0},
        "T1": {"石垛": 4.5, "石墙": -1.0},
        "T2": {"青玉阶": 4.8, "石墙": -1.1},
        "S1": {"墙根": 0.3},
        "S2": {"石墙": 0.2},
        "R_deai": {"石垛": 0.2},
    },
    # 5: 滚进来 / 蔓延 (R_deai 去书面总结动词)
    {
        "C0": {"蔓延": 5.7, "扩散": 4.2, "翻涌": 3.9, "滚进来": 3.6, "飘荡": 3.1},
        "T1": {"翻涌": 0.4},
        "T2": {"翻涌": 0.5},
        "S1": {"滚进来": 0.6},
        "S2": {"翻涌": 0.4},
        "R_deai": {"蔓延": -3.8, "扩散": -2.6, "滚进来": 4.3},
    },
    # 6: ， (C0 主导标点)
    {"C0": {"，": 7.8, "。": 2.4}, "T1": {"，": 0.02}, "T2": {"，": 0.02}, "S1": {"，": 0.03}, "S2": {"。": 0.1}, "R_deai": {"，": 0.02}},
    # 7: 学徒 (C0 主导主语)
    {"C0": {"学徒": 7.5, "这": 2.0, "守卫": 1.6}, "T1": {"学徒": 0.1}, "T2": {"学徒": 0.1}, "S1": {"学徒": 0.05}, "S2": {"学徒": 0.05}, "R_deai": {"学徒": 0.05}},
    # 8: 干脆 / 不由得 (R_deai 强压“不由得”)
    {
        "C0": {"不由得": 5.9, "顿时": 4.3, "索性": 3.8, "干脆": 3.6, "径直": 3.4},
        "T1": {"干脆": 0.1},
        "T2": {"径直": 0.2},
        "S1": {"干脆": 0.6, "索性": 0.4},
        "S2": {"径直": 0.9},
        "R_deai": {"不由得": -4.8, "顿时": -2.5, "干脆": 4.4},
    },
    # 9: 拎起 (C0 主导动作)
    {"C0": {"拎起": 7.4, "按住": 2.3, "伸手拦住": 1.5}, "T1": {"拎起": 0.06}, "T2": {"拎起": 0.06}, "S1": {"拎起": 0.1}, "S2": {"拎起": 0.05}, "R_deai": {"拎起": 0.08}},
    # 10: 秘银风灯 / 铜灯 / 青铜灵灯
    {
        "C0": {"铜灯": 5.6, "提灯": 4.3, "油灯": 3.8, "秘银风灯": 3.4, "青铜灵灯": 3.3},
        "T1": {"秘银风灯": 4.9, "铜灯": -1.2},
        "T2": {"青铜灵灯": 5.0, "铜灯": -1.2},
        "S1": {"秘银风灯": 0.2},
        "S2": {"提灯": 0.3},
        "R_deai": {"铜灯": 0.1},
    },
    # 11: 晃了晃 / 照了照 / 微微一顿
    {
        "C0": {"照了照": 5.5, "举了举": 4.3, "递过去": 3.9, "晃了晃": 3.6, "微微一顿": 3.4},
        "T1": {"晃了晃": 0.1},
        "T2": {"微微一顿": 0.3},
        "S1": {"晃了晃": 4.8, "照了照": -1.0},
        "S2": {"微微一顿": 4.6, "照了照": -0.9},
        "R_deai": {"晃了晃": 0.3},
    },
    # 12: ， (C0 主导标点)
    {"C0": {"，": 7.7, "。": 2.2}, "T1": {"，": 0.02}, "T2": {"，": 0.02}, "S1": {"，": 0.02}, "S2": {"，": 0.02}, "R_deai": {"，": 0.02}},
    # 13: 咧嘴笑道 / 缓缓说道 / 冷声道
    {
        "C0": {"缓缓说道": 5.8, "开口道": 4.4, "轻声说道": 4.0, "咧嘴笑道": 3.5, "冷声道": 3.5},
        "T1": {"开口道": 0.2},
        "T2": {"开口道": 0.2},
        "S1": {"咧嘴笑道": 5.0, "缓缓说道": -1.2},
        "S2": {"冷声道": 5.0, "缓缓说道": -1.2},
        "R_deai": {"缓缓说道": -4.2, "轻声说道": -2.4, "开口道": 1.2, "咧嘴笑道": 0.9},
    },
    # 14: ：“ (C0 主导，开启对白引号状态)
    {"C0": {"：“": 8.0, "，": 1.8}, "T1": {"：“": 0.01}, "T2": {"：“": 0.01}, "S1": {"：“": 0.03}, "S2": {"：“": 0.01}, "R_deai": {"：“": 0.02}},
    # 15 [对白内]: 老兄 / 先生 / 阁下 (S1 在对白状态被动态加权)
    {
        "C0": {"先生": 5.6, "官爷": 4.2, "差爷": 3.9, "老兄": 3.5, "阁下": 3.4},
        "T1": {"官爷": 0.3, "老兄": 0.2},
        "T2": {"阁下": 0.6},
        "S1": {"老兄": 4.7, "先生": -1.0},
        "S2": {"阁下": 4.8, "先生": -1.0},
        "R_deai": {"老兄": 0.3},
    },
    # 16 [对白内]: ，
    {"C0": {"，": 7.8, "。": 1.9}, "T1": {"，": 0.01}, "T2": {"，": 0.01}, "S1": {"，": 0.02}, "S2": {"，": 0.02}, "R_deai": {"，": 0.01}},
    # 17 [对白内]: 法印 / 这灯 / 符篆
    {
        "C0": {"这灯": 5.6, "封印": 4.1, "铭文": 3.8, "法印": 3.5, "符篆": 3.4},
        "T1": {"法印": 4.9, "这灯": -1.1},
        "T2": {"符篆": 5.0, "这灯": -1.1},
        "S1": {"法印": 0.2},
        "S2": {"封印": 0.4},
        "R_deai": {"法印": 0.1},
    },
    # 18 [对白内]: 压根没亮 / 并无异常
    {
        "C0": {"并无异常": 5.8, "并无问题": 4.3, "一点没亮": 3.9, "压根没亮": 3.6, "毫无动静": 3.5},
        "T1": {"压根没亮": 0.1},
        "T2": {"毫无动静": 0.3},
        "S1": {"压根没亮": 0.8},
        "S2": {"毫无动静": 1.0},
        "R_deai": {"并无异常": -4.4, "并无问题": -3.1, "压根没亮": 4.5},
    },
    # 19 [对白内]: ，
    {"C0": {"，": 7.8, "。": 1.8}, "T1": {"，": 0.02}, "T2": {"，": 0.02}, "S1": {"，": 0.02}, "S2": {"，": 0.02}, "R_deai": {"，": 0.02}},
    # 20 [对白内]: 算哪门子违禁品 / 怎算违禁品 / 何来违禁之说
    {
        "C0": {"怎算违禁品": 5.5, "怎么算违禁": 4.3, "哪算私货": 3.9, "算哪门子违禁品": 3.5, "何来违禁之说": 3.4},
        "T1": {"哪算私货": 0.3},
        "T2": {"何来违禁之说": 0.5},
        "S1": {"算哪门子违禁品": 4.8, "怎算违禁品": -1.0},
        "S2": {"何来违禁之说": 4.7, "怎算违禁品": -1.0},
        "R_deai": {"算哪门子违禁品": 0.4},
    },
    # 21 [对白结束]: ？” (闭合对白引号，切回叙述态)
    {"C0": {"？”": 8.0, "。”": 2.4}, "T1": {"？”": 0.02}, "T2": {"？”": 0.02}, "S1": {"？”": 0.04}, "S2": {"。”": 0.05}, "R_deai": {"？”": 0.02}},
    # 22 [叙述]: 港卡哨卫 / 守卫 / 山门执事
    {
        "C0": {"守卫": 5.7, "税吏": 4.4, "卫兵": 4.0, "港卡哨卫": 3.4, "山门执事": 3.3},
        "T1": {"港卡哨卫": 4.8, "守卫": -1.1},
        "T2": {"山门执事": 4.9, "守卫": -1.1},
        "S1": {"税吏": 0.2},
        "S2": {"守卫": 0.2},
        "R_deai": {"港卡哨卫": 0.1},
    },
    # 23 [叙述]: 翻了个白眼 / 眼中闪过一丝怀疑 / 冷哼一声
    {
        "C0": {"眼中闪过一丝怀疑": 5.9, "皱起眉头": 4.3, "眯了眯眼": 4.0, "翻了个白眼": 3.5, "冷哼一声": 3.5},
        "T1": {"眯了眯眼": 0.2},
        "T2": {"冷哼一声": 0.3},
        "S1": {"翻了个白眼": 5.2, "眼中闪过一丝怀疑": -1.2},
        "S2": {"冷哼一声": 5.0, "眼中闪过一丝怀疑": -1.2},
        "R_deai": {"眼中闪过一丝怀疑": -4.8, "翻了个白眼": 1.0, "眯了眯眼": 0.8},
    },
    # 24 [叙述]: ，
    {"C0": {"，": 7.8, "。": 2.0}, "T1": {"，": 0.02}, "T2": {"，": 0.02}, "S1": {"，": 0.02}, "S2": {"，": 0.02}, "R_deai": {"，": 0.02}},
    # 25 [叙述]: 反手扣住 / 伸手拦住 / 往车前探身 (R_deai 压制“往...”）
    {
        "C0": {"伸手拦住": 5.6, "往车前探身": 5.1, "抬臂挡住": 4.1, "按住": 3.8, "反手扣住": 3.5},
        "T1": {"反手扣住": 0.2},
        "T2": {"抬臂挡住": 0.3},
        "S1": {"反手扣住": 0.3},
        "S2": {"按住": 0.6},
        "R_deai": {"往车前探身": -4.6, "伸手拦住": -2.4, "反手扣住": 4.6},
    },
    # 26 [叙述]: 橡木车辕 / 货车 / 灵木车辕
    {
        "C0": {"货车": 5.6, "车架": 4.3, "板车": 3.9, "橡木车辕": 3.4, "灵木车辕": 3.3},
        "T1": {"橡木车辕": 4.9, "货车": -1.1},
        "T2": {"灵木车辕": 5.0, "货车": -1.1},
        "S1": {"板车": 0.2},
        "S2": {"车架": 0.2},
        "R_deai": {"橡木车辕": 0.2},
    },
    # 27 [叙述->对白]: ：“
    {"C0": {"：“": 8.0, "，": 1.8}, "T1": {"：“": 0.01}, "T2": {"：“": 0.01}, "S1": {"：“": 0.02}, "S2": {"：“": 0.02}, "R_deai": {"：“": 0.01}},
    # 28 [对白内]: 少来这套 / 请配合检查 / 莫废话
    {
        "C0": {"请配合检查": 5.6, "按规矩办事": 4.4, "别打马虎眼": 3.9, "少来这套": 3.5, "莫废话": 3.5},
        "T1": {"按规矩办事": 0.2},
        "T2": {"莫废话": 0.4},
        "S1": {"少来这套": 4.9, "请配合检查": -1.1},
        "S2": {"莫废话": 4.9, "请配合检查": -1.1},
        "R_deai": {"请配合检查": -1.8, "少来这套": 0.5},
    },
    # 29 [对白内]: ，
    {"C0": {"，": 7.8, "。": 1.9}, "T1": {"，": 0.01}, "T2": {"，": 0.01}, "S1": {"，": 0.02}, "S2": {"，": 0.02}, "R_deai": {"，": 0.01}},
    # 30 [对白内]: 先掀篷布 / 将篷布打开
    {
        "C0": {"将篷布打开": 5.7, "把布掀开": 4.3, "揭开篷布": 4.0, "掀开看看": 3.7, "先掀篷布": 3.6},
        "T1": {"先掀篷布": 0.2},
        "T2": {"揭开篷布": 0.3},
        "S1": {"掀开看看": 0.5, "先掀篷布": 0.3},
        "S2": {"揭开篷布": 0.7},
        "R_deai": {"将篷布打开": -4.2, "把布掀开": -1.8, "先掀篷布": 4.5},
    },
    # 31 [对白结束]: 。”
    {"C0": {"。”": 8.0, "？”": 2.0}, "T1": {"。”": 0.01}, "T2": {"。”": 0.01}, "S1": {"。”": 0.02}, "S2": {"。”": 0.02}, "R_deai": {"。”": 0.01}},
    # 32: EOS 终止
    {"C0": {"<|endoftext|>": 9.0, "。": 1.5}, "T1": {"<|endoftext|>": 0.1}, "T2": {"<|endoftext|>": 0.1}, "S1": {"<|endoftext|>": 0.1}, "S2": {"<|endoftext|>": 0.1}, "R_deai": {"<|endoftext|>": 0.1}},
]


def build_mock_demo_manifests(
    slots: Sequence[str] = ("C0", "T1", "S1", "R_deai"),
    base_model: str = DEFAULT_BASE_MODEL,
    base_revision: str = DEFAULT_BASE_REVISION,
    parent_mode: str = "base_plus_frozen_c0",
) -> List[Dict[str, Any]]:
    """构造完全符合 `manifest_validator` 规范的通用脱敏示范适配器清单组。"""
    c0_sha = "demo_c0_fingerprint_sha1_v23"
    slot_meta: Dict[str, Dict[str, Any]] = {
        "C0": {
            "adapter_id": "C0_common_zh_r16_demo",
            "rank": 16,
            "alpha": 32,
            "template_version": DEFAULT_TEMPLATE_VERSION,
            "mutually_exclusive_with": [],
            "dataset_sha1": "demo_ds_c0_sha1",
        },
        "T1": {
            "adapter_id": "T1_western_fantasy_r8_demo",
            "rank": 8,
            "alpha": 16,
            "template_version": DEFAULT_TEMPLATE_VERSION,
            "mutually_exclusive_with": ["T2", "J"],
            "dataset_sha1": "demo_ds_t1_sha1",
        },
        "T2": {
            "adapter_id": "T2_eastern_xianxia_r8_demo",
            "rank": 8,
            "alpha": 16,
            "template_version": DEFAULT_TEMPLATE_VERSION,
            "mutually_exclusive_with": ["T1", "J"],
            "dataset_sha1": "demo_ds_t2_sha1",
        },
        "S1": {
            "adapter_id": "S1_lightnovel_breezy_r8_demo",
            "rank": 8,
            "alpha": 16,
            "template_version": DEFAULT_TEMPLATE_VERSION,
            "mutually_exclusive_with": ["S2", "J"],
            "dataset_sha1": "demo_ds_s1_sha1",
        },
        "S2": {
            "adapter_id": "S2_austere_restrained_r8_demo",
            "rank": 8,
            "alpha": 16,
            "template_version": DEFAULT_TEMPLATE_VERSION,
            "mutually_exclusive_with": ["S1", "J"],
            "dataset_sha1": "demo_ds_s2_sha1",
        },
        "R_deai": {
            "adapter_id": "R_deai_microblock_r8_demo",
            "rank": 8,
            "alpha": 16,
            "template_version": "v2.3-deai-microblock-1.0",
            "mutually_exclusive_with": [],
            "dataset_sha1": "demo_ds_rdeai_sha1",
        },
        "J": {
            "adapter_id": "J_joint_all_r16_demo",
            "rank": 16,
            "alpha": 32,
            "template_version": DEFAULT_TEMPLATE_VERSION,
            "mutually_exclusive_with": ["T1", "T2", "S1", "S2"],
            "dataset_sha1": "demo_ds_j_sha1",
        },
    }
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    manifests: List[Dict[str, Any]] = []
    for slot in slots:
        meta = slot_meta.get(slot)
        if meta is None:
            raise ValueError(f"未知示范槽位：{slot}")
        item: Dict[str, Any] = {
            "adapter_id": meta["adapter_id"],
            "slot": slot,
            "parent_mode": "raw_base" if slot == "C0" else parent_mode,
            "base_model": base_model,
            "base_revision": base_revision,
            "template_version": meta["template_version"],
            "rank": meta["rank"],
            "alpha": meta["alpha"],
            "target_modules": target_modules,
            "dataset_sha1": meta["dataset_sha1"],
            "mutually_exclusive_with": list(meta["mutually_exclusive_with"]),
        }
        if slot == "C0":
            item["best_adapter_sha1"] = c0_sha
        elif parent_mode == "base_plus_frozen_c0":
            item["c0_adapter_sha1"] = c0_sha
            item["c0_frozen_verified"] = True
        manifests.append(item)
    return manifests


class MockMultiBranchLogitsBackend(BaseLogitsBackend):
    """
    零外部依赖的确定性多分支模拟后端：
    - 每步输出完整词表（105 词元）的真实数值 logits；
    - 支持 `T1/T2`、`S1/S2`、`R_deai` 任意子集；
    - 全部权重归零时自然生成偏书面中性 `C0` 文本，启用三轴融合时逐词呈现题材词、
      对白风味词与去 AI 味动词的正交叠加效果，所有概率与贡献度均由真实数值公式算得。
    """

    def __init__(
        self,
        branch_slots: Sequence[str] = ("T1", "S1", "R_deai"),
        script_steps: Optional[List[Dict[str, Dict[str, float]]]] = None,
        vocab: Optional[List[str]] = None,
        eos_id: int = _MOCK_EOS_ID,
    ) -> None:
        self._branch_slots = [s for s in branch_slots if s != "C0"]
        self._vocab = list(vocab) if vocab is not None else list(_MOCK_VOCAB)
        self._tok2id = {tok: idx for idx, tok in enumerate(self._vocab)}
        self._steps = script_steps if script_steps is not None else _MOCK_SCRIPT_STEPS
        self._eos_id = eos_id
        self._cursor = 0
        self._history: List[int] = []

    @property
    def branch_slots(self) -> List[str]:
        return list(self._branch_slots)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    @property
    def eos_token_id(self) -> Optional[int]:
        return self._eos_id

    @property
    def backend_name(self) -> str:
        return "mock_demo"

    def reset_and_prefill(self, prompt: str) -> List[int]:
        self._cursor = 0
        self._history = []
        # 模拟将 prompt 编码为确定性非生成前缀占位 ID（不与生成词表冲突）
        return []

    def _build_step_logits(self, step_idx: int) -> Tuple[List[float], Dict[str, List[float]]]:
        v_size = len(self._vocab)
        # 背景底噪低分（确定性微小梯度，避免所有背景词完全相等）
        z_c0 = [-2.5 + ((i * 7 + step_idx * 3) % 11) * 0.02 for i in range(v_size)]

        if step_idx >= len(self._steps):
            z_c0[self._eos_id] = 10.0
            return z_c0, {slot: list(z_c0) for slot in self._branch_slots}

        spec = self._steps[step_idx]
        for tok, val in spec.get("C0", {}).items():
            if tok in self._tok2id:
                z_c0[self._tok2id[tok]] = float(val)

        branch_map: Dict[str, List[float]] = {}
        for slot in self._branch_slots:
            z_k = list(z_c0)
            for tok, delta in spec.get(slot, {}).items():
                if tok in self._tok2id:
                    z_k[self._tok2id[tok]] += float(delta)
            branch_map[slot] = z_k

        return z_c0, branch_map

    def collect_next_token_logits(self) -> Tuple[List[float], Dict[str, List[float]]]:
        return self._build_step_logits(self._cursor)

    def commit_token(self, token_id: int) -> None:
        self._history.append(int(token_id))
        self._cursor += 1

    def decode_token(self, token_id: int) -> str:
        tid = int(token_id)
        if 0 <= tid < len(self._vocab):
            return self._vocab[tid]
        return f"<unk:{tid}>"


# ---------------------------------------------------------------------------
# 逐词归因分析辅助（纯 Python 与 Torch 快速路径统一）
# ---------------------------------------------------------------------------

def _scalar_at(vec: Any, idx: int) -> float:
    if _is_torch_tensor(vec):
        t = vec[0] if vec.ndim == 2 else vec
        return float(t[idx].item())
    return float(vec[idx])


def _topk_indices(probs: Any, k: int) -> List[int]:
    if _is_torch_tensor(probs):
        p = probs[0] if probs.ndim == 2 else probs
        kk = min(k, int(p.shape[-1]))
        _, indices = _TORCH.topk(p, k=kk, largest=True, sorted=True)
        return [int(i) for i in indices.cpu().tolist()]
    vals = _to_float_list(probs)
    ranked = sorted(range(len(vals)), key=lambda i: (-vals[i], i))
    return ranked[: min(k, len(vals))]


def _margin_over_runner_up(logits: Any, chosen_id: int) -> float:
    """计算选中 token 相对最佳竞品（次选词）的原始融合 logit 分差。"""
    if _is_torch_tensor(logits):
        t = logits[0] if logits.ndim == 2 else logits
        if int(t.shape[-1]) <= 1:
            return 0.0
        top2_vals, top2_idx = _TORCH.topk(t, k=2, largest=True, sorted=True)
        chosen_val = float(t[chosen_id].item())
        runner_up = float(top2_vals[1].item()) if int(top2_idx[0].item()) == chosen_id else float(top2_vals[0].item())
        return chosen_val - runner_up

    vals = _to_float_list(logits)
    if len(vals) <= 1:
        return 0.0
    chosen_val = vals[chosen_id]
    best_other = max(v for idx, v in enumerate(vals) if idx != chosen_id)
    return chosen_val - best_other


def _determine_dominant_module(
    effective_deltas: Mapping[str, float],
    prob_lifts: Mapping[str, float],
    chosen_prob_c0: float,
    delta_threshold: float = 0.25,
    lift_threshold: float = 0.08,
) -> str:
    """
    可解释且数学一致的逐词主导模块判定规则：
    1. 若全部专项分支对选中 token 的有效残差均 <= 1e-6（例如权重全为 0，或各分支均给负分而仍靠 C0 胜出），
       主导模块必为 `"C0"`；
    2. 否则找出正向有效残差最大的分支 `best_branch`（增量 `best_delta`、留一法概率拉升 `best_lift`）：
       当 `best_delta >= delta_threshold` 且满足以下任一条件时归因给 `best_branch`：
       - `C0` 原本把握不足（`chosen_prob_c0 < 0.50`），或
       - 该分支带来了显著概率拉升（`best_lift >= lift_threshold`），或
       - 该分支残差推力极强（`best_delta >= 0.60`）；
       否则（如高频标点/虚词由 C0 绝对主导，分支仅微幅附和）归因给 `"C0"`。
    """
    positive_branches = [(k, d) for k, d in effective_deltas.items() if d > 1e-6]
    if not positive_branches:
        return "C0"

    # 稳定决胜：按 effective_delta 降序、槽位名升序
    positive_branches.sort(key=lambda item: (-item[1], item[0]))
    best_branch, best_delta = positive_branches[0]
    best_lift = float(prob_lifts.get(best_branch, 0.0))

    if best_delta >= delta_threshold and (
        chosen_prob_c0 < 0.50 or best_lift >= lift_threshold or best_delta >= 0.60
    ):
        return best_branch
    return "C0"


# ---------------------------------------------------------------------------
# 核心融合推理与逐词追踪引擎
# ---------------------------------------------------------------------------

class LogitsFusionEngine:
    """
    做法 B 逐词 Logits 融合与每字模块贡献度追踪引擎。

    实例化时强制执行 `manifest_validator.validate_adapter_stack` 挂载前硬门禁；
    任何版本漂移、重复叠挂 C0、C0 指纹失配、互斥槽位冲突或倍率越界均在推理前阻断。
    """

    def __init__(
        self,
        backend: BaseLogitsBackend,
        manifests: List[Dict[str, Any]],
        base_weights: Mapping[str, float],
        fusion_mode: str = "delta_residual",
        scheduler: Optional[BaseWeightScheduler] = None,
        expected_base_model: Optional[str] = DEFAULT_BASE_MODEL,
        expected_base_revision: Optional[str] = DEFAULT_BASE_REVISION,
        expected_template_version: str = DEFAULT_TEMPLATE_VERSION,
        allow_unseen_t2_s1_semantic: bool = False,
    ) -> None:
        if fusion_mode not in SUPPORTED_FUSION_MODES:
            raise ValueError(f"不支持的 fusion_mode={fusion_mode!r}，可选：{SUPPORTED_FUSION_MODES}")

        self.backend = backend
        self.manifests = list(manifests)
        self.fusion_mode = fusion_mode
        self.scheduler: BaseWeightScheduler = scheduler if scheduler is not None else StaticWeightScheduler()
        self.expected_base_model = expected_base_model
        self.expected_base_revision = expected_base_revision
        self.expected_template_version = expected_template_version
        self.allow_unseen_t2_s1_semantic = allow_unseen_t2_s1_semantic

        # 规范化权重字典：自动补全未显式给出的活跃分支为 0.0，并校验 C0 默认基准 1.0
        manifest_slots = [str(m.get("slot")) for m in self.manifests if m.get("slot")]
        self.base_weights: Dict[str, float] = {}
        if "C0" in manifest_slots or "C0" in base_weights:
            self.base_weights["C0"] = float(base_weights.get("C0", 1.0))
        for slot in backend.branch_slots:
            self.base_weights[slot] = float(base_weights.get(slot, 0.0))
        # 保留调用方可能传入的多余/越界键以便门禁完整校验
        for k, v in base_weights.items():
            if k not in self.base_weights:
                self.base_weights[k] = float(v)

        # 1. 挂载前硬门禁（强制复用 manifest_validator.validate_adapter_stack）
        self.validation_report: Dict[str, Any] = validate_adapter_stack(
            manifests=self.manifests,
            expected_base_model=expected_base_model,
            expected_base_revision=expected_base_revision,
            expected_template_version=expected_template_version,
            scales=self.base_weights,
            allow_unseen_t2_s1_semantic=allow_unseen_t2_s1_semantic,
        )
        if not self.validation_report.get("ok", False):
            diff_summary = "; ".join(self.validation_report.get("diffs", []))
            fallback = self.validation_report.get("fallback_action", "reject_and_stay_on_base")
            raise ManifestGateError(
                f"挂载前清单硬门禁拦截（建议回退动作：{fallback}）：{diff_summary}",
                validation_report=self.validation_report,
            )

        # 2. 核验后端分支与清单非 C0 槽位一致，避免漏挂或幽灵权重
        manifest_branch_slots = [s for s in manifest_slots if s != "C0"]
        if set(manifest_branch_slots) != set(backend.branch_slots):
            raise ValueError(
                f"后端分支槽位 {sorted(backend.branch_slots)} 与清单专项槽位 {sorted(manifest_branch_slots)} 不一致"
            )
        extra_weight_keys = [k for k in self.base_weights.keys() if k != "C0" and k not in set(backend.branch_slots)]
        if extra_weight_keys:
            raise ValueError(f"base_weights 包含未挂载槽位：{extra_weight_keys}")

    def _compute_ablation_prob(
        self,
        z_c0: Any,
        branch_logits: Mapping[str, Any],
        effective_weights: Mapping[str, float],
        disabled_slot: str,
        chosen_id: int,
        eval_temp: float,
    ) -> float:
        """留一法反事实重算：临时将 `disabled_slot` 权重置 0，重算选中词元的全词表概率。"""
        ablated_weights = dict(effective_weights)
        ablated_weights[disabled_slot] = 0.0
        z_ablated = fuse_logits(
            z_c0=z_c0,
            branch_logits=branch_logits,
            weights=ablated_weights,
            mode=self.fusion_mode,
        )
        p_ablated = softmax_logits(z_ablated, temperature=eval_temp)
        return _scalar_at(p_ablated, chosen_id)

    def generate(
        self,
        prompt: str,
        decoding_config: Optional[DecodingConfig] = None,
    ) -> Dict[str, Any]:
        """执行逐词融合解码并返回完整 `v2.3-token-trace-1.0` 结构化 Trace 字典。"""
        cfg = decoding_config if decoding_config is not None else DecodingConfig()
        t_start = time.perf_counter()

        prompt_ids = self.backend.reset_and_prefill(prompt)
        seen_ids: List[int] = list(prompt_ids)
        generated_ids: List[int] = []
        generated_text = ""
        steps_trace: List[Dict[str, Any]] = []
        rng = random.Random(cfg.seed)

        effective_eos = cfg.eos_token_id if cfg.eos_token_id is not None else self.backend.eos_token_id
        if self.backend.eos_token_id is not None and cfg.eos_token_id == 151643 and self.backend.vocab_size <= 151643:
            # 适配小词表 Mock 后端的专属 EOS ID
            effective_eos = self.backend.eos_token_id

        eval_temp = float(cfg.temperature) if (cfg.do_sample and cfg.temperature > 0.0) else 1.0
        stopped_reason = "max_new_tokens"

        dominant_counts: Dict[str, int] = {"C0": 0, **{slot: 0 for slot in self.backend.branch_slots}}
        abs_delta_sums: Dict[str, float] = {slot: 0.0 for slot in self.backend.branch_slots}
        entropy_sum = 0.0
        dialogue_steps = 0
        narration_steps = 0

        for step in range(cfg.max_new_tokens):
            context_state, eff_weights = self.scheduler.resolve(
                step=step,
                generated_text=generated_text,
                base_weights=self.base_weights,
                prompt_text=prompt,
            )

            z_c0, branch_logits = self.backend.collect_next_token_logits()
            z_fused = fuse_logits(
                z_c0=z_c0,
                branch_logits=branch_logits,
                weights=eff_weights,
                mode=self.fusion_mode,
            )

            # 全词表融合概率与各模块原始概率（统一采用 eval_temp，便于横向对比）
            p_fused_pre = softmax_logits(z_fused, temperature=eval_temp)
            p_c0 = softmax_logits(z_c0, temperature=eval_temp)
            p_branches = {
                slot: softmax_logits(z_k, temperature=eval_temp)
                for slot, z_k in branch_logits.items()
            }

            # 采样（含 repetition_penalty + top_k + top_p）
            chosen_id, chosen_sampling_prob, p_filtered = sample_next_token(
                logits=z_fused,
                seen_token_ids=seen_ids,
                do_sample=cfg.do_sample,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                top_k=cfg.top_k,
                repetition_penalty=cfg.repetition_penalty,
                rng=rng,
            )

            if effective_eos is not None and chosen_id == effective_eos:
                stopped_reason = "eos"
                break

            token_text = self.backend.decode_token(chosen_id)
            char_start = len(generated_text)
            next_generated_text = generated_text + token_text

            # 停止词检查
            hit_stop = False
            for stop_s in cfg.stop_strings:
                if stop_s and stop_s in next_generated_text:
                    stopped_reason = "stop_string"
                    hit_stop = True
                    break
            if hit_stop:
                break

            # 计算逐词贡献度指标
            chosen_logit_c0 = _scalar_at(z_c0, chosen_id)
            chosen_logit_fused = _scalar_at(z_fused, chosen_id)
            chosen_prob = _scalar_at(p_fused_pre, chosen_id)
            chosen_prob_c0 = _scalar_at(p_c0, chosen_id)
            step_entropy = compute_entropy(p_fused_pre)
            margin_runner_up = _margin_over_runner_up(z_fused, chosen_id)

            # 计算各分支加权残差与有效残差（convex_linear 下有效残差除以总权重和，使之和精确等于 z_fused - z_C0）
            convex_weight_sum = (
                float(eff_weights.get("C0", 1.0))
                + sum(float(eff_weights.get(s, 0.0)) for s in self.backend.branch_slots)
            )
            raw_deltas: Dict[str, float] = {}
            weighted_deltas: Dict[str, float] = {}
            effective_deltas: Dict[str, float] = {}

            for slot in self.backend.branch_slots:
                w_k = float(eff_weights.get(slot, 0.0))
                z_k_chosen = _scalar_at(branch_logits[slot], chosen_id)
                r_delta = z_k_chosen - chosen_logit_c0
                w_delta = w_k * r_delta
                e_delta = w_delta if self.fusion_mode == "delta_residual" else (w_delta / convex_weight_sum)
                raw_deltas[slot] = r_delta
                weighted_deltas[slot] = w_delta
                effective_deltas[slot] = e_delta
                abs_delta_sums[slot] += abs(e_delta)

            abs_total = sum(abs(v) for v in effective_deltas.values())
            module_deltas_record: Dict[str, Dict[str, float]] = {}
            prob_lifts: Dict[str, float] = {}

            for slot in self.backend.branch_slots:
                w_k = float(eff_weights.get(slot, 0.0))
                e_delta = effective_deltas[slot]
                share = (abs(e_delta) / abs_total) if abs_total > 1e-12 else 0.0
                signed_share = (e_delta / abs_total) if abs_total > 1e-12 else 0.0
                if w_k == 0.0:
                    p_without = chosen_prob
                else:
                    p_without = self._compute_ablation_prob(
                        z_c0=z_c0,
                        branch_logits=branch_logits,
                        effective_weights=eff_weights,
                        disabled_slot=slot,
                        chosen_id=chosen_id,
                        eval_temp=eval_temp,
                    )
                p_lift = chosen_prob - p_without
                prob_lifts[slot] = p_lift
                module_deltas_record[slot] = {
                    "weight": round(w_k, 6),
                    "raw_delta": round(raw_deltas[slot], 6),
                    "weighted_delta": round(weighted_deltas[slot], 6),
                    "effective_delta": round(e_delta, 6),
                    "contrib_share": round(share, 6),
                    "signed_contrib_share": round(signed_share, 6),
                    "branch_prob": round(_scalar_at(p_branches[slot], chosen_id), 6),
                    "prob_without_module": round(p_without, 6),
                    "prob_lift": round(p_lift, 6),
                }

            dominant_module = _determine_dominant_module(
                effective_deltas=effective_deltas,
                prob_lifts=prob_lifts,
                chosen_prob_c0=chosen_prob_c0,
            )
            dominant_counts[dominant_module] = dominant_counts.get(dominant_module, 0) + 1
            entropy_sum += step_entropy
            if context_state == "dialogue":
                dialogue_steps += 1
            else:
                narration_steps += 1

            # Top-5 候选词（含融合概率、过滤后概率及各模块原始概率与原始 logit）
            top5_ids = _topk_indices(p_fused_pre, k=5)
            top5_candidates: List[Dict[str, Any]] = []
            for rank_idx, cid in enumerate(top5_ids, start=1):
                mod_probs: Dict[str, float] = {"C0": round(_scalar_at(p_c0, cid), 6)}
                mod_logits: Dict[str, float] = {"C0": round(_scalar_at(z_c0, cid), 6)}
                for slot in self.backend.branch_slots:
                    mod_probs[slot] = round(_scalar_at(p_branches[slot], cid), 6)
                    mod_logits[slot] = round(_scalar_at(branch_logits[slot], cid), 6)
                top5_candidates.append(
                    {
                        "rank": rank_idx,
                        "token_id": cid,
                        "token_text": self.backend.decode_token(cid),
                        "is_chosen": cid == chosen_id,
                        "fused_logit": round(_scalar_at(z_fused, cid), 6),
                        "fused_prob": round(_scalar_at(p_fused_pre, cid), 6),
                        "filtered_prob": round(_scalar_at(p_filtered, cid), 6),
                        "module_probs": mod_probs,
                        "module_logits": mod_logits,
                    }
                )

            steps_trace.append(
                {
                    "step": step,
                    "token_id": chosen_id,
                    "token_text": token_text,
                    "char_span": [char_start, len(next_generated_text)],
                    "context_state": context_state,
                    "effective_weights": {k: round(float(v), 6) for k, v in eff_weights.items()},
                    "chosen_logit_c0": round(chosen_logit_c0, 6),
                    "chosen_logit_fused": round(chosen_logit_fused, 6),
                    "chosen_prob": round(chosen_prob, 6),
                    "chosen_sampling_prob": round(chosen_sampling_prob, 6),
                    "chosen_prob_c0": round(chosen_prob_c0, 6),
                    "margin_over_runner_up": round(margin_runner_up, 6),
                    "entropy": round(step_entropy, 6),
                    "chosen_in_top5": chosen_id in top5_ids,
                    "module_deltas": module_deltas_record,
                    "dominant_module": dominant_module,
                    "top5_candidates": top5_candidates,
                }
            )

            # 提交共享词元到全部后端分支
            generated_ids.append(chosen_id)
            seen_ids.append(chosen_id)
            generated_text = next_generated_text
            self.backend.commit_token(chosen_id)

        elapsed = max(1e-9, time.perf_counter() - t_start)
        total_steps = len(steps_trace)
        non_ws_chars = sum(1 for ch in generated_text if not ch.isspace())

        # 提取底座元信息
        first_manifest = self.manifests[0] if self.manifests else {}
        trace: Dict[str, Any] = {
            "trace_schema_version": TRACE_SCHEMA_VERSION,
            "created_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "engine_mode": self.backend.backend_name,
            "fusion_mode": self.fusion_mode,
            "prompt": prompt,
            "generated_text": generated_text,
            "stopped_reason": stopped_reason,
            "adapter_stack": {
                "base_model": first_manifest.get("base_model", self.expected_base_model),
                "base_revision": first_manifest.get("base_revision", self.expected_base_revision),
                "template_version": self.expected_template_version,
                "anchor_slot": "C0",
                "active_slots": ["C0", *self.backend.branch_slots],
                "base_weights": {k: round(float(v), 6) for k, v in self.base_weights.items()},
                "dynamic_scheduler": self.scheduler.describe(),
                "kv_cache_mode": getattr(self.backend, "kv_cache_mode", "n/a"),
                "manifests": self.manifests,
                "validation_report": self.validation_report,
            },
            "decoding_config": cfg.to_dict(),
            "summary": {
                "total_steps": total_steps,
                "total_chars": non_ws_chars,
                "elapsed_sec": round(elapsed, 6),
                "tokens_per_sec": round(total_steps / elapsed, 2) if total_steps > 0 else 0.0,
                "mean_entropy": round(entropy_sum / total_steps, 6) if total_steps > 0 else 0.0,
                "dominant_module_counts": dominant_counts,
                "dominant_module_ratios": {
                    k: round(v / total_steps, 6) if total_steps > 0 else 0.0
                    for k, v in dominant_counts.items()
                },
                "mean_abs_delta_by_module": {
                    k: round(v / total_steps, 6) if total_steps > 0 else 0.0
                    for k, v in abs_delta_sums.items()
                },
                "dialogue_steps": dialogue_steps,
                "narration_steps": narration_steps,
            },
            "steps": steps_trace,
        }
        return trace

    @staticmethod
    def export_trace(trace: Mapping[str, Any], output_path: Union[str, Path]) -> Path:
        """导出规范 UTF-8 JSON Trace 文件，自动创建父目录。"""
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
        return out_p


def validate_trace_schema(trace: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    """
    校验导出 Trace 是否完整符合 `v2.3-token-trace-1.0` 协议（供单测与 T14/T18 回放器自检）。
    """
    errors: List[str] = []
    if trace.get("trace_schema_version") != TRACE_SCHEMA_VERSION:
        errors.append(
            f"trace_schema_version 不匹配：期望 {TRACE_SCHEMA_VERSION}，实际 {trace.get('trace_schema_version')!r}"
        )

    for top_key in (
        "created_at",
        "engine_mode",
        "fusion_mode",
        "prompt",
        "generated_text",
        "stopped_reason",
        "adapter_stack",
        "decoding_config",
        "summary",
        "steps",
    ):
        if top_key not in trace:
            errors.append(f"缺少顶层必需字段：{top_key}")

    steps = trace.get("steps")
    if not isinstance(steps, list):
        errors.append("steps 必须为 list")
        return False, errors

    active_slots = trace.get("adapter_stack", {}).get("active_slots", [])
    expected_branches = [s for s in active_slots if s != "C0"]

    required_step_keys = (
        "step",
        "token_id",
        "token_text",
        "chosen_prob",
        "entropy",
        "module_deltas",
        "dominant_module",
        "top5_candidates",
    )
    for idx, st in enumerate(steps):
        for sk in required_step_keys:
            if sk not in st:
                errors.append(f"step[{idx}] 缺少必需字段：{sk}")
        if st.get("step") != idx:
            errors.append(f"step[{idx}] 索引不连续：{st.get('step')}")
        md = st.get("module_deltas", {})
        if set(md.keys()) != set(expected_branches):
            errors.append(f"step[{idx}] module_deltas 键 {sorted(md.keys())} != 期望分支 {sorted(expected_branches)}")
        for br, info in md.items():
            for mk in ("weighted_delta", "contrib_share", "branch_prob", "prob_without_module", "prob_lift"):
                if mk not in info:
                    errors.append(f"step[{idx}].module_deltas[{br}] 缺少字段：{mk}")
        top5 = st.get("top5_candidates", [])
        if not isinstance(top5, list) or len(top5) == 0 or len(top5) > 5:
            errors.append(f"step[{idx}].top5_candidates 长度异常：{len(top5) if isinstance(top5, list) else type(top5)}")
        else:
            for c_idx, cand in enumerate(top5):
                for ck in ("token_id", "token_text", "fused_prob", "module_probs"):
                    if ck not in cand:
                        errors.append(f"step[{idx}].top5_candidates[{c_idx}] 缺少字段：{ck}")
                if "C0" not in cand.get("module_probs", {}):
                    errors.append(f"step[{idx}].top5_candidates[{c_idx}].module_probs 缺少 C0")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# CLI 入口（支持 `--mock-demo` 与真实 PEFT 多分支挂载）
# ---------------------------------------------------------------------------

def _parse_weights_arg(raw: str) -> Dict[str, float]:
    raw = raw.strip()
    if not raw:
        return {}
    if raw.startswith("{"):
        parsed = json.loads(raw)
        return {str(k): float(v) for k, v in parsed.items()}
    result: Dict[str, float] = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise ValueError(f"无法解析权重项 {pair!r}，请使用 SLOT=VALUE 格式（如 T1=0.65,S1=0.55,R_deai=0.60）")
        k, v = pair.split("=", 1)
        result[k.strip()] = float(v.strip())
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="T13 做法 B：逐词 Logits 融合与每字模块贡献度追踪引擎（支持 --mock-demo 与 PEFT 真实推理）"
    )
    parser.add_argument("--mock-demo", action="store_true", help="运行确定性三轴正交融合 Mock 演示（零外部依赖）")
    parser.add_argument(
        "--slots",
        default="C0,T1,S1,R_deai",
        help="Mock 模式启用的槽位列表（逗号分隔，如 C0,T1,S1,R_deai 或 C0,T2,S2,R_deai）",
    )
    parser.add_argument("--manifests", nargs="+", default=[], help="真实 PEFT 模式的 lora_manifest.json（或其目录）路径列表")
    parser.add_argument(
        "--fusion-mode",
        choices=SUPPORTED_FUSION_MODES,
        default="delta_residual",
        help="Logits 融合公式：delta_residual（默认正交残差）或 convex_linear（凸加权平均对照）",
    )
    parser.add_argument(
        "--weights",
        default="",
        help="各槽位倍率（如 T1=0.60,S1=0.55,R_deai=0.60 或 JSON 字符串）；Mock 默认三轴均衡倍率",
    )
    parser.add_argument(
        "--no-dynamic-schedule",
        action="store_true",
        help="禁用对白/叙述动态倍率调度，改用静态倍率",
    )
    parser.add_argument(
        "--prompt",
        default="【场景】雾港北门税卡，傍晚。学徒带一盏风灯想免税过卡，老哨卫盯着货车不放。\n\n### 正文开始\n",
        help="输入提示词 / 场景骨架",
    )
    parser.add_argument("--greedy", action="store_true", help="启用确定性贪婪解码（等同 do_sample=False, temperature=0.0）")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-unseen-t2-s1", action="store_true", help="仅 T17 封存终测开封后启用")
    parser.add_argument(
        "--kv-cache-mode",
        choices=SUPPORTED_KV_CACHE_MODES,
        default="per_branch_isolated",
        help="真实 PEFT 后端的 KV Cache 策略",
    )
    parser.add_argument("--offload-kv-to-cpu", action="store_true", help="真实 PEFT 后端将非当前分支 KV 暂存 CPU RAM 以节省 8GB 显存")
    parser.add_argument("--no-4bit", action="store_true", help="真实 PEFT 后端禁用 4-bit NF4 量化")
    parser.add_argument("--export-trace", default="", help="导出 v2.3-token-trace-1.0 JSON 文件路径")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not args.mock_demo and not args.manifests:
        parser.error("请指定 --mock-demo 运行零依赖示范，或通过 --manifests 提供适配器清单以启用真实 PEFT 后端。")

    scheduler: BaseWeightScheduler = (
        StaticWeightScheduler() if args.no_dynamic_schedule else DialogueNarrationWeightScheduler()
    )
    decoding = DecodingConfig(
        do_sample=not args.greedy,
        temperature=0.0 if args.greedy else args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )

    if args.mock_demo:
        slots = [s.strip() for s in args.slots.split(",") if s.strip()]
        manifests = build_mock_demo_manifests(slots=slots)
        branch_slots = [s for s in slots if s != "C0"]
        if args.weights:
            weights = _parse_weights_arg(args.weights)
        else:
            default_map = {"C0": 1.0, "T1": 0.60, "T2": 0.60, "S1": 0.55, "S2": 0.55, "R_deai": 0.60}
            weights = {s: default_map.get(s, 0.5) for s in slots}
        backend: BaseLogitsBackend = MockMultiBranchLogitsBackend(branch_slots=branch_slots)
        engine = LogitsFusionEngine(
            backend=backend,
            manifests=manifests,
            base_weights=weights,
            fusion_mode=args.fusion_mode,
            scheduler=scheduler,
            allow_unseen_t2_s1_semantic=args.allow_unseen_t2_s1,
        )
    else:
        manifest_paths = [Path(p) for p in args.manifests]
        manifests = [load_manifest(p) for p in manifest_paths]
        adapter_paths: Dict[str, Path] = {}
        for p, m in zip(manifest_paths, manifests):
            slot = str(m.get("slot"))
            adapter_paths[slot] = p if p.is_dir() else p.parent

        branch_manifests = [m for m in manifests if m.get("slot") != "C0"]
        inferred_parent_mode = (
            str(branch_manifests[0].get("parent_mode", "base_plus_frozen_c0"))
            if branch_manifests
            else "base_plus_frozen_c0"
        )
        base_model_id = str(manifests[0].get("base_model", DEFAULT_BASE_MODEL))
        base_rev = str(manifests[0].get("base_revision", DEFAULT_BASE_REVISION))
        weights = _parse_weights_arg(args.weights) if args.weights else {str(m["slot"]): 0.6 for m in branch_manifests}
        if any(m.get("slot") == "C0" for m in manifests) and "C0" not in weights:
            weights["C0"] = 1.0

        # 先过硬门禁，再加载昂贵的 4-bit 模型权重
        pre_report = validate_adapter_stack(
            manifests=manifests,
            expected_base_model=base_model_id,
            expected_base_revision=base_rev,
            scales=weights,
            allow_unseen_t2_s1_semantic=args.allow_unseen_t2_s1,
        )
        if not pre_report["ok"]:
            raise ManifestGateError(
                f"挂载前清单硬门禁拦截：{'; '.join(pre_report['diffs'])}",
                validation_report=pre_report,
            )

        backend = PeftMultiBranchLogitsBackend(
            base_model_id=base_model_id,
            adapter_paths=adapter_paths,
            parent_mode=inferred_parent_mode,
            base_revision=base_rev,
            load_in_4bit=not args.no_4bit,
            kv_cache_mode=args.kv_cache_mode,
            offload_branch_kv_to_cpu=args.offload_kv_to_cpu,
            auto_load=True,
        )
        engine = LogitsFusionEngine(
            backend=backend,
            manifests=manifests,
            base_weights=weights,
            fusion_mode=args.fusion_mode,
            scheduler=scheduler,
            expected_base_model=base_model_id,
            expected_base_revision=base_rev,
            allow_unseen_t2_s1_semantic=args.allow_unseen_t2_s1,
        )

    trace = engine.generate(prompt=args.prompt, decoding_config=decoding)
    if args.export_trace:
        out_path = engine.export_trace(trace, args.export_trace)
        print(f"[Trace Exported] {out_path} (schema={trace['trace_schema_version']})")

    summary = trace["summary"]
    print(f"=== 做法 B 逐词 Logits 融合完成 ({trace['engine_mode']} | {trace['fusion_mode']}) ===")
    print(f"活跃槽位：{trace['adapter_stack']['active_slots']} | 基础倍率：{trace['adapter_stack']['base_weights']}")
    if trace["adapter_stack"]["validation_report"].get("warnings"):
        for w in trace["adapter_stack"]["validation_report"]["warnings"]:
            print(f"[WARNING] {w}")
    print(f"生成正文（{summary['total_steps']} steps / {summary['total_chars']} chars）：")
    print(trace["generated_text"])
    print(
        f"主导模块分布：{summary['dominant_module_counts']} | "
        f"平均熵：{summary['mean_entropy']:.4f} | "
        f"对白/叙述步数：{summary['dialogue_steps']}/{summary['narration_steps']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
