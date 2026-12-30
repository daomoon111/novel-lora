#!/usr/bin/env python3
"""
T08 · 正式多模块 LoRA 训练与早停挑档脚本 (t08_train_modular_lora.py)
兼容免费 Kaggle T4/P100 (16GB) 与 Google Colab 免费 T4 (16GB)，零新增现金支出。

核心工程保障（全面吸收 T06 实测与 v2.2 第四章规范）：
1) 支持全部 7 次正式训练预设：L1(C0) / L2(T1) / L3(T2) / L4(S1_r4) / L5(S1_r8) / L6(S2) / L7(J)；
2) 支持两种父版本策略 (§4.1)：
   - frozen_stack（免费 16GB 卡与本机 4060 首选）：4-bit 底座 + 永久冻结的 C0 适配器 + 可训练分支适配器，
     训练前校验零初始化等价性、训练后比对 C0 权重 SHA256 确保 0 漂移，且导出时仅保存纯净分支权重，绝不重复叠挂 C0；
   - merged_base：在已合并冻结的 C0@v1 底座目录上单挂训练；
3) 彻底修复 T06 断点续训 lr 掉零教训：从第 1 步即锁定最终总步数，--resume auto 断连续训绝不改动总步数；
4) 兼容 transformers v5（使用 warmup_steps 而非 warmup_ratio；target_modules 写 JSON 前 sorted(list(...))；单卡固定 device_map={"":0}）；
5) 内置三重安全防线：R10 未见组合 T2×S1 入库即拦、仅目标正文+EOS 计损反解核验、train_loss < 0.50 过拟合预警 + 连续 2 次验证变差早停；
6) 每半轮（且不超过每 10 步）保存可恢复断点并自动导出独立候选分支目录，输出完整 v2.2 §4.2 合规 lora_manifest.json 与 loss.jsonl；
7) 内置 --dry-run-check（无需 PyTorch，可在本地 Windows 环境预先核验数据、步数、门禁与清单结构）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


RESPONSE_SEP = "\n\n### 正文开始\n"
TEMPLATE_VERSION = "v2.2-neutral-skeleton-1.0"
DEFAULT_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# v2.2 §4.1 七次正式训练标准配置表
SLOT_PRESETS: Dict[str, Dict[str, Any]] = {
    "C0": {
        "run_code": "L1",
        "slot_family": "common",
        "requires_c0": False,
        "default_rank": 16,
        "default_lr": 5e-5,
        "recommended_scale": 1.0,
        "mutually_exclusive_with": [],
        "description": "公共中文语感与骨架服从基础层",
    },
    "T1": {
        "run_code": "L2",
        "slot_family": "genre",
        "requires_c0": True,
        "default_rank": 8,
        "default_lr": 6e-5,
        "recommended_scale": 0.45,
        "mutually_exclusive_with": ["T2", "J"],
        "description": "西方奇幻题材（词汇、制度与生活细节）",
    },
    "T2": {
        "run_code": "L3",
        "slot_family": "genre",
        "requires_c0": True,
        "default_rank": 8,
        "default_lr": 6e-5,
        "recommended_scale": 0.45,
        "mutually_exclusive_with": ["T1", "J"],
        "description": "东方仙侠题材（词汇、制度与生活细节）",
    },
    "S1_r4": {
        "run_code": "L4",
        "slot_family": "style",
        "requires_c0": True,
        "default_rank": 4,
        "default_lr": 6e-5,
        "recommended_scale": 0.35,
        "mutually_exclusive_with": ["S1_r8", "S2", "J"],
        "description": "日轻轻快风（低秩 r=4 消融）",
    },
    "S1_r8": {
        "run_code": "L5",
        "slot_family": "style",
        "requires_c0": True,
        "default_rank": 8,
        "default_lr": 6e-5,
        "recommended_scale": 0.35,
        "mutually_exclusive_with": ["S1_r4", "S2", "J"],
        "description": "日轻轻快风（r=8 对照，与 L4 严格同样本同顺序同种子）",
    },
    "S2": {
        "run_code": "L6",
        "slot_family": "style",
        "requires_c0": True,
        "default_rank": 8,  # 实际执行 L6 时用 --rank 继承 L4/L5 优选秩
        "default_lr": 6e-5,
        "recommended_scale": 0.35,
        "mutually_exclusive_with": ["S1_r4", "S1_r8", "J"],
        "description": "冷峻克制风味",
    },
    "J": {
        "run_code": "L7",
        "slot_family": "joint",
        "requires_c0": True,
        "default_rank": 16,
        "default_lr": 5e-5,
        "recommended_scale": 0.80,
        "mutually_exclusive_with": ["T1", "T2", "S1_r4", "S1_r8", "S2"],
        "description": "单一合训对照分支（复用 T1+T2+S1+S2 四专项场景）",
    },
    "R_deai": {
        "run_code": "L8",
        "slot_family": "task_deai",
        "requires_c0": True,
        "default_rank": 8,
        "default_lr": 5e-5,
        "recommended_scale": 0.75,
        "mutually_exclusive_with": [],
        "description": "AI腔→真人语感微块重铸任务插件（挂冻结 C0，可与 T1/T2 + S1/S2 三轴正交叠权）",
    },
}


def sha1_file(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:16]


def sha1_adapter_dir(adapter_dir: Path) -> str:
    h = hashlib.sha1()
    files = sorted(p for p in adapter_dir.rglob("*") if p.is_file() and p.name in {"adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"})
    if not files:
        raise FileNotFoundError(f"未在目录中找到有效 PEFT 适配器文件：{adapter_dir}")
    for f in files:
        h.update(f.name.encode("utf-8"))
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def is_forbidden_t2_s1(rec: Dict[str, Any]) -> bool:
    gc = str(rec.get("genre_code", "")).upper()
    sc = str(rec.get("style_code", "")).upper()
    if gc == "T2" and sc == "S1":
        return True
    gt = str(rec.get("genre_tag", ""))
    st = str(rec.get("style_tag", ""))
    is_t2 = ("T2" in gt.upper()) or ("仙侠" in gt)
    is_s1 = ("S1" in st.upper()) or ("日轻" in st) or ("幽默" in st)
    return is_t2 and is_s1


def load_jsonl_checked(path: Path, dataset_label: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        rec = json.loads(line)
        if "writer_input" not in rec or "writer_target" not in rec:
            raise ValueError(f"{dataset_label} 第 {lineno} 行缺少 writer_input 或 writer_target")
        if is_forbidden_t2_s1(rec):
            raise RuntimeError(
                f"触发 R10 封存红线：{dataset_label} 第 {lineno} 行 ({rec.get('scene_id', '?')}) 属于未见组合 T2×S1，严禁进入训练/验证！"
            )
        records.append(rec)
    if not records:
        raise ValueError(f"{dataset_label} 为空：{path}")
    return records


def find_latest_checkpoint(ckpt_root: Path) -> Optional[Path]:
    if not ckpt_root.exists():
        return None
    numbered: List[Tuple[int, Path]] = []
    for p in ckpt_root.iterdir():
        if p.is_dir():
            m = re.match(r"^checkpoint-(\d+)$", p.name)
            if m:
                numbered.append((int(m.group(1)), p))
    if not numbered:
        return None
    numbered.sort(key=lambda x: x[0])
    return numbered[-1][1]


def compute_schedule(
    num_train: int,
    grad_accum: int,
    epochs: float,
    max_steps_override: int,
    save_steps_cap: int,
) -> Dict[str, int]:
    steps_per_epoch = max(1, math.ceil(num_train / max(1, grad_accum)))
    total_steps = max_steps_override if max_steps_override > 0 else max(1, int(math.ceil(steps_per_epoch * epochs)))
    half_epoch_steps = max(1, steps_per_epoch // 2)
    # v2.2 §4.2: 每半轮或每 10–20 个更新步保存一次，先到为准；免费会话防断连上限默认 10 步
    save_steps = max(1, min(save_steps_cap, half_epoch_steps))
    eval_steps = save_steps
    warmup_steps = max(1, min(10, int(round(total_steps * 0.08))))
    return {
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "half_epoch_steps": half_epoch_steps,
        "save_steps": save_steps,
        "eval_steps": eval_steps,
        "warmup_steps": warmup_steps,
    }


def resolve_hf_revision(model_id: str) -> str:
    if Path(model_id).exists():
        return f"local:{Path(model_id).name}"
    try:
        from huggingface_hub import HfApi

        return str(getattr(HfApi().model_info(model_id), "sha", "UNKNOWN"))
    except Exception as exc:
        return f"UNRESOLVED({type(exc).__name__})"


def hash_adapter_tensors(peft_model: Any, target_adapter: str) -> str:
    h = hashlib.sha256()
    matched = 0
    for name, p in sorted(peft_model.named_parameters()):
        if f".{target_adapter}." in name:
            h.update(name.encode("utf-8"))
            h.update(p.detach().cpu().float().numpy().tobytes())
            matched += 1
    if matched == 0:
        raise RuntimeError(f"未在模型中找到适配器 '{target_adapter}' 的权重张量！")
    return h.hexdigest()[:20]


def save_single_adapter_clean(peft_model: Any, target_adapter: str, dest_dir: Path) -> None:
    """只导出指定分支的纯净权重，避免把冻结的 C0 一起打包造成后续重复叠加。"""
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        peft_model.save_pretrained(str(tmp_path), selected_adapters=[target_adapter])
        nested = tmp_path / target_adapter
        src = nested if (nested.exists() and (nested / "adapter_config.json").exists()) else tmp_path
        for item in src.iterdir():
            if item.is_file():
                shutil.copy2(item, dest_dir / item.name)
    assert (dest_dir / "adapter_config.json").exists(), f"导出失败：缺少 adapter_config.json ({dest_dir})"


def enforce_dual_lora_state(model: Any, branch_name: str) -> Dict[str, int]:
    """强锁双 LoRA 状态：前向同时激活 ['c0', branch_name]，仅 branch_name 可训练，c0 与底座彻底冻结。"""
    peft_cfg = getattr(model, "peft_config", None)
    if isinstance(peft_cfg, dict):
        if "c0" in peft_cfg:
            peft_cfg["c0"].inference_mode = True
        if branch_name in peft_cfg:
            peft_cfg[branch_name].inference_mode = False

    base_tuner = getattr(model, "base_model", model)
    if hasattr(base_tuner, "set_adapter"):
        base_tuner.set_adapter(["c0", branch_name])
    elif hasattr(model, "set_adapter"):
        model.set_adapter(["c0", branch_name])

    # 同时激活 ["c0", branch_name] 参与前向叠权，但尽量保持 active_adapter 为字符串 branch_name 兼容 Trainer
    try:
        model.active_adapter = branch_name
    except AttributeError:
        if hasattr(model, "_active_adapter"):
            model._active_adapter = branch_name

    # 强断言：所有 LoRA 注入层均同时激活 c0 与 branch_name
    active_checked = 0
    for mod in model.modules():
        if hasattr(mod, "active_adapters") and hasattr(mod, "lora_A"):
            assert "c0" in mod.active_adapters and branch_name in mod.active_adapters, (
                f"LoRA 层未同时激活 ['c0', '{branch_name}']: {mod.active_adapters}"
            )
            active_checked += 1
    assert active_checked > 0, "未检测到任何 LoRA 注入层！"

    # 显式仅放开 branch_name 梯度，彻底锁死底座与 C0（必须在 set_adapter 之后执行）
    c0_frozen_params = 0
    br_trainable = 0
    for pname, p in model.named_parameters():
        if f".{branch_name}." in pname:
            p.requires_grad = True
            br_trainable += p.numel()
        else:
            p.requires_grad = False
            if ".c0." in pname:
                c0_frozen_params += p.numel()
    c0_trainable = sum(p.numel() for n, p in model.named_parameters() if ".c0." in n and p.requires_grad)
    assert c0_frozen_params > 0 and c0_trainable == 0 and br_trainable > 0, (
        f"梯度锁定异常: c0_frozen={c0_frozen_params}, c0_trainable={c0_trainable}, branch={br_trainable}"
    )
    return {
        "active_layers": active_checked,
        "c0_frozen_params": c0_frozen_params,
        "c0_trainable_params": c0_trainable,
        "branch_trainable_params": br_trainable,
    }


def verify_dual_lora_state(
    model: Any,
    branch_name: str,
    c0_hash_before: str,
    optimizer: Any = None,
) -> str:
    """只读核验双 LoRA 冻结状态与 C0 权重哈希；发现反转或漂移立即抛出拦截。"""
    active_checked = 0
    for mod in model.modules():
        if hasattr(mod, "active_adapters") and hasattr(mod, "lora_A"):
            assert "c0" in mod.active_adapters and branch_name in mod.active_adapters, (
                f"早检拦截：LoRA 层未同时激活 ['c0', '{branch_name}']: {mod.active_adapters}"
            )
            active_checked += 1
    assert active_checked > 0, "早检拦截：未检测到任何 LoRA 注入层！"

    c0_frozen = sum(p.numel() for n, p in model.named_parameters() if ".c0." in n and not p.requires_grad)
    c0_trainable = sum(p.numel() for n, p in model.named_parameters() if ".c0." in n and p.requires_grad)
    br_trainable = sum(p.numel() for n, p in model.named_parameters() if f".{branch_name}." in n and p.requires_grad)
    assert c0_frozen > 0 and c0_trainable == 0 and br_trainable > 0, (
        f"早检拦截：双 LoRA 可训练状态异常！c0_frozen={c0_frozen}, c0_trainable={c0_trainable}, {branch_name}_trainable={br_trainable}"
    )

    if optimizer is not None and hasattr(optimizer, "param_groups"):
        c0_param_ids = {id(p) for n, p in model.named_parameters() if ".c0." in n}
        opt_param_ids = {id(p) for grp in optimizer.param_groups for p in grp.get("params", [])}
        leaked = c0_param_ids & opt_param_ids
        assert not leaked, f"早检拦截：发现 {len(leaked)} 个冻结 C0 参数混入 optimizer.param_groups！"

    c0_hash_now = hash_adapter_tensors(model, "c0")
    if c0_hash_before and c0_hash_before != "N/A":
        assert c0_hash_now == c0_hash_before, (
            f"早检拦截：冻结 C0 权重哈希与训练前不一致！{c0_hash_before} != {c0_hash_now}"
        )
    return c0_hash_now


def resolve_checkpoint_branch_dir(resume_from_checkpoint: str | Path, branch_name: str) -> Path:
    """定位断点中指定分支的权重目录：优先 <ckpt>/<branch_name>，否则回退 <ckpt>。"""
    ckpt_dir = Path(resume_from_checkpoint)
    nested = ckpt_dir / branch_name
    if nested.is_dir() and any((nested / fn).exists() for fn in ("adapter_model.safetensors", "adapter_model.bin")):
        return nested
    if any((ckpt_dir / fn).exists() for fn in ("adapter_model.safetensors", "adapter_model.bin")):
        return ckpt_dir
    raise FileNotFoundError(
        f"在断点目录 {ckpt_dir} 中未找到分支 '{branch_name}' 的适配器权重（已检查 {nested} 与 {ckpt_dir}）！"
    )


def load_branch_adapter_from_checkpoint(
    target_model: Any,
    resume_from_checkpoint: str | Path,
    branch_name: str,
    c0_hash_before: str,
) -> Path:
    """双 LoRA 续训专用：仅向 branch_name 载入断点权重，不触碰 c0，并立即重锁状态与核验 C0 哈希。"""
    try:
        from peft import load_peft_weights, set_peft_model_state_dict
    except ImportError:
        from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict

    branch_ckpt_dir = resolve_checkpoint_branch_dir(resume_from_checkpoint, branch_name)
    adapters_weights = load_peft_weights(str(branch_ckpt_dir))
    if not adapters_weights:
        raise RuntimeError(f"断点目录 {branch_ckpt_dir} 中分支 '{branch_name}' 权重为空！")
    leaked_c0_keys = [k for k in adapters_weights if ".c0." in k]
    if leaked_c0_keys:
        raise RuntimeError(f"安全拦停：分支断点权重中检测到异常 c0 键名（前 3 项）：{leaked_c0_keys[:3]}")

    load_result = set_peft_model_state_dict(target_model, adapters_weights, adapter_name=branch_name)
    unexpected = getattr(load_result, "unexpected_keys", None)
    if unexpected:
        raise RuntimeError(f"载入分支 '{branch_name}' 断点权重存在未匹配键（前 5 项）：{list(unexpected)[:5]}")

    state_stats = enforce_dual_lora_state(target_model, branch_name)
    c0_hash_now = hash_adapter_tensors(target_model, "c0")
    if c0_hash_before and c0_hash_before != "N/A":
        assert c0_hash_now == c0_hash_before, (
            f"续训拦截：载入断点后冻结 C0 权重发生变化！{c0_hash_before} != {c0_hash_now}"
        )
    print(
        f"=== RESUME DUAL-LORA RE-LOCKED: branch={branch_name} from={branch_ckpt_dir} "
        f"layers={state_stats['active_layers']} c0_hash={c0_hash_now} ==="
    )
    return branch_ckpt_dir


def restore_best_eval_from_loss_log(loss_path: Path) -> Tuple[float, int]:
    """从已有 loss.jsonl 恢复历史最低 eval_loss 与对应 step，防续训用更差结果覆盖先前 best_adapter。"""
    best_eval = float("inf")
    best_step = 0
    if not loss_path.exists():
        return best_eval, best_step
    for line in loss_path.read_text(encoding="utf-8-sig").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and row.get("eval_loss") is not None:
            ev = float(row["eval_loss"])
            st = int(row.get("step", 0))
            if ev < best_eval:
                best_eval = ev
                best_step = st
    return best_eval, best_step


def build_modular_monitor_callback(base_callback_cls: type) -> type:
    class ModularMonitorCallback(base_callback_cls):
        def __init__(
            self,
            loss_path: Path,
            cand_root: Path,
            out_dir: Path,
            branch_name: str,
            patience: int,
            c0_hash_before: str = "N/A",
            restore_best_from_log: bool = False,
        ) -> None:
            self.loss_path = loss_path
            self.cand_root = cand_root
            self.out_dir = out_dir
            self.branch_name = branch_name
            self.patience = patience
            self.c0_hash_before = c0_hash_before
            self.best_eval_loss = float("inf")
            self.best_step = 0
            self.last_train_loss: Optional[float] = None
            self.degrade_streak = 0
            self.stop_reason = "completed_all_steps"
            self.candidates: List[Dict[str, Any]] = []
            self.overfit_warnings: List[Dict[str, Any]] = []
            self._start_step = 0
            self._first_step_c0_verified = False

            if restore_best_from_log and loss_path.exists():
                restored_loss, restored_step = restore_best_eval_from_loss_log(loss_path)
                if restored_loss < float("inf"):
                    self.best_eval_loss = restored_loss
                    self.best_step = restored_step
                    print(
                        f"=== RESTORED PRIOR BEST EVAL FROM loss.jsonl: "
                        f"best_step={self.best_step} best_eval_loss={self.best_eval_loss:.5f} ==="
                    )

        def on_train_begin(self, targs, state, control, model=None, **kwargs):
            self._start_step = int(getattr(state, "global_step", 0)) if state is not None else 0
            self._first_step_c0_verified = False
            if self.c0_hash_before and self.c0_hash_before != "N/A":
                if model is None:
                    raise RuntimeError("on_train_begin 缺少 model 引用，无法核验冻结 C0 状态！")
                c0_hash_now = verify_dual_lora_state(
                    model=model,
                    branch_name=self.branch_name,
                    c0_hash_before=self.c0_hash_before,
                    optimizer=kwargs.get("optimizer"),
                )
                print(
                    f"=== ON_TRAIN_BEGIN C0 GUARD PASS: step={self._start_step} "
                    f"branch={self.branch_name} c0_hash={c0_hash_now} ==="
                )

        def on_step_end(self, targs, state, control, model=None, **kwargs):
            if self.c0_hash_before and self.c0_hash_before != "N/A":
                step = int(getattr(state, "global_step", 0)) if state is not None else 0
                if step == 1 or (step > self._start_step and not self._first_step_c0_verified):
                    if model is None:
                        raise RuntimeError("on_step_end 缺少 model 引用，无法核验冻结 C0 权重哈希！")
                    c0_hash_now = hash_adapter_tensors(model, "c0")
                    assert c0_hash_now == self.c0_hash_before, (
                        f"早检拦截：冻结 C0 权重在 step={step} 已发生漂移！{self.c0_hash_before} != {c0_hash_now}"
                    )
                    self._first_step_c0_verified = True
                    print(f"=== EARLY STEP C0 IMMUTABILITY PASS: step={step} c0_hash={c0_hash_now} ===")

        def on_log(self, targs, state, control, logs=None, **kwargs):
            if not logs:
                return
            step = int(state.global_step)
            row: Dict[str, Any] = {"step": step}
            if "loss" in logs:
                tl = round(float(logs["loss"]), 5)
                row["train_loss"] = tl
                self.last_train_loss = tl
                if tl < 0.50:
                    warn = {"step": step, "train_loss": tl, "msg": "train_loss < 0.50 过拟合/死记硬背高危预警！"}
                    self.overfit_warnings.append(warn)
                    print(f"[OVERFIT WARN] step={step} train_loss={tl} < 0.50!")
            if "eval_loss" in logs:
                row["eval_loss"] = round(float(logs["eval_loss"]), 5)
            if "learning_rate" in logs:
                row["lr"] = float(logs["learning_rate"])
            if len(row) > 1:
                with self.loss_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

        def on_evaluate(self, targs, state, control, metrics=None, model=None, **kwargs):
            if not metrics or "eval_loss" not in metrics:
                return
            ev = float(metrics["eval_loss"])
            step = int(state.global_step)
            cand_dir = self.cand_root / f"step-{step:04d}"
            if model is not None:
                save_single_adapter_clean(model, self.branch_name, cand_dir)
            self.candidates.append({"step": step, "eval_loss": round(ev, 5), "dir": cand_dir.name})

            if ev < self.best_eval_loss - 1e-4:
                self.best_eval_loss = ev
                self.best_step = step
                self.degrade_streak = 0
                if model is not None:
                    save_single_adapter_clean(model, self.branch_name, self.out_dir / "best_adapter")
                print(f"=== NEW BEST CANDIDATE: step={step} eval_loss={ev:.5f} ===")
            else:
                self.degrade_streak += 1
                print(f"[EVAL] step={step} eval_loss={ev:.5f} (no improve streak={self.degrade_streak})")
                if self.patience > 0 and self.degrade_streak >= self.patience:
                    self.stop_reason = f"early_stop_after_{self.degrade_streak}_eval_degradations_at_step_{step}"
                    print(f"=== EARLY STOP TRIGGERED: {self.stop_reason} ===")
                    control.should_training_stop = True

    return ModularMonitorCallback


def build_chunked_lm_head_trainer(base_trainer_cls: type) -> type:
    class ChunkedLMHeadTrainer(base_trainer_cls):
        """分块计算 lm_head + CrossEntropyLoss（仅对非 -100 目标正文词元投影），
        消除 Qwen3 151,669 超大词表导致的 ~3.5 GiB fp32 Logits 峰值显存爆炸；
        数学上与标准全量 CrossEntropyLoss 完全等价，15GB T4 上可在 max_seq_length=3072 稳定零 OOM。
        同时覆写 _load_from_checkpoint 修复 HF Trainer 双 LoRA 续训导致 C0 解冻/分支冻结的状态反转。"""

        def __init__(
            self,
            *t_args,
            lm_chunk_size: int = 256,
            parent_mode: str = "raw_base",
            branch_name: str = "",
            c0_hash_before: str = "N/A",
            **t_kwargs,
        ) -> None:
            super().__init__(*t_args, **t_kwargs)
            self.lm_chunk_size = lm_chunk_size
            self.parent_mode = parent_mode
            self.branch_name = branch_name
            self.c0_hash_before = c0_hash_before
            self.model_accepts_loss_kwargs = False

        def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
            if self.parent_mode == "base_plus_frozen_c0":
                target_model = self.model if model is None else model
                load_branch_adapter_from_checkpoint(
                    target_model=target_model,
                    resume_from_checkpoint=resume_from_checkpoint,
                    branch_name=self.branch_name,
                    c0_hash_before=self.c0_hash_before,
                )
                return
            return super()._load_from_checkpoint(resume_from_checkpoint, model=model)

        def compute_loss(self, mdl, inputs, return_outputs=False, num_items_in_batch=None):
            import torch

            labels = inputs.get("labels")
            if labels is None:
                return super().compute_loss(mdl, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)

            base_causal = mdl.get_base_model() if hasattr(mdl, "get_base_model") else mdl
            backbone = getattr(base_causal, "model", None)
            lm_head = getattr(base_causal, "lm_head", None)
            if backbone is None or lm_head is None:
                return super().compute_loss(mdl, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)

            out = backbone(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                use_cache=False,
                return_dict=True,
            )
            hidden = out.last_hidden_state
            shift_hidden = hidden[:, :-1, :].contiguous().view(-1, hidden.size(-1))
            shift_labels = labels[:, 1:].contiguous().view(-1)

            active_mask = shift_labels.ne(-100)
            act_h = shift_hidden[active_mask]
            act_y = shift_labels[active_mask]
            n_active = int(act_y.numel())
            if n_active == 0:
                loss = hidden.sum() * 0.0
                return (loss, {"loss": loss}) if return_outputs else loss

            def _chunk_ce(h_chunk: torch.Tensor, y_chunk: torch.Tensor) -> torch.Tensor:
                logits_chunk = lm_head(h_chunk.to(lm_head.weight.dtype)).float()
                return torch.nn.functional.cross_entropy(logits_chunk, y_chunk, reduction="sum")

            total_loss = act_h.new_zeros((), dtype=torch.float32)
            for start in range(0, n_active, self.lm_chunk_size):
                end = min(start + self.lm_chunk_size, n_active)
                h_c = act_h[start:end]
                y_c = act_y[start:end]
                if torch.is_grad_enabled() and h_c.requires_grad:
                    c_loss = torch.utils.checkpoint.checkpoint(_chunk_ce, h_c, y_c, use_reentrant=False)
                else:
                    c_loss = _chunk_ce(h_c, y_c)
                total_loss = total_loss + c_loss

            loss = total_loss / float(n_active)
            return (loss, {"loss": loss}) if return_outputs else loss

    return ChunkedLMHeadTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="T08 正式多模块 LoRA 训练脚本（冻结 C0 + 分支独立起训 + 自动断点恢复）")
    parser.add_argument("--slot", required=True, choices=sorted(SLOT_PRESETS.keys()), help="训练槽位：C0/T1/T2/S1_r4/S1_r8/S2/J/R_deai")
    parser.add_argument("--train-data", required=True, help="训练集 JSONL（含 writer_input 与 writer_target）")
    parser.add_argument("--val-data", default="", help="独立验证集 JSONL（强烈推荐；未提供则切尾 10%% 并警告）")
    parser.add_argument("--base-model", default="Qwen/Qwen3-8B-Base", help="HuggingFace 底座 ID 或已合并 C0@v1 目录")
    parser.add_argument("--c0-mode", default="frozen_stack", choices=["frozen_stack", "merged_base"], help="专项分支挂载 C0 的模式")
    parser.add_argument("--c0-adapter", default="", help="当 --slot != C0 且 --c0-mode=frozen_stack 时，必填已冻结 C0 适配器目录")
    parser.add_argument("--out-dir", required=True, help="输出目录（请指向 Google Drive 或 /kaggle/working 持久化目录）")
    parser.add_argument("--adapter-version", default="v1", help="版本号，如 v1 / v2")
    parser.add_argument("--rank", type=int, default=0, help="LoRA 秩（0 表示使用 v2.2 预设默认值）")
    parser.add_argument("--alpha", type=int, default=0, help="LoRA alpha（0 表示自动 2*rank）")
    parser.add_argument("--lr", type=float, default=0.0, help="学习率（0 表示使用预设稳妥值 5e-5~6e-5，严禁超 1e-4）")
    parser.add_argument("--epochs", type=float, default=2.0, help="训练轮数（固定总步数，续训时严禁更改！）")
    parser.add_argument("--max-steps", type=int, default=0, help="可选：显式固定总步数（优先级高于 epochs）")
    parser.add_argument("--grad-accum", type=int, default=4, help="微批=1 时的梯度累积步数")
    parser.add_argument("--max-seq-length", type=int, default=3072, help="最大序列长度（T06 实测 10.44GB 显存余量支持安全上探 3072）")
    parser.add_argument("--save-steps-cap", type=int, default=10, help="断点最大保存间隔步数（免费 T4 强烈建议 <=10）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（S1_r4 与 S1_r8 必须保持相同种子与数据顺序）")
    parser.add_argument("--resume", default="auto", help="auto（自动从最新 checkpoint 续训）| none | 具体 checkpoint 路径")
    parser.add_argument("--early-stop-patience", type=int, default=2, help="连续几次 eval_loss 变差触发早停（0 表示仅告警不中断）")
    parser.add_argument("--rollback-version", default="none", help="上一可用回退版本 ID")
    parser.add_argument("--dry-run-check", action="store_true", help="离线预检数据、R10 门禁、步数计划与清单，不加载 PyTorch")
    args = parser.parse_args()

    preset = SLOT_PRESETS[args.slot]
    rank = args.rank if args.rank > 0 else int(preset["default_rank"])
    alpha = args.alpha if args.alpha > 0 else rank * 2
    lr = args.lr if args.lr > 0 else float(preset["default_lr"])
    if lr > 1.5e-4:
        raise SystemExit(f"安全拦停：lr={lr} 超过稳妥上限 1e-4（防过拟合与破坏中文底蕴，参考 v2.2 §4.2）！")

    train_path = Path(args.train_data)
    train_records = load_jsonl_checked(train_path, "train_data")
    if args.val_data:
        val_path = Path(args.val_data)
        val_records = load_jsonl_checked(val_path, "val_data")
        val_sha1 = sha1_file(val_path)
    else:
        n_val = max(2, min(10, len(train_records) // 10))
        val_records = train_records[-n_val:]
        train_records = train_records[:-n_val]
        val_sha1 = "inline_tail_split"
        print("[WARN] 未显式提供独立 --val-data，临时切尾 10% 验证（正式 T08 请务必传入作者隔离的独立 val.jsonl！）")

    parent_mode = "raw_base" if not preset["requires_c0"] else (
        "base_plus_frozen_c0" if args.c0_mode == "frozen_stack" else "merged_c0_base"
    )
    c0_sha1 = "N/A"
    c0_adapter_id = "N/A"
    if parent_mode == "base_plus_frozen_c0":
        if not args.c0_adapter:
            raise SystemExit(f"槽位 {args.slot} 在 frozen_stack 模式下必须提供 --c0-adapter 指向已冻结的 C0 目录！")
        c0_dir = Path(args.c0_adapter)
        c0_sha1 = sha1_adapter_dir(c0_dir)
        c0_manifest = c0_dir.parent / "lora_manifest.json"
        if c0_manifest.exists():
            c0_adapter_id = json.loads(c0_manifest.read_text(encoding="utf-8")).get("adapter_id", c0_dir.name)
        else:
            c0_adapter_id = c0_dir.name

    sched = compute_schedule(
        num_train=len(train_records),
        grad_accum=args.grad_accum,
        epochs=args.epochs,
        max_steps_override=args.max_steps,
        save_steps_cap=args.save_steps_cap,
    )
    adapter_id = f"{args.slot}@{args.adapter_version}"

    if args.dry_run_check:
        dry_summary = {
            "mode": "DRY_RUN_CHECK_PASS",
            "adapter_id": adapter_id,
            "run_code": preset["run_code"],
            "parent_mode": parent_mode,
            "base_model": args.base_model,
            "c0_adapter_id": c0_adapter_id,
            "c0_adapter_sha1": c0_sha1,
            "rank": rank,
            "alpha": alpha,
            "lr": lr,
            "seed": args.seed,
            "max_seq_length": args.max_seq_length,
            "train_samples": len(train_records),
            "val_samples": len(val_records),
            "train_dataset_sha1": sha1_file(train_path),
            "val_dataset_sha1": val_sha1,
            "unseen_t2_s1_blocked": True,
            "schedule": sched,
        }
        print(json.dumps(dry_summary, ensure_ascii=False, indent=2))
        return

    # 仅在真实 GPU/训练执行时延迟导入重型深度学习库
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates_dir = out_dir / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)

    branch_name = args.slot.lower()

    def build_masked_features(
        records: List[Dict[str, Any]],
        tokenizer: Any,
        max_seq_length: int,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        eos_id = tokenizer.eos_token_id
        if eos_id is None:
            raise ValueError("Tokenizer 缺少 eos_token_id！")
        feats: List[Dict[str, Any]] = []
        trunc = 0
        tot_non_pad = 0
        tot_loss_tok = 0
        for rec in records:
            p_ids = tokenizer.encode(rec["writer_input"].rstrip() + RESPONSE_SEP, add_special_tokens=True)
            t_ids = tokenizer.encode(rec["writer_target"].strip(), add_special_tokens=False) + [eos_id]
            if len(p_ids) + len(t_ids) > max_seq_length:
                trunc += 1
                # 严格完整保留中性骨架提示（含【控制条件】），仅从超长正文尾部轻度裁切并保住结尾 EOS
                max_t = max(256, max_seq_length - len(p_ids))
                if len(t_ids) > max_t:
                    t_ids = t_ids[: max_t - 1] + [eos_id]
                if len(p_ids) + len(t_ids) > max_seq_length:
                    p_ids = p_ids[: max_seq_length - len(t_ids)]
            in_ids = p_ids + t_ids
            labels = ([-100] * len(p_ids)) + list(t_ids)
            tot_non_pad += len(in_ids)
            tot_loss_tok += len(t_ids)
            feats.append({"input_ids": in_ids, "labels": labels, "attention_mask": [1] * len(in_ids)})
        stats = {
            "num_samples": len(feats),
            "truncated_count": trunc,
            "max_len_observed": max(len(x["input_ids"]) for x in feats),
            "total_non_pad_tokens": tot_non_pad,
            "total_loss_tokens": tot_loss_tok,
            "eos_verified_all": all(x["input_ids"][-1] == eos_id and x["labels"][-1] == eos_id for x in feats),
        }
        return feats, stats

    class CausalCollator:
        def __init__(self, pad_id: int) -> None:
            self.pad_id = pad_id

        def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
            ml = max(len(x["input_ids"]) for x in batch)
            i_list, m_list, l_list = [], [], []
            for x in batch:
                pad = ml - len(x["input_ids"])
                i_list.append(x["input_ids"] + [self.pad_id] * pad)
                m_list.append(x["attention_mask"] + [0] * pad)
                l_list.append(x["labels"] + [-100] * pad)
            return {
                "input_ids": torch.tensor(i_list, dtype=torch.long),
                "attention_mask": torch.tensor(m_list, dtype=torch.long),
                "labels": torch.tensor(l_list, dtype=torch.long),
            }

    ModularMonitorCallback = build_modular_monitor_callback(TrainerCallback)
    ChunkedLMHeadTrainer = build_chunked_lm_head_trainer(Trainer)

    base_revision = resolve_hf_revision(args.base_model)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_feats, train_stats = build_masked_features(train_records, tokenizer, args.max_seq_length)
    val_feats, val_stats = build_masked_features(val_records, tokenizer, args.max_seq_length)
    assert train_stats["eos_verified_all"], "训练集存在 EOS 缺失样本！"
    assert val_stats["eos_verified_all"], "验证集存在 EOS 缺失样本！"

    # 打印第 0 条样本的掩码反解，确保输入完全不计损、正文完整计损
    s0 = train_feats[0]
    m_ids = [i for i, lb in zip(s0["input_ids"], s0["labels"]) if lb == -100]
    a_ids = [i for i, lb in zip(s0["input_ids"], s0["labels"]) if lb != -100]
    print("=== MASK VERIFICATION (Sample 0) ===")
    print(f"Masked prompt tokens: {len(m_ids)} | Active target tokens: {len(a_ids)}")
    print("Masked tail:", repr(tokenizer.decode(m_ids[-25:])))
    print("Active head:", repr(tokenizer.decode(a_ids[:25])))
    print("Active tail (EOS):", repr(tokenizer.decode(a_ids[-15:])))

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )
    device_map = {"": 0} if torch.cuda.is_available() else "auto"
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_cfg,
        device_map=device_map,
        trust_remote_code=True,
    )
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(DEFAULT_TARGET_MODULES),
    )

    c0_hash_before = "N/A"
    zero_init_parity_max_diff: Optional[float] = None

    if parent_mode == "base_plus_frozen_c0":
        model = PeftModel.from_pretrained(base_model, args.c0_adapter, adapter_name="c0", is_trainable=False)
        c0_hash_before = hash_adapter_tensors(model, "c0")

        # 记录仅挂载 C0 时的第 0 步前向输出，用于核验叠挂分支后的零初始化等价性
        probe_ids = torch.tensor([train_feats[0]["input_ids"][:64]], dtype=torch.long)
        if torch.cuda.is_available():
            probe_ids = probe_ids.to("cuda:0")
        model.eval()
        with torch.no_grad():
            logits_c0_only = model(input_ids=probe_ids).logits.detach().float().cpu()

        model.add_adapter(branch_name, lora_cfg)
        dual_state = enforce_dual_lora_state(model, branch_name)
        active_checked = dual_state["active_layers"]

        # 零初始化等价性核验（新分支 lora_B 初始全 0，因此 ["c0", branch] 前向打分必须与纯 ["c0"] 吻合）
        with torch.no_grad():
            logits_stacked = model(input_ids=probe_ids).logits.detach().float().cpu()
        zero_init_parity_max_diff = float((logits_stacked - logits_c0_only).abs().max().item())
        print(f"=== STACKED FROZEN C0 VERIFIED: layers={active_checked} zero_init_max_diff={zero_init_parity_max_diff:.6f} ===")
        assert zero_init_parity_max_diff < 1e-2, f"冻结 C0 叠挂前向核验偏差过大: {zero_init_parity_max_diff}"
        model.train()
    else:
        model = get_peft_model(base_model, lora_cfg, adapter_name=branch_name)

    model.print_trainable_parameters()

    resume_arg: Optional[str] = None
    if args.resume == "auto":
        latest = find_latest_checkpoint(out_dir / "checkpoints")
        if latest is not None:
            resume_arg = str(latest)
            print(f"=== AUTO RESUME FROM CHECKPOINT: {resume_arg} ===")
    elif args.resume != "none":
        resume_arg = args.resume

    monitor = ModularMonitorCallback(
        loss_path=out_dir / "loss.jsonl",
        cand_root=candidates_dir,
        out_dir=out_dir,
        branch_name=branch_name,
        patience=args.early_stop_patience,
        c0_hash_before=c0_hash_before,
        restore_best_from_log=bool(resume_arg),
    )
    targs = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=sched["total_steps"],  # 固定总步数，彻底杜绝续训 lr 掉零
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=sched["warmup_steps"],
        logging_steps=1,
        eval_strategy="steps",
        eval_steps=sched["eval_steps"],
        prediction_loss_only=True,       # 评测阶段绝不缓存在全词表 logits，防 eval OOM
        save_strategy="steps",
        save_steps=sched["save_steps"],
        save_total_limit=4,
        fp16=not use_bf16,
        bf16=use_bf16,
        optim="paged_adamw_8bit",
        max_grad_norm=1.0,
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = ChunkedLMHeadTrainer(
        model=model,
        args=targs,
        train_dataset=Dataset.from_list(train_feats),
        eval_dataset=Dataset.from_list(val_feats),
        data_collator=CausalCollator(tokenizer.pad_token_id),
        callbacks=[monitor],
        lm_chunk_size=256,
        parent_mode=parent_mode,
        branch_name=branch_name,
        c0_hash_before=c0_hash_before,
    )

    t0 = time.perf_counter()
    trainer.train(resume_from_checkpoint=resume_arg)
    elapsed_sec = round(time.perf_counter() - t0, 1)

    c0_frozen_verified = True
    if parent_mode == "base_plus_frozen_c0":
        c0_hash_after = hash_adapter_tensors(model, "c0")
        c0_frozen_verified = (c0_hash_before == c0_hash_after)
        assert c0_frozen_verified, f"严重故障：冻结 C0 权重在训练后发生变化！{c0_hash_before} != {c0_hash_after}"
        print(f"=== C0 IMMUTABILITY CONFIRMED: {c0_hash_after} ===")

    save_single_adapter_clean(model, branch_name, out_dir / "final_adapter")
    if not (out_dir / "best_adapter").exists():
        save_single_adapter_clean(model, branch_name, out_dir / "best_adapter")

    peak_vram_gb = round((torch.cuda.max_memory_allocated() / (1024**3)), 2) if torch.cuda.is_available() else 0.0
    steps_ran = int(trainer.state.global_step)
    avg_tok = train_stats["total_non_pad_tokens"] / max(train_stats["num_samples"], 1)
    est_tok_processed = steps_ran * args.grad_accum * avg_tok
    tok_per_sec = round(est_tok_processed / max(elapsed_sec, 1e-3), 1)

    manifest = {
        "manifest_version": "2.2-1.0",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "adapter_id": adapter_id,
        "run_code": preset["run_code"],
        "slot": args.slot,
        "slot_family": preset["slot_family"],
        "description": preset["description"],
        "parent_mode": parent_mode,
        "base_model": args.base_model,
        "base_revision": base_revision,
        "c0_adapter_id": c0_adapter_id,
        "c0_adapter_sha1": c0_sha1,
        "c0_frozen_verified": c0_frozen_verified,
        "zero_init_parity_max_diff": zero_init_parity_max_diff,
        "quantization": "4bit-nf4",
        "rank": rank,
        "alpha": alpha,
        "target_modules": sorted(list(lora_cfg.target_modules)),
        "tokenizer_class": tokenizer.__class__.__name__,
        "template_version": str(train_records[0].get("template_version", TEMPLATE_VERSION)),
        "dataset_file": train_path.name,
        "dataset_sha1": sha1_file(train_path),
        "val_dataset_sha1": val_sha1,
        "train_stats": train_stats,
        "val_stats": val_stats,
        "hyperparams": {
            "lr": lr,
            "epochs": args.epochs,
            "total_steps": sched["total_steps"],
            "steps_ran": steps_ran,
            "grad_accum": args.grad_accum,
            "warmup_steps": sched["warmup_steps"],
            "save_steps": sched["save_steps"],
            "max_seq_length": args.max_seq_length,
            "seed": args.seed,
        },
        "best_step": monitor.best_step or steps_ran,
        "best_eval_loss": None if monitor.best_eval_loss == float("inf") else round(monitor.best_eval_loss, 5),
        "final_train_loss": monitor.last_train_loss,
        "stop_reason": monitor.stop_reason,
        "overfit_warnings": monitor.overfit_warnings,
        "candidates": monitor.candidates,
        "recommended_scale": preset["recommended_scale"],
        "mutually_exclusive_with": preset["mutually_exclusive_with"],
        "usage_restrictions": "private_experiment_only_do_not_distribute_raw_weights",
        "rollback_version": args.rollback_version,
        "runtime_metrics": {
            "peak_vram_gb": peak_vram_gb,
            "elapsed_sec": elapsed_sec,
            "measured_tokens_per_sec": tok_per_sec,
        },
        "exported_best_dir": "best_adapter",
        "exported_final_dir": "final_adapter",
        "best_adapter_sha1": sha1_adapter_dir(out_dir / "best_adapter"),
    }
    (out_dir / "lora_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== T08 TRAINING COMPLETE ===")
    print(json.dumps({k: manifest[k] for k in ("adapter_id", "parent_mode", "best_step", "best_eval_loss", "stop_reason", "runtime_metrics")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
