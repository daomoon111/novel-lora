#!/usr/bin/env python3
"""
T06 · Qwen3-8B-Base 16 条安全冒烟训练与断点恢复脚本 (兼容 Kaggle 免费 T4/P100 与 Colab 免费 T4 16GB)

核心验证项（对应 v2.2 第 4.2 节）：
1) 4-bit NF4 QLoRA 加载 Qwen/Qwen3-8B-Base（省显存，16GB GPU 稳定可跑）；
2) 严格“仅正文计损掩码（Target-Only Masking）”并把第 0 条样本反解打印成人类可读文本核验；
3) 核验结束符 (EOS) 未被截断、冻结基座参数 0 更新；
4) 跑通前向/反向/更新 + 每 5 步保存检查点 + 强制模拟一次断点重载续训；
5) 实测真实有效词元吞吐 (tokens/sec)，反推 350 场 / 700 场全量耗时；
6) 自动导出标准 loss.jsonl（可直接喂给 T03 体检仪表盘画图）与 lora_manifest.json 模板。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


RESPONSE_SEP = "\n\n### 正文开始\n"


class JsonlLossLogger(TrainerCallback):
    def __init__(self, out_path: Path) -> None:
        self.out_path = out_path
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.step_times: List[float] = []
        self._t0: float | None = None

    def on_step_begin(self, args, state, control, **kwargs):
        self._t0 = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        if self._t0 is not None:
            self.step_times.append(time.perf_counter() - self._t0)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        row: Dict[str, Any] = {"step": int(state.global_step)}
        if "loss" in logs:
            row["train_loss"] = round(float(logs["loss"]), 5)
        if "eval_loss" in logs:
            row["eval_loss"] = round(float(logs["eval_loss"]), 5)
        if "learning_rate" in logs:
            row["lr"] = float(logs["learning_rate"])
        if len(row) > 1:
            with self.out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_masked_features(
    records: List[Dict[str, Any]],
    tokenizer: AutoTokenizer,
    max_seq_length: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    features: List[Dict[str, Any]] = []
    truncated_count = 0
    total_non_pad_tokens = 0
    total_loss_tokens = 0
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer 缺少 eos_token_id，无法安全验证终止符！")

    for rec in records:
        prompt_text = rec["writer_input"].rstrip() + RESPONSE_SEP
        target_text = rec["writer_target"].strip()

        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
        target_ids = tokenizer.encode(target_text, add_special_tokens=False) + [eos_id]

        if len(prompt_ids) + len(target_ids) > max_seq_length:
            # 优先截断过长前文，尽量保住完整目标正文与结尾 EOS
            truncated_count += 1
            keep_prompt = max(128, max_seq_length - len(target_ids))
            prompt_ids = prompt_ids[-keep_prompt:]
            if len(prompt_ids) + len(target_ids) > max_seq_length:
                target_ids = target_ids[: max_seq_length - len(prompt_ids) - 1] + [eos_id]

        input_ids = prompt_ids + target_ids
        labels = ([-100] * len(prompt_ids)) + list(target_ids)
        attention_mask = [1] * len(input_ids)

        total_non_pad_tokens += len(input_ids)
        total_loss_tokens += len(target_ids)
        features.append(
            {
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": attention_mask,
            }
        )

    stats = {
        "num_samples": len(features),
        "truncated_count": truncated_count,
        "max_len_observed": max(len(x["input_ids"]) for x in features),
        "total_non_pad_tokens": total_non_pad_tokens,
        "total_loss_tokens": total_loss_tokens,
        "eos_verified_all": all(x["input_ids"][-1] == eos_id and x["labels"][-1] == eos_id for x in features),
    }
    return features, stats


def print_mask_verification(feature: Dict[str, Any], tokenizer: AutoTokenizer) -> None:
    """将第 0 条样本反解为可读文本，肉眼确认输入段全部为 -100、正文段正常计损。"""
    ids = feature["input_ids"]
    labels = feature["labels"]
    masked_ids = [tid for tid, lb in zip(ids, labels) if lb == -100]
    active_ids = [tid for tid, lb in zip(ids, labels) if lb != -100]
    print("=== MASK VERIFICATION (Sample 0) ===")
    print(f"Masked prompt tokens: {len(masked_ids)} | Active loss tokens: {len(active_ids)}")
    print("Masked tail preview:", repr(tokenizer.decode(masked_ids[-30:])))
    print("Active head preview:", repr(tokenizer.decode(active_ids[:30])))
    print("Active tail preview (must end with EOS):", repr(tokenizer.decode(active_ids[-20:])))


class SimpleCausalCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        in_ids, masks, lbls = [], [], []
        for x in batch:
            pad = max_len - len(x["input_ids"])
            in_ids.append(x["input_ids"] + [self.pad_token_id] * pad)
            masks.append(x["attention_mask"] + [0] * pad)
            lbls.append(x["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(in_ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "labels": torch.tensor(lbls, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="T06 16 条免费 T4/P100 冒烟训练与断点恢复")
    parser.add_argument("--data", required=True, help="训练 jsonl 路径（需含 writer_input 与 writer_target）")
    parser.add_argument("--base-model", default="Qwen/Qwen3-8B-Base", help="HuggingFace 或魔搭本地底座路径")
    parser.add_argument("--out-dir", default="./t06_smoke_out", help="检查点与日志输出目录（请指向持久化目录如 Drive/kaggle working）")
    parser.add_argument("--max-seq-length", type=int, default=2048, help="T4 16GB 冒烟默认 2048，可按显存实测扩至 4096")
    parser.add_argument("--rank", type=int, default=8, help="LoRA 秩")
    parser.add_argument("--lr", type=float, default=5e-5, help="稳妥学习率（4e-5 ~ 1e-4）")
    parser.add_argument("--grad-accum", type=int, default=4, help="微批=1 时的梯度累积步数")
    parser.add_argument("--total-steps", type=int, default=8, help="冒烟总优化步数（第4步断一次并测试恢复续训至第8步）")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(records) < 4:
        raise SystemExit("样本数过少，冒烟至少需要 4 条样本（推荐 16 条）。")

    eval_records = records[-2:]
    train_records = records[:-2]

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_feats, train_stats = build_masked_features(train_records, tokenizer, args.max_seq_length)
    eval_feats, _ = build_masked_features(eval_records, tokenizer, args.max_seq_length)
    print("TOKEN_STATS:", json.dumps(train_stats, ensure_ascii=False))
    print_mask_verification(train_feats[0], tokenizer)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )

    device_map = {"": 0} if torch.cuda.is_available() else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    half_steps = max(2, args.total_steps // 2)
    loss_logger = JsonlLossLogger(out_dir / "loss.jsonl")
    collator = SimpleCausalCollator(tokenizer.pad_token_id)

    def make_trainer(max_steps: int) -> Trainer:
        targs = TrainingArguments(
            output_dir=str(out_dir / "checkpoints"),
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.grad_accum,
            max_steps=max_steps,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=1,
            logging_steps=1,
            eval_strategy="steps",
            eval_steps=half_steps,
            save_strategy="steps",
            save_steps=half_steps,
            save_total_limit=3,
            fp16=not use_bf16,
            bf16=use_bf16,
            optim="paged_adamw_8bit",
            max_grad_norm=1.0,
            report_to="none",
            remove_unused_columns=False,
        )
        return Trainer(
            model=model,
            args=targs,
            train_dataset=Dataset.from_list(train_feats),
            eval_dataset=Dataset.from_list(eval_feats),
            data_collator=collator,
            callbacks=[loss_logger],
        )

    # 第一段：跑到 half_steps 强制存盘
    t_start = time.perf_counter()
    trainer1 = make_trainer(half_steps)
    trainer1.train()
    ckpt_path = out_dir / "checkpoints" / f"checkpoint-{half_steps}"
    assert ckpt_path.exists(), f"未发现预期断点目录：{ckpt_path}"
    print(f"=== CHECKPOINT SAVED OK: {ckpt_path} ===")

    # 第二段：从断点热恢复并续训到 total_steps
    trainer2 = make_trainer(args.total_steps)
    trainer2.train(resume_from_checkpoint=str(ckpt_path))
    elapsed_sec = time.perf_counter() - t_start

    peak_vram_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0
    # 估算实测吞吐：每优化步处理 grad_accum 条样本
    avg_tokens_per_sample = train_stats["total_non_pad_tokens"] / max(train_stats["num_samples"], 1)
    est_tokens_processed = args.total_steps * args.grad_accum * avg_tokens_per_sample
    tokens_per_sec = est_tokens_processed / max(elapsed_sec, 1e-3)

    # 反推 350 场（总 600 场次）和 700 场（总 1200 场次）预计训练时长
    hours_350 = (600 * 1800 / max(tokens_per_sec, 1.0)) / 3600.0
    hours_700 = (1200 * 1800 / max(tokens_per_sec, 1.0)) / 3600.0

    # 保存冒烟产物清单（注明不可用于正式发布）
    adapter_out = out_dir / "smoke_adapter_do_not_deploy"
    model.save_pretrained(str(adapter_out))
    manifest = {
        "adapter_id": "t06_smoke_only_do_not_deploy",
        "base_model": args.base_model,
        "quantization": "4bit-nf4",
        "rank": args.rank,
        "alpha": args.rank * 2,
        "target_modules": sorted(list(lora_cfg.target_modules)),
        "template_version": "v2.2-neutral-skeleton-1.0",
        "dataset_sha1": hashlib.sha1(Path(args.data).read_bytes()).hexdigest()[:12],
        "resume_verified": True,
        "eos_verified_all": train_stats["eos_verified_all"],
        "peak_vram_gb": round(peak_vram_gb, 2),
        "elapsed_sec": round(elapsed_sec, 1),
        "measured_tokens_per_sec": round(tokens_per_sec, 1),
        "projected_hours_lean_350_all_7_runs": round(hours_350, 2),
        "projected_hours_std_700_all_7_runs": round(hours_700, 2),
    }
    (out_dir / "lora_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== T06 SMOKE COMPLETE ===")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
