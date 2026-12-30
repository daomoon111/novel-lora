#!/usr/bin/env python3
"""
T08b · 零参考模型显存开销的 R_deai 轻量 ORPO 偏好强化脚本 (t08b_orpo_dpo_deai.py)

为什么选用 ORPO（Odds Ratio Preference Optimization）而不是传统 DPO？
1) 传统 DPO 需要在显存中保留一份参考模型或反复开关 adapter 跑四次前向；
   ORPO 仅需单次 policy 前向即可同时完成 SFT 稳态保持 + 对“AI 味负例 (rejected)”的主动降权：
       L_ORPO = L_NLL(chosen) + lambda_or * (-log sigmoid(log_odds(chosen) - log_odds(rejected)))
2) 复用本项目自研的 ChunkedLMHead 分块投影（lm_chunk_size=256），把 151,669 词表的 log-prob 峰值显存压到极低，
   在免费 15GB Kaggle T4 上直接从冻结 C0@v1 + R_deai SFT 权重续跑 1 轮（约 30–40 分钟），零 OOM；
3) 输出张量结构与原始 R_deai SFT LoRA 100% 一致，无缝兼容做法 A（GGUF 热插拔）与做法 B（逐词 Logits 融合）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple


def sha1_file(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:16]


def load_pref_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        r = json.loads(line)
        for k in ("prompt", "chosen", "rejected"):
            if not r.get(k):
                raise ValueError(f"{path} 第 {lineno} 行缺少字段 {k}")
        gt = str(r.get("genre_tag", ""))
        st = str(r.get("style_tag", ""))
        if (("T2" in gt.upper()) or ("仙侠" in gt)) and (("S1" in st.upper()) or ("日轻" in st) or ("幽默" in st)):
            raise RuntimeError(f"触发 R10 红线：{path} 第 {lineno} 行包含封存未见组合 T2×S1！")
        rows.append(r)
    if not rows:
        raise ValueError(f"偏好对数据集为空：{path}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="T08b R_deai 轻量 ORPO 偏好对齐强化（15GB T4 零 OOM 版）")
    parser.add_argument("--train-pref", required=True, help="R_deai_pref_train.jsonl")
    parser.add_argument("--val-pref", required=True, help="R_deai_pref_val.jsonl")
    parser.add_argument("--base-model", default="Qwen/Qwen3-8B-Base")
    parser.add_argument("--c0-adapter", required=True, help="已冻结 C0@v1 best_adapter 目录")
    parser.add_argument("--sft-adapter", required=True, help="R_deai SFT best_adapter 目录（起点）")
    parser.add_argument("--out-dir", required=True, help="输出目录")
    parser.add_argument("--lr", type=float, default=2e-5, help="ORPO 保守学习率（防过拟合破坏语感）")
    parser.add_argument("--lambda-or", type=float, default=0.15, help="ORPO 偏好惩罚权重（推荐 0.1–0.2）")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--lm-chunk-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run-check", action="store_true")
    args = parser.parse_args()

    tr_rows = load_pref_jsonl(Path(args.train_pref))
    va_rows = load_pref_jsonl(Path(args.val_pref))
    total_steps = max(1, int(math.ceil(len(tr_rows) / max(1, args.grad_accum) * args.epochs)))

    if args.dry_run_check:
        print(
            json.dumps(
                {
                    "mode": "ORPO_DRY_RUN_PASS",
                    "train_pairs": len(tr_rows),
                    "val_pairs": len(va_rows),
                    "total_steps": total_steps,
                    "lr": args.lr,
                    "lambda_or": args.lambda_or,
                    "unseen_t2_s1_blocked": True,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    import torch
    import torch.nn.functional as F
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos_id = tokenizer.eos_token_id

    def encode_pair(prompt: str, resp: str) -> Tuple[List[int], List[int]]:
        p_ids = tokenizer.encode(prompt, add_special_tokens=True)
        r_ids = tokenizer.encode(resp.strip(), add_special_tokens=False) + [eos_id]
        if len(p_ids) + len(r_ids) > args.max_seq_length:
            max_r = max(160, args.max_seq_length - len(p_ids))
            if len(r_ids) > max_r:
                r_ids = r_ids[: max_r - 1] + [eos_id]
            if len(p_ids) + len(r_ids) > args.max_seq_length:
                p_ids = p_ids[: args.max_seq_length - len(r_ids)]
        return p_ids + r_ids, ([-100] * len(p_ids)) + r_ids

    tr_encoded = [(encode_pair(r["prompt"], r["chosen"]), encode_pair(r["prompt"], r["rejected"])) for r in tr_rows]
    va_encoded = [(encode_pair(r["prompt"], r["chosen"]), encode_pair(r["prompt"], r["rejected"])) for r in va_rows]

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_cfg,
        device_map={"": 0} if torch.cuda.is_available() else "auto",
        trust_remote_code=True,
    )
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(
        base_model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    model = PeftModel.from_pretrained(base_model, args.c0_adapter, adapter_name="c0", is_trainable=False)
    model.load_adapter(args.sft_adapter, adapter_name="r_deai", is_trainable=True)
    model.base_model.set_adapter(["c0", "r_deai"])
    model.active_adapter = "r_deai"

    for n, p in model.named_parameters():
        p.requires_grad = ".r_deai." in n

    def hash_c0() -> str:
        h = hashlib.sha256()
        for n, p in sorted(model.named_parameters()):
            if ".c0." in n:
                h.update(n.encode("utf-8"))
                h.update(p.detach().cpu().float().numpy().tobytes())
        return h.hexdigest()[:20]

    c0_before = hash_c0()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    base_causal = model.get_base_model()
    backbone = base_causal.model
    lm_head = base_causal.lm_head

    def avg_logprob_chunked(input_ids: List[int], labels: List[int]) -> torch.Tensor:
        device = next(lm_head.parameters()).device
        ids_t = torch.tensor([input_ids], dtype=torch.long, device=device)
        lbl_t = torch.tensor([labels], dtype=torch.long, device=device)
        hidden = backbone(input_ids=ids_t, use_cache=False, return_dict=True).last_hidden_state
        sh = hidden[:, :-1, :].contiguous().view(-1, hidden.size(-1))
        sy = lbl_t[:, 1:].contiguous().view(-1)
        mask = sy.ne(-100)
        act_h = sh[mask]
        act_y = sy[mask]
        n_act = int(act_y.numel())

        def _chunk_nll(hc: torch.Tensor, yc: torch.Tensor) -> torch.Tensor:
            logits = lm_head(hc.to(lm_head.weight.dtype)).float()
            return F.cross_entropy(logits, yc, reduction="sum")

        tot_nll = act_h.new_zeros((), dtype=torch.float32)
        for st in range(0, n_act, args.lm_chunk_size):
            ed = min(st + args.lm_chunk_size, n_act)
            hc, yc = act_h[st:ed], act_y[st:ed]
            if torch.is_grad_enabled() and hc.requires_grad:
                tot_nll = tot_nll + torch.utils.checkpoint.checkpoint(_chunk_nll, hc, yc, use_reentrant=False)
            else:
                tot_nll = tot_nll + _chunk_nll(hc, yc)
        return -(tot_nll / float(max(1, n_act)))

    def orpo_step_loss(ch_pair, rj_pair) -> Tuple[torch.Tensor, float, float]:
        lp_c = avg_logprob_chunked(*ch_pair)
        lp_r = avg_logprob_chunked(*rj_pair)
        nll_c = -lp_c
        # log_odds = log(p / (1 - p)) = lp - log(1 - exp(lp))
        lo_c = lp_c - torch.log1p(-torch.exp(lp_c.clamp(max=-1e-6)).clamp(max=1.0 - 1e-6))
        lo_r = lp_r - torch.log1p(-torch.exp(lp_r.clamp(max=-1e-6)).clamp(max=1.0 - 1e-6))
        log_or = lo_c - lo_r
        loss_or = -F.logsigmoid(log_or)
        loss = nll_c + args.lambda_or * loss_or
        return loss, float(nll_c.detach().item()), float(log_or.detach().item())

    def eval_pref() -> Dict[str, float]:
        model.eval()
        wins = 0
        tot_nll = 0.0
        tot_margin = 0.0
        with torch.no_grad():
            for ch_p, rj_p in va_encoded:
                _, nll_c, margin = orpo_step_loss(ch_p, rj_p)
                tot_nll += nll_c
                tot_margin += margin
                if margin > 0:
                    wins += 1
        model.train()
        n = max(1, len(va_encoded))
        return {
            "val_chosen_nll": round(tot_nll / n, 5),
            "val_pref_acc": round(wins / n, 4),
            "val_log_odds_margin": round(tot_margin / n, 4),
        }

    def save_r_deai(dest: Path) -> None:
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            model.save_pretrained(str(tp), selected_adapters=["r_deai"])
            nested = tp / "r_deai"
            src = nested if (nested.exists() and (nested / "adapter_config.json").exists()) else tp
            for f in src.iterdir():
                if f.is_file():
                    shutil.copy2(f, dest / f.name)

    t0 = time.perf_counter()
    init_eval = eval_pref()
    print("=== INIT VAL BEFORE ORPO ===", json.dumps(init_eval, ensure_ascii=False))
    best_acc = init_eval["val_pref_acc"]
    best_margin = init_eval["val_log_odds_margin"]
    save_r_deai(out_dir / "best_adapter")

    loss_log = out_dir / "orpo_loss.jsonl"
    model.train()
    optimizer.zero_grad()
    global_step = 0
    accum_loss = 0.0
    accum_margin = 0.0
    eval_every = max(5, min(15, total_steps // 3))

    for idx, (ch_p, rj_p) in enumerate(tr_encoded, start=1):
        loss, nll_c, margin = orpo_step_loss(ch_p, rj_p)
        (loss / args.grad_accum).backward()
        accum_loss += float(loss.detach().item())
        accum_margin += margin

        if idx % args.grad_accum == 0 or idx == len(tr_encoded):
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad()
            global_step += 1
            denom = args.grad_accum if idx % args.grad_accum == 0 else (idx % args.grad_accum)
            row = {
                "step": global_step,
                "train_orpo_loss": round(accum_loss / denom, 5),
                "train_log_odds_margin": round(accum_margin / denom, 4),
            }
            accum_loss = 0.0
            accum_margin = 0.0
            if global_step % eval_every == 0 or idx == len(tr_encoded):
                ev = eval_pref()
                row.update(ev)
                if (ev["val_pref_acc"] > best_acc) or (
                    ev["val_pref_acc"] == best_acc and ev["val_log_odds_margin"] > best_margin
                ):
                    best_acc = ev["val_pref_acc"]
                    best_margin = ev["val_log_odds_margin"]
                    save_r_deai(out_dir / "best_adapter")
                    print(f"=== NEW BEST ORPO step={global_step}: {ev} ===")
            with loss_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(row)

    c0_after = hash_c0()
    assert c0_before == c0_after, f"C0 发生漂移: {c0_before} != {c0_after}"
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "slot": "R_deai",
        "stage": "orpo_refined",
        "c0_frozen_verified": True,
        "init_eval": init_eval,
        "best_val_pref_acc": best_acc,
        "best_val_log_odds_margin": best_margin,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "train_pref_sha1": sha1_file(Path(args.train_pref)),
        "val_pref_sha1": sha1_file(Path(args.val_pref)),
    }
    (out_dir / "orpo_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== ORPO COMPLETE ===", json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
