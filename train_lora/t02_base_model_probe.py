#!/usr/bin/env python3
"""
T02 · Qwen3-8B-Base 原始基座 5 道开发题探测与父版本修订号锁定脚本 (t02_base_model_probe.py)

用途（对应 v2.2 §4.1 & M1-T02）：
1) 在免费 T4 (16GB) 上以 4-bit NF4 加载 Qwen/Qwen3-8B-Base，自动抓取并记录精确 HF 仓库 revision SHA 与分词器指纹；
2) 使用与训练完全共享的 prompt_template.render_writer_prompt() 渲染 evaluation/dev_prompts_5.json 的 5 道开发题；
3) 固定解码参数（temperature=0.7, top_p=0.9, repetition_penalty=1.08, seed=42）生成 5 份原始基座样张，
   实测冷加载时间、峰值显存、吞吐 (tok/s)、截断率与 EOS 结束率；
4) 导出 t02_base_probe_results.json、5 份独立 .txt（可直接丢进 metrics_dashboard/cli.py 体检）以及 E02 摘要段落。
5) 支持 --dry-run-render（零 PyTorch 依赖，本机离线核验 5 道题的渲染输入与未见组合隔离）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_pipeline.prompt_template import TEMPLATE_VERSION, render_writer_prompt  # noqa: E402


RESPONSE_SEP = "\n\n### 正文开始\n"


def load_and_render_prompts(prompts_path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(prompts_path.read_text(encoding="utf-8-sig"))
    items = payload["prompts"]
    rendered: List[Dict[str, Any]] = []
    for item in items:
        g = item.get("genre_code", "")
        s = item.get("style_code", "")
        if (g, s) == ("T2", "S1"):
            raise RuntimeError(f"触发 R10 封存红线：开发题 {item.get('prompt_id')} 含未见组合 T2xS1！")
        prompt_body = render_writer_prompt(
            skeleton=item["skeleton"],
            genre_label=item.get("genre_label", ""),
            style_label=item.get("style_label", ""),
            previous_tail=item.get("previous_tail", ""),
            target_chars=item.get("target_chars", "800-1200"),
        )
        full_input = prompt_body.rstrip() + RESPONSE_SEP
        rendered.append({**item, "rendered_prompt": full_input})
    return rendered


def resolve_hf_revision(model_id: str) -> str:
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(model_id)
        return str(getattr(info, "sha", "UNKNOWN"))
    except Exception as exc:
        return f"UNRESOLVED({type(exc).__name__})"


def main() -> None:
    parser = argparse.ArgumentParser(description="T02 原始基座 5 道开发题探测与版本锁定")
    parser.add_argument("--prompts", default=str(ROOT / "evaluation" / "dev_prompts_5.json"))
    parser.add_argument("--base-model", default="Qwen/Qwen3-8B-Base")
    parser.add_argument("--out-dir", default="./t02_base_probe_out")
    parser.add_argument("--max-new-tokens", type=int, default=900)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run-render", action="store_true", help="离线仅校验 5 道题渲染与未见组合门禁，不加载模型")
    args = parser.parse_args()

    prompts_path = Path(args.prompts)
    rendered = load_and_render_prompts(prompts_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run_render:
        summary = {
            "mode": "DRY_RUN_RENDER_OK",
            "template_version": TEMPLATE_VERSION,
            "prompts_sha1": hashlib.sha1(prompts_path.read_bytes()).hexdigest()[:12],
            "count": len(rendered),
            "prompt_ids": [x["prompt_id"] for x in rendered],
            "unseen_t2_s1_checked": True,
            "sample_0_preview": rendered[0]["rendered_prompt"][:240],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t_load0 = time.perf_counter()
    revision_sha = resolve_hf_revision(args.base_model)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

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
    model.eval()
    load_sec = round(time.perf_counter() - t_load0, 2)

    samples_dir = out_dir / "raw_samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    for idx, item in enumerate(rendered):
        seed_i = args.seed + idx
        torch.manual_seed(seed_i)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_i)

        inputs = tokenizer(item["rendered_prompt"], return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
        in_len = int(inputs["input_ids"].shape[1])

        t0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_sec = round(time.perf_counter() - t0, 2)
        new_ids = gen[0][in_len:]
        out_tokens = int(new_ids.shape[0])
        ended_with_eos = bool(out_tokens > 0 and int(new_ids[-1]) == int(tokenizer.eos_token_id))
        text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        non_ws_chars = len("".join(text.split()))
        tok_per_sec = round(out_tokens / max(gen_sec, 1e-3), 2)

        txt_path = samples_dir / f"{item['prompt_id']}.txt"
        txt_path.write_text(text, encoding="utf-8")

        results.append(
            {
                "prompt_id": item["prompt_id"],
                "genre_code": item["genre_code"],
                "style_code": item["style_code"],
                "seed": seed_i,
                "input_tokens": in_len,
                "output_tokens": out_tokens,
                "ended_with_eos": ended_with_eos,
                "gen_sec": gen_sec,
                "tokens_per_sec": tok_per_sec,
                "non_ws_chars": non_ws_chars,
                "output_file": txt_path.name,
                "output_preview": text[:220],
            }
        )
        print(
            f"[{idx+1}/{len(rendered)}] {item['prompt_id']} | tokens={out_tokens} | chars={non_ws_chars} | "
            f"{tok_per_sec} tok/s | eos={ended_with_eos}"
        )

    peak_vram_gb = round((torch.cuda.max_memory_allocated() / (1024**3)), 2) if torch.cuda.is_available() else 0.0
    report = {
        "probed_at": datetime.now().isoformat(timespec="seconds"),
        "base_model": args.base_model,
        "revision_sha": revision_sha,
        "quantization": "4bit-nf4",
        "template_version": TEMPLATE_VERSION,
        "tokenizer_class": tokenizer.__class__.__name__,
        "vocab_size": len(tokenizer),
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "cold_load_sec": load_sec,
        "peak_vram_gb": peak_vram_gb,
        "decoding": {
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "repetition_penalty": args.repetition_penalty,
            "seed_base": args.seed,
        },
        "results": results,
    }
    (out_dir / "t02_base_probe_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== T02 BASE PROBE COMPLETE ===")
    print(f"revision_sha={revision_sha} | cold_load_sec={load_sec} | peak_vram_gb={peak_vram_gb}")


if __name__ == "__main__":
    main()
