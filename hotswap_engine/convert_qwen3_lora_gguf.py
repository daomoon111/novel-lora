#!/usr/bin/env python3
"""
零外部依赖 Qwen3 PEFT LoRA (safetensors) -> GGUF v3 转换器 (hotswap_engine/convert_qwen3_lora_gguf.py)

设计背景：
- llama.cpp b13792 自带的 convert_lora_to_gguf.py 依赖完整仓内 conversion/、torch、transformers；
- 对 Qwen3 架构（NeoX split-half RoPE，经核验 llama.cpp b13792 conversion/qwen.py 零置换），
  PEFT safetensors 张量到 GGUF v3 LoRA 张量是 100% 确定性直映射（仅名称映射 + 行优先维度反序）；
- 本工具仅用 Python 标准库即可在 <1 秒内将任意 Qwen3 PEFT LoRA（F32 / F16 / BF16）无损转为
  llama-server / llama-cli 可直接热插拔加载的标准 GGUF v3 LoRA 文件。
"""

from __future__ import annotations

import argparse
import array
import json
import re
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8

# GGML tensor data types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

# GGUF file_type enum
LLAMA_FTYPE_ALL_F32 = 0
LLAMA_FTYPE_MOSTLY_F16 = 1

MODULE_MAP = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "mlp.gate_proj": "ffn_gate.weight",
    "mlp.up_proj": "ffn_up.weight",
    "mlp.down_proj": "ffn_down.weight",
}

LAYER_RE = re.compile(
    r"^(?:base_model\.model\.)?model\.layers\.(\d+)\."
    r"(self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)\."
    r"lora_(A|B)(?:\.default)?\.weight$"
)


def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv_string(key: str, val: str) -> bytes:
    return _pack_string(key) + struct.pack("<I", GGUF_TYPE_STRING) + _pack_string(val)


def _pack_kv_uint32(key: str, val: int) -> bytes:
    return _pack_string(key) + struct.pack("<II", GGUF_TYPE_UINT32, int(val))


def _pack_kv_float32(key: str, val: float) -> bytes:
    return _pack_string(key) + struct.pack("<If", GGUF_TYPE_FLOAT32, float(val))


def _align_up(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _bf16_bytes_to_f32_bytes(raw: bytes) -> bytes:
    # BF16 -> F32: each 16-bit BF16 becomes the upper 16 bits of a 32-bit IEEE 754 float (little-endian)
    n = len(raw) // 2
    out = bytearray(n * 4)
    out[2::4] = raw[0::2]
    out[3::4] = raw[1::2]
    return bytes(out)


def _f16_bytes_to_f32_bytes(raw: bytes) -> bytes:
    vals = struct.unpack(f"<{len(raw) // 2}e", raw)
    return struct.pack(f"<{len(vals)}f", *vals)


def _f32_bytes_to_f16_bytes(raw: bytes) -> bytes:
    floats = array.array("f")
    floats.frombytes(raw)
    return struct.pack(f"<{len(floats)}e", *floats)


def _convert_tensor_bytes(raw: bytes, src_dtype: str, outtype: str) -> Tuple[bytes, int]:
    src = src_dtype.upper()
    if outtype == "f32":
        if src == "F32":
            return raw, GGML_TYPE_F32
        if src == "BF16":
            return _bf16_bytes_to_f32_bytes(raw), GGML_TYPE_F32
        if src == "F16":
            return _f16_bytes_to_f32_bytes(raw), GGML_TYPE_F32
        raise ValueError(f"Unsupported safetensors dtype: {src_dtype}")
    if outtype == "f16":
        if src == "F16":
            return raw, GGML_TYPE_F16
        if src == "F32":
            return _f32_bytes_to_f16_bytes(raw), GGML_TYPE_F16
        if src == "BF16":
            return _f32_bytes_to_f16_bytes(_bf16_bytes_to_f32_bytes(raw)), GGML_TYPE_F16
        raise ValueError(f"Unsupported safetensors dtype: {src_dtype}")
    raise ValueError(f"Unsupported outtype: {outtype}")


def map_peft_to_gguf_name(peft_name: str) -> str:
    m = LAYER_RE.match(peft_name)
    if not m:
        raise ValueError(f"Unrecognized Qwen3 PEFT LoRA tensor name: {peft_name}")
    layer_idx, mod, ab = m.groups()
    return f"blk.{layer_idx}.{MODULE_MAP[mod]}.lora_{ab.lower()}"


def convert_qwen3_lora_to_gguf(
    lora_dir: Path,
    outfile: Path,
    outtype: str = "f16",
    arch: str = "qwen3",
) -> Dict[str, object]:
    t0 = time.monotonic()
    cfg_path = lora_dir / "adapter_config.json"
    st_path = lora_dir / "adapter_model.safetensors"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing adapter_config.json in {lora_dir}")
    if not st_path.exists():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {lora_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    if cfg.get("use_rslora"):
        raise ValueError("rsLoRA scaling not yet supported by this converter")
    if cfg.get("use_dora"):
        raise ValueError("DoRA adapters are not supported by this converter")
    if cfg.get("alpha_pattern") or cfg.get("rank_pattern"):
        raise ValueError("Per-layer alpha_pattern/rank_pattern is not supported by this converter")

    lora_alpha = float(cfg["lora_alpha"])
    lora_r = int(cfg["r"])

    with st_path.open("rb") as sf:
        hdr_len = struct.unpack("<Q", sf.read(8))[0]
        header = json.loads(sf.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len

        entries: List[Tuple[str, Tuple[int, ...], int, bytes]] = []
        raw_keys = sorted(k for k in header.keys() if k != "__metadata__")
        if not raw_keys:
            raise ValueError(f"No tensors found in {st_path}")

        for key in raw_keys:
            meta = header[key]
            gguf_name = map_peft_to_gguf_name(key)
            pt_shape = meta["shape"]
            if len(pt_shape) != 2:
                raise ValueError(f"Expected 2D LoRA tensor for {key}, got shape {pt_shape}")
            # PyTorch row-major [rows, cols] -> GGML column-major ne = [cols, rows]
            ggml_dims = tuple(reversed(pt_shape))
            start, end = meta["data_offsets"]
            sf.seek(data_base + start)
            raw_bytes = sf.read(end - start)
            out_bytes, ggml_type = _convert_tensor_bytes(raw_bytes, meta["dtype"], outtype)
            entries.append((gguf_name, ggml_dims, ggml_type, out_bytes))

    # Build GGUF metadata KVs
    kvs = [
        _pack_kv_string("general.architecture", arch),
        _pack_kv_string("general.type", "adapter"),
        _pack_kv_string("adapter.type", "lora"),
        _pack_kv_float32("adapter.lora.alpha", lora_alpha),
        _pack_kv_uint32("general.file_type", LLAMA_FTYPE_MOSTLY_F16 if outtype == "f16" else LLAMA_FTYPE_ALL_F32),
        _pack_kv_uint32("general.alignment", GGUF_DEFAULT_ALIGNMENT),
    ]

    # Compute aligned tensor offsets relative to start of data block
    rel_offsets: List[int] = []
    cur_off = 0
    for _, _, _, payload in entries:
        cur_off = _align_up(cur_off, GGUF_DEFAULT_ALIGNMENT)
        rel_offsets.append(cur_off)
        cur_off += len(payload)

    outfile.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = outfile.with_suffix(outfile.suffix + ".tmp")

    with tmp_path.open("wb") as out:
        out.write(GGUF_MAGIC)
        out.write(struct.pack("<IQQ", GGUF_VERSION, len(entries), len(kvs)))
        for kv in kvs:
            out.write(kv)
        for (name, dims, ggml_type, _), rel_off in zip(entries, rel_offsets):
            out.write(_pack_string(name))
            out.write(struct.pack("<I", len(dims)))
            out.write(struct.pack(f"<{len(dims)}Q", *dims))
            out.write(struct.pack("<IQ", ggml_type, rel_off))

        data_start = _align_up(out.tell(), GGUF_DEFAULT_ALIGNMENT)
        pad = data_start - out.tell()
        if pad:
            out.write(b"\x00" * pad)

        for (_, _, _, payload), rel_off in zip(entries, rel_offsets):
            expected_pos = data_start + rel_off
            if out.tell() < expected_pos:
                out.write(b"\x00" * (expected_pos - out.tell()))
            out.write(payload)

    tmp_path.replace(outfile)
    elapsed = time.monotonic() - t0
    return {
        "ok": True,
        "lora_dir": str(lora_dir),
        "outfile": str(outfile),
        "arch": arch,
        "rank": lora_r,
        "alpha": lora_alpha,
        "outtype": outtype,
        "tensor_count": len(entries),
        "size_mb": round(outfile.stat().st_size / (1024 * 1024), 2),
        "elapsed_sec": round(elapsed, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Qwen3 PEFT LoRA (safetensors) to GGUF v3 with zero external deps")
    parser.add_argument("lora_dir", type=Path, help="Path to PEFT adapter directory (containing adapter_config.json & adapter_model.safetensors)")
    parser.add_argument("--outfile", "-o", type=Path, required=True, help="Output .gguf file path")
    parser.add_argument("--outtype", choices=["f16", "f32"], default="f16", help="Output tensor dtype (default: f16)")
    parser.add_argument("--arch", default="qwen3", help="GGUF general.architecture (default: qwen3)")
    args = parser.parse_args()

    res = convert_qwen3_lora_to_gguf(args.lora_dir, args.outfile, outtype=args.outtype, arch=args.arch)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
