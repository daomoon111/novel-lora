#!/usr/bin/env python3
"""Download and verify local RTX 4060 llama.cpp (CUDA 12.4) + Qwen3-8B-Base GGUF into LOCAL_MODELS_DIR (default ./models)."""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(os.environ.get("LOCAL_MODELS_DIR", "./models"))
LLAMA_DIR = ROOT / "llama_cpp"
BASE_DIR = ROOT / "gguf_base"
META_DIR = ROOT / "base_meta"
LORA_DIR = ROOT / "gguf_loras"

LLAMA_TAG = "b13792"
DOWNLOADS = [
    (
        "llama_bin",
        f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-win-cuda-12.4-x64.zip",
        LLAMA_DIR / f"llama-{LLAMA_TAG}-bin-win-cuda-12.4-x64.zip",
    ),
    (
        "cudart",
        f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/cudart-llama-bin-win-cuda-12.4-x64.zip",
        LLAMA_DIR / "cudart-llama-bin-win-cuda-12.4-x64.zip",
    ),
    (
        "convert_script",
        f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{LLAMA_TAG}/convert_lora_to_gguf.py",
        LLAMA_DIR / "convert_lora_to_gguf.py",
    ),
    (
        "gguf_base",
        "https://huggingface.co/mradermacher/Qwen3-8B-Base-i1-GGUF/resolve/main/Qwen3-8B-Base.i1-Q4_K_M.gguf",
        BASE_DIR / "Qwen3-8B-Base.i1-Q4_K_M.gguf",
    ),
]

META_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
]


def download_resumable(label: str, url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    # Head/range check to verify expected total size
    req_head = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}, method="HEAD")
    expected_size = None
    try:
        with urllib.request.urlopen(req_head, timeout=30) as r:
            cl = r.headers.get("Content-Length")
            if cl and cl.isdigit():
                expected_size = int(cl)
    except Exception:
        pass

    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        print(f"[SKIP] {label}: already complete ({dest.stat().st_size / 1024**2:.1f} MB) -> {dest}", flush=True)
        return

    existing = part.stat().st_size if part.exists() else 0
    if expected_size and existing == expected_size:
        part.replace(dest)
        print(f"[DONE] {label}: finalized from .part ({expected_size / 1024**2:.1f} MB)", flush=True)
        return
    if expected_size and existing > expected_size:
        part.unlink(missing_ok=True)
        existing = 0

    headers = {"User-Agent": "Mozilla/5.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        print(f"[RESUME] {label} from {existing / 1024**2:.1f} MB ...", flush=True)
    else:
        print(f"[DOWNLOAD] {label} -> {dest}", flush=True)

    req = urllib.request.Request(url, headers=headers)
    t0 = time.monotonic()
    last_log = t0
    downloaded = existing

    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        mode = "ab" if (existing > 0 and status == 206) else "wb"
        if mode == "wb":
            downloaded = 0
        cl = resp.headers.get("Content-Length")
        total = (downloaded + int(cl)) if (cl and cl.isdigit()) else expected_size

        with part.open(mode) as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                now = time.monotonic()
                if now - last_log >= 5.0:
                    dt = max(now - t0, 0.1)
                    speed = (downloaded - existing) / 1024**2 / dt
                    if total:
                        pct = downloaded * 100.0 / total
                        print(
                            f"  [{label}] {downloaded / 1024**2:.1f} / {total / 1024**2:.1f} MB ({pct:.1f}%) @ {speed:.1f} MB/s",
                            flush=True,
                        )
                    else:
                        print(f"  [{label}] {downloaded / 1024**2:.1f} MB @ {speed:.1f} MB/s", flush=True)
                    last_log = now

    if expected_size and part.stat().st_size != expected_size:
        raise RuntimeError(f"{label} size mismatch: got {part.stat().st_size}, expected {expected_size}")
    part.replace(dest)
    dt = max(time.monotonic() - t0, 0.1)
    print(f"[OK] {label}: {dest.stat().st_size / 1024**2:.1f} MB in {dt:.1f}s", flush=True)


def extract_zip(zip_path: Path, out_dir: Path) -> None:
    print(f"[EXTRACT] {zip_path.name} -> {out_dir}", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    zip_path.unlink(missing_ok=True)


def main() -> None:
    for d in (LLAMA_DIR, BASE_DIR, META_DIR, LORA_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Download base metadata for convert_lora_to_gguf.py (~12 MB)
    for fn in META_FILES:
        url = f"https://huggingface.co/Qwen/Qwen3-8B-Base/resolve/49e3418fbbbca6ecbdf9608b4d22e5a407081db4/{fn}"
        download_resumable(f"meta:{fn}", url, META_DIR / fn)

    # 2. Download llama.cpp CUDA 12.4 + cudart + convert script + Qwen3-8B-Base GGUF
    for label, url, dest in DOWNLOADS:
        if label in ("llama_bin", "cudart") and (LLAMA_DIR / "llama-server.exe").exists() and (LLAMA_DIR / "cudart64_12.dll").exists():
            print(f"[SKIP] {label}: llama.cpp binaries already extracted", flush=True)
            continue
        for attempt in range(1, 41):
            try:
                download_resumable(label, url, dest)
                break
            except Exception as exc:
                print(f"[WARN] {label} attempt {attempt} failed: {exc}", flush=True)
                if attempt == 40:
                    raise
                time.sleep(2)

    # 3. Extract zips if present
    for zp in (
        LLAMA_DIR / f"llama-{LLAMA_TAG}-bin-win-cuda-12.4-x64.zip",
        LLAMA_DIR / "cudart-llama-bin-win-cuda-12.4-x64.zip",
    ):
        if zp.exists():
            extract_zip(zp, LLAMA_DIR)

    # Flatten if zip created a nested bin subfolder
    server_matches = list(LLAMA_DIR.rglob("llama-server.exe"))
    assert server_matches, f"llama-server.exe not found under {LLAMA_DIR}"
    server_exe = server_matches[0]
    cli_exe = server_exe.parent / "llama-cli.exe"
    print(f"[VERIFY] llama-server: {server_exe}", flush=True)
    subprocess.run([str(server_exe), "--version"], check=True)

    # 4. Quick RTX 4060 CUDA smoke test (16 tokens)
    gguf_path = BASE_DIR / "Qwen3-8B-Base.i1-Q4_K_M.gguf"
    if cli_exe.exists() and gguf_path.exists():
        print("[SMOKE] Running 24-token RTX 4060 CUDA smoke test...", flush=True)
        res = subprocess.run(
            [
                str(cli_exe),
                "-m",
                str(gguf_path),
                "-ngl",
                "99",
                "-c",
                "2048",
                "-n",
                "24",
                "--no-display-prompt",
                "-p",
                "夜色沉沉，老石桥下河水拍岸，",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        print("SMOKE_RC:", res.returncode, flush=True)
        print("SMOKE_OUT:", res.stdout.strip()[:200], flush=True)
        for ln in res.stderr.splitlines():
            if any(k in ln.lower() for k in ("cuda", "4060", "eval time", "vram", "offloaded")):
                print("  ", ln, flush=True)

    print(f"=== {ROOT} SETUP COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
