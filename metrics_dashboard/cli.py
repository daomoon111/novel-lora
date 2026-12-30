#!/usr/bin/env python3
"""
通用命令行入口：对任意 .txt/.md 样张文件或文件夹跑 7 项语言特征体检并输出 Markdown + HTML 仪表盘。

示例：
  .venv\\Scripts\\python.exe metrics_dashboard\\cli.py --input sample.txt --genre western_fantasy --out evidence\\custom_check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metrics_dashboard.analyzer import run_full_checkup  # noqa: E402
from metrics_dashboard.report_renderer import render_html_dashboard, render_markdown_summary  # noqa: E402


def collect_texts(path: Path) -> List[Tuple[str, str]]:
    if path.is_file():
        return [(path.name, path.read_text(encoding="utf-8"))]
    out: List[Tuple[str, str]] = []
    for p in sorted(path.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".txt", ".md"}:
            out.append((p.name, p.read_text(encoding="utf-8")))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="运行通用中文小说 7 项语言特征体检")
    parser.add_argument("--input", required=True, help="待检文本文件或目录（.txt/.md）")
    parser.add_argument("--genre", default="western_fantasy", help="目标题材（western_fantasy / eastern_xianxia / modern_urban）")
    parser.add_argument("--corpus", default="", help="可选：训练原书目录，用于 12 字连续重合防抄袭扫描")
    parser.add_argument("--loss-log", default="", help="可选：训练 loss.jsonl 日志路径")
    parser.add_argument("--out", required=True, help="报告输出目录")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_texts = collect_texts(Path(args.corpus)) if args.corpus else []
    loss_log = Path(args.loss_log) if args.loss_log else None

    lexicons_path = ROOT / "configs" / "domain_lexicons.json"
    quiz_path = ROOT / "evaluation" / "idiomatic_40_dev.json"

    results = []
    ref_func = None
    for name, text in collect_texts(in_path):
        res = run_full_checkup(
            sample_name=name,
            text=text,
            target_genre=args.genre,
            lexicons_path=lexicons_path,
            quiz_path=quiz_path,
            reference_profile=ref_func,
            corpus_texts=corpus_texts,
            loss_log_path=loss_log,
        )
        if ref_func is None:
            ref_func = res["metrics"]["2_function_words"]
        results.append(res)

    (out_dir / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "metrics_summary.md").write_text(render_markdown_summary(results), encoding="utf-8")
    render_html_dashboard(results, out_dir / "dashboard.html")
    print(f"Checked {len(results)} file(s). Dashboard saved to: {out_dir / 'dashboard.html'}")


if __name__ == "__main__":
    main()
