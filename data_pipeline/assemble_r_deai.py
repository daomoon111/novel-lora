#!/usr/bin/env python3
"""
R_deai 教材验收、指纹对比与双格式装配器 (assemble_r_deai.py)

功能：
1) 汇总双族回译缓存（cache_jsonl），按 chunk_id 取最新结果，核验 PASS 率、作者隔离、T2xS1=0、重合上限；
2) 用本项目 7 项语言体检器（metrics_dashboard）量化对比「ai_draft（旗舰自然 AI 腔）」vs「human_prose（纯真人原笔）」的连词、介词口癖、对白占比、长句率与虚词 JS 散度差异，用数据证明去味学习信号真实存在；
3) 同步导出：
   - R_deai_train.jsonl / R_deai_val.jsonl（完全兼容 t08_train_modular_lora.py 的 SFT 格式）
   - R_deai_pref_pairs.jsonl（(prompt, chosen=真人原笔, rejected=旗舰AI草稿) 供可选 DPO/ORPO）
   - 人类可读人工抽检单（Markdown，并排对照 AI 草稿 vs 真人原笔 + 异族裁判评语）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_pipeline.prompt_template import DEAI_TEMPLATE_VERSION, render_deai_rewrite_prompt  # noqa: E402
from metrics_dashboard.analyzer import (  # noqa: E402
    compute_function_word_profile,
    compute_rhythm_profile,
    js_divergence,
    load_json,
    pos_tag_tokens,
)


def sha1_file(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:16]


def load_latest_cache(paths: List[Path]) -> Dict[str, Dict[str, Any]]:
    latest: Dict[str, Dict[str, Any]] = {}
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cid = rec.get("chunk_id")
                if cid:
                    # 若已存在 PASS，不被更早的 FAIL 覆盖；新 PASS 可覆盖旧记录
                    prev = latest.get(cid)
                    if prev is None or rec.get("status") == "PASS" or prev.get("status") != "PASS":
                        latest[cid] = rec
    return latest


def to_sft_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    lo = max(100, int(rec["chars"] * 0.85))
    hi = max(lo + 30, int(rec["chars"] * 1.15))
    prompt = render_deai_rewrite_prompt(
        draft_prose=rec["ai_draft"],
        genre_label=rec["genre_tag"],
        style_label=rec["style_tag"],
        previous_tail=rec.get("previous_tail", ""),
        target_chars=f"{lo}-{hi}",
    )
    return {
        "scene_id": rec["chunk_id"],
        "source_scene_id": rec["source_scene_id"],
        "book_id": rec["book_id"],
        "author_group": rec["author_group"],
        "split": rec["split"],
        "genre_code": rec["genre_code"],
        "style_code": rec["style_code"],
        "genre_tag": rec["genre_tag"],
        "style_tag": rec["style_tag"],
        "draft_teacher": rec["draft_teacher"],
        "audit_referee": rec["audit_referee"],
        "template_version": DEAI_TEMPLATE_VERSION,
        "writer_input": prompt,
        "writer_target": rec["human_prose"],
        "ai_draft": rec["ai_draft"],
        "overlap_zh": rec.get("overlap_zh", 0),
        "deai_signal_score": rec.get("audit", {}).get("deai_signal_score", 0),
    }


def to_pref_record(sft: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "scene_id": sft["scene_id"],
        "book_id": sft["book_id"],
        "author_group": sft["author_group"],
        "split": sft["split"],
        "genre_tag": sft["genre_tag"],
        "style_tag": sft["style_tag"],
        "draft_teacher": sft["draft_teacher"],
        "prompt": sft["writer_input"] + "\n\n### 正文开始\n",
        "chosen": sft["writer_target"],
        "rejected": sft["ai_draft"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="汇总校验 R_deai 双族回译成果并生成 SFT/DPO 教材与抽检报告")
    parser.add_argument("--cache", nargs="+", required=True, help="一个或多个回译 cache JSONL 文件")
    parser.add_argument("--out-dir", required=True, help="输出目录")
    parser.add_argument("--review-md", required=True, help="输出人工抽检单 Markdown 路径")
    parser.add_argument("--review-limit", type=int, default=20, help="抽检单展示条数")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    latest = load_latest_cache([Path(p) for p in args.cache])
    all_recs = list(latest.values())
    passed = [r for r in all_recs if r.get("status") == "PASS" and r.get("ai_draft")]
    failed = [r for r in all_recs if r not in passed]

    # 严守红线：零 T2xS1，训练/验证作者零交集
    for r in passed:
        assert not (r["genre_code"] == "T2" and r["style_code"] == "S1"), "R10 违规：发现 T2xS1！"

    tr_recs = [r for r in passed if r["split"] == "train"]
    va_recs = [r for r in passed if r["split"] == "val"]
    tr_authors = {r["author_group"] for r in tr_recs}
    va_authors = {r["author_group"] for r in va_recs}
    assert not (tr_authors & va_authors), f"作者跨集泄漏: {tr_authors & va_authors}"

    # 用 7 项语言体检器量化对比「旗舰自然 AI 草稿」vs「纯真人原笔」的真实分布鸿沟
    lexicons = load_json(ROOT / "configs" / "domain_lexicons.json")
    h_joined = "\n\n".join(r["human_prose"] for r in passed)
    a_joined = "\n\n".join(r["ai_draft"] for r in passed)
    if h_joined and a_joined:
        h_tok = pos_tag_tokens(h_joined)
        a_tok = pos_tag_tokens(a_joined)
        h_func = compute_function_word_profile(h_joined, h_tok, lexicons, None)
        a_func = compute_function_word_profile(a_joined, a_tok, lexicons, None)
        h_rhy = compute_rhythm_profile(h_joined)
        a_rhy = compute_rhythm_profile(a_joined)
        func_js = round(js_divergence(a_func.get("combined_func_dist", {}), h_func.get("combined_func_dist", {})), 4)
        h_prof = {
            "conjunctions_per_1k": h_func.get("conjunction_per_1k_chars"),
            "prepositions_per_1k": h_func.get("preposition_per_1k_chars"),
            "shunzhe_per_1k": round(h_joined.count("顺着") * 1000.0 / max(1, len(h_joined)), 2),
            "wang_per_1k": round(h_joined.count("往") * 1000.0 / max(1, len(h_joined)), 2),
            "ba_per_1k": round(h_joined.count("把") * 1000.0 / max(1, len(h_joined)), 2),
            "ai_cliche_total": h_func.get("ai_cliche_total"),
            "long_sentence_ratio_40": h_rhy.get("long_sentence_rate_ge40"),
            "avg_paragraph_chars": h_rhy.get("paragraph_len_mean"),
            "dialogue_ratio": h_rhy.get("dialogue_char_ratio"),
        }
        a_prof = {
            "conjunctions_per_1k": a_func.get("conjunction_per_1k_chars"),
            "prepositions_per_1k": a_func.get("preposition_per_1k_chars"),
            "shunzhe_per_1k": round(a_joined.count("顺着") * 1000.0 / max(1, len(a_joined)), 2),
            "wang_per_1k": round(a_joined.count("往") * 1000.0 / max(1, len(a_joined)), 2),
            "ba_per_1k": round(a_joined.count("把") * 1000.0 / max(1, len(a_joined)), 2),
            "ai_cliche_total": a_func.get("ai_cliche_total"),
            "long_sentence_ratio_40": a_rhy.get("long_sentence_rate_ge40"),
            "avg_paragraph_chars": a_rhy.get("paragraph_len_mean"),
            "dialogue_ratio": a_rhy.get("dialogue_char_ratio"),
        }
    else:
        h_prof, a_prof, func_js = {}, {}, 0.0

    tr_sft = [to_sft_record(r) for r in tr_recs]
    va_sft = [to_sft_record(r) for r in va_recs]
    tr_pref = [to_pref_record(x) for x in tr_sft]
    va_pref = [to_pref_record(x) for x in va_sft]

    def dump_jsonl(p: Path, rows: List[Dict[str, Any]]) -> str:
        with p.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return sha1_file(p) if rows else "empty"

    p_tr = out_dir / "R_deai_train.jsonl"
    p_va = out_dir / "R_deai_val.jsonl"
    p_ptr = out_dir / "R_deai_pref_train.jsonl"
    p_pva = out_dir / "R_deai_pref_val.jsonl"

    summary = {
        "total_in_cache": len(all_recs),
        "passed": len(passed),
        "failed": len(failed),
        "pass_rate": round(len(passed) / max(1, len(all_recs)), 4),
        "train_passed": len(tr_sft),
        "val_passed": len(va_sft),
        "train_sha1": dump_jsonl(p_tr, tr_sft),
        "val_sha1": dump_jsonl(p_va, va_sft),
        "pref_train_sha1": dump_jsonl(p_ptr, tr_pref),
        "pref_val_sha1": dump_jsonl(p_pva, va_pref),
        "train_genre_marginals": dict(Counter(r["genre_code"] for r in tr_recs)),
        "train_style_marginals": dict(Counter(r["style_code"] for r in tr_recs)),
        "teacher_counts_passed": dict(Counter(r["draft_teacher"] for r in passed)),
        "corrupt_mode_counts": dict(Counter(r.get("corrupt_mode", "v1") for r in passed)),
        "avg_beats_ratio": round(sum(r.get("beats_ratio", 0.0) for r in passed) / max(1, len(passed)), 3),
        "avg_overlap_zh": round(sum(r.get("overlap_zh", 0) for r in passed) / max(1, len(passed)), 2),
        "max_overlap_zh": max((r.get("overlap_zh", 0) for r in passed), default=0),
        "avg_deai_signal_score": round(
            sum(r.get("audit", {}).get("deai_signal_score", 0) for r in passed) / max(1, len(passed)), 2
        ),
        "fingerprint_gap_ai_vs_human": {
            "function_word_js_divergence": func_js,
            "human_conjunctions_per_1k": h_prof.get("conjunctions_per_1k"),
            "ai_conjunctions_per_1k": a_prof.get("conjunctions_per_1k"),
            "human_shunzhe_per_1k": h_prof.get("shunzhe_per_1k"),
            "ai_shunzhe_per_1k": a_prof.get("shunzhe_per_1k"),
            "human_wang_per_1k": h_prof.get("wang_per_1k"),
            "ai_wang_per_1k": a_prof.get("wang_per_1k"),
            "human_ba_per_1k": h_prof.get("ba_per_1k"),
            "ai_ba_per_1k": a_prof.get("ba_per_1k"),
            "human_long_sent_ratio": h_prof.get("long_sentence_ratio_40"),
            "ai_long_sent_ratio": a_prof.get("long_sentence_ratio_40"),
            "human_avg_para_chars": h_prof.get("avg_paragraph_chars"),
            "ai_avg_para_chars": a_prof.get("avg_paragraph_chars"),
            "human_dialogue_ratio": h_prof.get("dialogue_ratio"),
            "ai_dialogue_ratio": a_prof.get("dialogue_ratio"),
        },
        "failed_ids": [
            {"chunk_id": r["chunk_id"], "fix_note": r.get("audit", {}).get("fix_note", ""), "overlap": r.get("overlap_zh", 0)}
            for r in failed
        ],
    }
    (out_dir / "R_deai_assembly_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 生成人工抽检单 Markdown
    review_path = Path(args.review_md)
    review_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# `R_deai` 双族自然回译与异族互审人工核验单",
        "",
        f"- **总计**：`{len(passed)}/{len(all_recs)}` 通过（通过率 `{summary['pass_rate']*100:.1f}%`，训练 `{len(tr_sft)}` / 隔离验证 `{len(va_sft)}`）",
        f"- **双族老师分布**：`{summary['teacher_counts_passed']}` ｜ **最大原文连续重合**：`{summary['max_overlap_zh']}` 字（均值 `{summary['avg_overlap_zh']}` 字）",
        f"- **去味信号评分均值**：`{summary['avg_deai_signal_score']} / 5.0`",
        "",
        "## 旗舰 AI 回译草稿 vs 纯真人原笔 · 7 项指纹真实鸿沟",
        "",
        "| 指标 | 旗舰自然 AI 草稿（输入端） | 纯真人作家原笔（目标端） | 说明 |",
        "|---|---:|---:|---|",
        f"| 连词密度（/千字） | `{a_prof.get('conjunctions_per_1k', '-')}` | `{h_prof.get('conjunctions_per_1k', '-')}` | 越低越贴近旧 Ch.1-3 (`2.81`) |",
        f"| `顺着 / 往 / 把`（/千字） | `{a_prof.get('shunzhe_per_1k', '-')}` / `{a_prof.get('wang_per_1k', '-')}` / `{a_prof.get('ba_per_1k', '-')}` | `{h_prof.get('shunzhe_per_1k', '-')}` / `{h_prof.get('wang_per_1k', '-')}` / `{h_prof.get('ba_per_1k', '-')}` | 空间动作介词 AI 口癖 |",
        f"| ≥40 字长句率 | `{a_prof.get('long_sentence_ratio_40', '-')}` | `{h_prof.get('long_sentence_ratio_40', '-')}` | 呼吸节奏差异 |",
        f"| 平均段落字数 | `{a_prof.get('avg_paragraph_chars', '-')}` | `{h_prof.get('avg_paragraph_chars', '-')}` | 段落呼吸差异 |",
        f"| 对白占比 | `{a_prof.get('dialogue_ratio', '-')}` | `{h_prof.get('dialogue_ratio', '-')}` | 对话保留度 |",
        f"| 虚词分布 JS 散度 | `{func_js}` | `0.0000` | 目标 0.16–0.25（旧 Ch.1-3 为 `0.2531`） |",
        "",
        "---",
        "",
    ]

    # 按书目轮流挑出 review_limit 条展示
    sample_show = passed[: args.review_limit]
    for idx, r in enumerate(sample_show, start=1):
        aud = r.get("audit", {})
        lines.extend(
            [
                f"### 样本 {idx:02d} · `{r['chunk_id']}`（`{r['book_id']}` / `{r['split']}` / `{r['genre_tag']}` × `{r['style_tag']}`）",
                f"- **扩写老师**：`{r['draft_teacher']}` ｜ **病灶模式**：`{r.get('corrupt_mode', 'v1')}` ｜ **抽骨占比**：`{r.get('beats_ratio', '-')}` ｜ **异族裁判**：`{r['audit_referee']}` ｜ **重试**：`{r.get('retry_count', 0)}` ｜ **原文重合**：`{r.get('overlap_zh', 0)}` 字 ｜ **去味信号分**：`{aud.get('deai_signal_score', '-')}/5`",
                "",
                "**【输入端：旗舰盲写自然 AI 味草稿】**",
                "",
                "> " + r["ai_draft"].replace("\n", "\n> "),
                "",
                "**【目标端：100% 原装真人作家原笔】**",
                "",
                "> " + r["human_prose"].replace("\n", "\n> "),
                "",
                "---",
                "",
            ]
        )

    review_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
