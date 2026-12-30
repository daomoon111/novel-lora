#!/usr/bin/env python3
"""
T05 / T07 中性骨架人工抽检单生成器与自动防泄密校验器 (skeleton_audit.py)

用途（对应 v2.2 §3.4 与 R06）：
1) 对 reverse_skeleton.py 产出的骨架 JSONL 做自动完整性与隔离校验：
   - 必需字段齐全（pov_and_setting / public_rules / visible_clues / must_happen / forbidden_additions / narrative_freedom）；
   - audit_only_notes 绝未拼入 writer_input（防答案泄漏）；
   - 统计原正文连续重合预警数与平均骨架压缩比；
2) 支持全量导出（T05 30 条逐条审查）或按 book_id 分层抽检 5%–10%（T07 批量放行审查）；
3) 生成直观的 Markdown 人工核验单，内嵌 v2.2 必答三问与勾选栏，方便作者快速逐条签收。
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


REQUIRED_SKELETON_KEYS = (
    "pov_and_setting",
    "public_rules",
    "visible_clues",
    "must_happen",
    "forbidden_additions",
    "narrative_freedom",
)


def inspect_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    schema_errors: List[str] = []
    audit_note_leaks: List[str] = []
    overlap_warnings: List[Dict[str, Any]] = []
    book_counts: Counter = Counter()

    for rec in records:
        sid = rec.get("scene_id", "<unknown>")
        book_counts[rec.get("book_id", "unknown")] += 1
        sk = rec.get("skeleton", {})
        missing = [k for k in REQUIRED_SKELETON_KEYS if not sk.get(k)]
        if missing:
            schema_errors.append(f"{sid}: 缺少骨架字段 {missing}")

        audit_note = str(rec.get("audit_only_notes", "")).strip()
        writer_input = str(rec.get("writer_input", ""))
        if audit_note and len(audit_note) >= 8 and audit_note in writer_input:
            audit_note_leaks.append(sid)

        leak = rec.get("leakage_check", {})
        if leak.get("flagged_for_review"):
            overlap_warnings.append(
                {
                    "scene_id": sid,
                    "max_overlap_zh": leak.get("max_overlap_zh", 0),
                    "snippet": leak.get("overlap_snippet", ""),
                }
            )

    return {
        "total_records": len(records),
        "book_counts": dict(book_counts),
        "schema_errors": schema_errors,
        "audit_note_leaks": audit_note_leaks,
        "overlap_warnings": overlap_warnings,
        "auto_gate_pass": (len(schema_errors) == 0 and len(audit_note_leaks) == 0),
    }


def select_for_review(
    records: List[Dict[str, Any]],
    mode: str,
    ratio: float,
    seed: int,
) -> List[Dict[str, Any]]:
    if mode == "all":
        return list(records)
    rng = random.Random(seed)
    by_book: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_book[rec.get("book_id", "unknown")].append(rec)

    selected: List[Dict[str, Any]] = []
    for bid in sorted(by_book.keys()):
        bucket = list(by_book[bid])
        # 优先纳入所有触发重合预警的样本，再随机补足到目标抽检比例
        flagged = [r for r in bucket if r.get("leakage_check", {}).get("flagged_for_review")]
        clean = [r for r in bucket if not r.get("leakage_check", {}).get("flagged_for_review")]
        target_n = max(1, int(round(len(bucket) * ratio)))
        rng.shuffle(clean)
        picked = flagged[:target_n]
        if len(picked) < target_n:
            picked.extend(clean[: target_n - len(picked)])
        selected.extend(picked)
    return selected


def render_review_markdown(
    summary: Dict[str, Any],
    selected: List[Dict[str, Any]],
    source_name: str,
) -> str:
    lines = [
        f"# 中性事件骨架人工抽检核验单（{source_name}）",
        "",
        f"**生成时间**：{datetime.now().isoformat(timespec='seconds')}　｜　**总条数**：`{summary['total_records']}`　｜　**本次抽审条数**：`{len(selected)}`",
        "",
        "## 一、自动前置体检",
        "",
        f"- **字段完整性**：{'✅ 0 缺漏' if not summary['schema_errors'] else '❌ 发现 ' + str(len(summary['schema_errors'])) + ' 条异常'}",
        f"- **验收备注隔离（`audit_only_notes` 未拼入训练输入）**：{'✅ 0 泄漏' if not summary['audit_note_leaks'] else '❌ 泄漏 ' + str(summary['audit_note_leaks'])}",
        f"- **连续汉字重合预警（>=10 字）**：`{len(summary['overlap_warnings'])}` 条（已在下方优先标红复核）",
        "",
        "> **v2.2 §3.4 逐条核验三问**（连续出现两次同类缺陷须暂停该来源并修复提示词）：",
        "> 1. **角色凭什么知道？**（严禁未说出口的私心/后文剧透混入可见线索）",
        "> 2. **结果凭什么发生？**（严禁把兑现结局必需的硬事实删光，防止 R06 失真）",
        "> 3. **不用原句能否写出至少一种成立的解法？**（严禁照搬原文金句/笑点包袱）",
        "",
        "---",
        "",
    ]

    for idx, rec in enumerate(selected, start=1):
        sid = rec.get("scene_id", f"row_{idx}")
        leak = rec.get("leakage_check", {})
        warn_badge = f" ⚠️ 重合 {leak.get('max_overlap_zh', 0)} 字：`{leak.get('overlap_snippet', '')}`" if leak.get("flagged_for_review") else " ✅ 0 重合预警"
        prose = str(rec.get("writer_target", ""))
        prose_preview = prose if len(prose) <= 600 else (prose[:320] + "\n\n……（中略，共 " + str(len(prose)) + " 字）……\n\n" + prose[-240:])

        lines.extend([
            f"## [{idx}/{len(selected)}] `{sid}` ({rec.get('genre_tag', '')} / {rec.get('style_tag', '')}){warn_badge}",
            "",
            "**核验判定**：`[ ] 通过`　`[ ] 缺关键事实(R06)`　`[ ] 视角越权泄密`　`[ ] 照搬原句/丢中性`",
            "",
            "### 1. 下游模型实际看到的训练输入（`writer_input`）",
            "```text",
            str(rec.get("writer_input", "")).strip(),
            "```",
            "",
            f"### 2. 验收独有备注（`audit_only_notes`，绝不给模型看）",
            f"> {rec.get('audit_only_notes', '无') or '无'}",
            "",
            "### 3. 对应人类正文预览（首尾核对因果闭环）",
            "```text",
            prose_preview.strip(),
            "```",
            "",
            "**修改备忘（若不通过写一句）**：",
            "",
            "---",
            "",
        ])

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="T05/T07 中性骨架自动校验与人工抽检单生成器")
    parser.add_argument("--input", required=True, help="reverse_skeleton.py 输出的 skeletons.jsonl")
    parser.add_argument("--out-md", required=True, help="输出的人工审核 Markdown 路径")
    parser.add_argument("--mode", default="all", choices=["all", "stratified"], help="T05 用 all（30 条全审），T07 用 stratified")
    parser.add_argument("--ratio", type=float, default=0.10, help="stratified 模式抽检比例（v2.2 要求 0.05-0.10）")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    in_path = Path(args.input)
    records = [json.loads(line) for line in in_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    summary = inspect_records(records)
    selected = select_for_review(records, mode=args.mode, ratio=args.ratio, seed=args.seed)
    md = render_review_markdown(summary, selected, in_path.name)

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    print(json.dumps({**summary, "selected_for_review": len(selected), "out_md": str(out_md)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
