#!/usr/bin/env python3
"""
R_deai v2 细粒度句群切片器 (140–260 字，600 条：540 训 + 60 验)

针对 v1 (320–580 字) 实测暴露的 8B 工作记忆与复读先验瓶颈升级：
1) 将重铸粒度精准收敛至 140–260 纯汉字（1–3 个自然段，单动作链/单对话回合），大幅降低 8B 跳段与事实错乱；
2) 严格继承 E04 的 8 训 + 2 验作者物理隔离与 T2×S1 = 0 门禁；
3) 强制与 T07 全部 390 场 + R_deai v1 全部 340 块双层 12-gram & 行号零重合；
4) 训练集 540 条严格满足 T1=180 / T2=180 / X=180 与 S1=180 / S2=180 / N=180 双重边际对称，
   验证集 60 条 100% 来自独立 2 位验证作者（val_01 30 + val_02 30）；
5) 病灶配比针对真实商业病灶调优：60% mode_b_telegraphic_checklist（零连词+顺着/往/把清单腔）+ 40% mode_a_formal_sandwich；
6) 自动拆成 Part 1 (300 条：270 训 + 30 验) 与 Part 2 (300 条：270 训 + 30 验)，方便分波次稳控 5h 额度。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_pipeline.build_deai_microchunks import (  # noqa: E402
    DEFAULT_BOOK_SPECS,
    load_book_specs,
    dialogue_ratio,
    load_t07_exclusions,
    make_12grams,
    norm_zh,
    overlaps_any_range,
    pick_stratified,
)
from data_pipeline.clean_and_slice import clean_and_slice_book  # noqa: E402

# 精确满足 T1=180, T2=180, X=180 且 S1=180, S2=180, N=180 且 T2xS1=0 的 540 训 + 60 验配额
V2_QUOTAS: Dict[str, int] = {
    "wf_01": 30,  # T1 x S1 (train)
    "wf_02": 30,  # T1 x S1 (train)
    "wf_03": 60,  # T1 x S2 (train)
    "wf_04": 60,  # T1 x N  (train)
    "xx_01": 60,  # T2 x S2 (train)
    "xx_02": 120, # T2 x N  (train)
    "ln_01": 120, # X  x S1 (train)
    "xm_01": 60,  # X  x S2 (train)
    "val_01": 30, # T1 x S2 (val)
    "val_02": 30, # X  x S1 (val)
}


def load_v1_exclusions(v1_paths: List[Path]) -> Tuple[Dict[str, List[Tuple[int, int]]], Set[str]]:
    by_book_lines: Dict[str, List[Tuple[int, int]]] = {}
    grams: Set[str] = set()
    for p in v1_paths:
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8-sig").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            bid = r.get("book_id", "")
            lr = r.get("line_range", [])
            if bid and len(lr) == 2:
                by_book_lines.setdefault(bid, []).append((int(lr[0]), int(lr[1])))
            prose = r.get("human_prose", "")
            s = norm_zh(prose)
            for i in range(0, max(0, len(s) - 11), 4):
                grams.add(s[i : i + 12])
    return by_book_lines, grams


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 R_deai v2 600 条 140–260 字细粒度真人句群")
    parser.add_argument(
        "--t07-all-scenes",
        default=str(ROOT / "private_workspace" / "t07_sliced_10books" / "all_390_scenes.jsonl"),
    )
    parser.add_argument(
        "--v1-dir",
        default=str(ROOT / "private_workspace" / "r_deai_dataset"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "private_workspace" / "r_deai_v2_dataset"),
    )
    parser.add_argument("--min-chars", type=int, default=140)
    parser.add_argument("--max-chars", type=int, default=260)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    t07_ranges, t07_grams = load_t07_exclusions(Path(args.t07_all_scenes))
    v1_dir = Path(args.v1_dir)
    v1_ranges, v1_grams = load_v1_exclusions(
        [v1_dir / "microchunks_train_300.jsonl", v1_dir / "microchunks_val_40.jsonl"]
    )
    all_forbidden_grams = t07_grams | v1_grams
    print(f"Loaded exclusions: T07+v1 grams={len(all_forbidden_grams)}")

    train_chunks: List[Dict[str, Any]] = []
    val_chunks: List[Dict[str, Any]] = []
    book_reports: List[Dict[str, Any]] = []

    for spec in load_book_specs(DEFAULT_BOOK_SPECS):
        assert not (spec["genre_code"] == "T2" and spec["style_code"] == "S1"), "R10 禁令：严禁 T2×S1！"
        quota = V2_QUOTAS[spec["book_id"]]
        book_path = Path(spec["path"])
        if not book_path.exists():
            raise FileNotFoundError(f"找不到原书: {book_path}")

        raw_scenes, ledger = clean_and_slice_book(
            book_path=book_path,
            book_id=spec["book_id"],
            author_group=spec["author_group"],
            genre_tag=spec["genre_tag"],
            style_tag=spec["style_tag"],
            split_name=spec["split"],
            min_chars=args.min_chars,
            max_chars=args.max_chars,
            max_scenes=0,
        )

        forbidden_lr = t07_ranges.get(spec["book_id"], []) + v1_ranges.get(spec["book_id"], [])
        clean_cands: List[Dict[str, Any]] = []
        skipped_overlap = 0
        for sc in raw_scenes:
            if sc.get("quality_flags"):
                continue
            cl = int(sc["chars"])
            if cl < args.min_chars or cl > args.max_chars:
                continue
            if overlaps_any_range(sc["line_range"], forbidden_lr, pad=3):
                skipped_overlap += 1
                continue
            cand_grams = make_12grams(sc["target_prose"], step=4)
            if cand_grams & all_forbidden_grams:
                skipped_overlap += 1
                continue

            prev_tail = sc.get("previous_tail", "").strip()
            if len(prev_tail) > 90:
                prev_tail = prev_tail[-90:].lstrip("，。！？；：、 \n")

            cid = f"deai2_{spec['book_id']}_{hashlib.sha1((sc['scene_id'] + sc['target_prose'][:40]).encode('utf-8')).hexdigest()[:10]}"
            clean_cands.append(
                {
                    "chunk_id": cid,
                    "source_scene_id": sc["scene_id"],
                    "book_id": spec["book_id"],
                    "author_group": spec["author_group"],
                    "split": spec["split"],
                    "genre_code": spec["genre_code"],
                    "style_code": spec["style_code"],
                    "genre_tag": spec["genre_tag"],
                    "style_tag": spec["style_tag"],
                    "chapter_title": sc["chapter_title"],
                    "line_range": sc["line_range"],
                    "chars": cl,
                    "dialogue_ratio": dialogue_ratio(sc["target_prose"]),
                    "previous_tail": prev_tail,
                    "human_prose": sc["target_prose"],
                }
            )

        picked = pick_stratified(clean_cands, quota, rng)
        if spec["split"] == "train":
            train_chunks.extend(picked)
        else:
            val_chunks.extend(picked)

        book_reports.append(
            {
                "book_id": spec["book_id"],
                "split": spec["split"],
                "cell": f"{spec['genre_code']}x{spec['style_code']}",
                "clean_pool": len(clean_cands),
                "selected": len(picked),
                "avg_chars": round(sum(x["chars"] for x in picked) / len(picked), 1),
                "avg_dialogue_ratio": round(sum(x["dialogue_ratio"] for x in picked) / len(picked), 3),
                "skipped_overlap": skipped_overlap,
            }
        )
        print(
            f"[{spec['book_id']} | {spec['split']} | {spec['genre_code']}x{spec['style_code']}] "
            f"pool={len(clean_cands)} selected={len(picked)} avg_chars={book_reports[-1]['avg_chars']}"
        )

    # 严格验证隔离与对称平衡
    assert not ({x["author_group"] for x in train_chunks} & {x["author_group"] for x in val_chunks})
    g_cnt = Counter(x["genre_code"] for x in train_chunks)
    s_cnt = Counter(x["style_code"] for x in train_chunks)
    cell_cnt = Counter(f"{x['genre_code']}x{x['style_code']}" for x in train_chunks)
    assert cell_cnt.get("T2xS1", 0) == 0
    assert g_cnt == {"T1": 180, "T2": 180, "X": 180}, dict(g_cnt)
    assert s_cnt == {"S1": 180, "S2": 180, "N": 180}, dict(s_cnt)

    tr_grams: Set[str] = set()
    for x in train_chunks:
        tr_grams |= make_12grams(x["human_prose"], step=4)
    val_dup_hits = sum(1 for x in val_chunks if make_12grams(x["human_prose"], step=4) & tr_grams)
    assert val_dup_hits == 0, f"cross split 12-gram overlap: {val_dup_hits}"

    # 精确分配 50/50 双族老师 + 60/40 双病灶模式（60% mode_b 零连词清单腔 + 40% mode_a 书面夹心腔）
    def assign_meta(items: List[Dict[str, Any]]) -> None:
        by_book: Dict[str, List[Dict[str, Any]]] = {}
        for x in items:
            by_book.setdefault(x["book_id"], []).append(x)
        for arr in by_book.values():
            for idx, item in enumerate(arr):
                if idx % 2 == 0:
                    item["draft_teacher"] = "gemini"
                    item["audit_referee"] = "codex"
                else:
                    item["draft_teacher"] = "codex"
                    item["audit_referee"] = "gemini"
                item["corrupt_mode"] = "mode_b_telegraphic_checklist" if (idx % 5 in (0, 1, 2)) else "mode_a_formal_sandwich"

    assign_meta(train_chunks)
    assign_meta(val_chunks)

    # 分层一分为二：Part 1 (270 训 + 30 验 = 300 条) 与 Part 2 (270 训 + 30 验 = 300 条)，每批都保持书目/老师/病灶均衡
    part1, part2 = [], []
    for group in (train_chunks, val_chunks):
        by_book: Dict[str, List[Dict[str, Any]]] = {}
        for x in group:
            by_book.setdefault(x["book_id"], []).append(x)
        for arr in by_book.values():
            half = len(arr) // 2
            part1.extend(arr[:half])
            part2.extend(arr[half:])

    def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> str:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return hashlib.sha1(path.read_bytes()).hexdigest()[:16]

    p1_sha = write_jsonl(out_dir / "finechunks_part1_300.jsonl", part1)
    p2_sha = write_jsonl(out_dir / "finechunks_part2_300.jsonl", part2)
    all_sha = write_jsonl(out_dir / "finechunks_all_600.jsonl", train_chunks + val_chunks)

    audit = {
        "train_count": len(train_chunks),
        "val_count": len(val_chunks),
        "part1_count": len(part1),
        "part2_count": len(part2),
        "char_window": [args.min_chars, args.max_chars],
        "part1_sha1": p1_sha,
        "part2_sha1": p2_sha,
        "all_sha1": all_sha,
        "train_genre_marginals": dict(g_cnt),
        "train_style_marginals": dict(s_cnt),
        "train_cell_counts": dict(cell_cnt),
        "teacher_split_all": dict(Counter(x["draft_teacher"] for x in train_chunks + val_chunks)),
        "corrupt_mode_split_all": dict(Counter(x["corrupt_mode"] for x in train_chunks + val_chunks)),
        "author_overlap_train_val": 0,
        "cross_split_12gram_overlap": val_dup_hits,
        "t07_and_v1_zero_overlap_verified": True,
        "t2_s1_count": 0,
        "books": book_reports,
    }
    (out_dir / "finechunks_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== R_DEAI V2 600 FINE-CHUNKS BUILT PASS ===")
    print(json.dumps({k: v for k, v in audit.items() if k != "books"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
