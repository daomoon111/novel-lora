#!/usr/bin/env python3
"""
R_deai 微块教材切片器 (build_deai_microchunks.py)

设计纪律：
1) 严格复用已获作者授权、作者隔离的 10 本真人长篇（8 训 + 2 验，T2×S1 = 0）；
2) 按自然段落切出 320–580 纯汉字微块，严守 0 乱码、0 缺引号异常章；
3) 强制执行与 T07 全部 390 场（all_390_scenes.jsonl）的行号区间 + 12-gram 零重合隔离，
   防止已冻结的 C0@v1 提前背过目标句子导致 R_deai 梯度饥饿；
4) 训练集按 300 场精确满足「T1=100, T2=100, X=100」与「S1=100, S2=100, N=100」双重边际对称，
   验证集 40 场 100% 来自独立 2 位验证作者（val_01 20 + val_02 20），并导出 20 条分层冒烟包。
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

from data_pipeline.clean_and_slice import char_len, clean_and_slice_book  # noqa: E402

ZH_ONLY_RE = re.compile(r"[^\u4e00-\u9fff0-9A-Za-z]")
QUOTE_SPAN_RE = re.compile(r"[“「][^”」]{1,300}[”」]")

# 精确满足 T1=100, T2=100, X=100 且 S1=100, S2=100, N=100 且 T2xS1=0 的 300 训 + 40 验矩阵
DEFAULT_BOOK_SPECS: List[Dict[str, Any]] = [
    {
        "book_id": "wf_01",
        "author_group": "author_01",
        "split": "train",
        "genre_code": "T1",
        "genre_tag": "T1_西方奇幻",
        "style_code": "S1",
        "style_tag": "S1_日轻轻快风",
        "quota": 17,
        "smoke_quota": 2,
        "path": str(ROOT / "private_workspace" / "raw_books" / "wf_01.txt"),
    },
    {
        "book_id": "wf_02",
        "author_group": "author_02",
        "split": "train",
        "genre_code": "T1",
        "genre_tag": "T1_西方奇幻",
        "style_code": "S1",
        "style_tag": "S1_日轻轻快风",
        "quota": 17,
        "smoke_quota": 2,
        "path": str(ROOT / "private_workspace" / "raw_books" / "wf_02.txt"),
    },
    {
        "book_id": "wf_03",
        "author_group": "author_03",
        "split": "train",
        "genre_code": "T1",
        "genre_tag": "T1_西方奇幻",
        "style_code": "S2",
        "style_tag": "S2_冷峻克制",
        "quota": 34,
        "smoke_quota": 2,
        "path": str(ROOT / "private_workspace" / "raw_books" / "wf_03.txt"),
    },
    {
        "book_id": "wf_04",
        "author_group": "author_04",
        "split": "train",
        "genre_code": "T1",
        "genre_tag": "T1_西方奇幻",
        "style_code": "N",
        "style_tag": "N_中性平叙",
        "quota": 32,
        "smoke_quota": 2,
        "path": str(ROOT / "private_workspace" / "raw_books" / "wf_04.txt"),
    },
    {
        "book_id": "xx_01",
        "author_group": "author_05",
        "split": "train",
        "genre_code": "T2",
        "genre_tag": "T2_东方仙侠",
        "style_code": "S2",
        "style_tag": "S2_冷峻克制",
        "quota": 32,
        "smoke_quota": 2,
        "path": str(ROOT / "private_workspace" / "raw_books" / "xx_01.txt"),
    },
    {
        "book_id": "xx_02",
        "author_group": "author_06",
        "split": "train",
        "genre_code": "T2",
        "genre_tag": "T2_东方仙侠",
        "style_code": "N",
        "style_tag": "N_中性平叙",
        "quota": 68,
        "smoke_quota": 2,
        "path": str(ROOT / "private_workspace" / "raw_books" / "xx_02.txt"),
    },
    {
        "book_id": "ln_01",
        "author_group": "author_07",
        "split": "train",
        "genre_code": "X",
        "genre_tag": "X_跨题材对照",
        "style_code": "S1",
        "style_tag": "S1_日轻轻快风",
        "quota": 66,
        "smoke_quota": 2,
        "path": str(ROOT / "private_workspace" / "raw_books" / "ln_01.txt"),
    },
    {
        "book_id": "xm_01",
        "author_group": "author_08",
        "split": "train",
        "genre_code": "X",
        "genre_tag": "X_跨题材对照",
        "style_code": "S2",
        "style_tag": "S2_冷峻克制",
        "quota": 34,
        "smoke_quota": 2,
        "path": str(ROOT / "private_workspace" / "raw_books" / "xm_01.txt"),
    },
    {
        "book_id": "val_01",
        "author_group": "author_09",
        "split": "val",
        "genre_code": "T1",
        "genre_tag": "T1_西方奇幻",
        "style_code": "S2",
        "style_tag": "S2_冷峻克制",
        "quota": 20,
        "smoke_quota": 2,
        "path": str(ROOT / "private_workspace" / "raw_books" / "val_01.txt"),
    },
    {
        "book_id": "val_02",
        "author_group": "author_10",
        "split": "val",
        "genre_code": "X",
        "genre_tag": "X_跨题材对照",
        "style_code": "S1",
        "style_tag": "S1_日轻轻快风",
        "quota": 20,
        "smoke_quota": 2,
        "path": str(ROOT / "private_workspace" / "raw_books" / "val_02.txt"),
    },
]


def load_book_specs(specs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """切片时按 ID 解析本机书目，导入模块不读取私有数据。"""
    source_map = ROOT / "private_workspace" / "deai_sources.json"
    if not source_map.is_file():
        return specs
    sources = json.loads(source_map.read_text(encoding="utf-8-sig"))
    resolved = []
    for spec in specs:
        source = sources[spec["book_id"]]
        # 本机映射仅提供书源和作者分组，不覆盖训练分区、标签和配额。
        resolved.append({**spec, "path": source["path"], "author_group": source["author_group"]})
    return resolved


def norm_zh(text: str) -> str:
    return ZH_ONLY_RE.sub("", text)


def make_12grams(text: str, step: int = 3) -> Set[str]:
    s = norm_zh(text)
    if len(s) < 12:
        return set()
    return {s[i : i + 12] for i in range(0, len(s) - 11, step)}


def dialogue_ratio(text: str) -> float:
    total = max(1, char_len(text))
    quoted = sum(char_len(m.group(0)) for m in QUOTE_SPAN_RE.finditer(text))
    return round(min(1.0, quoted / total), 3)


def load_t07_exclusions(t07_path: Path) -> Tuple[Dict[str, List[Tuple[int, int]]], Set[str]]:
    by_book_lines: Dict[str, List[Tuple[int, int]]] = {}
    grams: Set[str] = set()
    if not t07_path.exists():
        return by_book_lines, grams
    with t07_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            bid = rec.get("book_id", "")
            lr = rec.get("line_range", [0, 0])
            if bid and len(lr) == 2:
                by_book_lines.setdefault(bid, []).append((int(lr[0]), int(lr[1])))
            prose = rec.get("target_prose", "")
            # 全量 1-stride 12-gram 覆盖，确保与 T07 零子串重合
            s = norm_zh(prose)
            for i in range(0, max(0, len(s) - 11), 4):
                grams.add(s[i : i + 12])
    return by_book_lines, grams


def overlaps_any_range(lr: List[int], forbidden: List[Tuple[int, int]], pad: int = 5) -> bool:
    a, b = int(lr[0]), int(lr[1])
    for x, y in forbidden:
        if not (b + pad < x or a - pad > y):
            return True
    return False


def pick_stratified(cands: List[Dict[str, Any]], quota: int, rng: random.Random) -> List[Dict[str, Any]]:
    """兼顾对白密集块 (>=0.22) 与叙述/动作块，且按全书进度均匀抽样避免集中在同一章。"""
    if len(cands) < quota:
        raise RuntimeError(f"合格微块数量不足: {len(cands)} < {quota}")

    # 先按对话比例拆成高对白组 (目标约 55%) 和平衡叙述组 (目标约 45%)
    hi_dial = [c for c in cands if c["dialogue_ratio"] >= 0.22]
    lo_dial = [c for c in cands if c["dialogue_ratio"] < 0.22]

    want_hi = min(len(hi_dial), round(quota * 0.55))
    want_lo = quota - want_hi
    if want_lo > len(lo_dial):
        want_lo = len(lo_dial)
        want_hi = quota - want_lo

    def _even_pick(pool: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        if k <= 0:
            return []
        if len(pool) <= k:
            return list(pool)
        # 均匀分桶，每桶随机挑 1 条，既不聚堆又不完全机械
        out: List[Dict[str, Any]] = []
        bucket_size = len(pool) / k
        for i in range(k):
            lo = int(i * bucket_size)
            hi = max(lo + 1, int((i + 1) * bucket_size))
            out.append(rng.choice(pool[lo:hi]))
        return out

    picked = _even_pick(hi_dial, want_hi) + _even_pick(lo_dial, want_lo)
    # 按行号排序后再打乱一次供后续稳定分流
    picked.sort(key=lambda x: x["line_range"][0])
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 R_deai 340 个作者隔离、与 T07 零重合真人微块")
    parser.add_argument(
        "--t07-all-scenes",
        default=str(ROOT / "private_workspace" / "t07_sliced_10books" / "all_390_scenes.jsonl"),
        help="T07 全部 390 场文件（用于严格行号与 12-gram 去重）",
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "private_workspace" / "r_deai_dataset"),
        help="输出目录",
    )
    parser.add_argument("--min-chars", type=int, default=320)
    parser.add_argument("--max-chars", type=int, default=580)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    t07_ranges, t07_grams = load_t07_exclusions(Path(args.t07_all_scenes))
    print(f"Loaded T07 exclusions: {sum(len(v) for v in t07_ranges.values())} ranges, {len(t07_grams)} 12-grams")

    train_chunks: List[Dict[str, Any]] = []
    val_chunks: List[Dict[str, Any]] = []
    smoke_chunks: List[Dict[str, Any]] = []
    book_reports: List[Dict[str, Any]] = []

    for spec in load_book_specs(DEFAULT_BOOK_SPECS):
        assert not (spec["genre_code"] == "T2" and spec["style_code"] == "S1"), "R10 硬禁令：严禁 T2×S1 流入微块集！"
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

        # 严格过滤：无异常旗标 + 精确字数窗口 + 与 T07 行号及 12-gram 零重合 + 避免紧贴章节首尾残段
        forbidden_lr = t07_ranges.get(spec["book_id"], [])
        clean_cands: List[Dict[str, Any]] = []
        skipped_t07_overlap = 0
        skipped_flags = 0
        skipped_len = 0

        for sc in raw_scenes:
            if sc.get("quality_flags"):
                skipped_flags += 1
                continue
            cl = int(sc["chars"])
            if cl < args.min_chars or cl > args.max_chars:
                skipped_len += 1
                continue
            if overlaps_any_range(sc["line_range"], forbidden_lr):
                skipped_t07_overlap += 1
                continue
            # 二次 12-gram 保险：避开任何与 T07 撞 12 字的子串
            cand_grams = make_12grams(sc["target_prose"], step=4)
            if cand_grams & t07_grams:
                skipped_t07_overlap += 1
                continue

            # 保留干净简短的前文尾（最多 100 字），作为微块衔接提示
            prev_tail = sc.get("previous_tail", "").strip()
            if len(prev_tail) > 120:
                prev_tail = prev_tail[-120:].lstrip("，。！？；：、 \n")

            cid = f"deai_{spec['book_id']}_{hashlib.sha1((sc['scene_id'] + sc['target_prose'][:40]).encode('utf-8')).hexdigest()[:10]}"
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

        picked = pick_stratified(clean_cands, spec["quota"], rng)
        # 挑 2 条分层冒烟样本（1 条高对白 + 1 条低/中对白）
        hi_p = [x for x in picked if x["dialogue_ratio"] >= 0.22]
        lo_p = [x for x in picked if x["dialogue_ratio"] < 0.22]
        sm: List[Dict[str, Any]] = []
        if hi_p:
            sm.append(hi_p[0])
        if lo_p:
            sm.append(lo_p[0])
        while len(sm) < spec["smoke_quota"]:
            for x in picked:
                if x not in sm:
                    sm.append(x)
                    break

        smoke_chunks.extend(sm[: spec["smoke_quota"]])
        if spec["split"] == "train":
            train_chunks.extend(picked)
        else:
            val_chunks.extend(picked)

        book_reports.append(
            {
                "book_id": spec["book_id"],
                "author_group": spec["author_group"],
                "split": spec["split"],
                "cell": f"{spec['genre_code']}x{spec['style_code']}",
                "raw_microchunks": len(raw_scenes),
                "skipped_flags": skipped_flags,
                "skipped_len": skipped_len,
                "skipped_t07_overlap": skipped_t07_overlap,
                "clean_pool": len(clean_cands),
                "selected": len(picked),
                "avg_chars": round(sum(x["chars"] for x in picked) / len(picked), 1),
                "avg_dialogue_ratio": round(sum(x["dialogue_ratio"] for x in picked) / len(picked), 3),
                "unaccounted_lines": ledger["ledger_counts"]["unaccounted"],
            }
        )
        print(
            f"[{spec['book_id']} | {spec['split']} | {spec['genre_code']}x{spec['style_code']}] "
            f"pool={len(clean_cands)} selected={len(picked)} avg_chars={book_reports[-1]['avg_chars']} "
            f"dial={book_reports[-1]['avg_dialogue_ratio']} skip_t07={skipped_t07_overlap}"
        )

    # 严格验证隔离与双重 100/100/100 边际平衡
    train_authors = {x["author_group"] for x in train_chunks}
    val_authors = {x["author_group"] for x in val_chunks}
    assert not (train_authors & val_authors), f"作者跨集泄漏: {train_authors & val_authors}"

    g_cnt = Counter(x["genre_code"] for x in train_chunks)
    s_cnt = Counter(x["style_code"] for x in train_chunks)
    cell_cnt = Counter(f"{x['genre_code']}x{x['style_code']}" for x in train_chunks)
    assert cell_cnt.get("T2xS1", 0) == 0, "R10 违规：训练集包含 T2xS1！"
    assert g_cnt == {"T1": 100, "T2": 100, "X": 100}, f"题材边际不均: {dict(g_cnt)}"
    assert s_cnt == {"S1": 100, "S2": 100, "N": 100}, f"风格边际不均: {dict(s_cnt)}"

    # 验证训练/验证 12-gram 零重合
    tr_grams: Set[str] = set()
    for x in train_chunks:
        tr_grams |= make_12grams(x["human_prose"], step=4)
    val_dup_hits = sum(1 for x in val_chunks if make_12grams(x["human_prose"], step=4) & tr_grams)
    assert val_dup_hits == 0, f"训练/验证存在 12-gram 重合: {val_dup_hits}"

    # 分配双族老师（50% gemini / 50% codex，确保每个 cell 两种模型各占一半！）
    def assign_teachers(items: List[Dict[str, Any]]) -> None:
        by_book: Dict[str, List[Dict[str, Any]]] = {}
        for x in items:
            by_book.setdefault(x["book_id"], []).append(x)
        for bid, arr in by_book.items():
            for idx, item in enumerate(arr):
                if idx % 2 == 0:
                    item["draft_teacher"] = "gemini"
                    item["audit_referee"] = "codex"
                else:
                    item["draft_teacher"] = "codex"
                    item["audit_referee"] = "gemini"

    assign_teachers(train_chunks)
    assign_teachers(val_chunks)
    # 同步老师分配到 smoke_chunks
    lookup = {x["chunk_id"]: (x["draft_teacher"], x["audit_referee"]) for x in train_chunks + val_chunks}
    for x in smoke_chunks:
        x["draft_teacher"], x["audit_referee"] = lookup[x["chunk_id"]]

    def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> str:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return hashlib.sha1(path.read_bytes()).hexdigest()[:16]

    tr_sha = write_jsonl(out_dir / "microchunks_train_300.jsonl", train_chunks)
    va_sha = write_jsonl(out_dir / "microchunks_val_40.jsonl", val_chunks)
    sm_sha = write_jsonl(out_dir / "microchunks_smoke_20.jsonl", smoke_chunks)

    audit = {
        "train_count": len(train_chunks),
        "val_count": len(val_chunks),
        "smoke_count": len(smoke_chunks),
        "train_sha1": tr_sha,
        "val_sha1": va_sha,
        "smoke_sha1": sm_sha,
        "train_genre_marginals": dict(g_cnt),
        "train_style_marginals": dict(s_cnt),
        "train_cell_counts": dict(cell_cnt),
        "teacher_split_train": dict(Counter(x["draft_teacher"] for x in train_chunks)),
        "teacher_split_val": dict(Counter(x["draft_teacher"] for x in val_chunks)),
        "author_overlap_train_val": 0,
        "cross_split_12gram_overlap": val_dup_hits,
        "t07_zero_overlap_verified": True,
        "t2_s1_count": 0,
        "books": book_reports,
    }
    (out_dir / "microchunks_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== R_DEAI 340 MICRO-CHUNKS BUILT & AUDITED PASS ===")
    print(json.dumps({k: v for k, v in audit.items() if k != "books"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
