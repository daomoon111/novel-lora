#!/usr/bin/env python3
"""
T04 / T07 语料用途门控、作者隔离审计与交叉取样装配器 (corpus_ledger.py)

严格落实项目计划书 v2.2 第三章防坑硬线：
1) 权限分项门控 (R07)：按用途（local_process / third_party_api / cloud_train / commercial_use / public_excerpt / weight_distribution）逐书核验，未明确 allow 的书目严禁进入对应流程；
2) 作者与作品组严格隔离 (§3.2)：断言 train / val / sealed_test 三个集合的 author_group 与 work_group 交集必须为 0；
3) 跨集合近重复查杀 (§3.2)：提取正文 12 字汉字切片指纹，自动捕获跨集合搬运或改版泄漏；
4) 未见组合 T2×S1 封存门禁 (R10)：严禁任何 T2(东方仙侠) × S1(日轻轻快) 样本流入 train / val / C0 / J；
5) 交叉取样矩阵装配 (§3.3 / §7.2)：支持 lean_350（350 场精简启动版）与 standard_700（700 场标准满配版），
   保证 C0 / T1 / T2 / S1 / S2 场景严格互不重叠，J 复用四专项，按作者轮询均衡抽样，并输出可追溯指纹账本（支持撤回追溯）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


ZH_ONLY_RE = re.compile(r"[^\u4e00-\u9fff]+")
DIALOGUE_QUOTE_RE = re.compile(r"[“\"「]([^”\"」]+)[”\"」]")

# 合法编码：题材 T1(西幻) / T2(仙侠) / X(都市或跨题材对照)；风味 S1(日轻轻快) / S2(冷峻克制) / N(中性平叙)
VALID_GENRES = {"T1", "T2", "X"}
VALID_STYLES = {"S1", "S2", "N"}
VALID_SPLITS = {"train", "val", "sealed_test"}
VALID_PERMS = {"allow", "pending", "deny"}
FORBIDDEN_UNSEEN_COMBO = ("T2", "S1")  # 日轻仙侠 / 幽默仙侠：T17 前严禁进入任何训练/验证集

# v2.2 §3.3 标准满配 700 场交叉取样矩阵（每个非零格减半即得到 lean_350）
MATRIX_STANDARD_700: Dict[str, Dict[Tuple[str, str], int]] = {
    "C0": {
        ("T1", "S1"): 50,
        ("T1", "S2"): 50,
        ("T2", "S2"): 50,
        ("T2", "N"): 50,
        ("X", "S1"): 50,
        ("X", "N"): 50,
    },
    "T1": {
        ("T1", "S2"): 50,
        ("T1", "N"): 50,
    },
    "T2": {
        ("T2", "S2"): 50,
        ("T2", "N"): 50,
    },
    "S1": {
        ("T1", "S1"): 50,
        ("X", "S1"): 50,
    },
    "S2": {
        ("T1", "S2"): 50,
        ("X", "S2"): 50,
    },
}

MATRIX_LEAN_350: Dict[str, Dict[Tuple[str, str], int]] = {
    slot: {cell: qty // 2 for cell, qty in cells.items()}
    for slot, cells in MATRIX_STANDARD_700.items()
}

# 7 格零 X×N 严格对称精简矩阵（10 本高质量书「8训+2验」闭环专用）：
# 保持 C0 三题材 50/50/50、三风味 50/50/50；T1/T2 均见 25 S2 + 25 N；S1/S2 均见 25 T1 + 25 X；T2×S1 = 0
MATRIX_LEAN_350_7CELL: Dict[str, Dict[Tuple[str, str], int]] = {
    "C0": {
        ("T1", "S1"): 25,
        ("T1", "N"): 25,
        ("T2", "S2"): 25,
        ("T2", "N"): 25,
        ("X", "S1"): 25,
        ("X", "S2"): 25,
    },
    "T1": {
        ("T1", "S2"): 25,
        ("T1", "N"): 25,
    },
    "T2": {
        ("T2", "S2"): 25,
        ("T2", "N"): 25,
    },
    "S1": {
        ("T1", "S1"): 25,
        ("X", "S1"): 25,
    },
    "S2": {
        ("T1", "S2"): 25,
        ("X", "S2"): 25,
    },
}

CELL_NAMES = {
    ("T1", "S1"): "T1×S1 (西幻·日轻轻快)",
    ("T1", "S2"): "T1×S2 (西幻·冷峻克制)",
    ("T1", "N"): "T1×N (西幻·中性平叙)",
    ("T2", "S1"): "T2×S1 (仙侠·日轻轻快 · 封存未见)",
    ("T2", "S2"): "T2×S2 (仙侠·冷峻克制)",
    ("T2", "N"): "T2×N (仙侠·中性平叙)",
    ("X", "S1"): "X×S1 (都市/跨题材·日轻轻快)",
    ("X", "S2"): "X×S2 (都市/跨题材·冷峻克制)",
    ("X", "N"): "X×N (都市/跨题材·中性平叙)",
}


def sha1_file(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:16]


def get_scene_prose(rec: Dict[str, Any]) -> str:
    return str(rec.get("writer_target") or rec.get("target_prose") or "")


def extract_shingles(text: str, k: int = 12, stride: int = 4) -> Set[str]:
    zh = ZH_ONLY_RE.sub("", text)
    if len(zh) < k:
        return set()
    return {zh[i : i + k] for i in range(0, len(zh) - k + 1, stride)}


def compute_dialogue_ratio(text: str) -> float:
    clean = re.sub(r"\s+", "", text)
    if not clean:
        return 0.0
    d_chars = sum(len(re.sub(r"\s+", "", m.group(1))) for m in DIALOGUE_QUOTE_RE.finditer(text))
    return round(d_chars / len(clean), 4)


def load_registry(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if "books" not in data or not isinstance(data["books"], list):
        raise ValueError("registry JSON 必须包含 books 列表。")
    return data


def load_scenes_for_book(book: Dict[str, Any], base_dir: Path) -> List[Dict[str, Any]]:
    raw_path = str(book.get("scenes_file", "")).strip()
    if not raw_path:
        return []
    p = Path(raw_path)
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    if not p.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            rec = json.loads(line)
            # 补齐来自账本的权威元数据，防止单文件标签漂移
            rec.setdefault("book_id", book["book_id"])
            rec["author_group"] = book["author_group"]
            rec["work_group"] = book.get("work_group") or book["book_id"]
            rec["split"] = book["split"]
            rec["genre_code"] = book["genre_code"]
            rec["style_code"] = book["style_code"]
            rows.append(rec)
    return rows


def get_matrix(scale: str) -> Dict[str, Dict[Tuple[str, str], int]]:
    if scale == "lean_350":
        return MATRIX_LEAN_350
    if scale == "lean_350_7cell":
        return MATRIX_LEAN_350_7CELL
    if scale == "standard_700":
        return MATRIX_STANDARD_700
    raise ValueError(f"未知规模档位: {scale}（支持 lean_350 / lean_350_7cell / standard_700）")


def required_cell_totals(scale: str) -> Dict[Tuple[str, str], int]:
    matrix = get_matrix(scale)
    totals: Counter = Counter()
    for cells in matrix.values():
        for cell, qty in cells.items():
            totals[cell] += qty
    return dict(totals)


def audit_registry(
    registry: Dict[str, Any],
    base_dir: Path,
    scale: str = "lean_350",
    required_purpose: str = "local_process",
    min_overlap_shingles: int = 3,
) -> Dict[str, Any]:
    books = registry["books"]
    hard_errors: List[str] = []
    warnings: List[str] = []

    authors_by_split: Dict[str, Set[str]] = defaultdict(set)
    works_by_split: Dict[str, Set[str]] = defaultdict(set)
    book_scene_counts: Dict[str, int] = {}
    scenes_by_split: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    cell_avail_train: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    cell_authors_train: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    permission_blocked: List[Dict[str, Any]] = []
    missing_files: List[str] = []

    for b in books:
        bid = b.get("book_id", "<unknown>")
        g = b.get("genre_code", "")
        s = b.get("style_code", "")
        sp = b.get("split", "")
        ag = b.get("author_group", "")
        wg = b.get("work_group") or bid
        perms = b.get("permissions", {})

        if g not in VALID_GENRES:
            hard_errors.append(f"[{bid}] 非法 genre_code={g!r}（仅允许 {sorted(VALID_GENRES)}）")
        if s not in VALID_STYLES:
            hard_errors.append(f"[{bid}] 非法 style_code={s!r}（仅允许 {sorted(VALID_STYLES)}）")
        if sp not in VALID_SPLITS:
            hard_errors.append(f"[{bid}] 非法 split={sp!r}（仅允许 {sorted(VALID_SPLITS)}）")
        if not ag:
            hard_errors.append(f"[{bid}] 缺少 author_group，无法做作者隔离校验")

        if (g, s) == FORBIDDEN_UNSEEN_COMBO and sp in {"train", "val"}:
            hard_errors.append(
                f"[{bid}] 触发 R10 封存红线：未见组合 {FORBIDDEN_UNSEEN_COMBO} 严禁进入 {sp}！"
            )

        perm_status = perms.get(required_purpose, "pending")
        if perm_status not in VALID_PERMS:
            hard_errors.append(f"[{bid}] 权限字段 {required_purpose}={perm_status!r} 非法")
        elif perm_status != "allow":
            permission_blocked.append(
                {
                    "book_id": bid,
                    "title_alias": b.get("title_alias", ""),
                    "required_purpose": required_purpose,
                    "status": perm_status,
                }
            )

        authors_by_split[sp].add(ag)
        works_by_split[sp].add(wg)

        scenes = load_scenes_for_book(b, base_dir)
        book_scene_counts[bid] = len(scenes)
        if b.get("scenes_file") and len(scenes) == 0:
            missing_files.append(f"{bid}: {b['scenes_file']}")

        for sc in scenes:
            scenes_by_split[sp].append(sc)
            if sp == "train" and perm_status == "allow":
                cell_avail_train[(g, s)].append(sc)
                cell_authors_train[(g, s)][ag] += 1

    # 1. 作者组与作品组跨集零交集校验
    split_pairs = [("train", "val"), ("train", "sealed_test"), ("val", "sealed_test")]
    author_intersections: Dict[str, List[str]] = {}
    work_intersections: Dict[str, List[str]] = {}
    for a, b in split_pairs:
        ai = sorted(authors_by_split[a] & authors_by_split[b])
        wi = sorted(works_by_split[a] & works_by_split[b])
        if ai:
            author_intersections[f"{a}&{b}"] = ai
            hard_errors.append(f"触发作者泄漏红线：{a} 与 {b} 存在重叠 author_group={ai}")
        if wi:
            work_intersections[f"{a}&{b}"] = wi
            hard_errors.append(f"触发作品组泄漏红线：{a} 与 {b} 存在重叠 work_group={wi}")

    # 2. 跨集合 12-gram 近重复查杀（train vs val, train vs sealed_test, val vs sealed_test）
    shingle_index: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
    for sp, scs in scenes_by_split.items():
        for sc in scs:
            sid = sc["scene_id"]
            for sh in extract_shingles(get_scene_prose(sc), k=12, stride=4):
                shingle_index[sp][sh].add(sid)

    near_dup_hits: List[Dict[str, Any]] = []
    for a, b in split_pairs:
        shared_shingles = set(shingle_index[a].keys()) & set(shingle_index[b].keys())
        pair_counter: Counter = Counter()
        for sh in shared_shingles:
            for sid_a in shingle_index[a][sh]:
                for sid_b in shingle_index[b][sh]:
                    pair_counter[(sid_a, sid_b)] += 1
        for (sid_a, sid_b), cnt in pair_counter.items():
            if cnt >= min_overlap_shingles:
                near_dup_hits.append(
                    {"splits": f"{a}&{b}", "scene_a": sid_a, "scene_b": sid_b, "shared_12grams": cnt}
                )
    if near_dup_hits:
        hard_errors.append(f"发现 {len(near_dup_hits)} 对跨集合近重复场景（>= {min_overlap_shingles} 组 12 字切片重合）")

    # 3. 交叉取样矩阵覆盖缺口 + 单作者占比检查
    req_totals = required_cell_totals(scale)
    cell_coverage: List[Dict[str, Any]] = []
    total_gap = 0
    for cell, need in sorted(req_totals.items()):
        avail = len(cell_avail_train.get(cell, []))
        gap = max(0, need - avail)
        total_gap += gap
        author_dist = dict(cell_authors_train.get(cell, {}))
        num_authors = len(author_dist)
        max_share = (max(author_dist.values()) / avail) if avail > 0 else 0.0
        note = "OK"
        if gap > 0:
            note = f"缺 {gap} 场（未满足 {scale}）"
        elif num_authors < 2:
            note = "仅 1 位作者（v2.2 建议 >=2 作者，注意单作者占比 >50%）"
            warnings.append(f"{CELL_NAMES[cell]} 仅有 1 位作者：{list(author_dist.keys())}")
        elif max_share > 0.50:
            note = f"单一作者占比 {max_share:.0%} > 50%"
            warnings.append(f"{CELL_NAMES[cell]} 单作者占比偏高（{max_share:.0%}）")

        cell_coverage.append(
            {
                "cell": f"{cell[0]}x{cell[1]}",
                "label": CELL_NAMES[cell],
                "required": need,
                "available_allowed": avail,
                "gap": gap,
                "author_groups": author_dist,
                "status": note,
            }
        )

    if permission_blocked:
        warnings.append(
            f"有 {len(permission_blocked)} 本书在用途 '{required_purpose}' 下尚未放行（pending/deny），不会进入导出集"
        )
    if missing_files:
        warnings.append(f"有 {len(missing_files)} 本书尚未生成切片文件：{missing_files}")

    ready_to_build = (len(hard_errors) == 0) and (total_gap == 0)
    return {
        "audited_at": datetime.now().isoformat(timespec="seconds"),
        "scale": scale,
        "required_purpose": required_purpose,
        "total_books_registered": len(books),
        "book_scene_counts": book_scene_counts,
        "split_scene_counts": {k: len(v) for k, v in scenes_by_split.items()},
        "author_groups_by_split": {k: sorted(v) for k, v in authors_by_split.items()},
        "author_intersections": author_intersections,
        "work_intersections": work_intersections,
        "near_duplicate_hits": near_dup_hits[:30],
        "permission_blocked": permission_blocked,
        "missing_files": missing_files,
        "cell_coverage": cell_coverage,
        "total_scene_gap": total_gap,
        "hard_errors": hard_errors,
        "warnings": warnings,
        "ready_to_build": ready_to_build,
    }


def balanced_take(
    pool: List[Dict[str, Any]],
    count: int,
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """按 author_group 轮询均衡抽取 count 条场景，同时返回剩余未用池，确保各分支互不重叠。"""
    if len(pool) < count:
        raise ValueError(f"可用场景数不足：需要 {count}，实际仅 {len(pool)}")
    by_author: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for sc in pool:
        by_author[sc["author_group"]].append(sc)
    authors = sorted(by_author.keys())
    for ag in authors:
        rng.shuffle(by_author[ag])

    taken: List[Dict[str, Any]] = []
    idx_map = {ag: 0 for ag in authors}
    while len(taken) < count:
        progressed = False
        for ag in authors:
            if len(taken) >= count:
                break
            if idx_map[ag] < len(by_author[ag]):
                taken.append(by_author[ag][idx_map[ag]])
                idx_map[ag] += 1
                progressed = True
        if not progressed:
            break

    taken_ids = {x["scene_id"] for x in taken}
    remaining = [x for x in pool if x["scene_id"] not in taken_ids]
    return taken, remaining


def build_datasets(
    registry: Dict[str, Any],
    base_dir: Path,
    out_dir: Path,
    scale: str = "lean_350",
    required_purpose: str = "cloud_train",
    seed: int = 42,
    require_skeleton: bool = True,
) -> Dict[str, Any]:
    report = audit_registry(registry, base_dir, scale=scale, required_purpose=required_purpose)
    if report["hard_errors"]:
        raise RuntimeError("审计未通过（存在硬红线错误），严禁装配数据集：\n- " + "\n- ".join(report["hard_errors"]))
    if report["total_scene_gap"] > 0:
        raise RuntimeError(
            f"当前通过 '{required_purpose}' 授权的可用场景尚缺 {report['total_scene_gap']} 场，无法满足 {scale} 矩阵。"
        )

    rng = random.Random(seed)
    pools: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    val_scenes: List[Dict[str, Any]] = []

    for b in registry["books"]:
        if b.get("permissions", {}).get(required_purpose) != "allow":
            continue
        scenes = load_scenes_for_book(b, base_dir)
        for sc in scenes:
            if require_skeleton and ("writer_input" not in sc or "writer_target" not in sc):
                raise RuntimeError(
                    f"场景 {sc.get('scene_id')} 缺少 writer_input/writer_target，请先跑 reverse_skeleton.py 抽骨架（或加 --allow-raw-scenes 仅作演练）。"
                )
            if (b["genre_code"], b["style_code"]) == FORBIDDEN_UNSEEN_COMBO and b["split"] in {"train", "val"}:
                raise RuntimeError("触发 R10 封存红线：T2×S1 严禁进入训练或验证集！")
            if b["split"] == "train":
                pools[(b["genre_code"], b["style_code"])].append(sc)
            elif b["split"] == "val":
                val_scenes.append(sc)

    matrix = get_matrix(scale)
    out_dir.mkdir(parents=True, exist_ok=True)
    slot_outputs: Dict[str, List[Dict[str, Any]]] = {}

    for slot in ("C0", "T1", "T2", "S1", "S2"):
        chosen: List[Dict[str, Any]] = []
        for cell, qty in matrix[slot].items():
            picked, remaining = balanced_take(pools[cell], qty, rng)
            pools[cell] = remaining
            chosen.extend(picked)
        rng.shuffle(chosen)
        slot_outputs[slot] = chosen

    # 二次强校验：C0 / T1 / T2 / S1 / S2 五组场景 ID 严格零交集
    seen_all: Set[str] = set()
    for slot, rows in slot_outputs.items():
        ids = {r["scene_id"] for r in rows}
        overlap = seen_all & ids
        if overlap:
            raise AssertionError(f"严重内部错误：分支 {slot} 存在重复场景 {list(overlap)[:5]}")
        seen_all |= ids

    # L7 单一合训对照 J：复用 T1 + T2 + S1 + S2（与 v2.2 §4.1 完全一致，不增加独立样本数）
    j_rows = slot_outputs["T1"] + slot_outputs["T2"] + slot_outputs["S1"] + slot_outputs["S2"]
    rng.shuffle(j_rows)
    slot_outputs["J"] = j_rows

    file_manifests: Dict[str, Any] = {}
    lineage: Dict[str, Dict[str, Any]] = {}

    def _write_jsonl(name: str, rows: List[Dict[str, Any]]) -> None:
        p = out_dir / f"{name}.jsonl"
        p.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
            encoding="utf-8",
        )
        author_cnt = Counter(r["author_group"] for r in rows)
        cell_cnt = Counter(f"{r['genre_code']}x{r['style_code']}" for r in rows)
        avg_chars = round(sum(len(re.sub(r"\s+", "", get_scene_prose(r))) for r in rows) / max(len(rows), 1), 1)
        avg_dial = round(sum(compute_dialogue_ratio(get_scene_prose(r)) for r in rows) / max(len(rows), 1), 3)
        file_manifests[name] = {
            "file": p.name,
            "count": len(rows),
            "sha1": sha1_file(p),
            "authors": dict(author_cnt),
            "cells": dict(cell_cnt),
            "avg_prose_chars": avg_chars,
            "avg_dialogue_ratio": avg_dial,
        }
        for r in rows:
            sid = r["scene_id"]
            lineage.setdefault(
                sid,
                {
                    "book_id": r["book_id"],
                    "author_group": r["author_group"],
                    "cell": f"{r['genre_code']}x{r['style_code']}",
                    "used_in": [],
                },
            )
            if name not in lineage[sid]["used_in"]:
                lineage[sid]["used_in"].append(name)

    for slot in ("C0", "T1", "T2", "S1", "S2", "J"):
        _write_jsonl(f"{slot}_train", slot_outputs[slot])
    _write_jsonl("val", val_scenes)

    manifest = {
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "scale": scale,
        "required_purpose": required_purpose,
        "seed": seed,
        "unseen_heldout_combo": "T2xS1",
        "disjoint_verified_c0_t1_t2_s1_s2": True,
        "files": file_manifests,
        "scene_lineage": lineage,
    }
    (out_dir / "dataset_ledger_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def render_audit_markdown(report: Dict[str, Any]) -> str:
    lines = [
        f"# 语料用途门控、作者隔离与交叉取样审计报告（{report['scale']}）",
        "",
        f"**审计时间**：{report['audited_at']}　｜　**门控用途**：`{report['required_purpose']}`　｜　**是否具备放量装配条件**：`{'✅ READY' if report['ready_to_build'] else '🟡 尚有缺口/待核项'}`",
        "",
        "## 一、硬红线校验结果",
        "",
        f"- **作者隔离（train / val / sealed_test 零交集）**：{'✅ PASS' if not report['author_intersections'] else '❌ FAIL ' + str(report['author_intersections'])}",
        f"- **作品组隔离（零交集）**：{'✅ PASS' if not report['work_intersections'] else '❌ FAIL ' + str(report['work_intersections'])}",
        f"- **跨集合 12 字近重复命中数**：`{len(report['near_duplicate_hits'])}`（要求为 0）",
        f"- **硬错误总数**：`{len(report['hard_errors'])}`",
        "",
    ]
    if report["hard_errors"]:
        lines.append("### ❌ 必须立即修复的硬错误")
        for e in report["hard_errors"]:
            lines.append(f"- {e}")
        lines.append("")

    if report["permission_blocked"]:
        lines.append("## 二、权限待核 / 拦截清单（R07）")
        lines.append("")
        lines.append("| 书目编号 | 书目代称 | 核验用途 | 当前状态 |")
        lines.append("|---|---|---|---|")
        for p in report["permission_blocked"]:
            lines.append(f"| `{p['book_id']}` | {p['title_alias']} | `{p['required_purpose']}` | `{p['status']}` |")
        lines.append("")

    lines.extend([
        f"## 三、交叉取样矩阵覆盖缺口（`{report['scale']}`，封存未见组合 `T2×S1 = 0`）",
        "",
        "| 组合格 | 需用场数 | 已放行可用场数 | 缺口 | 作者分布 | 状态 |",
        "|---|---:|---:|---:|---|---|",
    ])
    for row in report["cell_coverage"]:
        au = ", ".join(f"{k}:{v}" for k, v in row["author_groups"].items()) or "无"
        lines.append(
            f"| {row['label']} | {row['required']} | {row['available_allowed']} | **{row['gap']}** | {au} | {row['status']} |"
        )
    lines.append("")
    if report["warnings"]:
        lines.append("## 四、提示与风险备注")
        for w in report["warnings"]:
            lines.append(f"- {w}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="T04/T07 语料用途门控、作者隔离审计与交叉取样装配器")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_audit = sub.add_parser("audit", help="执行权限、作者隔离、近重复与矩阵缺口审计")
    p_audit.add_argument("--registry", required=True, help="语料登记账本 JSON 路径")
    p_audit.add_argument("--scale", default="lean_350", choices=["lean_350", "lean_350_7cell", "standard_700"])
    p_audit.add_argument("--purpose", default="local_process", help="校验哪一项用途权限（如 local_process / third_party_api / cloud_train）")
    p_audit.add_argument("--out-md", default="", help="可选：输出 Markdown 审计报告路径")
    p_audit.add_argument("--out-json", default="", help="可选：输出 JSON 审计报告路径")

    p_build = sub.add_parser("build", help="通过全部审计门禁后，按交叉矩阵装配 C0/T1/T2/S1/S2/J/val 训练包")
    p_build.add_argument("--registry", required=True, help="语料登记账本 JSON 路径")
    p_build.add_argument("--out-dir", required=True, help="输出目录（请放 private_workspace 下）")
    p_build.add_argument("--scale", default="lean_350", choices=["lean_350", "lean_350_7cell", "standard_700"])
    p_build.add_argument("--purpose", default="cloud_train", help="导出前必须全部 allow 的用途权限")
    p_build.add_argument("--seed", type=int, default=42)
    p_build.add_argument("--allow-raw-scenes", action="store_true", help="仅限离线演练：允许尚未抽骨架的 raw scenes 装配")

    args = parser.parse_args()
    reg_path = Path(args.registry).resolve()
    registry = load_registry(reg_path)
    base_dir = reg_path.parent

    if args.cmd == "audit":
        report = audit_registry(registry, base_dir, scale=args.scale, required_purpose=args.purpose)
        md = render_audit_markdown(report)
        if args.out_md:
            out_md = Path(args.out_md)
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(md, encoding="utf-8")
        if args.out_json:
            out_json = Path(args.out_json)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(md)
        if report["hard_errors"]:
            sys.exit(2)
    elif args.cmd == "build":
        manifest = build_datasets(
            registry=registry,
            base_dir=base_dir,
            out_dir=Path(args.out_dir),
            scale=args.scale,
            required_purpose=args.purpose,
            seed=args.seed,
            require_skeleton=not args.allow_raw_scenes,
        )
        print(json.dumps({k: v for k, v in manifest.items() if k != "scene_lineage"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
