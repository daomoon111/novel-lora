#!/usr/bin/env python3
"""
T05 无损清洗、逐段核账与语义切片器 (clean_and_slice.py)
设计铁律：
1) 严格只读原书，绝不改动原文件；
2) 原书每一行都有唯一行号与去向记录（kept / chapter_header / noise_boilerplate / empty），实现 0 静默漏尾；
3) 仅剔除明确站务噪声（求月票/求收藏/本章完/纯广告行），绝不因为命中某连接词或无对话而整场误删；
4) 按自然段落边界切为 1,000–1,800 字完整场景，自动保留紧接上文前 120–200 字作为合法前文尾。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


CHAPTER_HEADER_RE = re.compile(
    r"^\s*(?:第[0-9零一二三四五六七八九十百千万两]+[章卷回节幕][\s：:、.\-]*.*|番外[\s：:].*|序章.*|楔子.*)\s*$"
)
NOISE_BOILERPLATE_RE = re.compile(
    r"^\s*(?:"
    r"PS[:：].*|ps[:：].*|作者的话[:：].*|作者有话说[:：].*|"
    r"求(?:月票|推荐票|打赏|收藏|追读|五星好评|书架|催更).*|"
    r".{0,12}(?:本章完|未完待续|感谢.*?打赏|感谢.*?月票).{0,12}|"
    r"(?:新书发布|推一本朋友的书|群号[:：]\d+).*|"
    r"[-=—*_]{4,}"
    r")\s*$"
)
NON_WS_RE = re.compile(r"\s+")
DIALOGUE_VERB_RE = re.compile(r"(?:说道|问道|答道|笑道|冷笑道|嘟囔道|低声道|沉声道|开口道|摇摇头道|轻声道)")


def read_text_auto(path: Path) -> Tuple[str, str]:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    # 若极少数坏字节导致严格解码失败，比较 utf-8 与 gb18030 的乱码数，绝不把 GBK 误解成 UTF-8 乱码
    sample = raw[:200000]
    best_enc = min(("utf-8", "gb18030"), key=lambda e: sample.decode(e, errors="replace").count("\ufffd"))
    return raw.decode(best_enc, errors="replace"), f"{best_enc}-replace"


def detect_scene_quality_flags(prose: str) -> List[str]:
    flags: List[str] = []
    if "\ufffd" in prose:
        flags.append("corrupt_char")
    quote_cnt = prose.count("“") + prose.count("「")
    verb_cnt = len(DIALOGUE_VERB_RE.findall(prose))
    if verb_cnt >= 2 and quote_cnt == 0:
        flags.append("missing_quotes_suspected")
    return flags


def char_len(text: str) -> int:
    return len(NON_WS_RE.sub("", text))


def clean_and_slice_book(
    book_path: Path,
    book_id: str,
    author_group: str,
    genre_tag: str,
    style_tag: str,
    split_name: str = "train",
    min_chars: int = 1000,
    max_chars: int = 1800,
    max_scenes: int = 0,
    sample_mode: str = "even",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw_text, encoding_used = read_text_auto(book_path)
    raw_lines = raw_text.splitlines()

    ledger_counts = {
        "total_lines": len(raw_lines),
        "empty": 0,
        "preface_metadata": 0,
        "chapter_header": 0,
        "noise_boilerplate": 0,
        "kept_prose_lines": 0,
        "unaccounted": 0,
    }
    noise_examples: List[Dict[str, Any]] = []

    # 先判断全书是否含明确章节标题（若有，则第一章之前不超过 120 行的书籍信息/简介归入 preface_metadata，防污染正文）
    first_chap_idx: int | None = None
    for idx, raw_line in enumerate(raw_lines[:180], start=1):
        s = raw_line.strip().replace("\u3000", " ").strip()
        if s and CHAPTER_HEADER_RE.match(s) and len(s) <= 45:
            first_chap_idx = idx
            break

    # 逐行核账并按章节分组（保证不跨章节强行粘合两场不相关的戏）
    chapters: List[Dict[str, Any]] = []
    cur_chapter = {"title": "开篇", "paragraphs": []}

    for idx, raw_line in enumerate(raw_lines, start=1):
        line = raw_line.strip().replace("\u3000", " ").strip()
        if not line:
            ledger_counts["empty"] += 1
            continue
        if first_chap_idx is not None and idx < first_chap_idx:
            ledger_counts["preface_metadata"] += 1
            continue
        if CHAPTER_HEADER_RE.match(line) and len(line) <= 45:
            ledger_counts["chapter_header"] += 1
            if cur_chapter["paragraphs"]:
                chapters.append(cur_chapter)
            cur_chapter = {"title": line, "paragraphs": []}
            continue
        # 严格保护台词：含引号的对话行即使出现“求月票”类字眼也不当站务噪声删掉
        has_quote = any(q in line for q in ("“", "”", "「", "」", "\""))
        if not has_quote and NOISE_BOILERPLATE_RE.match(line) and len(line) <= 80:
            ledger_counts["noise_boilerplate"] += 1
            if len(noise_examples) < 15:
                noise_examples.append({"line_no": idx, "text": line})
            continue

        ledger_counts["kept_prose_lines"] += 1
        cur_chapter["paragraphs"].append({"line_no": idx, "text": line, "chars": char_len(line)})

    if cur_chapter["paragraphs"]:
        chapters.append(cur_chapter)

    accounted = (
        ledger_counts["empty"]
        + ledger_counts["preface_metadata"]
        + ledger_counts["chapter_header"]
        + ledger_counts["noise_boilerplate"]
        + ledger_counts["kept_prose_lines"]
    )
    ledger_counts["unaccounted"] = ledger_counts["total_lines"] - accounted

    # 逐章按自然段切为 1000-1800 字完整场景，确保章尾不静默漏失
    all_scenes: List[Dict[str, Any]] = []
    dropped_short_tail_paras = 0
    total_kept_chars_in_chapters = sum(p["chars"] for ch in chapters for p in ch["paragraphs"])
    total_chars_in_scenes = 0

    for ch_idx, ch in enumerate(chapters, start=1):
        paras = ch["paragraphs"]
        ch_scenes: List[List[Dict[str, Any]]] = []
        buf: List[Dict[str, Any]] = []
        buf_chars = 0

        for p in paras:
            if buf and (buf_chars + p["chars"] > max_chars) and buf_chars >= min_chars:
                ch_scenes.append(buf)
                buf = [p]
                buf_chars = p["chars"]
            else:
                buf.append(p)
                buf_chars += p["chars"]

        # 处理章尾剩余段落：绝不静默丢尾！
        if buf:
            if ch_scenes and buf_chars < min_chars:
                # 若合并进上一场仍 <= max_chars + 450，则并入保留完整收尾；否则保留为独立短尾场并显式标记
                prev_chars = sum(x["chars"] for x in ch_scenes[-1])
                if prev_chars + buf_chars <= max_chars + 450:
                    ch_scenes[-1].extend(buf)
                else:
                    ch_scenes.append(buf)
            else:
                ch_scenes.append(buf)

        prev_scene_tail = ""
        for sc_idx, sc_paras in enumerate(ch_scenes, start=1):
            prose = "\n\n".join(x["text"] for x in sc_paras)
            sc_chars = sum(x["chars"] for x in sc_paras)
            total_chars_in_scenes += sc_chars
            line_start = sc_paras[0]["line_no"]
            line_end = sc_paras[-1]["line_no"]
            scene_hash = hashlib.sha1(prose.encode("utf-8")).hexdigest()[:10]
            q_flags = detect_scene_quality_flags(prose)
            all_scenes.append(
                {
                    "scene_id": f"{book_id}_c{ch_idx:04d}_s{sc_idx:02d}_{scene_hash}",
                    "book_id": book_id,
                    "author_group": author_group,
                    "source_file": book_path.name,
                    "chapter_title": ch["title"],
                    "line_range": [line_start, line_end],
                    "split": split_name,
                    "genre_tag": genre_tag,
                    "style_tag": style_tag,
                    "chars": sc_chars,
                    "is_short_scene": sc_chars < min_chars,
                    "quality_flags": q_flags,
                    "previous_tail": prev_scene_tail,
                    "target_prose": prose,
                }
            )
            # 取本场最后 1-2 段（约 120-220 字）作为同章下一场的合法上文尾
            tail_parts: List[str] = []
            tc = 0
            for tp in reversed(sc_paras):
                tail_parts.insert(0, tp["text"])
                tc += tp["chars"]
                if tc >= 140:
                    break
            prev_scene_tail = "\n".join(tail_parts)

    # 精确校验 0 漏字
    char_loss = total_kept_chars_in_chapters - total_chars_in_scenes
    flagged_scenes_count = sum(1 for s in all_scenes if s["quality_flags"])

    # 若指定 max_scenes，按均匀抽样（避开开篇前 2 章穿越交代段、异常乱码与缺引号章）取出代表性纯净子集
    selected_scenes = all_scenes
    if max_scenes > 0 and len(all_scenes) > max_scenes:
        clean_pool = [
            s for s in all_scenes
            if min_chars <= s["chars"] <= max_chars + 350 and not s["quality_flags"]
        ]
        # 若纯净池足够大，默认跳过最前 2 场开篇引子（常含现代穿越前铺垫）
        if len(clean_pool) > max_scenes + 4:
            clean_pool = clean_pool[2:]
        pool = clean_pool if len(clean_pool) >= max_scenes else all_scenes
        if sample_mode == "head":
            selected_scenes = pool[:max_scenes]
        else:
            step = len(pool) / float(max_scenes)
            selected_scenes = [pool[int(i * step)] for i in range(max_scenes)]

    audit = {
        "book_id": book_id,
        "source_file": book_path.name,
        "encoding_used": encoding_used,
        "chapters_detected": len(chapters),
        "ledger_counts": ledger_counts,
        "total_kept_chars": total_kept_chars_in_chapters,
        "total_sliced_chars": total_chars_in_scenes,
        "silent_char_loss": char_loss,
        "dropped_short_tail_paras": dropped_short_tail_paras,
        "flagged_quality_scenes": flagged_scenes_count,
        "total_scenes_generated": len(all_scenes),
        "selected_scenes_count": len(selected_scenes),
        "noise_examples_sample": noise_examples,
    }
    return selected_scenes, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="无损清洗与逐段核账切片器")
    parser.add_argument("--book", required=True, help="原书 TXT 路径（只读）")
    parser.add_argument("--book-id", required=True, help="书目唯一编号，如 wf_01")
    parser.add_argument("--author-group", required=True, help="作者隔离组 ID")
    parser.add_argument("--genre", required=True, help="题材标签，如 T1_西幻")
    parser.add_argument("--style", required=True, help="风味标签，如 S1_日轻轻快")
    parser.add_argument("--split", default="train", help="数据划分：train / val / sealed_test")
    parser.add_argument("--max-scenes", type=int, default=0, help="抽样场景数上限（0 表示全量导出）")
    parser.add_argument("--out-dir", required=True, help="输出目录（请指向 private_workspace 下）")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes, audit = clean_and_slice_book(
        book_path=Path(args.book),
        book_id=args.book_id,
        author_group=args.author_group,
        genre_tag=args.genre,
        style_tag=args.style,
        split_name=args.split,
        max_scenes=args.max_scenes,
    )

    scenes_path = out_dir / f"{args.book_id}_scenes.jsonl"
    scenes_path.write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in scenes) + "\n",
        encoding="utf-8",
    )
    audit_path = out_dir / f"{args.book_id}_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[{args.book_id}] lines={audit['ledger_counts']['total_lines']} "
        f"unaccounted={audit['ledger_counts']['unaccounted']} "
        f"silent_char_loss={audit['silent_char_loss']} "
        f"total_scenes={audit['total_scenes_generated']} selected={audit['selected_scenes_count']}"
    )


if __name__ == "__main__":
    main()
