#!/usr/bin/env python3
"""
通用微块去 AI 味重铸与异族纯裁判桥接引擎 (hotswap_engine/microblock_deai_runner.py)

核心职责（落实 v2.3 架构拍板）：
1) 零压力微块切分：将整章锁定稿按自然段落切为 6–8 个 300–600 字微块，保留 `***` 场次边界与前文 90–120 字衔接尾；
2) 多 LoRA 三轴正交热插拔推理：支持连接本机 RTX 4060 `llama-server`（GGUF 做法 A 叠权 `C0 + R_deai + T1 + S1/S2`）
   或任意 OpenAI 兼容端点，按每块预设风格开关（S1 日轻轻快 / S2 冷峻克制）为每块生成 **Best-of-2** 两个候选重铸稿；
3) 7 项真人指纹程序初筛：调用 `metrics_dashboard/analyzer.py` 量化评估候选稿的连词密度、空间动作介词（顺着/往/把）、
   浅层 AI 套词与段落呼吸，并核验字数变动范围与关键硬数字/专名留存；
4) 异族 Codex CLI 纯裁判选优（**严禁 Codex 抢笔重写覆盖千问**）：
   调用空白隔离 `codex.cmd exec --ephemeral --no-read-memories` 核验候选 A/B 对原微块的事实守恒度与真人活人感，
   仅返回选择编号（`A` / `B` / `KEEP_ORIG`）与事实风险提示；
5) 拼装输出完整定稿 Markdown + 左右对照 HTML 审阅面板，可通过标准输入输出接入外部工作流。
"""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_pipeline.prompt_template import render_deai_rewrite_prompt  # noqa: E402
from metrics_dashboard.analyzer import (  # noqa: E402
    compute_function_word_profile,
    compute_rhythm_profile,
    count_non_ws_chars,
    load_json,
    pos_tag_tokens,
)

DEFAULT_CODEX_CMD = str(Path.home() / "AppData" / "Roaming" / "npm" / "codex.cmd")
AI_PREP_WATCH = ("顺着", "往", "把")
SCENE_BREAK_RE = re.compile(r"^\s*\*{3,}\s*$")


def split_chapter_into_microblocks(
    chapter_text: str,
    min_chars: int = 300,
    max_chars: int = 600,
    default_genre: str = "T1_西方奇幻",
    default_style: str = "S1_日轻轻快风",
) -> List[Dict[str, Any]]:
    """按自然段落边界与 `***` 场次分隔将整章切分为 300–600 字微块，零丢字、零跨场粘合。"""
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n", chapter_text.strip()) if p.strip()]
    scenes: List[List[str]] = [[]]
    for p in raw_paras:
        if SCENE_BREAK_RE.match(p):
            if scenes[-1]:
                scenes.append([])
        else:
            scenes[-1].append(p)
    scenes = [s for s in scenes if s]

    blocks: List[Dict[str, Any]] = []
    idx = 0
    for sc_idx, paras in enumerate(scenes, start=1):
        buf: List[str] = []
        buf_chars = 0
        prev_block_text = ""

        def _flush(cur_buf: List[str], prev_txt: str, is_scene_start: bool) -> str:
            nonlocal idx
            idx += 1
            joined = "\n\n".join(cur_buf)
            tail = prev_txt[-110:].lstrip("，。！？；：、 \n") if prev_txt else ""
            blocks.append(
                {
                    "block_id": f"b{idx:02d}",
                    "scene_index": sc_idx,
                    "is_scene_start": is_scene_start,
                    "genre_tag": default_genre,
                    "style_tag": default_style,
                    "chars": count_non_ws_chars(joined),
                    "previous_tail": tail,
                    "orig_draft": joined,
                    "hard_anchors": [],
                }
            )
            return joined

        first_in_scene = True
        for p in paras:
            pc = count_non_ws_chars(p)
            if buf and (buf_chars + pc > max_chars) and buf_chars >= min_chars:
                prev_block_text = _flush(buf, prev_block_text, first_in_scene)
                first_in_scene = False
                buf = [p]
                buf_chars = pc
            else:
                buf.append(p)
                buf_chars += pc
        if buf:
            # 若尾块过短 (<180字) 且同场已有前块，并入前块避免孤立残句
            if buf_chars < 180 and blocks and blocks[-1]["scene_index"] == sc_idx and (blocks[-1]["chars"] + buf_chars <= max_chars + 180):
                blocks[-1]["orig_draft"] = blocks[-1]["orig_draft"] + "\n\n" + "\n\n".join(buf)
                blocks[-1]["chars"] = count_non_ws_chars(blocks[-1]["orig_draft"])
            else:
                _flush(buf, prev_block_text, first_in_scene)
    return blocks


def score_human_fingerprint(text: str, lexicons: Dict[str, Any], orig_chars: int, anchors: List[str]) -> Dict[str, Any]:
    """用 7 项语言体检器量化单微块的去 AI 味得分（越高越自然，同时硬核锚点守恒）。"""
    chars = count_non_ws_chars(text)
    toks = pos_tag_tokens(text)
    fprof = compute_function_word_profile(text, toks, lexicons, None)
    rprof = compute_rhythm_profile(text)

    prep_watch_hits = sum(text.count(w) for w in AI_PREP_WATCH)
    prep_per_1k = round(prep_watch_hits * 1000.0 / max(1, chars), 2)
    conj_per_1k = float(fprof.get("conjunction_per_1k_chars", 0.0))
    cliches = int(fprof.get("ai_cliche_total", 0))
    ratio = round(chars / max(1, orig_chars), 3)
    missing_anchors = [a for a in anchors if a and a not in text]

    # 启发式真人分（仅作初筛参考，最终事实守恒由 Codex 裁判把关）
    score = 100.0
    score -= cliches * 12.0
    score -= max(0.0, prep_per_1k - 4.0) * 3.0
    score += min(15.0, conj_per_1k) * 0.8
    if ratio < 0.72 or ratio > 1.32:
        score -= 20.0
    if missing_anchors:
        score -= len(missing_anchors) * 25.0

    return {
        "chars": chars,
        "len_ratio": ratio,
        "conj_per_1k": conj_per_1k,
        "ai_prep_per_1k": prep_per_1k,
        "ai_cliche_total": cliches,
        "avg_para_chars": rprof.get("paragraph_len_mean", 0.0),
        "dialogue_ratio": rprof.get("dialogue_char_ratio", 0.0),
        "missing_anchors": missing_anchors,
        "heuristic_score": round(score, 2),
    }


def apply_lora_adapters(endpoint: str, lora_scales: List[Dict[str, Any]], timeout: int = 15) -> None:
    """通过 llama-server `POST /lora-adapters` 实时切换本微块的活跃 LoRA 叠权配置。"""
    base = re.sub(r"/(completion|v1/completions)/?$", "", endpoint.rstrip("/"))
    url = f"{base}/lora-adapters"
    req = urllib.request.Request(
        url,
        data=json.dumps(lora_scales).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        resp.read()


def parse_lora_map(spec: str) -> Dict[str, Tuple[int, float]]:
    """解析形如 `C0=0:1.0,R_deai=1:0.9,T1=2:0.55,S1=3:0.5,S2=4:0.5` 的适配器槽位映射。"""
    mapping: Dict[str, Tuple[int, float]] = {}
    for item in [x.strip() for x in spec.split(",") if x.strip()]:
        slot, rest = item.split("=", 1)
        idx_s, scale_s = rest.split(":", 1)
        mapping[slot.strip()] = (int(idx_s.strip()), float(scale_s.strip()))
    return mapping


def build_block_lora_scales(lora_map: Dict[str, Tuple[int, float]], genre_tag: str, style_tag: str) -> List[Dict[str, Any]]:
    """按微块题材/风格标签动态构造本块 `POST /lora-adapters` 倍率列表（自动互斥切换 T1/T2 与 S1/S2）。"""
    want_genre = "T1" if genre_tag.startswith("T1") else ("T2" if genre_tag.startswith("T2") else "")
    want_style = "S1" if style_tag.startswith("S1") else ("S2" if style_tag.startswith("S2") else "")
    scales: List[Dict[str, Any]] = []
    for slot, (adapter_id, default_scale) in lora_map.items():
        if slot in ("C0", "R_deai"):
            sc = default_scale
        elif slot in ("T1", "T2"):
            sc = default_scale if slot == want_genre else 0.0
        elif slot in ("S1", "S2"):
            sc = default_scale if slot == want_style else 0.0
        else:
            sc = default_scale
        scales.append({"id": adapter_id, "scale": sc})
    scales.sort(key=lambda x: x["id"])
    return scales


def call_local_completion(
    endpoint: str,
    prompt: str,
    max_tokens: int = 900,
    temperature: float = 0.72,
    top_p: float = 0.9,
    seed: int = 42,
    lora_scales: Optional[List[Dict[str, Any]]] = None,
    timeout: int = 180,
) -> str:
    """调用本地 llama-server (/completion 或 /v1/completions) 获取千问 8B LoRA 重铸候选。"""
    full_prompt = prompt.rstrip() + "\n\n### 正文开始\n"
    if endpoint.rstrip("/").endswith("/completion"):
        payload: Dict[str, Any] = {
            "prompt": full_prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "repeat_penalty": 1.08,
            "seed": seed,
            "cache_prompt": False,
            "stop": ["<|endoftext|>", "<|im_end|>"],
        }
        if lora_scales:
            payload["lora"] = lora_scales
    else:
        payload = {
            "model": "qwen3-8b-lora",
            "prompt": full_prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
            "stop": ["<|endoftext|>", "<|im_end|>"],
        }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if "content" in data:
        return str(data["content"]).strip()
    if "choices" in data and data["choices"]:
        ch = data["choices"][0]
        return str(ch.get("text") or ch.get("message", {}).get("content", "")).strip()
    raise RuntimeError(f"无法识别推理响应: {list(data.keys())}")


def call_codex_referee(
    orig_draft: str,
    cand_a: str,
    cand_b: str,
    metrics_a: Dict[str, Any],
    metrics_b: Dict[str, Any],
    hard_anchors: List[str],
    style_tag: str,
    block_fact_guard: str = "",
    codex_cmd: str = DEFAULT_CODEX_CMD,
) -> Dict[str, Any]:
    """调用空白隔离 Codex CLI 当纯裁判：只核验事实零吃书并从 A/B 中择优，严禁 Codex 自行改写覆盖千问！"""
    guard_line = f"\n因果/立场守恒红线：{block_fact_guard}" if block_fact_guard else ""
    prompt = f"""你是严格的小说洗味重铸纯裁判。本地真人语感模型（Qwen3-8B LoRA）基于原草稿生成了候选 A 与候选 B。
【铁律】：你只能当裁判选出胜者，**绝对禁止自行重写、润色或输出你自己的改写正文**！

目标风格：{style_tag}
必保硬锚点：{json.dumps(hard_anchors, ensure_ascii=False)}{guard_line}

【原草稿（事实真相基准）】
{orig_draft}

【候选 A】（程序体检：{json.dumps(metrics_a, ensure_ascii=False)}）
{cand_a}

【候选 B】（程序体检：{json.dumps(metrics_b, ensure_ascii=False)}）
{cand_b}

评判标准（按优先级）：
1. 事实守恒（一票否决）：是否 100% 保留全部人名、称谓、物件、数字、动作先后顺序与核心因果，无编造新设定、无篡改人称（他/她）、无丢硬锚点；
2. 真人活人感：谁更自然地去掉了书面总结腔、动作夹心对白与机械“顺着/往/把”，且符合目标风格（{style_tag}）。

请严格只输出单个合法 JSON（不要 markdown 代码块）：
{{"winner": "A" | "B" | "KEEP_ORIG", "a_fact_ok": true, "b_fact_ok": true, "reason": "一句话说明胜出或退回理由", "fact_risk_note": "若均存在细节漂移则指出具体偏差，否则空串"}}"""

    with tempfile.TemporaryDirectory(prefix="referee_ctx_") as empty_cwd:
        out_file = Path(empty_cwd) / "referee.txt"
        cmd = [
            codex_cmd,
            "exec",
            "--ephemeral",
            "--no-read-memories",
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "--effort",
            "low",
            "-C",
            empty_cwd,
            "-o",
            str(out_file),
            "-",
        ]
        proc = subprocess.run(cmd, input=prompt, text=True, encoding="utf-8", capture_output=True, timeout=150)
        if proc.returncode != 0:
            raise RuntimeError(f"Codex referee failed: {(proc.stderr or proc.stdout)[-300:]}")
        raw = out_file.read_text(encoding="utf-8").strip() if out_file.exists() else proc.stdout.strip()
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if not m:
            raise RuntimeError(f"Codex 裁判未返回合法 JSON: {raw[:200]}")
        return json.loads(m.group(0))


def render_review_html(results: List[Dict[str, Any]], title: str, out_html: Path) -> None:
    cards: List[str] = []
    for r in results:
        w = r.get("referee", {}).get("winner", "A")
        chosen_txt = r["final_text"]
        cards.append(
            f"""
            <div class="card">
              <div class="head">
                <b>{html.escape(r['block_id'])}</b>
                <span class="tag">{html.escape(r['genre_tag'])} / {html.escape(r['style_tag'])}</span>
                <span class="win">裁判选定：{html.escape(w)}</span>
                <span class="meta">原 {r['chars']} 字 → 终 {count_non_ws_chars(chosen_txt)} 字</span>
              </div>
              <div class="note">裁判评语：{html.escape(r.get('referee', {}).get('reason', ''))}</div>
              <div class="grid">
                <div class="col"><h4>原 AI 锁定草稿</h4><pre>{html.escape(r['orig_draft'])}</pre></div>
                <div class="col"><h4>千问 8B 胜出重铸稿（{html.escape(w)}）</h4><pre>{html.escape(chosen_txt)}</pre></div>
              </div>
            </div>
            """
        )
    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{font-family:"Microsoft YaHei",sans-serif;background:#f7f8fa;color:#222;margin:24px;}}
.card{{background:#fff;border:1px solid #e2e6ec;border-radius:10px;padding:16px;margin-bottom:18px;box-shadow:0 2px 6px rgba(0,0,0,.04);}}
.head{{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:8px;}}
.tag{{background:#eef4ff;color:#2452b3;padding:2px 8px;border-radius:4px;font-size:13px;}}
.win{{background:#e9f8ee;color:#147a3a;padding:2px 8px;border-radius:4px;font-size:13px;font-weight:bold;}}
.meta{{color:#666;font-size:13px;}}
.note{{font-size:13px;color:#444;margin-bottom:10px;}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px;}}
.col pre{{white-space:pre-wrap;font-family:inherit;line-height:1.75;background:#fafbfc;padding:12px;border-radius:6px;border:1px solid #eceff3;margin:0;}}
h4{{margin:0 0 6px 0;font-size:14px;color:#333;}}
</style></head><body><h2>{html.escape(title)}</h2>{''.join(cards)}</body></html>"""
    out_html.write_text(doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="微块去 AI 味重铸 + Best-of-2 + Codex 纯裁判桥接器")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="将整章草稿切分为 300-600 字微块任务包 JSON")
    p_prep.add_argument("--chapter-md", required=True)
    p_prep.add_argument("--out-packet", required=True)
    p_prep.add_argument("--genre", default="T1_西方奇幻")
    p_prep.add_argument("--style", default="S1_日轻轻快风")
    p_prep.add_argument("--min-chars", type=int, default=300)
    p_prep.add_argument("--max-chars", type=int, default=600)

    p_run = sub.add_parser("run", help="对微块任务包执行 Best-of-2 千问重铸 + 7 项指纹 + Codex 纯裁判选优")
    p_run.add_argument("--packet", required=True, help="prepare 生成的微块任务包 JSON")
    p_run.add_argument("--endpoint", default="http://127.0.0.1:8080/completion", help="本机 llama-server 推理端点")
    p_run.add_argument("--out-dir", required=True, help="输出目录（保存定稿 md、详细 json 与对照 html）")
    p_run.add_argument("--lora-map", default="", help="可选：按块热插拔适配器倍率映射，如 C0=0:1.0,R_deai=1:0.9,T1=2:0.55,S1=3:0.5,S2=4:0.5")
    p_run.add_argument("--skip-codex-referee", action="store_true", help="离线冒烟时仅按程序 7 项指纹选优")
    p_run.add_argument("--dry-run", action="store_true", help="不调用推理服务，仅核验提示渲染与流程结构")
    args = parser.parse_args()

    if args.cmd == "prepare":
        txt = Path(args.chapter_md).read_text(encoding="utf-8-sig")
        blocks = split_chapter_into_microblocks(
            txt, min_chars=args.min_chars, max_chars=args.max_chars, default_genre=args.genre, default_style=args.style
        )
        pkt = {
            "source_file": str(args.chapter_md),
            "chapter_chars": count_non_ws_chars(txt),
            "num_blocks": len(blocks),
            "blocks": blocks,
        }
        out_p = Path(args.out_packet)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(pkt, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Prepared {len(blocks)} micro-blocks ({pkt['chapter_chars']} chars) -> {out_p}")
        return

    pkt = json.loads(Path(args.packet).read_text(encoding="utf-8-sig"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lexicons = load_json(ROOT / "configs" / "domain_lexicons.json")
    lora_map = parse_lora_map(args.lora_map) if args.lora_map else {}

    results: List[Dict[str, Any]] = []
    for blk in pkt["blocks"]:
        prompt = render_deai_rewrite_prompt(
            draft_prose=blk["orig_draft"],
            genre_label=blk["genre_tag"],
            style_label=blk["style_tag"],
            previous_tail=blk.get("previous_tail", ""),
            target_chars=f"{max(240, int(blk['chars'] * 0.85))}-{int(blk['chars'] * 1.15)}",
        )
        active_scales = build_block_lora_scales(lora_map, blk["genre_tag"], blk["style_tag"]) if lora_map else None
        if args.dry_run:
            cand_a = blk["orig_draft"]
            cand_b = blk["orig_draft"]
        else:
            if active_scales:
                apply_lora_adapters(args.endpoint, active_scales)
            cand_a = call_local_completion(args.endpoint, prompt, seed=101, temperature=0.70)
            cand_b = call_local_completion(args.endpoint, prompt, seed=202, temperature=0.80)

        ma = score_human_fingerprint(cand_a, lexicons, blk["chars"], blk.get("hard_anchors", []))
        mb = score_human_fingerprint(cand_b, lexicons, blk["chars"], blk.get("hard_anchors", []))

        if args.dry_run or args.skip_codex_referee:
            winner = "A" if ma["heuristic_score"] >= mb["heuristic_score"] else "B"
            ref = {"winner": winner, "a_fact_ok": True, "b_fact_ok": True, "reason": "heuristic_only", "fact_risk_note": ""}
        else:
            ref = call_codex_referee(
                blk["orig_draft"],
                cand_a,
                cand_b,
                ma,
                mb,
                blk.get("hard_anchors", []),
                blk["style_tag"],
                block_fact_guard=blk.get("block_fact_guard", ""),
            )
            winner = ref.get("winner", "A")

        final_txt = cand_a if winner == "A" else (cand_b if winner == "B" else blk["orig_draft"])
        results.append(
            {
                **blk,
                "active_lora_scales": active_scales or [],
                "cand_a": cand_a,
                "cand_b": cand_b,
                "metrics_a": ma,
                "metrics_b": mb,
                "referee": ref,
                "final_text": final_txt,
            }
        )
        print(f"[{blk['block_id']} | {blk['style_tag']}] winner={winner} | A={ma['heuristic_score']} B={mb['heuristic_score']}")

    # 无损拼回整章（保留 *** 场次分隔）
    stitched_parts: List[str] = []
    for idx_r, r in enumerate(results):
        if idx_r > 0 and r.get("is_scene_start"):
            stitched_parts.append("***")
        stitched_parts.append(r["final_text"])
    stitched_md = "\n\n".join(stitched_parts)

    (out_dir / "result.md").write_text(stitched_md, encoding="utf-8")
    (out_dir / "microblock_trace.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    render_review_html(results, f"微块去 AI 味审阅面板 · {Path(pkt['source_file']).name}", out_dir / "review_compare.html")
    print(f"DONE -> {out_dir / 'result.md'} ({count_non_ws_chars(stitched_md)} chars)")


if __name__ == "__main__":
    main()
