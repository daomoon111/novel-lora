#!/usr/bin/env python3
"""
将 7 项语言特征体检结果渲染为：
1) 简洁可读的 Markdown 汇总表
2) 零外部依赖的离线交互式 HTML + SVG 体检仪表盘（直接双击浏览器即可打开）
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List


def _svg_bar_chart(title: str, items: List[tuple[str, float]], color: str = "#2563eb", unit: str = "") -> str:
    if not items:
        return f"<div class='chart-empty'>{html.escape(title)}：暂无数据</div>"
    max_val = max(v for _, v in items) or 1.0
    row_h = 26
    pad_top = 28
    width = 460
    label_w = 135
    bar_max_w = 240
    height = pad_top + len(items) * row_h + 12

    bars = [f"<text x='0' y='18' font-size='13' font-weight='700' fill='#0f172a'>{html.escape(title)}</text>"]
    for idx, (label, val) in enumerate(items):
        y = pad_top + idx * row_h
        bw = max(2.0, (val / max_val) * bar_max_w)
        bars.append(
            f"<text x='{label_w - 8}' y='{y + 15}' text-anchor='end' font-size='12' fill='#334155'>{html.escape(str(label))}</text>"
            f"<rect x='{label_w}' y='{y + 3}' width='{bw:.1f}' height='16' rx='4' fill='{color}' />"
            f"<text x='{label_w + bw + 6:.1f}' y='{y + 15}' font-size='12' fill='#0f172a'>{val:.2f}{html.escape(unit)}</text>"
        )
    return f"<svg viewBox='0 0 {width} {height}' width='100%' style='max-width:{width}px'>{''.join(bars)}</svg>"


def _svg_loss_chart(loss_data: Dict[str, Any]) -> str:
    pts = loss_data.get("points", [])
    if not pts:
        return "<div class='chart-empty'>① 训练曲线：尚未开启正式训练（等待 T06/T08 写入 loss.jsonl）</div>"
    width, height = 520, 200
    pad_l, pad_r, pad_t, pad_b = 44, 20, 24, 30
    steps = [float(p.get("step", i)) for i, p in enumerate(pts)]
    tr_vals = [float(p["train_loss"]) for p in pts if p.get("train_loss") is not None]
    ev_pts = [(float(p.get("step", i)), float(p["eval_loss"])) for i, p in enumerate(pts) if p.get("eval_loss") is not None]
    all_y = tr_vals + [y for _, y in ev_pts]
    if not all_y:
        return "<div class='chart-empty'>① 训练曲线：无有效 Loss 点</div>"

    min_x, max_x = min(steps), max(steps)
    min_y, max_y = max(0.0, min(all_y) - 0.15), max(all_y) + 0.15
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 0.1)

    def px(x: float) -> float:
        return pad_l + (x - min_x) / span_x * (width - pad_l - pad_r)

    def py(y: float) -> float:
        return height - pad_b - (y - min_y) / span_y * (height - pad_t - pad_b)

    tr_poly = " ".join(
        f"{px(float(p.get('step', i))):.1f},{py(float(p['train_loss'])):.1f}"
        for i, p in enumerate(pts)
        if p.get("train_loss") is not None
    )
    ev_poly = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in ev_pts)
    ev_dots = "".join(f"<circle cx='{px(x):.1f}' cy='{py(y):.1f}' r='3.5' fill='#dc2626'/>" for x, y in ev_pts)

    warn_line_y = py(0.5) if min_y <= 0.5 <= max_y else None
    warn_svg = (
        f"<line x1='{pad_l}' y1='{warn_line_y:.1f}' x2='{width-pad_r}' y2='{warn_line_y:.1f}' "
        f"stroke='#f59e0b' stroke-dasharray='4 3' stroke-width='1.2'/>"
        f"<text x='{width-pad_r-4}' y='{warn_line_y-4:.1f}' text-anchor='end' font-size='10' fill='#b45309'>0.50 过拟合警戒线</text>"
        if warn_line_y is not None
        else ""
    )

    return (
        f"<svg viewBox='0 0 {width} {height}' width='100%' style='max-width:{width}px'>"
        f"<text x='{pad_l}' y='15' font-size='13' font-weight='700' fill='#0f172a'>① 训练/验证 Loss 曲线（蓝=train，红=eval）</text>"
        f"<line x1='{pad_l}' y1='{pad_t}' x2='{pad_l}' y2='{height-pad_b}' stroke='#94a3b8'/>"
        f"<line x1='{pad_l}' y1='{height-pad_b}' x2='{width-pad_r}' y2='{height-pad_b}' stroke='#94a3b8'/>"
        f"<text x='{pad_l-6}' y='{pad_t+4}' text-anchor='end' font-size='10' fill='#64748b'>{max_y:.2f}</text>"
        f"<text x='{pad_l-6}' y='{height-pad_b}' text-anchor='end' font-size='10' fill='#64748b'>{min_y:.2f}</text>"
        f"{warn_svg}"
        f"<polyline fill='none' stroke='#2563eb' stroke-width='2' points='{tr_poly}'/>"
        + (f"<polyline fill='none' stroke='#dc2626' stroke-width='2' points='{ev_poly}'/>{ev_dots}" if ev_poly else "")
        + "</svg>"
    )


def render_markdown_summary(results: List[Dict[str, Any]], fault_report: Dict[str, Any] | None = None) -> str:
    lines = [
        "# 7 项语言特征体检对比表（自动生成）",
        "",
        "| 样本名 | 目标题材 | 总字数 | 连词/千字 | 介词/千字 | 形容词/千字 | 名动TTR | 长句率(≥40字) | 对白比 | 跨界串词数 | AI套词数 | 防抄袭最长重合(字) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        m = r["metrics"]
        f2 = m["2_function_words"]
        p3 = m["3_pos_and_collocation"]
        r4 = m["4_rhythm"]
        d5 = m["5_domain_leakage"]
        m7 = m["7_anti_memorization"]
        lines.append(
            f"| {r['sample_name']} | {r['target_genre']} | {r4['total_non_ws_chars']} | "
            f"{f2['conjunction_per_1k_chars']} | {f2['preposition_per_1k_chars']} | "
            f"{p3['adj_per_1k_chars']} | {p3['vn_ttr_window_normalized']} | "
            f"{r4['long_sentence_rate_ge40']*100:.1f}% | {r4['dialogue_char_ratio']*100:.1f}% | "
            f"{d5['cross_leakage_count']} | {f2['ai_cliche_total']} | {m7['max_contiguous_zh_overlap']} |"
        )

    if fault_report:
        lines.extend([
            "",
            "## 叙事故障探针测试结果（验证“体检表全绿 ≠ 剧情无错”）",
            "",
            "| 用例编号 | 标题 | 预期是否故障 | 探针是否拦下 | 语言体检跨界串词 | 判定说明 |",
            "|---|---|---|---|---:|---|",
        ])
        for c in fault_report.get("cases", []):
            lines.append(
                f"| `{c['case_id']}` | {c['title']} | {'故障' if c['expected_fault'] else '正常对照'} | "
                f"{'✅ 已拦截' if c['detected_fault'] else '放行'} ({'符合预期' if c['probe_passed'] else '❌ 异常'}) | "
                f"{c['cross_leakage_count']} | {c['reason']} |"
            )
    return "\n".join(lines) + "\n"


def render_html_dashboard(
    results: List[Dict[str, Any]],
    output_html: Path,
    fault_report: Dict[str, Any] | None = None,
) -> None:
    cards_html = []
    for r in results:
        m = r["metrics"]
        f2 = m["2_function_words"]
        p3 = m["3_pos_and_collocation"]
        r4 = m["4_rhythm"]
        d5 = m["5_domain_leakage"]
        m7 = m["7_anti_memorization"]
        l1 = m["1_loss"]

        leak_badge = (
            "<span class='badge ok'>零串词 PASS</span>"
            if d5["pass_zero_leakage"]
            else f"<span class='badge err'>跨界串词 {d5['cross_leakage_count']} 处</span>"
        )
        memo_badge = (
            "<span class='badge ok'>防抄袭 PASS</span>"
            if m7["pass_anti_memorization"]
            else f"<span class='badge err'>连续重合 {m7['max_contiguous_zh_overlap']} 字</span>"
        )

        pos_chart = _svg_bar_chart(
            "③ 词性密度（每千字）",
            [
                ("动词", p3["verb_per_1k_chars"]),
                ("名词", p3["noun_per_1k_chars"]),
                ("形容词", p3["adj_per_1k_chars"]),
                ("副词", p3["adv_per_1k_chars"]),
                ("连词", f2["conjunction_per_1k_chars"]),
                ("介词", f2["preposition_per_1k_chars"]),
            ],
            color="#2563eb",
        )
        rhythm_chart = _svg_bar_chart(
            "④ 句长分位数（字）",
            [
                ("P25", r4["sent_len_p25"]),
                ("P50 中位", r4["sent_len_p50"]),
                ("P75", r4["sent_len_p75"]),
                ("P90", r4["sent_len_p90"]),
            ],
            color="#059669",
            unit=" 字",
        )
        loss_chart = _svg_loss_chart(l1)

        leak_detail = (
            "<ul>"
            + "".join(
                f"<li><b>[{html.escape(x['domain'])}] {html.escape(x['term'])}</b>：...{html.escape(x['snippet'])}...</li>"
                for x in d5["leakage_examples"][:6]
            )
            + "</ul>"
            if d5["leakage_examples"]
            else "<p class='muted'>未检出跨题材违禁词。</p>"
        )

        cards_html.append(
            f"<section class='card'>"
            f"<div class='card-head'><h2>{html.escape(r['sample_name'])} <small>({html.escape(r['target_genre'])})</small></h2>"
            f"<div>{leak_badge} {memo_badge}</div></div>"
            f"<div class='kpi-row'>"
            f"<div class='kpi'><span>总字数</span><b>{r4['total_non_ws_chars']}</b></div>"
            f"<div class='kpi'><span>名动搭配 TTR</span><b>{p3['vn_ttr_window_normalized']}</b></div>"
            f"<div class='kpi'><span>长句率(≥40字)</span><b>{r4['long_sentence_rate_ge40']*100:.1f}%</b></div>"
            f"<div class='kpi'><span>对白占比</span><b>{r4['dialogue_char_ratio']*100:.1f}%</b></div>"
            f"<div class='kpi'><span>AI诊断套词</span><b>{f2['ai_cliche_total']}</b></div>"
            f"<div class='kpi'><span>虚词JS散度</span><b>{f2['js_divergence_vs_reference'] if f2['js_divergence_vs_reference'] is not None else '基线'}</b></div>"
            f"</div>"
            f"<div class='charts'>{pos_chart}{rhythm_chart}</div>"
            f"<div class='loss-wrap'>{loss_chart}</div>"
            f"<div class='detail'><strong>⑤ 词域串词明细：</strong>{leak_detail}</div>"
            f"</section>"
        )

    fault_html = ""
    if fault_report:
        rows = "".join(
            f"<tr><td><code>{html.escape(c['case_id'])}</code></td>"
            f"<td>{html.escape(c['title'])}</td>"
            f"<td>{'故障' if c['expected_fault'] else '正常对照'}</td>"
            f"<td><span class='badge {'ok' if c['probe_passed'] else 'err'}'>{'已拦截' if c['detected_fault'] else '放行'}</span></td>"
            f"<td>{c['cross_leakage_count']}</td>"
            f"<td>{html.escape(c['reason'])}</td></tr>"
            for c in fault_report.get("cases", [])
        )
        fault_html = (
            "<section class='card'>"
            "<h2>叙事故障探针测试（验证“语言体检全绿 ≠ 剧情无硬伤”）</h2>"
            f"<table><thead><tr><th>编号</th><th>场景</th><th>预期</th><th>探针结果</th><th>跨界词数</th><th>说明</th></tr></thead><tbody>{rows}</tbody></table>"
            "</section>"
        )

    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>通用中文小说 LoRA · 7 项语言特征体检仪表盘</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 24px; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .sub {{ color: #475569; margin: 0 0 20px; font-size: 14px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 18px 20px; margin-bottom: 18px; box-shadow: 0 1px 2px rgba(15,23,42,0.04); }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }}
  .card-head h2 {{ margin: 0; font-size: 17px; }}
  .card-head small {{ color: #64748b; font-weight: 400; }}
  .badge {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .badge.ok {{ background: #dcfce7; color: #166534; }}
  .badge.err {{ background: #fee2e2; color: #991b1b; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 10px; margin: 14px 0; }}
  .kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px 10px; }}
  .kpi span {{ display: block; font-size: 12px; color: #64748b; }}
  .kpi b {{ font-size: 18px; color: #0f172a; }}
  .charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; margin-top: 10px; }}
  .loss-wrap {{ margin-top: 12px; padding-top: 10px; border-top: 1px dashed #e2e8f0; }}
  .chart-empty {{ color: #64748b; font-size: 13px; padding: 8px 0; }}
  .detail {{ margin-top: 10px; font-size: 13px; color: #334155; }}
  .muted {{ color: #64748b; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; }}
  th {{ background: #f1f5f9; }}
</style>
</head>
<body>
  <h1>通用中文小说多风格 LoRA · 7 项语言特征体检仪表盘</h1>
  <p class="sub">自动统计虚词/名动搭配/句长节奏/跨界词域污染/防抄袭重合，并附叙事故障探针测试。</p>
  {''.join(cards_html)}
  {fault_html}
</body>
</html>"""
    output_html.write_text(doc, encoding="utf-8")
