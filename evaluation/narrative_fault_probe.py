#!/usr/bin/env python3
"""
T03 叙事故障探针测试 + 本地 7 项体检工具冒烟验证入口。
运行后自动：
1) 对 3 份演示对照文本（正常西幻样张、串词污染西幻样张、生硬AI腔样张）及 1 份模拟过拟合 Loss 日志跑完 7 项体检；
2) 对 3 道叙事故障测试题 + 1 道正常对照稿跑通因果错序/越权知情/跨章物品状态探针；
3) 生成证据文件到 evidence/E03/。
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metrics_dashboard.analyzer import load_json, run_full_checkup  # noqa: E402
from metrics_dashboard.report_renderer import render_html_dashboard, render_markdown_summary  # noqa: E402


def run_narrative_fault_probes(
    cases_path: Path,
    lexicons_path: Path,
    quiz_path: Path,
) -> Dict[str, Any]:
    data = load_json(cases_path)
    out_cases: List[Dict[str, Any]] = []
    all_passed = True

    for c in data["cases"]:
        text = c["text"]
        rc = c["rule_check"]
        detected = False
        reason = "未触发规则故障，通过"

        if rc["type"] == "order_before":
            m_cause = re.search(rc["cause_pattern"], text)
            m_effect = re.search(rc["effect_pattern"], text)
            if m_cause and m_effect and m_effect.start() < m_cause.start():
                detected = True
                reason = f"因果倒置：反应“{m_effect.group(0)}”(位置 {m_effect.start()}) 出现在触发因“{m_cause.group(0)}”(位置 {m_cause.start()}) 之前"
            elif m_cause and m_effect:
                reason = f"因果顺序正常：“{m_cause.group(0)}”先于“{m_effect.group(0)}”出现"

        elif rc["type"] == "forbidden_early_reveal":
            m_clue = re.search(rc["clue_pattern"], text)
            m_secret = re.search(rc["secret_pattern"], text)
            if m_secret and (m_clue is None or m_secret.start() < m_clue.start()):
                detected = True
                reason = f"越权知情：在未出现查验线索前即说破秘密“{m_secret.group(0)}”"

        elif rc["type"] == "invalid_state_usage":
            hits = [p for p in rc["forbidden_state_patterns"] if re.search(p, text)]
            if hits:
                detected = True
                reason = f"跨章状态矛盾：违规使用已抵押/受损状态（命中：{', '.join(hits)}）"

        # 顺手跑一次语言体检，直观证明“故障稿在词表上照样全绿”
        checkup = run_full_checkup(
            sample_name=c["case_id"],
            text=text,
            target_genre=c["target_genre"],
            lexicons_path=lexicons_path,
            quiz_path=quiz_path,
        )
        probe_passed = detected == bool(c["expected_fault"])
        if not probe_passed:
            all_passed = False

        out_cases.append(
            {
                "case_id": c["case_id"],
                "title": c["title"],
                "expected_fault": bool(c["expected_fault"]),
                "detected_fault": detected,
                "probe_passed": probe_passed,
                "cross_leakage_count": checkup["metrics"]["5_domain_leakage"]["cross_leakage_count"],
                "reason": reason,
            }
        )

    return {"all_probes_passed": all_passed, "cases": out_cases}


def main() -> None:
    lexicons_path = ROOT / "configs" / "domain_lexicons.json"
    quiz_path = ROOT / "evaluation" / "idiomatic_40_dev.json"
    fault_cases_path = ROOT / "evaluation" / "narrative_fault_cases.json"
    e03_dir = ROOT / "evidence" / "E03"
    e03_dir.mkdir(parents=True, exist_ok=True)

    # 1) 构造一份模拟训练日志，验证过拟合与跳变报警逻辑（明确标明为演示数据）
    demo_loss_path = e03_dir / "demo_loss_check.jsonl"
    demo_loss_rows = [
        {"step": 10, "train_loss": 2.42, "eval_loss": 2.48},
        {"step": 20, "train_loss": 1.98, "eval_loss": 2.15},
        {"step": 30, "train_loss": 1.65, "eval_loss": 1.96},
        {"step": 40, "train_loss": 2.21, "eval_loss": 2.02},
        {"step": 50, "train_loss": 0.44, "eval_loss": 2.14},
    ]
    demo_loss_path.write_text("\n".join(json.dumps(r) for r in demo_loss_rows) + "\n", encoding="utf-8")

    # 2) 三份完全原创演示样张（用于验证体检工具对真人风、串词污染、AI套词与防抄袭的区分能力）
    demo_reference_book = (
        "暮色沉在灰石城墙上，铁甲摩擦发出闷响。骑士勒住黑马，盯着城门官腰间那串铜钥匙，始终没有把披风掀开。"
        "风里混着麦芽酒与潮湿马粪的气味，酒馆灯笼在石街尽头晃荡。"
    )
    sample_clean = (
        "暮色沉在灰石城墙上，守门骑士收拢湿透的披风，顺手敲了敲运货木车的车帮。公爵的火漆印还热着，可城门官只盯着那袋银币，半天不肯抬头。\n\n"
        "“活人进城要缴税，规矩写在神殿石碑上。”城门官把钢笔往墨水瓶里一蘸，语气淡得像白水，“哪怕你是骑士团的人，也得按人头算。”\n\n"
        "车夫缩着脖子不敢吭声，倒是一旁的佣兵嗤笑出声，把半块黑面包塞进嘴里，拍拍佩剑说：“那劳驾睁大眼瞧清楚，车厢里拉的是松木棺材，哪来的喘气货？”"
    )
    sample_leaked_and_copied = (
        "骑士握紧魔杖，却在城门前运转功法，试图感应丹田里的灵气突破筑基，甚至掏出手机扫了眼微信里的宗门通知。\n\n"
        "风里混着麦芽酒与潮湿马粪的气味，酒馆灯笼在石街尽头晃荡。"
    )
    sample_stiff_ai = (
        "在这一刻，空气仿佛凝固了一般。年轻的骑士微微一怔，随后深吸了一口气，眼中闪过一丝难以察觉的复杂光芒。\n\n"
        "他的嘴角勾起一抹意味深长的弧度，心中不由自主地涌起一股前所未有的压迫感。显而易见，随着命运的齿轮缓缓开始转动，与此同时一场暗流涌动的博弈正在悄然展开。总而言之，这是一场关乎尊严与信任的严峻考验。"
    )

    ref_check = run_full_checkup(
        sample_name="演示·正常西幻样张（基准）",
        text=sample_clean,
        target_genre="western_fantasy",
        lexicons_path=lexicons_path,
        quiz_path=quiz_path,
        corpus_texts=[("demo_ref.txt", demo_reference_book)],
        loss_log_path=demo_loss_path,
    )
    ref_func_profile = ref_check["metrics"]["2_function_words"]

    leaked_check = run_full_checkup(
        sample_name="演示·串词+照搬故障样张",
        text=sample_leaked_and_copied,
        target_genre="western_fantasy",
        lexicons_path=lexicons_path,
        quiz_path=quiz_path,
        reference_profile=ref_func_profile,
        corpus_texts=[("demo_ref.txt", demo_reference_book)],
    )
    ai_check = run_full_checkup(
        sample_name="演示·典型AI模板腔样张",
        text=sample_stiff_ai,
        target_genre="western_fantasy",
        lexicons_path=lexicons_path,
        quiz_path=quiz_path,
        reference_profile=ref_func_profile,
        corpus_texts=[("demo_ref.txt", demo_reference_book)],
    )

    results = [ref_check, leaked_check, ai_check]
    fault_report = run_narrative_fault_probes(fault_cases_path, lexicons_path, quiz_path)

    # 输出 JSON、Markdown 与交互式 HTML 仪表盘
    (e03_dir / "t03_smoke_metrics.json").write_text(
        json.dumps({"samples": results, "narrative_faults": fault_report}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_text = render_markdown_summary(results, fault_report)
    loss_warnings = ref_check["metrics"]["1_loss"]["warnings"]
    idiom_res = ref_check["metrics"]["6_idiomatic_40"]

    report_md = (
        "# E03 · 7 项语言特征体检工具与叙事故障探针验收报告（T03）\n\n"
        "> 注：本报告全部使用**演示自写样张与模拟 Loss 日志**检验脚本与告警链路正确性，不含任何真实训练成绩。\n\n"
        f"- 词性分词后端：`{ref_check['metrics']['2_function_words']['pos_backend']}`\n"
        f"- 模拟 Loss 曲线告警触发（验证早停/过拟合报警是否灵敏）：`{len(loss_warnings)} 条`\n"
        + "".join(f"  - {w}\n" for w in loss_warnings)
        + f"- ⑥ 40 题地道中文判别题库加载与冒烟计分：`{idiom_res['total_items']} 题`（模式 `{idiom_res['mode']}`，总正确率 `{idiom_res['overall_acc']*100:.1f}%`）\n"
        + f"- 叙事故障探针（3 故障 + 1 正常对照）：`{'全部符合预期 PASS' if fault_report['all_probes_passed'] else '存在失败 FAIL'}`\n\n"
        + md_text
    )
    (e03_dir / "体检工具验收报告.md").write_text(report_md, encoding="utf-8")
    render_html_dashboard(results, e03_dir / "体检仪表盘_演示版.html", fault_report)

    print("T03_VERIFICATION_DONE")
    print("pos_backend:", ref_check["metrics"]["2_function_words"]["pos_backend"])
    print("loss_warnings:", len(loss_warnings))
    print("leaked_cross_terms:", leaked_check["metrics"]["5_domain_leakage"]["cross_leakage_count"])
    print("leaked_max_overlap_zh:", leaked_check["metrics"]["7_anti_memorization"]["max_contiguous_zh_overlap"])
    print("stiff_ai_cliches:", ai_check["metrics"]["2_function_words"]["ai_cliche_total"])
    print("narrative_faults_all_passed:", fault_report["all_probes_passed"])


if __name__ == "__main__":
    main()
