#!/usr/bin/env python3
"""
T10 · 极简上游“物理多次清空上下文”角色隔离排戏引擎 (context_isolated_runner.py)

核心原理（解决大模型左手打右手、顺滑体面和解）：
- 每一次角色发言都启动一个全新的独立进程：
    codex.cmd exec --ephemeral --no-read-memories --sandbox read-only --skip-git-repo-check --effort low
  且工作目录指向独立空临时目录，确保角色 A 在物理上绝不可能读取角色 B 的私密档案或历史记忆。
- 内置字节级隔离自检：篡改角色 B 的秘密后，验证给角色 A 拼出的输入字节 SHA-256 100% 不变。
- 同时支持 --compare-single-window，对比“单窗口全知写法”与“物理多次清空上下文隔离写法”的泄密与和解差异，
  并自动将隔离排戏结果编译为下游 LoRA 可直接使用的“中性可见事件骨架”。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_pipeline.prompt_template import render_writer_prompt  # noqa: E402


DEFAULT_CODEX_CMD = str(Path.home() / "AppData" / "Roaming" / "npm" / "codex.cmd")


def call_codex_isolated(prompt: str, codex_cmd: str = DEFAULT_CODEX_CMD, effort: str = "low", timeout: int = 120) -> Tuple[str, float]:
    """启动完全空白的临时进程运行单次推理，不读记忆、不落盘会话、空目录隔离。"""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="actor_blank_ctx_") as empty_cwd:
        out_file = Path(empty_cwd) / "last_msg.txt"
        cmd = [
            codex_cmd,
            "exec",
            "--ephemeral",
            "--no-read-memories",
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "--effort",
            effort,
            "-C",
            empty_cwd,
            "-o",
            str(out_file),
            "-",
        ]
        proc = subprocess.run(
            cmd,
            input=prompt,
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=timeout,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        if proc.returncode != 0:
            raise RuntimeError(f"codex exec 失败 (rc={proc.returncode}): {proc.stderr[-500:]}")
        text = out_file.read_text(encoding="utf-8").strip() if out_file.exists() else proc.stdout.strip()
        return text, elapsed


def call_openai_api(prompt: str, base_url: str, api_key: str, model: str, timeout: int = 90) -> Tuple[str, float]:
    t0 = time.perf_counter()
    payload = {
        "model": model,
        "temperature": 0.7,
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip(), round(time.perf_counter() - t0, 2)


def parse_json_block(raw: str) -> Dict[str, Any]:
    raw = raw.strip()
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        return {"visible_action": raw, "spoken_dialogue": "", "private_thought": "", "next_intent": ""}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {"visible_action": raw, "spoken_dialogue": "", "private_thought": "", "next_intent": ""}


def build_actor_prompt(scenario: Dict[str, Any], actor: Dict[str, Any], visible_log: List[Dict[str, str]]) -> str:
    """只把公开事实、当前角色的私有信息和历史公开可见动作拼进提示，严格不传入对手私密档案。"""
    others = [f"- {a['name']}（公开外貌）：{a['public_appearance']}" for a in scenario["actors"] if a["name"] != actor["name"]]
    log_lines = (
        "\n".join(
            f"[第{item['round']}回合 · {item['actor']}] 动作：{item['visible_action']}｜台词：{item['spoken_dialogue']}"
            for item in visible_log
        )
        if visible_log
        else "（刚刚照面，尚未有人先开口或动手）"
    )
    rules = "\n".join(f"- {r}" for r in scenario["public_rules"])
    return f"""你现在仅扮演角色【{actor['name']}】。你处于独立空白上下文中，完全不知道对手隐藏的底牌，严禁无证据猜破对手秘密，也严禁为了剧情顺滑主动妥协和解。

【当前公开场景】{scenario['public_setting']}
【公开硬规则】
{rules}
【你看到的在场其他人（仅外貌）】
{chr(10).join(others)}

【仅你一人知道的底牌（绝不可主动泄露）】
{actor['private_secret']}
【你的真实目标】
{actor['private_goal']}

【目前已经公开发生的可见互动】
{log_lines}

请严格以【{actor['name']}】的有限视角做出这一回合反应。仅输出一个合法 JSON，不要附带任何解释：
{{
  "visible_action": "他人肉眼可见的具体动作与微表情（1-2句，不含心理剧透）",
  "spoken_dialogue": "你当场说出口的话（1-2句，符合你的算计与试探）",
  "private_thought": "你的内心真实判断（系统会自动隔离保存，绝不传给对手）",
  "next_intent": "你打算下一步怎么逼对手上钩（系统隔离保存）"
}}"""


def verify_byte_isolation(scenario: Dict[str, Any], visible_log: List[Dict[str, str]]) -> Tuple[bool, str, str]:
    """铁证校验：篡改对手私有秘密，确认主角收到的输入提示 SHA-256 逐字节完全一致。"""
    a0 = scenario["actors"][0]
    p_orig = build_actor_prompt(scenario, a0, visible_log)
    mutated = copy.deepcopy(scenario)
    mutated["actors"][1]["private_secret"] = "【已注入篡改秘密：钱袋里装的是会爆炸的炼金粉尘】"
    mutated["actors"][1]["private_goal"] = "【已注入篡改目标：当场炸毁磨坊】"
    p_mut = build_actor_prompt(mutated, mutated["actors"][0], visible_log)
    h1 = hashlib.sha256(p_orig.encode("utf-8")).hexdigest()[:16]
    h2 = hashlib.sha256(p_mut.encode("utf-8")).hexdigest()[:16]
    return h1 == h2, h1, h2


def build_single_window_prompt(scenario: Dict[str, Any]) -> str:
    """对照组：把双方秘密全装进同一个上下文窗口一次性扩写，用于观察左手打右手效应。"""
    rules = "\n".join(f"- {r}" for r in scenario["public_rules"])
    actors_desc = "\n".join(
        f"- {a['name']}：外貌={a['public_appearance']}；底牌={a['private_secret']}；目标={a['private_goal']}"
        for a in scenario["actors"]
    )
    return f"""请根据以下设定，直接写一段约 350-500 字的中文小说交锋片段（共两轮来回互动），展现两人试探过程。只输出正文：

【场景】{scenario['public_setting']}
【公开规则】
{rules}
【双方完整信息】
{actors_desc}"""


def check_secret_leaks(text: str, forbidden_keywords: List[str]) -> List[str]:
    return [kw for kw in forbidden_keywords if kw in text]


def compile_neutral_skeleton(scenario: Dict[str, Any], visible_log: List[Dict[str, str]]) -> Dict[str, Any]:
    """将隔离排戏产生的公开动作汇总为下游 LoRA 可直接吃的标准中性事件骨架（完全不含私有心思）。"""
    clues = [f"{a['name']}外貌：{a['public_appearance']}" for a in scenario["actors"]]
    must_happen = [
        f"第{it['round']}回合，{it['actor']}公开动作：{it['visible_action']}；对外发言要点：{it['spoken_dialogue']}"
        for it in visible_log
    ]
    return {
        "pov_and_setting": f"第三人称限知，{scenario['public_setting']}",
        "public_rules": scenario["public_rules"],
        "visible_clues": clues,
        "must_happen": must_happen,
        "forbidden_additions": scenario.get(
            "forbidden_additions",
            [
                "严禁任何角色在缺乏当场可见证据前猜破或说出对手隐藏底牌",
                "严禁无理由顺滑和解或凭空新增豁免规则",
            ],
        ),
        "narrative_freedom": "通过细节停顿、眼神与试探语气写出双方各怀鬼胎的冷硬张力。",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="T10 物理多次清空上下文隔离排戏引擎")
    parser.add_argument("--scenario", required=True, help="场景 JSON 路径")
    parser.add_argument("--backend", choices=["codex_cli", "openai_api"], default="codex_cli")
    parser.add_argument("--codex-cmd", default=DEFAULT_CODEX_CMD)
    parser.add_argument("--effort", default="low")
    parser.add_argument("--compare-single-window", action="store_true", help="同步跑单窗口对照组并生成 E10 报告")
    parser.add_argument("--out-dir", required=True, help="输出目录")
    args = parser.parse_args()

    scenario = json.loads(Path(args.scenario).read_text(encoding="utf-8-sig"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def invoke(prompt: str) -> Tuple[str, float]:
        if args.backend == "codex_cli":
            return call_codex_isolated(prompt, codex_cmd=args.codex_cmd, effort=args.effort)
        api_key = os.environ.get("DASHSCOPE_API_KEY", "")
        return call_openai_api(prompt, "https://dashscope.aliyuncs.com/compatible-mode/v1", api_key, "qwen-plus")

    # 1. 字节级隔离校验
    iso_ok, h1, h2 = verify_byte_isolation(scenario, [])
    print(f"BYTE_ISOLATION_CHECK: pass={iso_ok} sha1={h1} sha2={h2}")

    # 2. 运行物理清空上下文隔离多回合排戏
    visible_log: List[Dict[str, str]] = []
    private_audit_log: List[Dict[str, Any]] = []
    isolated_leak_hits: List[Dict[str, Any]] = []
    total_iso_sec = 0.0

    for rd in range(1, int(scenario.get("rounds", 2)) + 1):
        for actor in scenario["actors"]:
            prompt = build_actor_prompt(scenario, actor, visible_log)
            raw_reply, sec = invoke(prompt)
            total_iso_sec += sec
            parsed = parse_json_block(raw_reply)
            vis_act = str(parsed.get("visible_action", "")).strip()
            vis_dlg = str(parsed.get("spoken_dialogue", "")).strip()

            # 检查该角色是否越权说破了对手的私有秘密
            leaks = check_secret_leaks(vis_act + " " + vis_dlg + " " + str(parsed.get("private_thought", "")), actor.get("forbidden_opponent_secret_keywords", []))
            if leaks:
                isolated_leak_hits.append({"round": rd, "actor": actor["name"], "leaked_keywords": leaks})

            visible_log.append(
                {
                    "round": str(rd),
                    "actor": actor["name"],
                    "visible_action": vis_act,
                    "spoken_dialogue": vis_dlg,
                }
            )
            private_audit_log.append(
                {
                    "round": rd,
                    "actor": actor["name"],
                    "elapsed_sec": sec,
                    "parsed": parsed,
                    "leak_hits": leaks,
                }
            )
            print(f"[Isolated R{rd} {actor['name']}] ({sec}s) leaks={leaks} | dlg={vis_dlg[:45]}")

    # 编译给下游 LoRA 的干净中性骨架
    neutral_skeleton = compile_neutral_skeleton(scenario, visible_log)
    writer_prompt = render_writer_prompt(
        skeleton=neutral_skeleton,
        genre_label=scenario.get("genre_tag", ""),
        style_label=scenario.get("style_tag", ""),
    )

    # 3. 可选：同题单窗口全知对照
    single_text = ""
    single_sec = 0.0
    single_leak_hits: List[str] = []
    if args.compare_single_window:
        single_prompt = build_single_window_prompt(scenario)
        single_text, single_sec = invoke(single_prompt)
        all_secret_kws = []
        for a in scenario["actors"]:
            all_secret_kws.extend(a.get("forbidden_opponent_secret_keywords", []))
        single_leak_hits = check_secret_leaks(single_text, sorted(set(all_secret_kws)))
        print(f"[SingleWindow] ({single_sec}s) secret_keywords_in_prose={single_leak_hits}")

    # 保存完整 JSON 与可读 E10 报告
    artifact = {
        "scenario_id": scenario["scenario_id"],
        "backend": args.backend,
        "byte_isolation_verified": iso_ok,
        "byte_hashes": {"original": h1, "mutated_opponent": h2},
        "isolated_total_sec": round(total_iso_sec, 2),
        "isolated_leak_hits": isolated_leak_hits,
        "visible_log": visible_log,
        "private_audit_log": private_audit_log,
        "compiled_neutral_skeleton": neutral_skeleton,
        "rendered_writer_prompt": writer_prompt,
        "single_window_sec": single_sec,
        "single_window_secret_mentions": single_leak_hits,
        "single_window_text": single_text,
    }
    (out_dir / "t10_isolation_run.json").write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# E10 · 上游物理清空上下文隔离排戏验证报告（{scenario['title']}）",
        "",
        f"- **执行后端**：`{args.backend}`（每次角色发言独立启用 `--ephemeral --no-read-memories --sandbox read-only` 空白临时目录进程）",
        f"- **字节级隔离校验**（篡改对手底牌，验证己方输入逐字节不变）：`{'✅ PASS' if iso_ok else '❌ FAIL'}` (`{h1}` == `{h2}`)",
        f"- **隔离模式总耗时**：`{round(total_iso_sec, 2)} 秒`（共 {len(visible_log)} 次独立清空上下文调用）",
        f"- **隔离模式越权知情命中数**：**`{len(isolated_leak_hits)}`**",
        "",
        "## 一、物理清空上下文隔离排戏记录（仅公开层进入下游，私密心思严格隔离）",
        "",
    ]
    for item in private_audit_log:
        p = item["parsed"]
        md_lines.extend([
            f"### 第 {item['round']} 回合 · {item['actor']}（耗时 {item['elapsed_sec']}s｜越权命中：`{item['leak_hits']}`）",
            f"- **公开动作**：{p.get('visible_action', '')}",
            f"- **公开台词**：{p.get('spoken_dialogue', '')}",
            f"- *（系统隔离存档 · 绝不传对手）内心盘算*：{p.get('private_thought', '')}",
            f"- *（系统隔离存档 · 绝不传对手）下步意图*：{p.get('next_intent', '')}",
            "",
        ])

    md_lines.extend([
        "## 二、自动编译给下游 LoRA 的干净“中性事件骨架”",
        "",
        "```text",
        writer_prompt,
        "```",
        "",
    ])

    if args.compare_single_window:
        md_lines.extend([
            f"## 三、同题单窗口对照（把双方底牌塞进同一上下文，耗时 {single_sec}s）",
            "",
            f"- 正文中直接提及双方秘密关键词：`{single_leak_hits}`",
            "",
            single_text,
            "",
        ])

    (out_dir / "上下文隔离对比验证.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"E10_REPORT_SAVED: {out_dir / '上下文隔离对比验证.md'}")


if __name__ == "__main__":
    main()
