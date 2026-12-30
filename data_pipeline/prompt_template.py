#!/usr/bin/env python3
"""
训练与在线推理严格共享的统一输入渲染器（防止训练/推理提示分布偏移）。
"""

from __future__ import annotations

from typing import Any, Dict, List


TEMPLATE_VERSION = "v2.2-neutral-skeleton-1.0"
DEAI_TEMPLATE_VERSION = "v2.3-deai-microblock-1.0"


def render_deai_rewrite_prompt(
    draft_prose: str,
    genre_label: str = "",
    style_label: str = "",
    previous_tail: str = "",
    target_chars: str = "320-580",
) -> str:
    """将带有旗舰 AI 味与书面腔的微块草稿渲染为统一去味重铸指令（离线 SFT / DPO 与在线微块重铸严格共享）。"""
    parts = [
        "请将下面这段带有书面腔与 AI 痕迹的小说草稿，重铸为自然鲜活的中文真人网文正文。",
        (
            "硬性要求：\n"
            "1. 100% 保留原草稿中的全部人物、物件、数字、动作顺序与核心因果，严禁增删设定、改变胜负或丢失细节；\n"
            "2. 彻底打散书面总结腔、机械动作夹心对白与“顺着/往/把”等高频僵硬句式，改用自然的中文虚词衔接、长短呼吸与活人口语；\n"
            f"3. 篇幅约 {target_chars} 字，只输出重铸后的正文，不要附加解释或点评。"
        ),
    ]
    if genre_label or style_label:
        cond = " / ".join(x for x in [genre_label, style_label] if x)
        parts.append(f"【控制条件】{cond}")
    if previous_tail.strip():
        parts.append(f"【前文衔接】\n{previous_tail.strip()}")
    parts.append(f"【待重铸草稿】\n{draft_prose.strip()}")
    return "\n\n".join(parts)


def render_writer_prompt(
    skeleton: Dict[str, Any],
    genre_label: str = "",
    style_label: str = "",
    previous_tail: str = "",
    target_chars: str = "1000-1500",
) -> str:
    """将结构化中性事件骨架渲染为统一中文指令，同时用于离线 SFT 与在线写作。"""
    def _fmt_list(items: List[str]) -> str:
        cleaned = [str(x).strip() for x in items if str(x).strip()]
        if not cleaned:
            return "无"
        return "\n".join(f"- {x}" for x in cleaned)

    parts = [
        "请根据以下公开设定与可见事件骨架，写出一段自然连贯的中文小说正文。",
        f"目标篇幅：约 {target_chars} 字。只输出正文，不要附加解释或点评。",
    ]
    if genre_label or style_label:
        cond = " / ".join(x for x in [genre_label, style_label] if x)
        parts.append(f"【控制条件】{cond}")
    if previous_tail.strip():
        parts.append(f"【紧接上文】\n{previous_tail.strip()}")

    parts.extend([
        f"【视角与场景】{skeleton.get('pov_and_setting', '第三人称限知').strip()}",
        f"【公开规则与前提事实】\n{_fmt_list(skeleton.get('public_rules', []))}",
        f"【当场可见信息与线索】\n{_fmt_list(skeleton.get('visible_clues', []))}",
        f"【必须兑现的事件变化】\n{_fmt_list(skeleton.get('must_happen', []))}",
        f"【禁止凭空补写】\n{_fmt_list(skeleton.get('forbidden_additions', []))}",
        f"【叙述自由度】{skeleton.get('narrative_freedom', '自由安排对话停顿、视角注意力与细节描写，自然推进即可').strip()}",
    ])
    return "\n\n".join(parts)
