#!/usr/bin/env python3
"""
T05 中性事件骨架反向提取与防泄密校验脚本 (reverse_skeleton.py)
- 零第三方 SDK 依赖（标准库 urllib 直连 OpenAI 兼容接口，默认指向阿里云百炼 DashScope，完美使用 300 元学生券）；
- 内置 --dry-run 模式：不发送任何原文、0 费用，精确统计 token 量与预估费用；
- 内置 v2.2 防坑红线：
  1) 隐藏风格写法/笑点包袱/原文金句（概念熵蒸馏），但严禁删掉兑现结局必须依赖的前提事实（R06）；
  2) 严禁将对手未说出口的私心或后文剧透写入输入骨架；
  3) 自动扫描骨架与原正文连续重合字数，超过阈值（>=10 连续汉字）自动标记预警防答案泄漏。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_pipeline.prompt_template import TEMPLATE_VERSION, render_writer_prompt  # noqa: E402


DASHSCOPE_DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
ZH_ONLY_RE = re.compile(r"[^\u4e00-\u9fff]+")

SYSTEM_PROMPT = """你是一名严谨的中文小说训练数据架构师。你的任务是从给定的人类小说片段中，反向提取一份“风格完全中性、不含剧透、不照搬原句”的可见事件骨架（JSON），用于训练下游小说模型学习真人语感与表达张力。

必须严格遵守以下五条纪律：
1. 【风格彻底中性化】删去所有原文金句、比喻、修辞、吐槽包袱、人物口癖和渲染气氛的形容词，只用平实干练的大白话陈述事实。
2. 【保留必要因果事实与必备前提（防 R06 失真）】可以隐藏“笑点怎么抖、情绪怎么铺垫、悬念怎么留白”的写法，但绝不能删掉兑现结局所必需的硬事实、世界规则、物品前提或主角赖以破局的既有背景/技能（必须明确写入 public_rules，而非藏在 narrative_freedom 里）——确保另一位作家只看你的骨架也能合乎逻辑地写出相同结局，无需凭空编造新设定。
3. 【严守视角边界，杜绝“粉红大象”反剧透】绝不把对手未说出口的真实私心、或后文才会揭晓的秘密写进可见信息里；在 forbidden_additions 中也只写抽象禁令（如“不得凭空新增豁免规则”“不得越权描写他人未说出口的内心或提前揭晓人物隐秘关系”），严禁把原正文未明说的具体秘密词（如具体亲属关系、后文才披露的幕后黑手身份等）反写进禁止项里间接剧透！
4. 【禁止原句复述】不要直接抄录原正文超过 8 个字的连续原句（除非某个专有称谓、数字或契约条款本身是必须保留的硬证）。
5. 【严格输出 JSON】只返回一个合法 JSON 对象，不要 markdown 代码块外多余文字，字段必须精确包含：
{
  "pov_and_setting": "视角人物与时间地点简述",
  "public_rules": ["本场生效的世界规则、前提硬事实，以及主角破局必须依赖的既往履历/技能（1-3条）"],
  "visible_clues": ["视角人物当场看得到、听得到的具体线索（2-4条）"],
  "must_happen": ["本场必须兑现的因果变化或互动结果（1-3条，只写结果不教怎么演）"],
  "forbidden_additions": ["仅写抽象禁令，如：不得凭空新增豁免规则或未提及设定；不得越权描写他人未说出口的内心或提前揭晓隐秘关系（严禁写入具体血缘/亲属/幕后真相等推断词）（1-2条）"],
  "narrative_freedom": "留给执笔模型自由发挥的节奏、停顿或细节方向（1句话）",
  "audit_only_notes": "仅供人工核验的隐含张力或原文亮点说明（绝不拼入训练输入）"
}"""


def max_contiguous_zh_overlap(a: str, b: str) -> Tuple[int, str]:
    za = ZH_ONLY_RE.sub("", a)
    zb = ZH_ONLY_RE.sub("", b)
    if len(za) < 8 or len(zb) < 8:
        return 0, ""
    best = 0
    best_snip = ""
    # 轻量扫描（骨架很短，直接滑窗毫秒级完成）
    n = 8
    idx_b: Dict[str, List[int]] = {}
    for j in range(len(zb) - n + 1):
        idx_b.setdefault(zb[j : j + n], []).append(j)
    for i in range(len(za) - n + 1):
        sub = za[i : i + n]
        if sub in idx_b:
            for j in idx_b[sub]:
                ext = n
                while i + ext < len(za) and j + ext < len(zb) and za[i + ext] == zb[j + ext]:
                    ext += 1
                if ext > best:
                    best = ext
                    best_snip = za[i : i + ext]
    return best, best_snip


def call_openai_compatible(
    base_url: str,
    api_key: str,
    model: str,
    user_content: str,
    temperature: float = 0.2,
    timeout: int = 90,
    max_retries: int = 3,
    direct: bool = False,
    disable_thinking: bool = True,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }
    if disable_thinking:
        payload["enable_thinking"] = False
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if direct
        else urllib.request.build_opener()
    )
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with opener.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
            # 401/403 属于账号密钥或额度开关错误，立刻抛出停止，不盲目重跑
            if exc.code in (401, 403, 404):
                raise RuntimeError(f"FATAL_HTTP_{exc.code}: {err_body}") from exc
            last_exc = RuntimeError(f"HTTP_{exc.code}: {err_body}")
        except Exception as exc:
            last_exc = exc
        if attempt < max_retries:
            time.sleep(1.5 * attempt)
    assert last_exc is not None
    raise last_exc


def parse_json_safely(raw: str) -> Dict[str, Any]:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.S)
    return json.loads(raw)


def load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def estimate_cost(scenes: List[Dict[str, Any]], in_price_per_m: float, out_price_per_m: float) -> Dict[str, Any]:
    # 中文约 1 汉字 ≈ 0.85~1.1 token（按保守 1.1 估，另加系统提示约 450 token，每条输出估 450 token）
    est_in_tokens = sum(int(s["chars"] * 1.1) + 550 for s in scenes)
    est_out_tokens = len(scenes) * 450
    cost_cny = (est_in_tokens / 1e6) * in_price_per_m + (est_out_tokens / 1e6) * out_price_per_m
    return {
        "scene_count": len(scenes),
        "est_input_tokens": est_in_tokens,
        "est_output_tokens": est_out_tokens,
        "assumed_in_cny_per_1m": in_price_per_m,
        "assumed_out_cny_per_1m": out_price_per_m,
        "est_total_cny": round(cost_cny, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="中性事件骨架反向提取器（支持阿里云百炼与 Dry-Run 精算）")
    parser.add_argument("--input", required=True, help="clean_and_slice.py 产出的 scenes.jsonl")
    parser.add_argument("--output", required=True, help="输出带中性骨架与训练输入对的 jsonl")
    parser.add_argument("--base-url", default=DASHSCOPE_DEFAULT_BASE_URL, help="OpenAI 兼容接口地址")
    parser.add_argument("--model", default="qwen3.7-plus", help="抽骨架模型名（百炼推荐 qwen3.7-plus 或 qwen3.8-flash）")
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY", help="读取 API Key 的环境变量名")
    parser.add_argument("--dry-run", action="store_true", help="仅做离线 token 与成本精算，不上传任何原文")
    parser.add_argument("--in-price", type=float, default=0.8, help="预估输入单价（元/百万token，qwen-plus参考约0.8）")
    parser.add_argument("--out-price", type=float, default=2.0, help="预估输出单价（元/百万token，qwen-plus参考约2.0）")
    parser.add_argument("--max-overlap-zh", type=int, default=10, help="骨架与原正文允许的最大连续汉字重合预警线")
    parser.add_argument("--sleep", type=float, default=0.3, help="请求间隔秒数")
    parser.add_argument("--limit", type=int, default=0, help="仅处理前 N 条未完成样本（0 表示全部，推荐先用 --limit 1 验扣费渠道）")
    parser.add_argument("--direct", action="store_true", help="直连国内接口，跳过系统代理防止 VPN 导致 SSL 断流")
    parser.add_argument("--enable-thinking", action="store_true", help="显式开启深度思考模式（默认关闭以提速并输出纯 JSON）")
    parser.add_argument("--workers", type=int, default=1, help="并发线程数（批量 350 场推荐 4-6，默认 1）")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    scenes = [json.loads(line) for line in in_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    est = estimate_cost(scenes, args.in_price, args.out_price)

    if args.dry_run:
        print(json.dumps({"mode": "DRY_RUN_NO_UPLOAD", "model": args.model, "estimate": est}, ensure_ascii=False, indent=2))
        return

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(
            f"未检测到环境变量 {args.api_key_env}。请在项目根目录创建私有 .env 文件写入 {args.api_key_env}=你的Key 后重试。"
        )

    # 支持断点续跑：跳过已成功提取的 scene_id
    done_ids = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["scene_id"])

    todo: List[Tuple[int, Dict[str, Any]]] = []
    for idx, sc in enumerate(scenes, start=1):
        if sc["scene_id"] in done_ids:
            continue
        todo.append((idx, sc))
        if args.limit > 0 and len(todo) >= args.limit:
            break

    ok_cnt = leak_warn_cnt = err_cnt = 0
    write_lock = threading.Lock()
    fatal_abort = threading.Event()

    def process_one(item: Tuple[int, Dict[str, Any]]) -> Tuple[str, int, str]:
        idx, sc = item
        if fatal_abort.is_set():
            return ("skip", idx, sc["scene_id"])
        user_msg = (
            f"【合法前文尾（可空）】\n{sc.get('previous_tail', '') or '无'}\n\n"
            f"【待提取的人类小说正文】\n{sc['target_prose']}"
        )
        try:
            resp = call_openai_compatible(
                args.base_url,
                api_key,
                args.model,
                user_msg,
                direct=args.direct,
                disable_thinking=not args.enable_thinking,
            )
            raw_content = resp["choices"][0]["message"]["content"]
            skeleton = parse_json_safely(raw_content)

            # 白名单隔离：绝不把 audit_only_notes 拼进训练输入
            audit_notes = skeleton.pop("audit_only_notes", "")
            rendered_input = render_writer_prompt(
                skeleton=skeleton,
                genre_label=sc["genre_tag"],
                style_label=sc["style_tag"],
                previous_tail=sc.get("previous_tail", ""),
            )
            overlap_len, overlap_snip = max_contiguous_zh_overlap(rendered_input, sc["target_prose"])
            has_leak_warn = overlap_len >= args.max_overlap_zh

            record = {
                "scene_id": sc["scene_id"],
                "book_id": sc["book_id"],
                "author_group": sc["author_group"],
                "split": sc["split"],
                "genre_tag": sc["genre_tag"],
                "style_tag": sc["style_tag"],
                "template_version": TEMPLATE_VERSION,
                "skeleton": skeleton,
                "audit_only_notes": audit_notes,
                "writer_input": rendered_input,
                "writer_target": sc["target_prose"],
                "leakage_check": {
                    "max_overlap_zh": overlap_len,
                    "overlap_snippet": overlap_snip,
                    "flagged_for_review": has_leak_warn,
                },
                "usage": resp.get("usage", {}),
            }
            with write_lock:
                with out_path.open("a", encoding="utf-8") as fout:
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fout.flush()
                print(
                    f"[{idx}/{len(scenes)}] OK {sc['scene_id']} overlap={overlap_len}"
                    f"{' WARN' if has_leak_warn else ''}",
                    flush=True,
                )
            if args.sleep > 0:
                time.sleep(args.sleep)
            return ("warn" if has_leak_warn else "ok", idx, sc["scene_id"])
        except Exception as exc:
            msg = str(exc)
            with write_lock:
                print(f"[{idx}/{len(scenes)}] ERR {sc['scene_id']}: {msg}", file=sys.stderr, flush=True)
            if msg.startswith("FATAL_HTTP_"):
                fatal_abort.set()
            return ("err", idx, sc["scene_id"])

    workers = max(1, args.workers)
    if workers == 1:
        for item in todo:
            st, _, _ = process_one(item)
            if st == "ok":
                ok_cnt += 1
            elif st == "warn":
                ok_cnt += 1
                leak_warn_cnt += 1
            elif st == "err":
                err_cnt += 1
            if fatal_abort.is_set():
                print("检测到账号权限/额度开关错误，已立刻中止，避免无效重试。", file=sys.stderr)
                break
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(process_one, item) for item in todo]
            for fut in concurrent.futures.as_completed(futs):
                st, _, _ = fut.result()
                if st == "ok":
                    ok_cnt += 1
                elif st == "warn":
                    ok_cnt += 1
                    leak_warn_cnt += 1
                elif st == "err":
                    err_cnt += 1

    print(f"DONE: ok={ok_cnt}, leak_warnings={leak_warn_cnt}, errors={err_cnt}, skipped_done={len(done_ids)}")


if __name__ == "__main__":
    main()
