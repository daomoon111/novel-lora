#!/usr/bin/env python3
"""
T08 / T09 / T13 热插拔适配器清单校验器与防误挂门禁 (manifest_validator.py)

落实 v2.2 §4.1 & §4.2 强制规范：
- 任何时候准备同时挂载一组适配器（例如做法 A 叠权 `C0 + T1 + S1` 或做法 B 三路推理），加载器先校验再挂载；
- 核对：底座模型与修订号一致、模板版本一致、父版本模式一致（严禁把 merged_c0_base 分支再叠挂一层 C0）、
  C0 指纹哈希与各分支声明的 `c0_adapter_sha1` 一致、互斥项不冲突（如禁止同时挂 T1+T2、S1+S2 或 J+T1）、倍率合法；
- 一旦发现版本或父哈希不符，明确列出具体差异并自动给出“退回干净 C0”的安全回退方案。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


REQUIRED_MANIFEST_FIELDS = (
    "adapter_id",
    "slot",
    "parent_mode",
    "base_model",
    "base_revision",
    "template_version",
    "rank",
    "alpha",
    "target_modules",
    "dataset_sha1",
)


def load_manifest(path: Path) -> Dict[str, Any]:
    if path.is_dir():
        path = path / "lora_manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"未找到适配器清单文件：{path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate_adapter_stack(
    manifests: List[Dict[str, Any]],
    expected_base_model: Optional[str] = None,
    expected_base_revision: Optional[str] = None,
    expected_template_version: str = "v2.2-neutral-skeleton-1.0",
    scales: Optional[Dict[str, float]] = None,
    allow_unseen_t2_s1_semantic: bool = False,
) -> Dict[str, Any]:
    diffs: List[str] = []
    warnings: List[str] = []

    if not manifests:
        return {
            "ok": False,
            "diffs": ["适配器清单为空，无法挂载"],
            "warnings": [],
            "fallback_action": "stay_on_raw_base",
        }

    # 1. 基础字段完整度检查
    for idx, m in enumerate(manifests):
        aid = m.get("adapter_id", f"index_{idx}")
        missing = [k for k in REQUIRED_MANIFEST_FIELDS if k not in m or m[k] in (None, "")]
        if missing:
            diffs.append(f"[{aid}] 缺少必需清单字段：{missing}")

    # 2. 统一底座、修订号、模板版本校验
    base_models = {m.get("base_model") for m in manifests if m.get("base_model")}
    if len(base_models) > 1:
        diffs.append(f"底座模型不一致：{sorted(base_models)}")
    if expected_base_model and any(m.get("base_model") != expected_base_model for m in manifests):
        diffs.append(f"底座模型与期望不符：期望 {expected_base_model}，实际 {sorted(base_models)}")

    revs = {m.get("base_revision") for m in manifests if m.get("base_revision")}
    if len(revs) > 1:
        diffs.append(f"底座修订号 (base_revision) 不一致：{sorted(revs)}")
    if expected_base_revision and any(m.get("base_revision") != expected_base_revision for m in manifests):
        diffs.append(f"底座修订号与锁定值不符：期望 {expected_base_revision}，实际 {sorted(revs)}")

    tmpls = {m.get("template_version") for m in manifests if m.get("template_version")}
    allowed_compatible_tmpls = {expected_template_version, "v2.3-deai-microblock-1.0"} if expected_template_version else set()
    non_task_tmpls = {m.get("template_version") for m in manifests if m.get("slot") != "R_deai" and m.get("template_version")}
    if len(non_task_tmpls) > 1:
        diffs.append(f"非任务槽位输入模板版本不一致：{sorted(non_task_tmpls)}")
    if expected_template_version and any(t not in allowed_compatible_tmpls for t in tmpls):
        diffs.append(f"输入模板版本偏离允许集合 {sorted(allowed_compatible_tmpls)}：实际 {sorted(tmpls)}")

    # 3. 识别 C0 与专项分支，严禁重复叠挂 C0 或跨父版本混挂
    c0_list = [m for m in manifests if m.get("slot") == "C0"]
    branches = [m for m in manifests if m.get("slot") != "C0"]

    if len(c0_list) > 1:
        diffs.append(f"严禁同时挂载多个 C0 公共层：{[m.get('adapter_id') for m in c0_list]}")

    c0_manifest = c0_list[0] if len(c0_list) == 1 else None
    c0_sha = c0_manifest.get("best_adapter_sha1") if c0_manifest else None

    for br in branches:
        aid = br.get("adapter_id", "?")
        pm = br.get("parent_mode")
        if pm == "base_plus_frozen_c0":
            if c0_manifest is None:
                diffs.append(f"[{aid}] parent_mode=base_plus_frozen_c0，必须同时挂载对应的冻结 C0，但当前未提供 C0")
            else:
                if c0_sha and br.get("c0_adapter_sha1") and br.get("c0_adapter_sha1") != c0_sha:
                    diffs.append(
                        f"[{aid}] 父版本 C0 哈希不匹配：分支记录 {br.get('c0_adapter_sha1')} != 当前加载 C0 {c0_sha}"
                    )
                if br.get("c0_frozen_verified") is False:
                    diffs.append(f"[{aid}] 训练时 C0 不可变校验未通过 (c0_frozen_verified=False)，禁止上线")
        elif pm == "merged_c0_base":
            if c0_manifest is not None:
                diffs.append(
                    f"[{aid}] 触发重复叠加 C0 红线：该分支基于已合并的 merged_c0_base 训练，严禁再额外挂载 C0 ({c0_manifest.get('adapter_id')})！"
                )
        else:
            diffs.append(f"[{aid}] 未知或非法的专项 parent_mode={pm!r}")

    # 4. 互斥槽位冲突检查（如 T1+T2、S1+S2、J+T1）
    loaded_slots = [m.get("slot") for m in manifests]
    if len(loaded_slots) != len(set(loaded_slots)):
        diffs.append(f"存在重复槽位挂载：{loaded_slots}")

    slot_set = set(loaded_slots)
    for m in manifests:
        aid = m.get("adapter_id", "?")
        for excl in m.get("mutually_exclusive_with", []):
            if excl in slot_set:
                diffs.append(f"[{aid}] 与已选槽位 {excl} 互斥，严禁同时叠加！")

    # 5. 未见组合 T2×S1 提醒（T17 终测前仅允许无语义的加载/数值测试）
    has_t2 = "T2" in slot_set
    has_s1 = any(s in slot_set for s in ("S1", "S1_r4", "S1_r8"))
    if has_t2 and has_s1 and not allow_unseen_t2_s1_semantic:
        warnings.append(
            "当前组合为封存未见组合 T2×S1（日轻仙侠）：T17 正式终测开封前，仅限用于加载/卸载与不含语义评价的数值检验！"
        )

    # 6. 叠权倍率安全范围检查（双挂总和建议 0.7–0.8，三轴正交 R_deai+T+S 上限放宽至 1.8）
    if scales:
        branch_scale_sum = 0.0
        for slot_name, w in scales.items():
            if w < 0.0 or w > 1.5:
                diffs.append(f"槽位 {slot_name} 倍率 {w} 超出安全范围 [0.0, 1.5]")
            if slot_name != "C0":
                branch_scale_sum += w
        has_r_deai = "R_deai" in slot_set
        warn_cap = 1.8 if has_r_deai else 1.2
        if len(branches) >= 2 and branch_scale_sum > warn_cap:
            warnings.append(
                f"多挂分支倍率之和为 {branch_scale_sum:.2f}（偏高，建议调低防语感崩坏，参考上限 {warn_cap:.1f}）"
            )

    ok = len(diffs) == 0
    return {
        "ok": ok,
        "loaded_adapters": [m.get("adapter_id") for m in manifests],
        "loaded_slots": loaded_slots,
        "diffs": diffs,
        "warnings": warnings,
        "fallback_action": "none" if ok else ("fallback_to_clean_C0" if c0_manifest else "reject_and_stay_on_base"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA 热插拔清单校验器（挂载前防误配/防双挂 C0/防父版本漂移）")
    parser.add_argument("--manifests", nargs="+", required=True, help="一个或多个 lora_manifest.json 或其所在目录")
    parser.add_argument("--expected-base", default="", help="可选：期望的底座模型 ID")
    parser.add_argument("--expected-revision", default="", help="可选：期望锁定的底座 revision SHA")
    parser.add_argument("--expected-template", default="v2.2-neutral-skeleton-1.0")
    parser.add_argument("--allow-unseen-t2-s1", action="store_true", help="仅 T17 终测开封后启用")
    args = parser.parse_args()

    manifests = [load_manifest(Path(p)) for p in args.manifests]
    res = validate_adapter_stack(
        manifests=manifests,
        expected_base_model=args.expected_base or None,
        expected_base_revision=args.expected_revision or None,
        expected_template_version=args.expected_template,
        allow_unseen_t2_s1_semantic=args.allow_unseen_t2_s1,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if not res["ok"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
