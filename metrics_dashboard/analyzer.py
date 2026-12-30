#!/usr/bin/env python3
"""
通用中文小说多风格 LoRA · 7 项语言特征体检引擎 (T03)
支持离线零重型依赖运行（自动调用 jieba.posseg 做真实词性标注；如未安装则降级字符/词表模式并明确标注）。
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import jieba
    import jieba.posseg as pseg

    jieba.setLogLevel(20)
    HAS_JIEBA = True
except Exception:
    HAS_JIEBA = False


SENTENCE_SPLIT_RE = re.compile(r"[。！？!?…]+")
DIALOGUE_RE = re.compile(r"[“「『\"]([^”」』\"\n]+)[”」』\"]")
ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
NON_ZH_STRIP_RE = re.compile(r"[^\u4e00-\u9fff]+")


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_zh_only(text: str) -> str:
    return NON_ZH_STRIP_RE.sub("", text)


def count_non_ws_chars(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def quantile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] * (hi - pos) + sorted_vals[hi] * (pos - lo))


def js_divergence(dist_p: Dict[str, float], dist_q: Dict[str, float], eps: float = 1e-12) -> float:
    """计算两个离散概率分布的 Jensen-Shannon 散度（0=完全一致，log2(2)=1.0 为上限）。"""
    keys = set(dist_p.keys()) | set(dist_q.keys())
    if not keys:
        return 0.0
    sum_p = sum(dist_p.values())
    sum_q = sum(dist_q.values())
    if sum_p <= 0 or sum_q <= 0:
        return 1.0
    p = {k: dist_p.get(k, 0.0) / sum_p for k in keys}
    q = {k: dist_q.get(k, 0.0) / sum_q for k in keys}
    m = {k: 0.5 * (p[k] + q[k]) for k in keys}

    def kl(a: Dict[str, float], b: Dict[str, float]) -> float:
        total = 0.0
        for k in keys:
            av = a[k]
            if av > 0:
                total += av * math.log2(av / max(b[k], eps))
        return total

    return round(0.5 * kl(p, m) + 0.5 * kl(q, m), 6)


def split_dialogue_and_narration(text: str) -> Tuple[str, str]:
    dialogues = DIALOGUE_RE.findall(text)
    dialogue_text = "\n".join(dialogues)
    narration_text = DIALOGUE_RE.sub("", text)
    return dialogue_text, narration_text


def pos_tag_tokens(text: str) -> List[Tuple[str, str]]:
    if not text.strip():
        return []
    if HAS_JIEBA:
        return [(w, flag) for w, flag in pseg.cut(text) if w.strip()]
    # 极简降级：无 jieba 时按双字切块并标未知词性
    zh = extract_zh_only(text)
    return [(zh[i : i + 2], "unk") for i in range(0, len(zh), 2)]


def compute_function_word_profile(
    text: str,
    tokens: List[Tuple[str, str]],
    lexicons: Dict[str, Any],
    reference_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """② 虚词与衔接分布（连词、介词、跟踪过渡词频率及 JS 散度）。"""
    total_chars = max(count_non_ws_chars(text), 1)
    scale = 1000.0 / total_chars

    conj_counter: Counter[str] = Counter()
    prep_counter: Counter[str] = Counter()
    for word, flag in tokens:
        if flag.startswith("c"):
            conj_counter[word] += 1
        elif flag.startswith("p"):
            prep_counter[word] += 1

    tracked_conn = {w: text.count(w) for w in lexicons.get("tracked_connectors", [])}
    tracked_prep = {w: text.count(w) for w in lexicons.get("tracked_prepositions", [])}
    cliches = {w: text.count(w) for w in lexicons.get("ai_diagnostic_cliches", []) if text.count(w) > 0}

    combined_func_dist: Dict[str, float] = {}
    for w, cnt in tracked_conn.items():
        if cnt > 0:
            combined_func_dist[f"conn:{w}"] = float(cnt)
    for w, cnt in tracked_prep.items():
        if cnt > 0:
            combined_func_dist[f"prep:{w}"] = float(cnt)

    js_vs_ref: Optional[float] = None
    if reference_profile and reference_profile.get("combined_func_dist"):
        js_vs_ref = js_divergence(combined_func_dist, reference_profile["combined_func_dist"])

    return {
        "pos_backend": "jieba.posseg" if HAS_JIEBA else "fallback_no_jieba",
        "conjunction_per_1k_chars": round(sum(conj_counter.values()) * scale, 2),
        "preposition_per_1k_chars": round(sum(prep_counter.values()) * scale, 2),
        "tracked_connector_per_1k_chars": round(sum(tracked_conn.values()) * scale, 2),
        "top_conjunctions": conj_counter.most_common(10),
        "top_prepositions": prep_counter.most_common(10),
        "ai_cliche_hits": cliches,
        "ai_cliche_total": sum(cliches.values()),
        "combined_func_dist": combined_func_dist,
        "js_divergence_vs_reference": js_vs_ref,
    }


def compute_pos_and_collocation(
    text: str,
    tokens: List[Tuple[str, str]],
    window_chars: int = 500,
) -> Dict[str, Any]:
    """③ 名动搭配丰富度（按固定字符窗口归一化）与形容词/副词修饰密度。"""
    total_chars = max(count_non_ws_chars(text), 1)
    scale = 1000.0 / total_chars
    total_words = max(len([w for w, f in tokens if f != "x"]), 1)

    adj_cnt = sum(1 for _, f in tokens if f.startswith("a"))
    adv_cnt = sum(1 for _, f in tokens if f.startswith("d"))
    verb_cnt = sum(1 for _, f in tokens if f.startswith("v"))
    noun_cnt = sum(1 for _, f in tokens if f.startswith("n"))

    # 过滤虚化高频动词与空泛词，只统计实义名动搭配以提升区分度
    hollow_verbs = {"是", "有", "没", "没有", "在", "到", "为", "成", "要", "会", "能", "可以", "让", "叫", "被", "把", "给", "去", "来"}
    clean_tokens = [
        (w, f) for w, f in tokens
        if f != "x" and ZH_CHAR_RE.search(w) and not (f.startswith("v") and w in hollow_verbs)
    ]
    vn_pairs: List[str] = []
    for i in range(len(clean_tokens)):
        w1, f1 = clean_tokens[i]
        for step in (1, 2):
            if i + step >= len(clean_tokens):
                break
            w2, f2 = clean_tokens[i + step]
            # 排除人名 nr 霸榜，突出通用动作-名词实义搭配
            is_v1 = f1.startswith("v") and len(w1) >= 1
            is_n1 = f1.startswith("n") and f1 != "nr" and len(w1) >= 2
            is_v2 = f2.startswith("v") and len(w2) >= 1
            is_n2 = f2.startswith("n") and f2 != "nr" and len(w2) >= 2
            if (is_v1 and is_n2) or (is_n1 and is_v2):
                vn_pairs.append(f"{w1}+{w2}")
                break

    pair_counter = Counter(vn_pairs)

    # 固定长度窗口（降低篇幅差异影响）计算名动搭配 TTR
    zh_all = extract_zh_only(text)
    window_ttrs: List[float] = []
    if len(zh_all) >= window_chars:
        for start in range(0, len(zh_all) - window_chars + 1, window_chars):
            sub_tokens = [
                (w, f) for w, f in pos_tag_tokens(zh_all[start : start + window_chars])
                if f != "x" and not (f.startswith("v") and w in hollow_verbs)
            ]
            sub_pairs: List[str] = []
            for i in range(len(sub_tokens) - 1):
                w1, f1 = sub_tokens[i]
                w2, f2 = sub_tokens[i + 1]
                is_v1 = f1.startswith("v")
                is_n1 = f1.startswith("n") and f1 != "nr" and len(w1) >= 2
                is_v2 = f2.startswith("v")
                is_n2 = f2.startswith("n") and f2 != "nr" and len(w2) >= 2
                if (is_v1 and is_n2) or (is_n1 and is_v2):
                    sub_pairs.append(f"{w1}+{w2}")
            if sub_pairs:
                window_ttrs.append(len(set(sub_pairs)) / len(sub_pairs))

    overall_vn_ttr = (len(pair_counter) / len(vn_pairs)) if vn_pairs else 0.0
    norm_vn_ttr = (sum(window_ttrs) / len(window_ttrs)) if window_ttrs else overall_vn_ttr

    return {
        "adj_per_1k_chars": round(adj_cnt * scale, 2),
        "adv_per_1k_chars": round(adv_cnt * scale, 2),
        "verb_per_1k_chars": round(verb_cnt * scale, 2),
        "noun_per_1k_chars": round(noun_cnt * scale, 2),
        "adj_token_ratio": round(adj_cnt / total_words, 4),
        "adv_token_ratio": round(adv_cnt / total_words, 4),
        "vn_pair_count": len(vn_pairs),
        "vn_unique_count": len(pair_counter),
        "vn_ttr_window_normalized": round(norm_vn_ttr, 4),
        "top_vn_pairs": pair_counter.most_common(12),
    }


def compute_rhythm_profile(text: str) -> Dict[str, Any]:
    """④ 句长分布、≥40字长句率、段落节奏与对白/叙述分离统计。"""
    total_chars = max(count_non_ws_chars(text), 1)
    dialogue_text, narration_text = split_dialogue_and_narration(text)
    dialogue_chars = count_non_ws_chars(dialogue_text)
    narration_chars = count_non_ws_chars(narration_text)

    raw_sents = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if count_non_ws_chars(s) > 0]
    sent_lens = sorted(float(count_non_ws_chars(s)) for s in raw_sents)

    long_40 = sum(1 for x in sent_lens if x >= 40)
    short_12 = sum(1 for x in sent_lens if x <= 12)
    n_sents = max(len(sent_lens), 1)

    paras = [p.strip() for p in text.splitlines() if count_non_ws_chars(p) > 0]
    para_lens = [float(count_non_ws_chars(p)) for p in paras]
    para_mean = (sum(para_lens) / len(para_lens)) if para_lens else 0.0
    para_std = (
        math.sqrt(sum((x - para_mean) ** 2 for x in para_lens) / len(para_lens)) if para_lens else 0.0
    )

    excl_q = text.count("！") + text.count("!") + text.count("？") + text.count("?")

    return {
        "total_non_ws_chars": total_chars,
        "sentence_count": len(sent_lens),
        "sent_len_p25": round(quantile(sent_lens, 0.25), 1),
        "sent_len_p50": round(quantile(sent_lens, 0.50), 1),
        "sent_len_p75": round(quantile(sent_lens, 0.75), 1),
        "sent_len_p90": round(quantile(sent_lens, 0.90), 1),
        "long_sentence_rate_ge40": round(long_40 / n_sents, 4),
        "short_sentence_rate_le12": round(short_12 / n_sents, 4),
        "paragraph_count": len(para_lens),
        "paragraph_len_mean": round(para_mean, 1),
        "paragraph_len_std": round(para_std, 1),
        "dialogue_char_ratio": round(dialogue_chars / total_chars, 4),
        "narration_char_ratio": round(narration_chars / total_chars, 4),
        "excl_question_per_1k_chars": round(excl_q * 1000.0 / total_chars, 2),
    }


def compute_domain_leakage(
    text: str,
    target_genre: str,
    lexicons: Dict[str, Any],
) -> Dict[str, Any]:
    """⑤ 题材词域纯净度与跨界词污染率检测。"""
    total_chars = max(count_non_ws_chars(text), 1)
    domain_map = lexicons.get("domain_lexicons", {})
    forbidden_domains = lexicons.get("cross_leakage_rules", {}).get(target_genre, [])

    target_hits: Dict[str, int] = {}
    for term in domain_map.get(target_genre, []):
        cnt = text.count(term)
        if cnt > 0:
            target_hits[term] = cnt

    leakage_hits: List[Dict[str, Any]] = []
    total_leaks = 0
    for fdom in forbidden_domains:
        for term in domain_map.get(fdom, []):
            for match in re.finditer(re.escape(term), text):
                start = max(0, match.start() - 12)
                end = min(len(text), match.end() + 12)
                snippet = text[start:end].replace("\n", " ")
                leakage_hits.append({"domain": fdom, "term": term, "snippet": snippet})
                total_leaks += 1

    return {
        "target_genre": target_genre,
        "target_domain_term_hits": target_hits,
        "target_domain_hits_per_1k": round(sum(target_hits.values()) * 1000.0 / total_chars, 2),
        "forbidden_domains_checked": forbidden_domains,
        "cross_leakage_count": total_leaks,
        "cross_leakage_per_10k_chars": round(total_leaks * 10000.0 / total_chars, 2),
        "leakage_examples": leakage_hits[:20],
        "pass_zero_leakage": total_leaks == 0,
    }


def compute_memorization_overlap(
    text: str,
    corpus_texts: List[Tuple[str, str]],
    ngram_n: int = 12,
) -> Dict[str, Any]:
    """⑦ 反抄袭 / 防背诵红线：扫描连续 n-gram（默认 12 个纯汉字及以上）重合。"""
    gen_zh = extract_zh_only(text)
    if not corpus_texts:
        return {
            "status": "NO_CORPUS_SUPPLIED",
            "ngram_n": ngram_n,
            "overlap_hit_count": 0,
            "max_contiguous_zh_overlap": 0,
            "pass_anti_memorization": True,
            "matches": [],
        }

    if len(gen_zh) < ngram_n:
        return {
            "status": "TEXT_TOO_SHORT",
            "ngram_n": ngram_n,
            "overlap_hit_count": 0,
            "max_contiguous_zh_overlap": 0,
            "pass_anti_memorization": True,
            "matches": [],
        }

    # 为参考语料建 n-gram 索引
    gen_ngrams: Dict[str, List[int]] = {}
    for i in range(len(gen_zh) - ngram_n + 1):
        ng = gen_zh[i : i + ngram_n]
        gen_ngrams.setdefault(ng, []).append(i)

    matches: List[Dict[str, Any]] = []
    max_len = 0
    seen_spans = set()

    for doc_name, raw_doc in corpus_texts:
        doc_zh = extract_zh_only(raw_doc)
        j = 0
        while j <= len(doc_zh) - ngram_n:
            ng = doc_zh[j : j + ngram_n]
            if ng in gen_ngrams:
                for gi in gen_ngrams[ng]:
                    # 向右扩展找最长连续重合
                    ext = ngram_n
                    while gi + ext < len(gen_zh) and j + ext < len(doc_zh) and gen_zh[gi + ext] == doc_zh[j + ext]:
                        ext += 1
                    span_key = (doc_name, gi, ext)
                    if span_key not in seen_spans:
                        seen_spans.add(span_key)
                        snippet = gen_zh[gi : gi + ext]
                        matches.append(
                            {
                                "source": doc_name,
                                "length_zh": ext,
                                "snippet": snippet[:60],
                            }
                        )
                        if ext > max_len:
                            max_len = ext
                j += ngram_n
            else:
                j += 1

    matches.sort(key=lambda x: x["length_zh"], reverse=True)
    return {
        "status": "CHECKED",
        "ngram_n": ngram_n,
        "corpus_docs_checked": len(corpus_texts),
        "overlap_hit_count": len(matches),
        "max_contiguous_zh_overlap": max_len,
        "pass_anti_memorization": len(matches) == 0,
        "matches": matches[:15],
    }


def analyze_loss_log(loss_log_path: Optional[Path]) -> Dict[str, Any]:
    """① 训练与验证 Loss 曲线监控与过拟合预警。"""
    if not loss_log_path or not loss_log_path.exists():
        return {
            "status": "NO_TRAINING_LOG_YET",
            "points": [],
            "warnings": [],
        }
    points: List[Dict[str, Any]] = []
    for line in loss_log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        points.append(json.loads(line))

    warnings: List[str] = []
    prev_train: Optional[float] = None
    eval_losses: List[Tuple[int, float]] = []
    for pt in points:
        step = int(pt.get("step", 0))
        tr = pt.get("train_loss")
        ev = pt.get("eval_loss")
        if tr is not None:
            if prev_train is not None and (tr - prev_train) >= 0.5:
                warnings.append(f"Step {step}: train_loss 剧烈上跳 ({prev_train:.3f} -> {tr:.3f})，警惕学习率偏大")
            if tr < 0.50:
                warnings.append(f"Step {step}: train_loss={tr:.3f} < 0.50，高度警惕过拟合背诵风险")
            prev_train = float(tr)
        if ev is not None:
            eval_losses.append((step, float(ev)))

    # 连续两次验证 loss 上升预警
    if len(eval_losses) >= 3:
        for i in range(2, len(eval_losses)):
            if eval_losses[i][1] > eval_losses[i - 1][1] > eval_losses[i - 2][1]:
                warnings.append(
                    f"Step {eval_losses[i][0]}: eval_loss 连续两次回升 "
                    f"({eval_losses[i-2][1]:.3f} -> {eval_losses[i-1][1]:.3f} -> {eval_losses[i][1]:.3f})，建议回退早停"
                )

    best_eval = min(eval_losses, key=lambda x: x[1]) if eval_losses else None
    return {
        "status": "ANALYZED",
        "num_points": len(points),
        "best_eval_checkpoint": {"step": best_eval[0], "eval_loss": best_eval[1]} if best_eval else None,
        "warnings": warnings,
        "points": points,
    }


def score_idiomatic_40(
    quiz_path: Path,
    predictions: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """⑥ 固定 40 题地道中文 vs 翻译腔/AI模板句判别计分器（未传入模型预测时给出基线词典启发式演示分并标明）。"""
    data = load_json(quiz_path)
    items = data.get("items", [])
    mode = "external_model_predictions" if predictions is not None else "heuristic_smoke_demo"

    pos_total = pos_ok = neg_total = neg_ok = 0
    missed: List[Dict[str, Any]] = []

    ai_markers = [
        "空气仿佛凝固", "勾起一抹", "闪过一丝", "不由自主", "涌起一股", "微微一怔",
        "命运的齿轮", "显而易见", "不可否认", "总而言之", "深吸了一口气", "泛起了一丝",
        "与此同时", "极其", "亲爱的朋友", "我向你发誓", "天哪", "令人心碎", "前所未有",
        "陷入了深深的沉思",
    ]

    for item in items:
        iid = item["id"]
        gold = item["label"]
        if predictions is not None:
            pred = predictions.get(iid, "unknown")
        else:
            # 冒烟演示：仅用于验证计分与报表管道，绝不代替真实模型评测
            hit = any(m in item["text"] for m in ai_markers)
            pred = "stiff_ai" if hit else "idiomatic"

        if gold == "idiomatic":
            pos_total += 1
            if pred == gold:
                pos_ok += 1
            else:
                missed.append({"id": iid, "gold": gold, "pred": pred, "text": item["text"][:30]})
        else:
            neg_total += 1
            if pred == gold:
                neg_ok += 1
            else:
                missed.append({"id": iid, "gold": gold, "pred": pred, "text": item["text"][:30]})

    total = max(pos_total + neg_total, 1)
    return {
        "mode": mode,
        "total_items": len(items),
        "idiomatic_acc": round(pos_ok / max(pos_total, 1), 4),
        "stiff_ai_acc": round(neg_ok / max(neg_total, 1), 4),
        "overall_acc": round((pos_ok + neg_ok) / total, 4),
        "missed_count": len(missed),
        "missed_examples": missed[:10],
    }


def run_full_checkup(
    sample_name: str,
    text: str,
    target_genre: str,
    lexicons_path: Path,
    quiz_path: Path,
    reference_profile: Optional[Dict[str, Any]] = None,
    corpus_texts: Optional[List[Tuple[str, str]]] = None,
    loss_log_path: Optional[Path] = None,
    idiomatic_predictions: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """执行完整 7 项语言特征体检并返回结构化报告字典。"""
    lexicons = load_json(lexicons_path)
    tokens = pos_tag_tokens(text)
    dialogue_text, narration_text = split_dialogue_and_narration(text)

    m1_loss = analyze_loss_log(loss_log_path)
    m2_func = compute_function_word_profile(text, tokens, lexicons, reference_profile)
    m3_pos = compute_pos_and_collocation(text, tokens)
    m4_rhythm = compute_rhythm_profile(text)
    m5_domain = compute_domain_leakage(text, target_genre, lexicons)
    m6_idiom = score_idiomatic_40(quiz_path, idiomatic_predictions)
    m7_memo = compute_memorization_overlap(text, corpus_texts or [])

    # 额外输出叙述段与对话段的独立统计切片（满足 v2.2 第 5.1 节要求）
    narration_tokens = pos_tag_tokens(narration_text) if narration_text.strip() else []
    dialogue_tokens = pos_tag_tokens(dialogue_text) if dialogue_text.strip() else []

    return {
        "sample_name": sample_name,
        "target_genre": target_genre,
        "metrics": {
            "1_loss": m1_loss,
            "2_function_words": m2_func,
            "3_pos_and_collocation": m3_pos,
            "4_rhythm": m4_rhythm,
            "5_domain_leakage": m5_domain,
            "6_idiomatic_40": m6_idiom,
            "7_anti_memorization": m7_memo,
        },
        "split_slices": {
            "narration_adj_per_1k": compute_pos_and_collocation(narration_text, narration_tokens)["adj_per_1k_chars"]
            if narration_tokens
            else 0.0,
            "dialogue_adj_per_1k": compute_pos_and_collocation(dialogue_text, dialogue_tokens)["adj_per_1k_chars"]
            if dialogue_tokens
            else 0.0,
        },
    }
