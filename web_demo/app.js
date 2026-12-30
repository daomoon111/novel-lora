/* ==========================================================================
   Novel-LoRA · Interpretability & Evaluation Lab Application Logic
   Zero dependencies · Offline file:// & HTTP compatible
   ========================================================================== */

(function () {
  "use strict";

  const GREEK_LABELS = ["方案 α", "方案 β", "方案 γ", "方案 δ", "方案 ε", "方案 ζ", "方案 η"];
  const RATING_DIMS = [
    { key: "human_naturalness", label: "真人活人感（去 AI 味）" },
    { key: "genre_fidelity", label: "题材贴合度（无串词）" },
    { key: "style_accuracy", label: "目标文风还原度" },
    { key: "skeleton_coherence", label: "骨架服从与连贯性" },
  ];

  const ROUTE_COLORS = {
    F: "#60a5fa",
    P: "#f87171",
    J: "#a78bfa",
    A: "#f59e0b",
    B: "#10b981",
  };

  const BLIND_BAR_COLOR = "#64748b";

  // ======================== APPLICATION STATE ========================
  const state = {
    theme: "dark",
    activeTab: "tab-replay",
    dataSourceLabel: "内置脱敏演示样例",
    isImportedData: false,

    // Tab 1: Replay & Lambda Sandbox
    traces: [],
    activeTraceIdx: 0,
    weights: { C0: 1.0, T: 0.45, S: 0.35, R: 0.75 },
    moduleFilter: "ALL", // ALL | C0 | T | S | R | FLIP
    activeTokenIdx: 0,
    lockedTokenIdx: null,
    liveReplace: true,
    isPlaying: false,
    playTimer: null,
    playRevealLimit: Infinity,
    computedTokens: [],
    lastFlipJumpPtr: -1,

    // Tab 2: 5-Way Ablation & Blind Eval
    blindPack: null,
    blindItemIdx: 0,
    blindOrdersByItem: {}, // itemIdx -> array of candidate indices
    ratingsByItem: {}, // itemIdx -> { candidateIdx -> { scores: {dimKey: 1..5}, note: "" } }
    evalMode: "reveal", // reveal | blind
    blindOrder: [], // active item's array of candidate indices
    blindRevealed: false,
    ratings: {}, // pointer to ratingsByItem[blindItemIdx]
    metricsView: "charts", // charts | table

    // Tab 3: Engineering Evidence
    c0Metrics: null,
    showTrainOverlay: true,
    showLrOverlay: false,
  };

  // ======================== UTILITIES ========================
  function $(id) {
    return document.getElementById(id);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function clamp(val, min, max) {
    return Math.min(max, Math.max(min, val));
  }

  function fmtSigned(num, digits = 2) {
    const n = Number(num) || 0;
    return (n >= 0 ? "+" : "") + n.toFixed(digits);
  }

  function softmax(logits, temperature = 0.7) {
    const t = Math.max(0.05, Number(temperature) || 0.7);
    const scaled = logits.map((z) => z / t);
    const maxZ = Math.max(...scaled);
    const exps = scaled.map((z) => Math.exp(z - maxZ));
    const sum = exps.reduce((a, b) => a + b, 0) || 1;
    return exps.map((e) => e / sum);
  }

  function entropyBits(probs) {
    let h = 0;
    for (let i = 0; i < probs.length; i++) {
      const p = probs[i];
      if (p > 1e-12) h -= p * Math.log2(p);
    }
    return h;
  }

  function showToast(msg, kind = "info") {
    const box = $("toastContainer");
    if (!box) return;
    const el = document.createElement("div");
    el.className = "toast " + (kind === "ok" ? "ok" : kind === "err" ? "err" : "");
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transform = "translateY(4px)";
      el.style.transition = "opacity 200ms ease, transform 200ms ease";
      setTimeout(() => el.remove(), 220);
    }, 3400);
  }

  function downloadJson(filename, obj) {
    const blob = new Blob([JSON.stringify(obj, null, 2) + "\n"], { type: "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // ======================== SCHEMA NORMALIZERS ========================
  function normalizeCandidate(raw, genreSlot = "T1", styleSlot = "S1") {
    const deltas = raw.deltas || raw.module_deltas || raw.contributions || {};
    const ml = raw.module_logits && typeof raw.module_logits === "object" ? raw.module_logits : null;
    const zC0 =
      raw.z_c0 ?? raw.c0_logit ?? raw.base_logit ?? raw.logit_c0 ?? (ml && ml.C0 !== undefined ? ml.C0 : 0);
    const zC0Num = Number(zC0) || 0;
    const mlDelta = (keys) => {
      if (!ml) return undefined;
      for (const k of keys) {
        if (ml[k] !== undefined && ml[k] !== null) return Number(ml[k]) - zC0Num;
      }
      return undefined;
    };
    const dT =
      raw.d_T ?? raw.delta_T ?? deltas.T ?? deltas[genreSlot] ?? deltas.T1 ?? deltas.T2 ?? mlDelta([genreSlot, "T1", "T2", "T"]) ?? 0;
    const dS =
      raw.d_S ?? raw.delta_S ?? deltas.S ?? deltas[styleSlot] ?? deltas.S1 ?? deltas.S2 ?? mlDelta([styleSlot, "S1", "S2", "S"]) ?? 0;
    const dR =
      raw.d_R ?? raw.delta_R ?? deltas.R ?? deltas.R_deai ?? mlDelta(["R_deai", "R"]) ?? 0;
    return {
      token: String(raw.token ?? raw.token_text ?? raw.text ?? ""),
      z_c0: zC0Num,
      d_T: Number(dT) || 0,
      d_S: Number(dS) || 0,
      d_R: Number(dR) || 0,
      tag: String(raw.tag || ""),
    };
  }

  function normalizeTraceObject(raw, idx) {
    const stack = raw.adapter_stack && typeof raw.adapter_stack === "object" ? raw.adapter_stack : {};
    const activeSlots = Array.isArray(stack.active_slots) ? stack.active_slots.map(String) : [];
    const dw = raw.default_weights || raw.weights || raw.lambdas || stack.base_weights || {};
    const genreSlot = String(
      raw.genre_slot || activeSlots.find((s) => s === "T1" || s === "T2") || (dw.T2 !== undefined ? "T2" : "T1")
    );
    const styleSlot = String(
      raw.style_slot || activeSlots.find((s) => s === "S1" || s === "S2") || (dw.S2 !== undefined ? "S2" : "S1")
    );
    const defaultWeights = {
      C0: Number(dw.C0 ?? dw.c0 ?? 1.0),
      T: Number(dw.T ?? dw.w_T ?? dw[genreSlot] ?? dw.T1 ?? dw.T2 ?? 0.45),
      S: Number(dw.S ?? dw.w_S ?? dw[styleSlot] ?? dw.S1 ?? dw.S2 ?? 0.35),
      R: Number(dw.R ?? dw.w_R ?? dw.R_deai ?? 0.75),
    };
    const rawTokens = Array.isArray(raw.tokens)
      ? raw.tokens
      : Array.isArray(raw.steps)
        ? raw.steps
        : [];
    const tokens = rawTokens.map((t, i) => {
      const rawCands = t.candidates || t.top5_candidates || t.top_candidates || t.top_k || t.top5 || [];
      let cands = rawCands.map((c) => normalizeCandidate(c, genreSlot, styleSlot));
      const tokText = String(t.token ?? t.token_text ?? t.selected_token ?? t.text ?? (cands[0] ? cands[0].token : ""));
      if (!cands.length) {
        const d = t.deltas || t.contributions || t.module_deltas || {};
        const pickDelta = (obj) => (obj && typeof obj === "object" ? Number(obj.raw_delta ?? obj.weighted_delta ?? 0) : Number(obj || 0));
        cands = [
          {
            token: tokText,
            z_c0: Number(t.z_c0 ?? t.c0_logit ?? t.chosen_logit_c0 ?? 8.0),
            d_T: pickDelta(d.T ?? d[genreSlot] ?? d.T1 ?? d.T2 ?? 0),
            d_S: pickDelta(d.S ?? d[styleSlot] ?? d.S1 ?? d.S2 ?? 0),
            d_R: pickDelta(d.R ?? d.R_deai ?? 0),
            tag: "",
          },
        ];
      }
      return {
        index: i,
        token: tokText,
        role: String(t.role || t.category || t.context_state || "词元"),
        note: String(t.note || t.explanation || (t.dominant_module ? `主导模块：${t.dominant_module}` : "")),
        para_break_before: Boolean(t.para_break_before || tokText.startsWith("\n\n")),
        candidates: cands,
      };
    });

    const dec = raw.decoding_config && typeof raw.decoding_config === "object" ? raw.decoding_config : {};
    return {
      trace_id: String(raw.trace_id || `imported_trace_${idx + 1}`),
      title: String(raw.title || (raw.fusion_mode ? `导入 Trace · ${raw.fusion_mode}` : `导入回放样本 #${idx + 1}`)),
      subtitle: String(raw.subtitle || `${genreSlot} + ${styleSlot} + R_deai`),
      genre_slot: genreSlot,
      genre_label: String(raw.genre_label || genreSlot),
      style_slot: styleSlot,
      style_label: String(raw.style_label || styleSlot),
      style_color_key: styleSlot.toUpperCase().startsWith("S2") ? "S2" : "S1",
      task_slot: String(raw.task_slot || "R_deai"),
      task_label: String(raw.task_label || "R_deai 去AI味"),
      prompt_skeleton: String(raw.prompt_skeleton || raw.prompt || ""),
      default_weights: defaultWeights,
      temperature: Number(raw.temperature || dec.temperature || 0.7),
      imported: Boolean(raw.imported),
      tokens,
    };
  }

  function normalizeBlindPack(raw) {
    const defaultMetricDefs = state.blindPack ? state.blindPack.metric_definitions : [];
    const defaultHumanRef = state.blindPack ? state.blindPack.human_reference : {};
    const fmtPrompt = (p) => {
      if (!p) return "";
      if (typeof p === "string") return p;
      const lines = [];
      if (p.pov_and_setting) lines.push(`【视角与场景】${p.pov_and_setting}`);
      if (Array.isArray(p.public_rules) && p.public_rules.length) lines.push(`【公开规则】${p.public_rules.join("；")}`);
      if (Array.isArray(p.visible_clues) && p.visible_clues.length) lines.push(`【可见线索】${p.visible_clues.join("；")}`);
      if (Array.isArray(p.must_happen) && p.must_happen.length) lines.push(`【必须兑现】${p.must_happen.join("；")}`);
      if (Array.isArray(p.forbidden_additions) && p.forbidden_additions.length) lines.push(`【禁止补写】${p.forbidden_additions.join("；")}`);
      return lines.length ? lines.join("\n") : JSON.stringify(p, null, 2);
    };
    const mapCands = (arr) =>
      (Array.isArray(arr) ? arr : []).map((c, idx) => ({
        candidate_id: String(c.candidate_id || c.route_code || `OPT_${idx + 1}`),
        route_code: String(c.route_code || c.method || c.candidate_id || c.id || `M${idx + 1}`),
        route_name: String(c.route_name || c.display_label || c.label || c.route_code || `方法 ${idx + 1}`),
        route_desc: String(c.route_desc || c.description || (c.char_count ? `字数：${c.char_count}` : "")),
        text: String(c.text || c.output || ""),
        metrics: c.metrics || {},
      }));

    let items = [];
    if (Array.isArray(raw.items) && raw.items.length) {
      items = raw.items.map((it, idx) => ({
        blind_item_id: String(it.blind_item_id || `BLIND_${String(idx + 1).padStart(2, "0")}`),
        title: String(it.display_title || it.title || `盲评第 ${idx + 1} 题`),
        target_combo: String(it.scene_type || it.target_combo || ""),
        prompt_skeleton: fmtPrompt(it.prompt_context || it.prompt_skeleton || it.skeleton || ""),
        candidates: mapCands(it.candidates),
      }));
    } else {
      items = [
        {
          blind_item_id: String(raw.blind_item_id || "BLIND_01"),
          title: String(raw.title || "导入盲评任务包"),
          target_combo: String(raw.target_combo || ""),
          prompt_skeleton: fmtPrompt(raw.prompt_skeleton || raw.skeleton || ""),
          candidates: mapCands(raw.candidates),
        },
      ];
    }

    const first = items[0] || { blind_item_id: "BLIND_01", title: "导入盲评任务包", target_combo: "", prompt_skeleton: "", candidates: [] };
    return {
      eval_pack_version: String(raw.eval_pack_version || raw.schema_version || "v2.3-blind-eval-1.0"),
      pack_id: String(raw.pack_id || "imported_blind_pack"),
      blind_item_id: first.blind_item_id,
      title: String(raw.title || first.title),
      target_combo: first.target_combo,
      prompt_skeleton: first.prompt_skeleton,
      human_reference: raw.human_reference || defaultHumanRef,
      metric_definitions: Array.isArray(raw.metric_definitions) && raw.metric_definitions.length
        ? raw.metric_definitions
        : defaultMetricDefs,
      items,
      candidates: first.candidates,
    };
  }

  // ======================== TAB 1: LOGITS ENGINE ========================
  function computeTokenSnapshot(tok, weights, defaultWeights, temperature) {
    const cands = tok.candidates;
    const zC0Arr = cands.map((c) => c.z_c0);
    const zDefArr = cands.map((c) => c.z_c0 + defaultWeights.T * c.d_T + defaultWeights.S * c.d_S + defaultWeights.R * c.d_R);
    const zCurArr = cands.map((c) => c.z_c0 + weights.T * c.d_T + weights.S * c.d_S + weights.R * c.d_R);

    const pC0 = softmax(zC0Arr, temperature);
    const pCur = softmax(zCurArr, temperature);

    let c0WinnerIdx = 0;
    let defWinnerIdx = 0;
    let curWinnerIdx = 0;
    for (let i = 1; i < cands.length; i++) {
      if (zC0Arr[i] > zC0Arr[c0WinnerIdx]) c0WinnerIdx = i;
      if (zDefArr[i] > zDefArr[defWinnerIdx]) defWinnerIdx = i;
      if (zCurArr[i] > zCurArr[curWinnerIdx]) curWinnerIdx = i;
    }

    const win = cands[curWinnerIdx];
    const effT = weights.T * win.d_T;
    const effS = weights.S * win.d_S;
    const effR = weights.R * win.d_R;

    const entC0 = entropyBits(pC0);
    const entCur = entropyBits(pCur);

    // Determine dominant module for winning token
    const contribMap = [
      { mod: "T", val: effT, raw: win.d_T },
      { mod: "S", val: effS, raw: win.d_S },
      { mod: "R", val: effR, raw: win.d_R },
    ];
    contribMap.sort((a, b) => b.val - a.val);

    let dominant = "C0";
    let intensity = clamp(1 - entCur / 2.35, 0.25, 0.85);
    if (contribMap[0].val >= 0.42) {
      dominant = contribMap[0].mod;
      intensity = clamp(contribMap[0].val / 2.1, 0.28, 1.0);
    }

    // Build sorted candidate display rows (by current fused prob descending)
    const rankedCandidates = cands
      .map((c, idx) => ({
        ...c,
        origIdx: idx,
        z_fused: zCurArr[idx],
        p_c0: pC0[idx],
        p_fused: pCur[idx],
        delta_p: pCur[idx] - pC0[idx],
        isWinner: idx === curWinnerIdx,
        isDefault: idx === defWinnerIdx,
        isC0Top: idx === c0WinnerIdx,
      }))
      .sort((a, b) => b.p_fused - a.p_fused);

    const top1P = rankedCandidates[0] ? rankedCandidates[0].p_fused : 1;
    const top2P = rankedCandidates[1] ? rankedCandidates[1].p_fused : 0;

    return {
      index: tok.index,
      origToken: tok.token,
      defaultToken: cands[defWinnerIdx].token,
      selectedToken: win.token,
      c0TopToken: cands[c0WinnerIdx].token,
      role: tok.role,
      note: tok.note,
      para_break_before: tok.para_break_before,
      dominant,
      intensity,
      isFlippedFromDefault: curWinnerIdx !== defWinnerIdx,
      isOverriddenFromC0: curWinnerIdx !== c0WinnerIdx,
      zC0: win.z_c0,
      zFused: zCurArr[curWinnerIdx],
      effT,
      effS,
      effR,
      rawT: win.d_T,
      rawS: win.d_S,
      rawR: win.d_R,
      entC0,
      entCur,
      margin: top1P - top2P,
      rankedCandidates,
    };
  }

  function recomputeActiveTrace() {
    const trace = state.traces[state.activeTraceIdx];
    if (!trace) return;
    document.body.setAttribute("data-style-slot", trace.style_color_key || "S1");
    state.computedTokens = trace.tokens.map((t) =>
      computeTokenSnapshot(t, state.weights, trace.default_weights, trace.temperature)
    );
    if (state.activeTokenIdx >= state.computedTokens.length) {
      state.activeTokenIdx = Math.max(0, state.computedTokens.length - 1);
    }
    updateSandboxTelemetry();
    renderTokenCanvas();
    renderProportionBar();
    renderInspector();
    syncPlaybackControls();
  }

  function getActiveTrace() {
    return state.traces[state.activeTraceIdx];
  }

  function getModuleDisplayName(modKey) {
    const trace = getActiveTrace();
    if (modKey === "C0") return "C0 公共底盘";
    if (modKey === "T") return trace ? trace.genre_label : "T1 题材";
    if (modKey === "S") return trace ? trace.style_label : "S1 风格";
    if (modKey === "R") return trace ? trace.task_label : "R_deai 去AI味";
    return modKey;
  }

  function renderTraceSelector() {
    const wrap = $("traceSelector");
    if (!wrap) return;
    wrap.innerHTML = state.traces
      .map((tr, idx) => {
        const active = idx === state.activeTraceIdx ? " active" : "";
        const impTag = tr.imported ? `<span class="tab-code">真实导入</span>` : "";
        return `<button class="seg-btn${active}" data-trace-idx="${idx}" type="button">${escapeHtml(tr.title)} <span class="muted">(${escapeHtml(tr.genre_slot)}×${escapeHtml(tr.style_slot)})</span> ${impTag}</button>`;
      })
      .join("");

    wrap.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        stopPlayback();
        selectTrace(Number(btn.dataset.traceIdx));
      });
    });
  }

  function selectTrace(idx) {
    if (idx < 0 || idx >= state.traces.length) return;
    state.activeTraceIdx = idx;
    const tr = state.traces[idx];
    state.weights = { ...tr.default_weights };
    state.activeTokenIdx = 0;
    state.lockedTokenIdx = null;
    state.playRevealLimit = Infinity;
    state.lastFlipJumpPtr = -1;

    // Update labels
    $("streamTitle").textContent = `${tr.title} · ${tr.subtitle}`;
    $("traceSkeletonBox").innerHTML = tr.prompt_skeleton
      ? `<strong>共享骨架输入：</strong>${escapeHtml(tr.prompt_skeleton)}`
      : `<strong>融合配置：</strong>${escapeHtml(tr.subtitle)} · <code>temperature=${tr.temperature}</code>`;

    $("filterLabelT").textContent = tr.genre_label;
    $("filterLabelS").textContent = tr.style_label;
    $("sliderLabelT").textContent = `w_T · 题材轴 (${tr.genre_slot})`;
    $("sliderLabelS").textContent = `w_S · 风格轴 (${tr.style_slot})`;

    syncSliderInputs();
    renderTraceSelector();
    recomputeActiveTrace();
    updateLockBadge();
  }

  function syncSliderInputs() {
    $("sliderWT").value = state.weights.T.toFixed(2);
    $("sliderWS").value = state.weights.S.toFixed(2);
    $("sliderWR").value = state.weights.R.toFixed(2);
    $("valWT").textContent = state.weights.T.toFixed(2);
    $("valWS").textContent = state.weights.S.toFixed(2);
    $("valWR").textContent = state.weights.R.toFixed(2);
  }

  function updateSandboxTelemetry() {
    const sumW = state.weights.T + state.weights.S + state.weights.R;
    $("sumWeightReadout").textContent = sumW.toFixed(2);
    const guard = $("guardBadge");
    if (sumW <= 1.8 + 1e-9) {
      guard.className = "guard-badge ok";
      guard.textContent = "≤ 1.80 稳态";
    } else {
      guard.className = "guard-badge warn";
      guard.textContent = "> 1.80 过推预警";
    }

    const flipsDefault = state.computedTokens.filter((t) => t.isFlippedFromDefault).length;
    const flipsC0 = state.computedTokens.filter((t) => t.isOverriddenFromC0).length;
    $("flipDefaultCount").textContent = `${flipsDefault} 处`;
    $("flipC0Count").textContent = `${flipsC0} 处`;
    $("flipFilterCount").textContent = String(flipsDefault);
  }

  function renderTokenCanvas() {
    const canvas = $("tokenCanvas");
    if (!canvas) return;
    const snaps = state.computedTokens;
    const filter = state.moduleFilter;
    const activeIdx = state.lockedTokenIdx !== null ? state.lockedTokenIdx : state.activeTokenIdx;

    // Group into paragraphs
    const paras = [[]];
    for (let i = 0; i < snaps.length; i++) {
      if (snaps[i].para_break_before && paras[paras.length - 1].length > 0) {
        paras.push([]);
      }
      paras[paras.length - 1].push(snaps[i]);
    }

    const html = paras
      .map((para) => {
        const inner = para
          .map((s) => {
            const displayWord = state.liveReplace ? s.selectedToken : s.defaultToken;
            const classes = ["tok", `dom-${s.dominant}`];
            if (s.index === activeIdx) classes.push("active");
            if (s.isFlippedFromDefault) classes.push("flipped");
            if (s.index > state.playRevealLimit) classes.push("unrevealed");

            let match = true;
            if (filter === "FLIP") {
              match = s.isFlippedFromDefault;
            } else if (filter !== "ALL") {
              match = s.dominant === filter;
            }
            if (!match) classes.push("dimmed");

            const titleTip = s.isFlippedFromDefault
              ? `已翻转：${s.defaultToken} → ${s.selectedToken} (主导: ${getModuleDisplayName(s.dominant)})`
              : `${s.selectedToken} · 主导: ${getModuleDisplayName(s.dominant)}`;

            return `<span class="${classes.join(" ")}" data-tok-idx="${s.index}" style="--intensity:${s.intensity.toFixed(2)}" title="${escapeHtml(titleTip)}">${escapeHtml(displayWord)}</span>`;
          })
          .join("");
        return `<p class="token-para">${inner}</p>`;
      })
      .join("");

    canvas.innerHTML = html;

    canvas.querySelectorAll(".tok").forEach((el) => {
      const idx = Number(el.dataset.tokIdx);
      el.addEventListener("mouseenter", () => {
        if (state.lockedTokenIdx === null && !state.isPlaying) {
          state.activeTokenIdx = idx;
          highlightActiveTokenDOM(idx);
          renderInspector();
          syncPlaybackControls();
        }
      });
      el.addEventListener("click", () => {
        stopPlayback();
        state.playRevealLimit = Infinity;
        if (state.lockedTokenIdx === idx) {
          state.lockedTokenIdx = null;
        } else {
          state.lockedTokenIdx = idx;
          state.activeTokenIdx = idx;
        }
        updateLockBadge();
        renderTokenCanvas();
        renderInspector();
        syncPlaybackControls();
      });
    });
  }

  function highlightActiveTokenDOM(idx) {
    const canvas = $("tokenCanvas");
    if (!canvas) return;
    canvas.querySelectorAll(".tok.active").forEach((el) => el.classList.remove("active"));
    const target = canvas.querySelector(`.tok[data-tok-idx="${idx}"]`);
    if (target) target.classList.add("active");
  }

  function updateLockBadge() {
    const el = $("lockIndicator");
    if (!el) return;
    if (state.lockedTokenIdx !== null) {
      el.textContent = `已锁定 #${state.lockedTokenIdx + 1}（再次点击或按 Esc 解锁）`;
      el.classList.add("locked");
    } else {
      el.textContent = "悬停即时预览 · 点击锁定";
      el.classList.remove("locked");
    }
  }

  function renderProportionBar() {
    const snaps = state.computedTokens;
    const total = snaps.length || 1;
    const counts = { C0: 0, T: 0, S: 0, R: 0 };
    let entSum = 0;
    for (const s of snaps) {
      counts[s.dominant] = (counts[s.dominant] || 0) + 1;
      entSum += s.entCur;
    }
    const order = ["C0", "T", "S", "R"];
    $("proportionBar").innerHTML = order
      .map((k) => {
        const pct = (counts[k] / total) * 100;
        return pct > 0
          ? `<div class="prop-seg ${k}" style="width:${pct.toFixed(2)}%" title="${escapeHtml(getModuleDisplayName(k))}: ${counts[k]} 词 (${pct.toFixed(1)}%)"></div>`
          : "";
      })
      .join("");

    const dotColor = {
      C0: "var(--mod-c0)",
      T: "var(--mod-t)",
      S: "var(--mod-s)",
      R: "var(--mod-r)",
    };
    $("proportionLegend").innerHTML = order
      .map((k) => {
        const pct = ((counts[k] / total) * 100).toFixed(1);
        return `<span class="prop-legend-item"><i class="dot" style="background:${dotColor[k]}"></i>${escapeHtml(getModuleDisplayName(k))} <strong class="mono">${counts[k]}</strong> <span class="muted">(${pct}%)</span></span>`;
      })
      .join("");

    $("streamStatsText").textContent = `共 ${total} 词元 · 平均融合熵 ${(entSum / total).toFixed(2)} bits`;
  }

  function renderInspector() {
    const snaps = state.computedTokens;
    const tr = getActiveTrace();
    if (!snaps.length || !tr) return;
    const idx = state.lockedTokenIdx !== null ? state.lockedTokenIdx : state.activeTokenIdx;
    const s = snaps[clamp(idx, 0, snaps.length - 1)];

    $("inspIndex").textContent = `#${String(s.index + 1).padStart(2, "0")} / ${snaps.length}`;
    $("inspToken").textContent = `「${s.selectedToken}」`;

    const domBadge = $("inspDomBadge");
    domBadge.className = `dom-badge ${s.dominant}`;
    domBadge.textContent = `${getModuleDisplayName(s.dominant)} 主导`;
    $("inspRoleBadge").textContent = s.role;

    const flipCallout = $("inspFlipCallout");
    if (s.isFlippedFromDefault) {
      flipCallout.classList.remove("hidden");
      flipCallout.innerHTML = `<strong>⇄ λ 沙盒选词翻转：</strong>默认权重选 <code>「${escapeHtml(s.defaultToken)}」</code> → 当前权重翻转为 <code>「${escapeHtml(s.selectedToken)}」</code>`;
    } else if (s.isOverriddenFromC0) {
      flipCallout.classList.remove("hidden");
      flipCallout.innerHTML = `<strong>✦ 融合改写纯 C0：</strong>纯 C0 原首选 <code>「${escapeHtml(s.c0TopToken)}」</code> → 三轴融合改选 <code>「${escapeHtml(s.selectedToken)}」</code>`;
    } else {
      flipCallout.classList.add("hidden");
    }

    $("inspNote").textContent =
      s.note || "当前位置由冻结底座 C0 与三轴插件协同计算逐词 Logits 残差并重归一化概率分布。";

    // ① Diverging Logit Residual Waterfall
    $("inspLogitTotal").textContent = `z_fused = ${s.zFused.toFixed(2)}`;
    const maxAbs = Math.max(
      1.6,
      Math.abs(s.effT),
      Math.abs(s.effS),
      Math.abs(s.effR)
    );
    const wfItems = [
      { key: "T", label: `${tr.genre_slot} 题材`, eff: s.effT, raw: s.rawT, w: state.weights.T, color: "var(--mod-t)" },
      { key: "S", label: `${tr.style_slot} 风格`, eff: s.effS, raw: s.rawS, w: state.weights.S, color: "var(--mod-s)" },
      { key: "R", label: "R_deai 去味", eff: s.effR, raw: s.rawR, w: state.weights.R, color: "var(--mod-r)" },
    ];

    const wfHtml =
      `<div class="wf-base-row"><span>C0 冻结底盘基准 Logit</span><strong class="mono">${s.zC0.toFixed(2)}</strong></div>` +
      wfItems
        .map((item) => {
          const pct = Math.min(49, (Math.abs(item.eff) / maxAbs) * 48);
          const left = item.eff >= 0 ? 50 : 50 - pct;
          const barColor = item.eff >= 0 ? item.color : "var(--err)";
          const valCls = item.eff >= 0 ? "pos" : "neg";
          return (
            `<div class="wf-row" title="原始残差 Δ=${fmtSigned(item.raw)} × 权重 w=${item.w.toFixed(2)} = ${fmtSigned(item.eff)}">` +
            `<span class="wf-label"><i class="dot" style="background:${item.color}"></i>${escapeHtml(item.label)}</span>` +
            `<div class="wf-track"><div class="wf-zero"></div><div class="wf-bar" style="left:${left.toFixed(2)}%;width:${Math.max(1.5, pct).toFixed(2)}%;background:${barColor}"></div></div>` +
            `<span class="mono wf-val ${valCls}">${fmtSigned(item.eff)}</span>` +
            `</div>`
          );
        })
        .join("") +
      `<div class="wf-base-row" style="margin-top:6px;margin-bottom:0"><span>三轴净残差合计 (Σ w·Δ)</span><strong class="mono">${fmtSigned(s.effT + s.effS + s.effR)} → z = ${s.zFused.toFixed(2)}</strong></div>`;
    $("waterfallChart").innerHTML = wfHtml;

    // ② Top-5 Candidate Probability Comparison
    const tagLabels = {
      ai_cliche: "AI套词被抑制",
      ai_prep: "清单介词被抑制",
      domain_leak: "跨界串词被拦截",
    };

    const candHtml = s.rankedCandidates
      .slice(0, 5)
      .map((c) => {
        const pf = (c.p_fused * 100).toFixed(1);
        const pc = (c.p_c0 * 100).toFixed(1);
        const dp = c.delta_p * 100;
        const dpStr = `${dp >= 0 ? "+" : ""}${dp.toFixed(1)}%`;
        const dpCls = dp >= 0.05 ? "up" : dp <= -0.05 ? "down" : "muted";
        let tagBadge = "";
        if (c.isWinner) {
          tagBadge = `<span class="cand-tag selected-chip">当前选中</span>`;
        } else if (c.tag && tagLabels[c.tag]) {
          tagBadge = `<span class="cand-tag ${escapeHtml(c.tag)}">${tagLabels[c.tag]}</span>`;
        }
        return (
          `<div class="cand-row${c.isWinner ? " winner" : ""}">` +
          `<div class="cand-top">` +
          `<span class="cand-word-wrap"><span class="cand-word">${escapeHtml(c.token)}</span>${tagBadge}</span>` +
          `<span class="mono cand-nums"><strong>${pf}%</strong> <span class="muted">vs ${pc}%</span> <span class="cand-delta ${dpCls}">${dpStr}</span></span>` +
          `</div>` +
          `<div class="dual-bar-wrap">` +
          `<div class="bar-line"><div class="bar-fill-fused" style="width:${clamp(c.p_fused * 100, 1, 100).toFixed(1)}%"></div></div>` +
          `<div class="bar-line"><div class="bar-fill-c0" style="width:${clamp(c.p_c0 * 100, 1, 100).toFixed(1)}%"></div></div>` +
          `</div>` +
          `</div>`
        );
      })
      .join("");
    $("candidatesList").innerHTML = candHtml;

    // ③ Entropy & Weight Snapshot
    $("inspTempTag").textContent = `T = ${tr.temperature.toFixed(2)}`;
    const dEnt = s.entCur - s.entC0;
    const entSign = dEnt <= 0 ? `↓ ${Math.abs(dEnt).toFixed(2)} (更笃定)` : `↑ ${dEnt.toFixed(2)} (更发散)`;
    $("entropyGrid").innerHTML =
      `<div class="ent-card"><span>融合局部熵 H</span><strong>${s.entCur.toFixed(2)} b</strong><small>纯 C0: ${s.entC0.toFixed(2)} b (${entSign})</small></div>` +
      `<div class="ent-card"><span>Top-1 置信边际</span><strong>${(s.margin * 100).toFixed(1)}%</strong><small>p₁ - p₂ 概率领先幅度</small></div>` +
      `<div class="ent-card"><span>权重快照 (T/S/R)</span><strong>${state.weights.T.toFixed(2)}/${state.weights.S.toFixed(2)}/${state.weights.R.toFixed(2)}</strong><small>C0=1.00 · Σw=${(state.weights.T + state.weights.S + state.weights.R).toFixed(2)}</small></div>`;
  }

  // Playback Controls
  function syncPlaybackControls() {
    const total = state.computedTokens.length || 1;
    const idx = state.lockedTokenIdx !== null ? state.lockedTokenIdx : state.activeTokenIdx;
    const scrub = $("playScrubber");
    scrub.max = String(Math.max(0, total - 1));
    scrub.value = String(clamp(idx, 0, total - 1));
    $("scrubberReadout").textContent = `${idx + 1} / ${total}`;
  }

  function startPlayback() {
    if (!state.computedTokens.length) return;
    state.lockedTokenIdx = null;
    updateLockBadge();
    if (state.activeTokenIdx >= state.computedTokens.length - 1) {
      state.activeTokenIdx = 0;
    }
    state.isPlaying = true;
    state.playRevealLimit = state.activeTokenIdx;
    $("playPauseIcon").textContent = "⏸";
    $("playPauseText").textContent = "暂停播放";
    renderTokenCanvas();
    renderInspector();
    syncPlaybackControls();

    const stepMs = Number($("playSpeedSelect").value) || 380;
    clearInterval(state.playTimer);
    state.playTimer = setInterval(() => {
      if (state.activeTokenIdx >= state.computedTokens.length - 1) {
        stopPlayback();
        state.playRevealLimit = Infinity;
        renderTokenCanvas();
        return;
      }
      state.activeTokenIdx += 1;
      state.playRevealLimit = state.activeTokenIdx;
      renderTokenCanvas();
      renderInspector();
      syncPlaybackControls();
    }, stepMs);
  }

  function stopPlayback() {
    state.isPlaying = false;
    clearInterval(state.playTimer);
    state.playTimer = null;
    $("playPauseIcon").textContent = "▶";
    $("playPauseText").textContent = "逐字播放";
  }

  function stepToken(delta) {
    stopPlayback();
    state.playRevealLimit = Infinity;
    const total = state.computedTokens.length;
    if (!total) return;
    const cur = state.lockedTokenIdx !== null ? state.lockedTokenIdx : state.activeTokenIdx;
    const next = clamp(cur + delta, 0, total - 1);
    state.activeTokenIdx = next;
    if (state.lockedTokenIdx !== null) state.lockedTokenIdx = next;
    renderTokenCanvas();
    renderInspector();
    syncPlaybackControls();
  }

  function jumpToNextFlip() {
    const flipped = state.computedTokens.filter((t) => t.isFlippedFromDefault);
    if (!flipped.length) {
      showToast("当前权重下暂无相对默认选词的翻转位置，试试拖动 w_R / w_T / w_S 滑块！", "info");
      return;
    }
    stopPlayback();
    state.playRevealLimit = Infinity;
    state.lastFlipJumpPtr = (state.lastFlipJumpPtr + 1) % flipped.length;
    const target = flipped[state.lastFlipJumpPtr];
    state.activeTokenIdx = target.index;
    state.lockedTokenIdx = target.index;
    updateLockBadge();
    renderTokenCanvas();
    renderInspector();
    syncPlaybackControls();
    const domEl = $("tokenCanvas").querySelector(`.tok[data-tok-idx="${target.index}"]`);
    if (domEl) domEl.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  // ======================== TAB 2: ABLATION & BLIND EVAL ========================
  function getActiveBlindItem() {
    if (!state.blindPack) return null;
    const items = Array.isArray(state.blindPack.items) && state.blindPack.items.length
      ? state.blindPack.items
      : [{ blind_item_id: state.blindPack.blind_item_id || "BLIND_01", title: state.blindPack.title, prompt_skeleton: state.blindPack.prompt_skeleton, candidates: state.blindPack.candidates || [] }];
    return items[clamp(state.blindItemIdx, 0, items.length - 1)];
  }

  function isItemFullyRated(itemIdx) {
    if (!state.blindPack || !Array.isArray(state.blindPack.items)) return false;
    const it = state.blindPack.items[itemIdx];
    const rMap = state.ratingsByItem[itemIdx];
    if (!it || !rMap || !it.candidates.length) return false;
    return it.candidates.every((_, ci) => {
      const r = rMap[ci];
      return r && RATING_DIMS.every((d) => Number(r.scores[d.key]) >= 1 && Number(r.scores[d.key]) <= 5);
    });
  }

  function selectBlindItem(idx) {
    if (!state.blindPack || !Array.isArray(state.blindPack.items) || !state.blindPack.items.length) return;
    const clamped = clamp(idx, 0, state.blindPack.items.length - 1);
    state.blindItemIdx = clamped;
    const item = state.blindPack.items[clamped];
    state.blindPack.blind_item_id = item.blind_item_id;
    state.blindPack.prompt_skeleton = item.prompt_skeleton;
    state.blindPack.candidates = item.candidates;
    state.blindOrder = state.blindOrdersByItem[clamped] || item.candidates.map((_, i) => i);
    state.ratings = state.ratingsByItem[clamped] || {};
    renderAblationTab();
  }

  function renderBlindPager() {
    const bar = $("blindPagerBar");
    if (!bar || !state.blindPack) return;
    const items = Array.isArray(state.blindPack.items) ? state.blindPack.items : [];
    if (items.length <= 1) {
      bar.classList.add("hidden");
      return;
    }
    bar.classList.remove("hidden");
    const sel = $("blindItemSelect");
    if (sel) {
      sel.innerHTML = items
        .map((it, i) => {
          const done = isItemFullyRated(i);
          const mark = done ? "✓ " : "○ ";
          return `<option value="${i}"${i === state.blindItemIdx ? " selected" : ""}>${mark}第 ${i + 1}/${items.length} 题 · ${escapeHtml(it.blind_item_id)}${it.target_combo ? " · " + escapeHtml(it.target_combo) : ""}</option>`;
        })
        .join("");
    }
    const prevBtn = $("blindPrevItemBtn");
    const nextBtn = $("blindNextItemBtn");
    if (prevBtn) prevBtn.disabled = state.blindItemIdx <= 0;
    if (nextBtn) nextBtn.disabled = state.blindItemIdx >= items.length - 1;
    const doneItems = items.filter((_, i) => isItemFullyRated(i)).length;
    const prog = $("blindPackProgressText");
    if (prog) prog.textContent = `整包进度：${doneItems} / ${items.length} 题已评完`;
  }

  function initBlindEvalState(pack, autoBlind = false) {
    const normalized = Array.isArray(pack.items) && pack.items.length ? pack : normalizeBlindPack(pack);
    state.blindPack = normalized;
    state.blindItemIdx = 0;
    state.blindOrdersByItem = {};
    state.ratingsByItem = {};
    normalized.items.forEach((it, itemIdx) => {
      const order = it.candidates.map((_, i) => i);
      if (autoBlind) {
        for (let i = order.length - 1; i > 0; i--) {
          const j = Math.floor(Math.random() * (i + 1));
          [order[i], order[j]] = [order[j], order[i]];
        }
      }
      state.blindOrdersByItem[itemIdx] = order;
      const rMap = {};
      it.candidates.forEach((_, i) => {
        rMap[i] = { scores: {}, note: "" };
      });
      state.ratingsByItem[itemIdx] = rMap;
    });
    state.blindRevealed = false;
    if (autoBlind) state.evalMode = "blind";
    selectBlindItem(0);
  }

  function shuffleBlindOrder() {
    const arr = state.blindPack.candidates.map((_, i) => i);
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    state.blindOrdersByItem[state.blindItemIdx] = arr;
    state.blindOrder = arr;
    state.blindRevealed = false;
  }

  function getOrderedBlindEntries() {
    if (!state.blindPack) return [];
    const cands = state.blindPack.candidates;
    if (state.evalMode === "blind") {
      return state.blindOrder.map((origIdx, pos) => ({
        origIdx,
        blindLabel: GREEK_LABELS[pos] || `方案 ${pos + 1}`,
        cand: cands[origIdx],
      }));
    }
    return cands.map((cand, origIdx) => ({
      origIdx,
      blindLabel: GREEK_LABELS[origIdx] || `方案 ${origIdx + 1}`,
      cand,
    }));
  }

  function isCandidateFullyRated(origIdx) {
    const r = state.ratings[origIdx];
    if (!r) return false;
    return RATING_DIMS.every((d) => Number(r.scores[d.key]) >= 1 && Number(r.scores[d.key]) <= 5);
  }

  function getCandidateAvgScore(origIdx) {
    const r = state.ratings[origIdx];
    if (!r) return null;
    const vals = RATING_DIMS.map((d) => Number(r.scores[d.key])).filter((v) => v >= 1 && v <= 5);
    if (!vals.length) return null;
    return vals.reduce((a, b) => a + b, 0) / vals.length;
  }

  function updateRatingProgress() {
    if (!state.blindPack) return;
    const total = state.blindPack.candidates.length;
    const done = state.blindPack.candidates.filter((_, i) => isCandidateFullyRated(i)).length;
    $("ratingCompletionText").textContent = `${done} / ${total} 方案已完整评分`;
    $("blindProgressBanner").textContent = `已完成：${done} / ${total}`;
    renderBlindPager();
  }

  function renderAblationTab() {
    const pack = state.blindPack;
    if (!pack) return;
    const activeItem = getActiveBlindItem();
    const isBlind = state.evalMode === "blind" && !state.blindRevealed;
    const itemTag = Array.isArray(pack.items) && pack.items.length > 1
      ? `（第 ${state.blindItemIdx + 1} / ${pack.items.length} 题 · ${activeItem.blind_item_id}）`
      : "";

    $("ablationTitle").textContent = isBlind
      ? `匿名盲评打分台${itemTag}`
      : `${activeItem ? activeItem.title : pack.title}${itemTag}`;

    $("ablationSkeletonBox").innerHTML = `<strong>共享场景骨架：</strong>\n${escapeHtml(pack.prompt_skeleton)}`;
    renderBlindPager();

    // Mode toggle visual state
    $("evalModeToggle").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.evalMode === state.evalMode);
    });
    $("blindStatusBanner").classList.toggle("hidden", !isBlind);
    $("reshuffleBlindBtn").classList.toggle("hidden", state.evalMode !== "blind");
    $("unblindBtn").classList.toggle("hidden", !isBlind);

    renderUnblindSummary();
    renderAblationCards();
    renderFingerprintMetrics();
    updateRatingProgress();
  }

  function renderUnblindSummary() {
    const panel = $("unblindSummaryPanel");
    if (!state.blindRevealed || state.evalMode !== "blind") {
      panel.classList.add("hidden");
      return;
    }
    panel.classList.remove("hidden");
    const entries = getOrderedBlindEntries()
      .map((e) => ({
        ...e,
        avg: getCandidateAvgScore(e.origIdx),
      }))
      .sort((a, b) => (b.avg ?? -1) - (a.avg ?? -1));

    const cards = entries
      .map((e, rank) => {
        const scoreStr = e.avg !== null ? `${e.avg.toFixed(2)} / 5.00` : "未打分";
        return (
          `<div class="reveal-rank-item">` +
          `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">` +
          `<span class="mono muted">#${rank + 1} · ${escapeHtml(e.blindLabel)}</span>` +
          `<strong class="mono" style="color:var(--ok)">${scoreStr}</strong>` +
          `</div>` +
          `<div style="font-weight:700;font-size:14px">${escapeHtml(e.cand.route_name)}</div>` +
          `<div class="muted" style="font-size:11.8px;margin-top:2px">${escapeHtml(e.cand.route_desc)}</div>` +
          `</div>`
        );
      })
      .join("");

    panel.innerHTML =
      `<div class="panel-head" style="margin-bottom:4px">` +
      `<div><span class="section-eyebrow">UNBLINDED RESULT</span><h3>盲评解盲对照榜（按您的主观打分排序）</h3></div>` +
      `<button class="btn btn-ghost btn-xs" id="backToBlindBtn" type="button">重新洗牌并隐藏</button>` +
      `</div>` +
      `<div class="reveal-rank-grid">${cards}</div>`;

    const backBtn = $("backToBlindBtn");
    if (backBtn) {
      backBtn.addEventListener("click", () => {
        shuffleBlindOrder();
        renderAblationTab();
        showToast("已重新随机洗牌并隐藏方法标签。", "info");
      });
    }
  }

  function renderAblationCards() {
    const grid = $("ablationCardsGrid");
    const entries = getOrderedBlindEntries();
    const isBlindHidden = state.evalMode === "blind" && !state.blindRevealed;

    grid.innerHTML = entries
      .map((entry) => {
        const { origIdx, blindLabel, cand } = entry;
        const complete = isCandidateFullyRated(origIdx);
        const avg = getCandidateAvgScore(origIdx);
        const rating = state.ratings[origIdx] || { scores: {}, note: "" };
        const m = cand.metrics || {};

        const heading = isBlindHidden
          ? `<span class="ab-code-pill">${escapeHtml(blindLabel)}</span>`
          : `<span class="ab-code-pill" style="border-color:${ROUTE_COLORS[cand.route_code] || "var(--accent)"};color:${ROUTE_COLORS[cand.route_code] || "var(--accent)"}">${escapeHtml(cand.route_code)}</span><span>${escapeHtml(cand.route_name)}</span>` +
            (state.evalMode === "blind" ? `<span class="muted mono" style="font-size:11.5px">(${escapeHtml(blindLabel)})</span>` : "");

        const subDesc = isBlindHidden
          ? "盲评状态：方法名、训练策略与排序线索已隐藏"
          : cand.route_desc;

        const conjCls = m.conjunction_per_1k >= 16 ? "good" : m.conjunction_per_1k <= 6 ? "bad" : "";
        const prepCls = m.spatial_prep_per_1k <= 3.0 ? "good" : m.spatial_prep_per_1k >= 7.0 ? "bad" : "";
        const clicheCls = m.ai_cliche_count === 0 ? "good" : m.ai_cliche_count >= 3 ? "bad" : "";
        const jsCls = m.js_divergence <= 0.08 ? "good" : m.js_divergence >= 0.18 ? "bad" : "";

        const miniMetricsHtml = isBlindHidden
          ? `<span class="mini-m">字数 ${cand.text.replace(/\s+/g, "").length}</span><span class="mini-m">盲评期间已隐藏量化提示以防锚定偏差</span>`
          : `<span class="mini-m ${conjCls}">连词 ${Number(m.conjunction_per_1k || 0).toFixed(1)}/千字</span>` +
            `<span class="mini-m ${prepCls}">顺着/往/把 ${Number(m.spatial_prep_per_1k || 0).toFixed(1)}</span>` +
            `<span class="mini-m ${clicheCls}">AI套词 ${m.ai_cliche_count ?? "-"}</span>` +
            `<span class="mini-m ${jsCls}">JS散度 ${Number(m.js_divergence || 0).toFixed(3)}</span>`;

        const dimRows = RATING_DIMS.map((d) => {
          const curVal = Number(rating.scores[d.key] || 0);
          const pills = [1, 2, 3, 4, 5]
            .map(
              (n) =>
                `<button type="button" class="rate-pill${curVal === n ? " selected" : ""}" data-orig-idx="${origIdx}" data-dim="${d.key}" data-val="${n}">${n}</button>`
            )
            .join("");
          return `<div class="rate-row"><span class="rate-label">${escapeHtml(d.label)}</span><div class="rate-pills">${pills}</div></div>`;
        }).join("");

        return (
          `<article class="ablation-card${complete ? " rated-complete" : ""}">` +
          `<div class="ab-card-head">` +
          `<div><h3 class="ab-title">${heading}</h3><p class="ab-desc">${escapeHtml(subDesc)}</p></div>` +
          `<span class="ab-avg-score">${avg !== null ? `均分 ${avg.toFixed(2)}` : "待评分"}</span>` +
          `</div>` +
          `<div class="ab-excerpt">${escapeHtml(cand.text)}</div>` +
          `<div class="ab-mini-metrics">${miniMetricsHtml}</div>` +
          `<div class="rating-box">${dimRows}` +
          `<input type="text" class="rate-note-input" data-note-idx="${origIdx}" placeholder="可选简评（如：节奏自然 / 略有AI腔 / 跨题材串词）" value="${escapeHtml(rating.note || "")}" />` +
          `</div>` +
          `</article>`
        );
      })
      .join("");

    grid.querySelectorAll(".rate-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        const oi = Number(btn.dataset.origIdx);
        const dim = btn.dataset.dim;
        const val = Number(btn.dataset.val);
        state.ratings[oi].scores[dim] = val;
        renderAblationCards();
        renderUnblindSummary();
        updateRatingProgress();
      });
    });

    grid.querySelectorAll(".rate-note-input").forEach((inp) => {
      inp.addEventListener("input", () => {
        const oi = Number(inp.dataset.noteIdx);
        state.ratings[oi].note = inp.value;
      });
    });
  }

  function renderFingerprintMetrics() {
    const pack = state.blindPack;
    if (!pack) return;
    const isBlindHidden = state.evalMode === "blind" && !state.blindRevealed;
    const entries = getOrderedBlindEntries();
    const defs = pack.metric_definitions || [];
    const ref = pack.human_reference || {};

    // Toggle containers
    $("metricsChartsGrid").classList.toggle("hidden", state.metricsView !== "charts");
    $("metricsTableWrap").classList.toggle("hidden", state.metricsView !== "table");

    // 1) Pure SVG Small-Multiple Horizontal Bar Charts
    const chartsHtml = defs
      .map((def) => {
        const refVal = ref[def.key];
        const vals = entries.map((e) => Number((e.cand.metrics || {})[def.key] || 0));
        const maxVal = Math.max(def.max || 1, refVal || 0, ...vals, 0.01);

        const w = 360;
        const labelW = isBlindHidden ? 62 : 96;
        const barMaxW = 195;
        const rowH = 26;
        const topPad = 14;
        const h = topPad + entries.length * rowH + 14;

        const refX = refVal !== undefined ? labelW + (refVal / maxVal) * barMaxW : null;

        const rowsSvg = entries
          .map((e, i) => {
            const y = topPad + i * rowH;
            const v = Number((e.cand.metrics || {})[def.key] || 0);
            const bw = Math.max(2, (v / maxVal) * barMaxW);
            const lbl = isBlindHidden ? e.blindLabel : e.cand.route_name;
            const fill = isBlindHidden
              ? BLIND_BAR_COLOR
              : ROUTE_COLORS[e.cand.route_code] || "var(--accent)";
            const valFmt = def.key === "js_divergence" ? v.toFixed(3) : def.key === "ai_cliche_count" ? String(v) : v.toFixed(1);
            return (
              `<text x="${labelW - 8}" y="${y + 15}" text-anchor="end" font-size="11.5" fill="var(--text-2)">${escapeHtml(lbl)}</text>` +
              `<rect x="${labelW}" y="${y + 4}" width="${barMaxW}" height="14" rx="4" fill="var(--bg-subtle)" />` +
              `<rect x="${labelW}" y="${y + 4}" width="${bw.toFixed(1)}" height="14" rx="4" fill="${fill}" fill-opacity="0.88" />` +
              `<text x="${(labelW + bw + 6).toFixed(1)}" y="${y + 15}" font-size="11.5" font-family="var(--font-mono)" fill="var(--text)">${valFmt}${escapeHtml(def.unit)}</text>`
            );
          })
          .join("");

        const refLineSvg =
          refX !== null
            ? `<line x1="${refX.toFixed(1)}" y1="${topPad - 4}" x2="${refX.toFixed(1)}" y2="${h - 8}" stroke="var(--ok)" stroke-width="1.6" stroke-dasharray="4 3" />` +
              `<text x="${Math.min(w - 4, refX + 3).toFixed(1)}" y="10" font-size="9.5" font-family="var(--font-mono)" fill="var(--ok)">真人 ${refVal}</text>`
            : "";

        return (
          `<div class="metric-chart-card">` +
          `<div class="metric-chart-head"><strong>${escapeHtml(def.label)}</strong><span>${def.better === "lower" ? "越低越佳" : "越近基线越佳"}</span></div>` +
          `<p class="metric-hint">${escapeHtml(def.hint || "")}</p>` +
          `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img" aria-label="${escapeHtml(def.label)}对比图">${rowsSvg}${refLineSvg}</svg>` +
          `</div>`
        );
      })
      .join("");
    $("metricsChartsGrid").innerHTML = chartsHtml;

    // 2) Numeric Matrix Table
    const headerCols = defs.map((d) => `<th>${escapeHtml(d.label)}<br><small class="muted">${escapeHtml(d.unit)}</small></th>`).join("");
    const refCells = defs
      .map((d) => {
        const v = ref[d.key];
        return `<td class="mono">${v !== undefined ? (d.key === "js_divergence" ? Number(v).toFixed(3) : v) : "-"}</td>`;
      })
      .join("");
    const bodyRows = entries
      .map((e) => {
        const lbl = isBlindHidden ? e.blindLabel : e.cand.route_name;
        const tds = defs
          .map((d) => {
            const v = (e.cand.metrics || {})[d.key];
            const txt = v === undefined ? "-" : d.key === "js_divergence" ? Number(v).toFixed(3) : d.key === "ai_cliche_count" ? String(v) : Number(v).toFixed(1);
            return `<td class="mono">${txt}</td>`;
          })
          .join("");
        return `<tr><td><strong>${escapeHtml(lbl)}</strong></td>${tds}</tr>`;
      })
      .join("");

    $("metricsTableWrap").innerHTML =
      `<table class="data-table"><thead><tr><th>评测方案</th>${headerCols}</tr></thead>` +
      `<tbody><tr class="ref-row"><td>真人参照基线 (Human Ref)</td>${refCells}</tr>${bodyRows}</tbody></table>`;
  }

  function exportBlindScores() {
    const pack = state.blindPack;
    if (!pack) return;
    const reviewerId = ($("reviewerIdInput").value || "anonymous").trim();
    const entries = getOrderedBlindEntries();
    const PIPELINE_DIM_MAP = {
      human_naturalness: "naturalness",
      genre_fidelity: "genre_fit",
      style_accuracy: "style_distinctiveness",
      skeleton_coherence: "fact_preservation",
    };

    // 汇总整包全部题目的标准评分记录（直接兼容 evaluation/blind_eval_pipeline.py score）
    const allRatings = [];
    const items = Array.isArray(pack.items) && pack.items.length ? pack.items : [{ blind_item_id: pack.blind_item_id || "BLIND_01", candidates: pack.candidates }];
    items.forEach((it, itemIdx) => {
      const rMap = state.ratingsByItem[itemIdx] || {};
      it.candidates.forEach((cand, candIdx) => {
        const r = rMap[candIdx] || { scores: {}, note: "" };
        const mappedScores = {};
        let hasAny = false;
        Object.entries(PIPELINE_DIM_MAP).forEach(([uiKey, pipeKey]) => {
          const val = Number(r.scores[uiKey]);
          if (val >= 1 && val <= 5) {
            mappedScores[pipeKey] = val;
            hasAny = true;
          }
        });
        if (hasAny || items.length === 1) {
          allRatings.push({
            rater_id: reviewerId,
            blind_item_id: it.blind_item_id || `BLIND_${String(itemIdx + 1).padStart(2, "0")}`,
            candidate_id: cand.candidate_id || cand.route_code,
            scores: mappedScores,
            notes: r.note || "",
          });
        }
      });
    });

    const payload = {
      schema_version: "v2.3-blind-eval-scores-1.0",
      exported_at: new Date().toISOString(),
      pack_id: pack.pack_id,
      reviewer_id: reviewerId,
      mode_at_export: state.evalMode,
      unblinded_before_export: state.blindRevealed,
      num_items_in_pack: items.length,
      num_ratings_exported: allRatings.length,
      dimensions: RATING_DIMS,
      ratings: allRatings,
      evaluations: entries.map((e) => {
        const r = state.ratings[e.origIdx] || { scores: {}, note: "" };
        const avg = getCandidateAvgScore(e.origIdx);
        return {
          blind_item_id: pack.blind_item_id || "BLIND_01",
          blind_label: e.blindLabel,
          candidate_id: e.cand.candidate_id || e.cand.route_code,
          route_code: e.cand.route_code,
          route_name: e.cand.route_name,
          scores: { ...r.scores },
          average_score: avg !== null ? Number(avg.toFixed(3)) : null,
          note: r.note || "",
        };
      }),
    };
    const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    downloadJson(`novel_lora_eval_scores_${stamp}.json`, payload);
    showToast(`已导出 ${allRatings.length} 条盲评打分记录（兼容 blind_eval_pipeline.py score）！`, "ok");
  }

  // ======================== TAB 3: ENGINEERING EVIDENCE SVGs ========================
  function renderEvidenceTab() {
    renderC0LossSvg();
    renderC0ManifestFacts();
    renderSystemArchSvg();
    renderVramCompareSvg();
    renderT10IsolationSvg();
  }

  function renderC0LossSvg() {
    const wrap = $("c0LossChartWrap");
    const m = state.c0Metrics;
    if (!wrap || !m) return;

    const evalPts = m.eval_points || [];
    const trainPts = m.train_points || [];

    const W = 720;
    const H = 310;
    const padL = 56;
    const padR = state.showLrOverlay ? 58 : 26;
    const padT = 32;
    const padB = 40;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const maxStep = 76;
    const minY = state.showTrainOverlay ? 2.58 : 2.795;
    const maxY = state.showTrainOverlay ? 3.22 : 2.868;

    const sx = (step) => padL + (step / maxStep) * plotW;
    const sy = (loss) => padT + ((maxY - loss) / (maxY - minY)) * plotH;

    // Horizontal gridlines
    const ticks = state.showTrainOverlay
      ? [2.60, 2.75, 2.90, 3.05, 3.20]
      : [2.80, 2.815, 2.83, 2.845, 2.86];
    const gridSvg = ticks
      .map((tv) => {
        const y = sy(tv);
        return (
          `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--border)" stroke-dasharray="3 3" />` +
          `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" font-family="var(--font-mono)" fill="var(--muted)">${tv.toFixed(3)}</text>`
        );
      })
      .join("");

    const xTicks = [0, 10, 20, 30, 40, 50, 60, 70, 76];
    const xGridSvg = xTicks
      .map((st) => {
        const x = sx(st);
        return (
          `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${H - padB}" stroke="var(--border)" stroke-opacity="0.45" />` +
          `<text x="${x.toFixed(1)}" y="${H - padB + 17}" text-anchor="middle" font-size="11" font-family="var(--font-mono)" fill="var(--muted)">${st}</text>`
        );
      })
      .join("");

    // Train loss polyline (subtle)
    let trainSvg = "";
    if (state.showTrainOverlay && trainPts.length) {
      const ptsStr = trainPts.map((p) => `${sx(p.step).toFixed(1)},${sy(p.train_loss).toFixed(1)}`).join(" ");
      trainSvg = `<polyline fill="none" stroke="var(--mod-c0)" stroke-opacity="0.45" stroke-width="1.6" points="${ptsStr}" />`;
    }

    // Cosine LR overlay (optional right axis)
    let lrSvg = "";
    if (state.showLrOverlay && trainPts.length) {
      const maxLr = 5e-5;
      const lrY = (lr) => padT + ((maxLr - lr) / maxLr) * plotH;
      const ptsStr = trainPts.map((p) => `${sx(p.step).toFixed(1)},${lrY(p.lr).toFixed(1)}`).join(" ");
      lrSvg =
        `<polyline fill="none" stroke="var(--mod-t)" stroke-opacity="0.72" stroke-width="1.5" stroke-dasharray="5 3" points="${ptsStr}" />` +
        `<text x="${W - padR + 6}" y="${padT + 4}" font-size="10" font-family="var(--font-mono)" fill="var(--mod-t)">5e-5</text>` +
        `<text x="${W - padR + 6}" y="${H - padB}" font-size="10" font-family="var(--font-mono)" fill="var(--mod-t)">0</text>`;
    }

    // Eval loss area + main polyline
    const evalCoords = evalPts.map((p) => ({ ...p, x: sx(p.step), y: sy(p.eval_loss) }));
    const evalPoly = evalCoords.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
    const areaPath = evalCoords.length
      ? `M ${evalCoords[0].x.toFixed(1)} ${H - padB} ` +
        evalCoords.map((p) => `L ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(" ") +
        ` L ${evalCoords[evalCoords.length - 1].x.toFixed(1)} ${H - padB} Z`
      : "";

    const evalDots = evalCoords
      .map((p, i) => {
        const isBest = p.step === m.best_step;
        const r = isBest ? 6 : 4.5;
        const labelY = i % 2 === 0 ? p.y - 11 : p.y + 16;
        const prev = i > 0 ? evalCoords[i - 1].eval_loss : null;
        const deltaStr = prev !== null ? (p.eval_loss - prev).toFixed(5) : "基线首测";
        return (
          (isBest
            ? `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="11" fill="var(--ok)" fill-opacity="0.22" />`
            : "") +
          `<circle class="eval-pt" data-step="${p.step}" data-loss="${p.eval_loss.toFixed(5)}" data-delta="${deltaStr}" data-dir="${escapeHtml(p.dir)}" cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${r}" fill="${isBest ? "var(--ok)" : "var(--mod-r)"}" stroke="var(--bg-elev)" stroke-width="2" style="cursor:pointer" />` +
          `<text x="${p.x.toFixed(1)}" y="${labelY.toFixed(1)}" text-anchor="middle" font-size="10.2" font-weight="${isBest ? "800" : "600"}" font-family="var(--font-mono)" fill="${isBest ? "var(--ok)" : "var(--text)"}">${p.eval_loss.toFixed(5)}</text>`
        );
      })
      .join("");

    wrap.innerHTML =
      `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="C0@v1 验证损失 7 连降曲线">` +
      `<defs><linearGradient id="evalGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="var(--mod-r)" stop-opacity="0.22"/><stop offset="100%" stop-color="var(--mod-r)" stop-opacity="0.01"/></linearGradient></defs>` +
      `<text x="${padL}" y="17" font-size="12" font-weight="700" fill="var(--text)">eval_loss 7 连降 (2.85589 → 2.80854, Δ = -0.04735)</text>` +
      `<g font-size="11" fill="var(--muted)">` +
      `<rect x="${W - 250}" y="8" width="10" height="3" fill="var(--mod-r)"/><text x="${W - 236}" y="14">eval_loss</text>` +
      `<rect x="${W - 172}" y="8" width="10" height="3" fill="var(--mod-c0)" fill-opacity="0.65"/><text x="${W - 158}" y="14">train_loss</text>` +
      `<circle cx="${W - 86}" cy="10" r="3.5" fill="var(--ok)"/><text x="${W - 78}" y="14">best_step=70</text>` +
      `</g>` +
      gridSvg +
      xGridSvg +
      `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--border-strong)"/>` +
      `<line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--border-strong)"/>` +
      `<path d="${areaPath}" fill="url(#evalGrad)" />` +
      trainSvg +
      lrSvg +
      `<polyline fill="none" stroke="var(--mod-r)" stroke-width="2.6" stroke-linejoin="round" points="${evalPoly}" />` +
      evalDots +
      `<text x="${(padL + W - padR) / 2}" y="${H - 6}" text-anchor="middle" font-size="11" fill="var(--muted)">Training Update Steps (Total 76 Steps / 2.0 Epochs)</text>` +
      `</svg>` +
      `<div class="svg-tooltip hidden" id="lossTooltip"></div>`;

    const tip = $("lossTooltip");
    wrap.querySelectorAll(".eval-pt").forEach((dot) => {
      dot.addEventListener("mouseenter", () => {
        const rect = wrap.getBoundingClientRect();
        const dotRect = dot.getBoundingClientRect();
        tip.innerHTML =
          `<strong>Step ${dot.dataset.step}</strong> (${escapeHtml(dot.dataset.dir)})<br>` +
          `eval_loss: <span class="mono" style="color:var(--ok)">${dot.dataset.loss}</span><br>` +
          `单步变化 Δ: <span class="mono">${dot.dataset.delta}</span>`;
        tip.classList.remove("hidden");
        const left = clamp(dotRect.left - rect.left - 55, 8, rect.width - 175);
        const top = Math.max(8, dotRect.top - rect.top - 66);
        tip.style.left = `${left}px`;
        tip.style.top = `${top}px`;
      });
      dot.addEventListener("mouseleave", () => {
        tip.classList.add("hidden");
      });
    });
  }

  function renderC0ManifestFacts() {
    const box = $("c0ManifestFacts");
    const m = state.c0Metrics;
    if (!box || !m) return;
    box.innerHTML =
      `<div>` +
      `<span class="section-eyebrow">MANIFEST VERIFIED</span>` +
      `<h3 style="margin:3px 0 8px">${escapeHtml(m.adapter_id)} 实测档案</h3>` +
      `<div class="fact-list">` +
      `<div class="fact-box"><span>最优验证步</span><strong>Step ${m.best_step} / ${m.total_steps}</strong></div>` +
      `<div class="fact-box"><span>最优 eval_loss</span><strong style="color:var(--ok)">${m.best_eval_loss}</strong></div>` +
      `<div class="fact-box"><span>最终 train_loss</span><strong>${m.final_train_loss}</strong></div>` +
      `<div class="fact-box"><span>LoRA 规格</span><strong>r=${m.rank} · α=${m.alpha}</strong></div>` +
      `<div class="fact-box"><span>序列上限</span><strong>${m.max_seq_length} tok</strong></div>` +
      `<div class="fact-box"><span>学习率</span><strong>${m.lr}</strong></div>` +
      `<div class="fact-box"><span>权重指纹 SHA1</span><strong>${escapeHtml(m.best_adapter_sha1)}</strong></div>` +
      `<div class="fact-box"><span>底座修订</span><strong>${escapeHtml(m.base_revision)}</strong></div>` +
      `</div>` +
      `</div>` +
      `<div style="font-size:12px;color:var(--muted);border-top:1px solid var(--border);padding-top:9px">` +
      `校验状态：<strong style="color:var(--ok)">manifest_validator.py PASS</strong> · 7 连降零回弹，作为冻结底盘锁死 SHA-256 供 T / S / R_deai 三轴独立叠加。` +
      `</div>`;
  }

  function renderSystemArchSvg() {
    const wrap = $("systemArchSvgWrap");
    if (!wrap) return;
    wrap.innerHTML = `
      <svg viewBox="0 0 1080 286" width="100%" style="min-width:760px" role="img" aria-label="Novel-LoRA 三轴正交模块化系统架构图">
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--muted)" />
          </marker>
        </defs>

        <!-- Layer 0: T10 Upstream -->
        <rect x="14" y="42" width="175" height="200" rx="12" fill="var(--bg-elev)" stroke="var(--border-strong)" stroke-width="1.3"/>
        <text x="101" y="66" text-anchor="middle" font-size="11" font-family="var(--font-mono)" font-weight="700" fill="var(--accent)">LAYER 0 · T10</text>
        <text x="101" y="86" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--text)">上游物理隔离剧场</text>
        <rect x="28" y="102" width="147" height="36" rx="7" fill="var(--bg-subtle)" stroke="var(--border)"/>
        <text x="101" y="124" text-anchor="middle" font-size="11.5" fill="var(--text-2)">分角色独立空白窗口</text>
        <rect x="28" y="148" width="147" height="36" rx="7" fill="var(--bg-subtle)" stroke="var(--border)"/>
        <text x="101" y="170" text-anchor="middle" font-size="11.5" fill="var(--text-2)">共享事实账本 · 0 串台</text>
        <rect x="28" y="194" width="147" height="34" rx="7" fill="var(--ok-soft)" stroke="var(--ok)"/>
        <text x="101" y="215" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--ok)">输出中性骨架 / 微块</text>

        <line x1="189" y1="142" x2="225" y2="142" stroke="var(--muted)" stroke-width="1.6" marker-end="url(#arrow)"/>

        <!-- Layer 1: Frozen Base + C0 -->
        <rect x="228" y="42" width="195" height="200" rx="12" fill="var(--bg-elev)" stroke="var(--mod-c0)" stroke-width="1.5"/>
        <text x="325" y="66" text-anchor="middle" font-size="11" font-family="var(--font-mono)" font-weight="700" fill="var(--mod-c0)">LAYER 1 · FROZEN BASE</text>
        <text x="325" y="86" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--text)">冻结底座 + 公共底盘</text>
        <rect x="242" y="102" width="167" height="50" rx="8" fill="var(--bg-subtle)" stroke="var(--border)"/>
        <text x="325" y="123" text-anchor="middle" font-size="12" font-weight="700" fill="var(--text)">Qwen3-8B-Base</text>
        <text x="325" y="141" text-anchor="middle" font-size="10.5" font-family="var(--font-mono)" fill="var(--muted)">NF4 训练 / GGUF Q4_K_M</text>
        <rect x="242" y="164" width="167" height="62" rx="8" fill="var(--mod-c0-soft)" stroke="var(--mod-c0)"/>
        <text x="325" y="185" text-anchor="middle" font-size="12.5" font-weight="800" fill="var(--mod-c0)">C0@v1 (r=16, 冻结)</text>
        <text x="325" y="203" text-anchor="middle" font-size="10.5" fill="var(--text-2)">公共中文语感 &amp; 骨架服从</text>
        <text x="325" y="218" text-anchor="middle" font-size="10" font-family="var(--font-mono)" fill="var(--muted)">SHA-256 零漂移校验</text>

        <line x1="423" y1="142" x2="459" y2="142" stroke="var(--muted)" stroke-width="1.6" marker-end="url(#arrow)"/>

        <!-- Layer 2: Three Orthogonal LoRA Axes -->
        <rect x="462" y="18" width="248" height="248" rx="12" fill="var(--bg-elev)" stroke="var(--border-strong)" stroke-width="1.3"/>
        <text x="586" y="40" text-anchor="middle" font-size="11" font-family="var(--font-mono)" font-weight="700" fill="var(--text-2)">LAYER 2 · THREE ORTHOGONAL AXES</text>

        <!-- Axis T -->
        <rect x="478" y="54" width="216" height="58" rx="9" fill="var(--mod-t-soft)" stroke="var(--mod-t)"/>
        <text x="490" y="75" font-size="12" font-weight="800" fill="var(--mod-t)">Axis T · 题材轴 (r=8, w≈0.45)</text>
        <text x="490" y="96" font-size="11" fill="var(--text-2)">T1 西方奇幻 ∥ T2 东方仙侠 (互斥)</text>

        <!-- Axis S -->
        <rect x="478" y="124" width="216" height="58" rx="9" fill="var(--mod-s1-soft)" stroke="var(--mod-s1)"/>
        <text x="490" y="145" font-size="12" font-weight="800" fill="var(--mod-s1)">Axis S · 风格轴 (r=4/8, w≈0.35)</text>
        <text x="490" y="166" font-size="11" fill="var(--text-2)">S1 日轻轻快 ∥ S2 冷峻克制 (T2×S1 封存)</text>

        <!-- Axis R -->
        <rect x="478" y="194" width="216" height="58" rx="9" fill="var(--mod-r-soft)" stroke="var(--mod-r)"/>
        <text x="490" y="215" font-size="12" font-weight="800" fill="var(--mod-r)">Axis R · 任务轴 (r=8, w≈0.75)</text>
        <text x="490" y="236" font-size="11" fill="var(--text-2)">R_deai 双病灶去AI味微块重铸</text>

        <line x1="710" y1="96" x2="746" y2="96" stroke="var(--muted)" stroke-width="1.6" marker-end="url(#arrow)"/>
        <line x1="710" y1="190" x2="746" y2="190" stroke="var(--muted)" stroke-width="1.6" marker-end="url(#arrow)"/>

        <!-- Layer 3: Dual Track Inference -->
        <rect x="749" y="26" width="166" height="106" rx="11" fill="var(--bg-elev)" stroke="var(--mod-t)" stroke-width="1.3"/>
        <text x="832" y="48" text-anchor="middle" font-size="11" font-family="var(--font-mono)" font-weight="700" fill="var(--mod-t)">TRACK A · 做法 A</text>
        <text x="832" y="68" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--text)">权重空间热插拔</text>
        <text x="832" y="89" text-anchor="middle" font-size="11" fill="var(--muted)">llama.cpp GGUF 叠权</text>
        <text x="832" y="107" text-anchor="middle" font-size="10.5" font-family="var(--font-mono)" fill="var(--text-2)">RTX 4060 ~5.7 GB</text>

        <rect x="749" y="150" width="166" height="108" rx="11" fill="var(--bg-elev)" stroke="var(--flip-accent)" stroke-width="1.4"/>
        <text x="832" y="172" text-anchor="middle" font-size="11" font-family="var(--font-mono)" font-weight="700" fill="var(--flip-accent)">TRACK B · 做法 B</text>
        <text x="832" y="192" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--text)">逐词 Logits 融合</text>
        <text x="832" y="213" text-anchor="middle" font-size="10.5" font-family="var(--font-mono)" fill="var(--text-2)">z = z_C0 + Σ w_i·Δ_i</text>
        <text x="832" y="233" text-anchor="middle" font-size="11" fill="var(--muted)">全链路可解释性 Trace</text>

        <line x1="915" y1="80" x2="942" y2="122" stroke="var(--muted)" stroke-width="1.5" marker-end="url(#arrow)"/>
        <line x1="915" y1="204" x2="942" y2="162" stroke="var(--muted)" stroke-width="1.5" marker-end="url(#arrow)"/>

        <!-- Layer 4: Guardrails -->
        <rect x="945" y="56" width="122" height="172" rx="12" fill="var(--ok-soft)" stroke="var(--ok)" stroke-width="1.4"/>
        <text x="1006" y="82" text-anchor="middle" font-size="11" font-family="var(--font-mono)" font-weight="700" fill="var(--ok)">GATE · 护栏</text>
        <text x="1006" y="106" text-anchor="middle" font-size="12" font-weight="700" fill="var(--text)">7 项指纹体检</text>
        <text x="1006" y="130" text-anchor="middle" font-size="11" fill="var(--text-2)">叙事故障探针</text>
        <text x="1006" y="154" text-anchor="middle" font-size="11" fill="var(--text-2)">Best-of-2</text>
        <text x="1006" y="176" text-anchor="middle" font-size="11" fill="var(--text-2)">纯事实裁判</text>
        <text x="1006" y="206" text-anchor="middle" font-size="10" font-family="var(--font-mono)" fill="var(--ok)">Σw ≤ 1.80</text>
      </svg>`;
  }

  function renderVramCompareSvg() {
    const wrap = $("vramCompareSvg");
    if (!wrap) return;
    // Scale: 0 .. 17 GB across 360px
    const sx = (gb) => 122 + (gb / 17.5) * 350;
    const t4LimitX = sx(15.0);
    wrap.innerHTML = `
      <svg viewBox="0 0 510 132" width="100%" role="img" aria-label="ChunkedLMHeadTrainer 显存峰值对比">
        <text x="122" y="16" font-size="11" font-weight="700" fill="var(--text)">Kaggle T4 (15.0 GB) · max_seq_length=3072 · V=151,669</text>

        <!-- Row 1: Standard Trainer -->
        <text x="114" y="54" text-anchor="end" font-size="11.5" font-weight="600" fill="var(--text-2)">标准 Trainer</text>
        <rect x="122" y="38" width="${(sx(6.4) - 122).toFixed(1)}" height="24" rx="4" fill="var(--mod-c0)" fill-opacity="0.72"/>
        <rect x="${sx(6.4).toFixed(1)}" y="38" width="${(sx(12.2) - sx(6.4)).toFixed(1)}" height="24" fill="var(--mod-t)" fill-opacity="0.75"/>
        <rect x="${sx(12.2).toFixed(1)}" y="38" width="${(sx(15.9) - sx(12.2)).toFixed(1)}" height="24" rx="4" fill="var(--err)" fill-opacity="0.88"/>
        <text x="${(sx(15.9) + 5).toFixed(1)}" y="54" font-size="11" font-family="var(--font-mono)" font-weight="700" fill="var(--err)">~15.9 GB OOM</text>

        <!-- Row 2: ChunkedLMHeadTrainer -->
        <text x="114" y="96" text-anchor="end" font-size="11.5" font-weight="700" fill="var(--ok)">ChunkedLMHead</text>
        <rect x="122" y="80" width="${(sx(6.4) - 122).toFixed(1)}" height="24" rx="4" fill="var(--mod-c0)" fill-opacity="0.78"/>
        <rect x="${sx(6.4).toFixed(1)}" y="80" width="${(sx(10.15) - sx(6.4)).toFixed(1)}" height="24" fill="var(--mod-t)" fill-opacity="0.78"/>
        <rect x="${sx(10.15).toFixed(1)}" y="80" width="${(sx(10.44) - sx(10.15)).toFixed(1)}" height="24" rx="3" fill="var(--ok)"/>
        <text x="${(sx(10.44) + 6).toFixed(1)}" y="96" font-size="11.5" font-family="var(--font-mono)" font-weight="800" fill="var(--ok)">10.44 GB PASS</text>

        <!-- T4 15GB ceiling line -->
        <line x1="${t4LimitX.toFixed(1)}" y1="24" x2="${t4LimitX.toFixed(1)}" y2="112" stroke="var(--err)" stroke-width="1.5" stroke-dasharray="4 3"/>
        <text x="${(t4LimitX - 4).toFixed(1)}" y="124" text-anchor="end" font-size="10" font-family="var(--font-mono)" fill="var(--err)">T4 15.0 GB 显存红线</text>

        <!-- Legend -->
        <rect x="122" y="116" width="9" height="9" rx="2" fill="var(--mod-c0)"/><text x="135" y="124" font-size="10" fill="var(--muted)">4-bit底座+LoRA</text>
        <rect x="220" y="116" width="9" height="9" rx="2" fill="var(--mod-t)"/><text x="233" y="124" font-size="10" fill="var(--muted)">激活+8bit优化器</text>
        <rect x="318" y="116" width="9" height="9" rx="2" fill="var(--err)"/><text x="331" y="124" font-size="10" fill="var(--muted)">全量Logits 3.5+GB</text>
      </svg>`;
  }

  function renderT10IsolationSvg() {
    const wrap = $("t10IsolationSvg");
    if (!wrap) return;
    wrap.innerHTML = `
      <svg viewBox="0 0 510 138" width="100%" role="img" aria-label="T10 上下文物理隔离对比图">
        <!-- Left: Shared Window -->
        <rect x="6" y="10" width="224" height="118" rx="9" fill="var(--bg-elev)" stroke="var(--err)" stroke-opacity="0.6"/>
        <text x="118" y="29" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--err)">单窗全知扮演（易泄密）</text>
        <rect x="20" y="40" width="196" height="32" rx="6" fill="var(--err-soft)"/>
        <text x="118" y="60" text-anchor="middle" font-size="11" fill="var(--text)">[公共场景 + 甲方底牌 + 乙方底牌]</text>
        <text x="118" y="92" text-anchor="middle" font-size="10.5" fill="var(--muted)">共享同一 KV-Cache 历史</text>
        <text x="118" y="112" text-anchor="middle" font-size="11" font-weight="700" fill="var(--err)">✗ 上帝视角偷看 → 跨角色机密泄露</text>

        <!-- Right: T10 Physical Isolation -->
        <rect x="246" y="10" width="258" height="118" rx="9" fill="var(--bg-elev)" stroke="var(--ok)" stroke-opacity="0.75"/>
        <text x="375" y="29" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--ok)">T10 物理清空多窗隔离（0 泄密）</text>
        <rect x="258" y="40" width="110" height="44" rx="6" fill="var(--mod-c0-soft)" stroke="var(--mod-c0)"/>
        <text x="313" y="58" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--mod-c0)">空白窗 A (使者)</text>
        <text x="313" y="74" text-anchor="middle" font-size="9.5" fill="var(--text-2)">公共台词 + 仅甲底牌</text>

        <line x1="375" y1="40" x2="375" y2="86" stroke="var(--ok)" stroke-width="2" stroke-dasharray="3 2"/>

        <rect x="382" y="40" width="110" height="44" rx="6" fill="var(--mod-t-soft)" stroke="var(--mod-t)"/>
        <text x="437" y="58" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--mod-t)">空白窗 B (骑士)</text>
        <text x="437" y="74" text-anchor="middle" font-size="9.5" fill="var(--text-2)">公共台词 + 仅乙底牌</text>

        <text x="375" y="110" text-anchor="middle" font-size="11" font-weight="700" fill="var(--ok)">✓ 仅交换共享台词账本 · 4 轮 0 泄密</text>
      </svg>`;
  }

  // ======================== JSON FILE IMPORTER ========================
  function handleJsonTextImport(text, filename, preferredType = "auto") {
    let parsed;
    try {
      parsed = JSON.parse(text);
    } catch (err) {
      showToast(`JSON 解析失败：${err.message}`, "err");
      return;
    }

    const looksLikeTrace =
      preferredType === "trace" ||
      Boolean(parsed.trace_schema_version) ||
      Array.isArray(parsed.traces) ||
      Array.isArray(parsed.tokens) ||
      Array.isArray(parsed.steps);

    const looksLikeBlind =
      preferredType === "blind" ||
      Boolean(parsed.eval_pack_version) ||
      (Array.isArray(parsed.items) && parsed.items.some((it) => Array.isArray(it.candidates))) ||
      (Array.isArray(parsed.candidates) && parsed.candidates.some((c) => typeof c.text === "string"));

    if (looksLikeTrace && preferredType !== "blind") {
      const list = Array.isArray(parsed.traces) ? parsed.traces : [parsed];
      const normalized = list
        .map((tr, i) => normalizeTraceObject({ ...tr, imported: true }, i))
        .filter((tr) => tr.tokens.length > 0);
      if (!normalized.length) {
        showToast("未在 Trace JSON 中找到有效 tokens 数组。", "err");
        return;
      }
      const startIdx = state.traces.length;
      state.traces = [...state.traces, ...normalized];
      setGlobalMode(`已导入真实 Trace · ${filename}`, true);
      switchTab("tab-replay");
      selectTrace(startIdx);
      showToast(`成功导入 ${normalized.length} 组逐字 Trace (${filename})`, "ok");
      return;
    }

    if (looksLikeBlind) {
      const pack = normalizeBlindPack(parsed);
      if (!pack.candidates.length) {
        showToast("未在盲评包 JSON 中找到 candidates 列表。", "err");
        return;
      }
      setGlobalMode(`已导入盲评包 · ${filename}`, true);
      switchTab("tab-ablation");
      initBlindEvalState(pack, true);
      const itemCount = Array.isArray(pack.items) ? pack.items.length : 1;
      showToast(
        itemCount > 1
          ? `已导入 ${itemCount} 题 × ${pack.candidates.length} 路盲评包并自动进入真·盲评模式！`
          : `已导入 ${pack.candidates.length} 路盲评包并自动进入真·盲评模式！`,
        "ok"
      );
      return;
    }

    showToast("无法识别的 JSON 格式，请点击右上角 Schema 查看标准字段规范。", "err");
  }

  function readFileAsJson(file, preferredType = "auto") {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => handleJsonTextImport(String(reader.result || ""), file.name, preferredType);
    reader.onerror = () => showToast("读取文件失败。", "err");
    reader.readAsText(file, "utf-8");
  }

  function setGlobalMode(label, imported) {
    state.dataSourceLabel = label;
    state.isImportedData = imported;
    $("globalModeText").textContent = label;
    $("globalModeBadge").classList.toggle("imported", imported);
  }

  // ======================== NAVIGATION & THEME ========================
  function switchTab(tabId) {
    state.activeTab = tabId;
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const on = b.dataset.tab === tabId;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === tabId);
    });
    if (tabId !== "tab-replay") stopPlayback();
  }

  function applyTheme(theme) {
    state.theme = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", state.theme);
    $("themeIcon").textContent = state.theme === "dark" ? "☀" : "☾";
    $("themeLabel").textContent = state.theme === "dark" ? "亮色" : "暗色";
    try {
      localStorage.setItem("novel_lora_theme", state.theme);
    } catch (_) {
      /* ignore storage restrictions */
    }
  }

  // ======================== EVENT WIRING ========================
  function bindEvents() {
    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    // Theme toggle
    $("themeToggleBtn").addEventListener("click", () => {
      applyTheme(state.theme === "dark" ? "light" : "dark");
    });

    // Global JSON input
    $("globalJsonInput").addEventListener("change", (e) => {
      readFileAsJson(e.target.files[0], "auto");
      e.target.value = "";
    });

    // Schema modal
    $("openSchemaBtn").addEventListener("click", () => $("schemaModal").classList.remove("hidden"));
    $("closeSchemaBtn").addEventListener("click", () => $("schemaModal").classList.add("hidden"));
    $("schemaModal").addEventListener("click", (e) => {
      if (e.target === $("schemaModal")) $("schemaModal").classList.add("hidden");
    });

    // Tab 1: Drag & drop / click import
    const dz = $("traceDropzone");
    const traceInput = $("traceFileInput");
    dz.addEventListener("click", () => traceInput.click());
    traceInput.addEventListener("change", (e) => {
      readFileAsJson(e.target.files[0], "trace");
      e.target.value = "";
    });
    ["dragenter", "dragover"].forEach((ev) => {
      dz.addEventListener(ev, (e) => {
        e.preventDefault();
        dz.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      dz.addEventListener(ev, (e) => {
        e.preventDefault();
        dz.classList.remove("dragover");
      });
    });
    dz.addEventListener("drop", (e) => {
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      readFileAsJson(file, "trace");
    });

    // Tab 1: Module filters
    $("moduleFilters").querySelectorAll(".filter-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        state.moduleFilter = chip.dataset.filter;
        $("moduleFilters").querySelectorAll(".filter-chip").forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        renderTokenCanvas();
      });
    });

    // Tab 1: Playback
    $("playPauseBtn").addEventListener("click", () => {
      if (state.isPlaying) {
        stopPlayback();
        state.playRevealLimit = Infinity;
        renderTokenCanvas();
      } else {
        startPlayback();
      }
    });
    $("prevTokenBtn").addEventListener("click", () => stepToken(-1));
    $("nextTokenBtn").addEventListener("click", () => stepToken(1));
    $("resetPlayBtn").addEventListener("click", () => {
      stopPlayback();
      state.activeTokenIdx = 0;
      state.lockedTokenIdx = null;
      state.playRevealLimit = Infinity;
      updateLockBadge();
      renderTokenCanvas();
      renderInspector();
      syncPlaybackControls();
    });
    $("playSpeedSelect").addEventListener("change", () => {
      if (state.isPlaying) startPlayback();
    });
    $("playScrubber").addEventListener("input", (e) => {
      stopPlayback();
      const idx = Number(e.target.value);
      state.activeTokenIdx = idx;
      state.playRevealLimit = Infinity;
      if (state.lockedTokenIdx !== null) state.lockedTokenIdx = idx;
      renderTokenCanvas();
      renderInspector();
      syncPlaybackControls();
    });

    // Tab 1: Lambda sliders
    const onSlider = () => {
      state.weights.T = Number($("sliderWT").value);
      state.weights.S = Number($("sliderWS").value);
      state.weights.R = Number($("sliderWR").value);
      syncSliderInputs();
      recomputeActiveTrace();
    };
    $("sliderWT").addEventListener("input", onSlider);
    $("sliderWS").addEventListener("input", onSlider);
    $("sliderWR").addEventListener("input", onSlider);

    $("liveReplaceToggle").addEventListener("change", (e) => {
      state.liveReplace = e.target.checked;
      renderTokenCanvas();
    });

    $("jumpFlipBtn").addEventListener("click", jumpToNextFlip);

    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tr = getActiveTrace();
        const def = tr ? tr.default_weights : { T: 0.45, S: 0.35, R: 0.75 };
        const p = btn.dataset.preset;
        if (p === "default") state.weights = { C0: 1.0, T: def.T, S: def.S, R: def.R };
        else if (p === "pure_c0") state.weights = { C0: 1.0, T: 0, S: 0, R: 0 };
        else if (p === "no_deai") state.weights = { C0: 1.0, T: def.T, S: def.S, R: 0 };
        else if (p === "no_style") state.weights = { C0: 1.0, T: def.T, S: 0, R: def.R };
        else if (p === "strong_style") state.weights = { C0: 1.0, T: def.T, S: 1.15, R: def.R };
        state.lastFlipJumpPtr = -1;
        syncSliderInputs();
        recomputeActiveTrace();
      });
    });

    // Tab 2: Blind eval mode & actions
    $("evalModeToggle").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.evalMode;
        if (mode === state.evalMode) return;
        state.evalMode = mode;
        state.blindRevealed = false;
        if (mode === "blind") {
          shuffleBlindOrder();
          showToast("已切换至真·盲评模式：方法名已彻底隐藏并随机洗牌。", "info");
        }
        renderAblationTab();
      });
    });

    $("reshuffleBlindBtn").addEventListener("click", () => {
      shuffleBlindOrder();
      renderAblationTab();
      showToast("已重新洗牌方案 α–ε 顺序。", "info");
    });

    $("unblindBtn").addEventListener("click", () => {
      state.blindRevealed = true;
      renderAblationTab();
      showToast("已揭晓盲评对照映射与主观打分榜！", "ok");
    });

    $("blindFileInput").addEventListener("change", (e) => {
      readFileAsJson(e.target.files[0], "blind");
      e.target.value = "";
    });

    $("downloadSampleBlindBtn").addEventListener("click", () => {
      if (state.blindPack) {
        downloadJson("sample_blind_eval_pack.json", state.blindPack);
        showToast("已下载样例盲评包 JSON。", "ok");
      }
    });

    $("resetScoresBtn").addEventListener("click", () => {
      Object.keys(state.ratings).forEach((k) => {
        state.ratings[k] = { scores: {}, note: "" };
      });
      renderAblationTab();
      showToast("已清空当前打分记录。", "info");
    });

    $("exportScoresBtn").addEventListener("click", exportBlindScores);

    const prevItemBtn = $("blindPrevItemBtn");
    const nextItemBtn = $("blindNextItemBtn");
    const itemSelect = $("blindItemSelect");
    if (prevItemBtn) prevItemBtn.addEventListener("click", () => selectBlindItem(state.blindItemIdx - 1));
    if (nextItemBtn) nextItemBtn.addEventListener("click", () => selectBlindItem(state.blindItemIdx + 1));
    if (itemSelect) itemSelect.addEventListener("change", (e) => selectBlindItem(Number(e.target.value)));

    $("metricsViewToggle").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.metricsView = btn.dataset.view;
        $("metricsViewToggle").querySelectorAll(".seg-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.view === state.metricsView);
        });
        renderFingerprintMetrics();
      });
    });

    // Tab 3: Loss chart overlays
    $("toggleTrainLossOverlay").addEventListener("change", (e) => {
      state.showTrainOverlay = e.target.checked;
      renderC0LossSvg();
    });
    $("toggleLrCurve").addEventListener("change", (e) => {
      state.showLrOverlay = e.target.checked;
      renderC0LossSvg();
    });

    // Keyboard shortcuts
    document.addEventListener("keydown", (e) => {
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "Escape") {
        $("schemaModal").classList.add("hidden");
        if (state.lockedTokenIdx !== null) {
          state.lockedTokenIdx = null;
          updateLockBadge();
          renderTokenCanvas();
        }
        return;
      }
      if (state.activeTab !== "tab-replay") return;
      if (e.key === "ArrowRight") {
        e.preventDefault();
        stepToken(1);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        stepToken(-1);
      } else if (e.key === " ") {
        e.preventDefault();
        $("playPauseBtn").click();
      }
    });
  }

  // ======================== BOOTSTRAP ========================
  function bootstrap() {
    try {
      const savedTheme = localStorage.getItem("novel_lora_theme");
      if (savedTheme === "light" || savedTheme === "dark") applyTheme(savedTheme);
    } catch (_) {
      applyTheme("dark");
    }

    const bundle = window.__NOVEL_LORA_DEMO_BUNDLE__;
    if (bundle && bundle.tracesDoc) {
      state.traces = bundle.tracesDoc.traces.map((tr, i) => normalizeTraceObject(tr, i));
      state.c0Metrics = bundle.c0Metrics || null;
      bindEvents();
      selectTrace(0);
      initBlindEvalState(bundle.blindEvalPack, false);
      renderEvidenceTab();
    } else {
      // Fallback for HTTP-only deployment without sample_data.js
      bindEvents();
      fetch("./sample_traces.json")
        .then((r) => r.json())
        .then((doc) => {
          state.traces = (doc.traces || []).map((tr, i) => normalizeTraceObject(tr, i));
          selectTrace(0);
        })
        .catch(() => showToast("未加载到 sample_data.js 或 sample_traces.json。", "err"));
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootstrap);
  } else {
    bootstrap();
  }
})();
