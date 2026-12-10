/* CHEM frontend: talks only to the real FastAPI endpoints. No mock results. */
(() => {
  const qs = new URLSearchParams(location.search);
  const API = qs.get("api") || ((location.protocol.startsWith("http") && location.port === "8000") ? "" : "http://127.0.0.1:8000");
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (x) => (x == null ? "–" : (100 * x).toFixed(100 * x < 1 && x > 0 ? 2 : 1) + "%");

  const state = { image: null, video: null, audio: null, status: null, busy: false };
  const ICON_SAFE = '<svg viewBox="0 0 24 24"><path d="M12 2 4 5v6c0 5 3.4 9.4 8 11 4.6-1.6 8-6 8-11V5l-8-3z"/><path d="m8.5 12 2.4 2.4 4.6-4.8"/></svg>';
  const ICON_HARM = '<svg viewBox="0 0 24 24"><path d="M12 2 4 5v6c0 5 3.4 9.4 8 11 4.6-1.6 8-6 8-11V5l-8-3z"/><path d="M12 8v5M12 16.5v.01"/></svg>';
  const ICON_NA = '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M8 12h8"/></svg>';

  // ------------------------------------------------------------------ status
  async function loadStatus() {
    const pill = $("status-pill"), txt = $("status-text");
    try {
      const r = await fetch(API + "/api/models/status");
      const j = await r.json();
      state.status = j.models;
      const ti = j.models.text_image, vi = j.models.video;
      const avail = [ti.available && "ALIGN", vi.available && "Video GAT"].filter(Boolean);
      const loaded = [ti.loaded && "ALIGN", vi.loaded && "Video GAT"].filter(Boolean);
      if (avail.length === 2) {
        pill.className = "pill pill-ok";
        txt.textContent = loaded.length === 2 ? "Models Loaded" : loaded.length ? `Loaded: ${loaded.join(", ")}` : "Models Available (load on first use)";
      } else if (avail.length) {
        pill.className = "pill pill-warn"; txt.textContent = `Available: ${avail.join(", ")}`;
      } else { pill.className = "pill pill-bad"; txt.textContent = "No models available"; }
      pill.title = `ALIGN: ${ti.available ? "checkpoints found" : "MISSING"}${ti.load_error ? " (" + ti.load_error + ")" : ""}\n` +
                   `Video GAT: ${vi.available ? "checkpoint found" : "MISSING"}${vi.load_error ? " (" + vi.load_error + ")" : ""}\n` +
                   (j.models.text_model ? `Unified text model: ${j.models.text_model.available ? "3 checkpoints found" : "MISSING"}${j.models.text_model.loaded ? " (loaded)" : ""}${j.models.text_model.load_error ? " (" + j.models.text_model.load_error + ")" : ""}\n` : "") +
                   `Audio: unavailable (no trained model)`;
      const audio = j.models.audio;
      const drop = $("drop-audio");
      if (!audio.available) {
        drop.classList.add("disabled"); drop.title = audio.reason;
        $("file-audio").disabled = true;
        $("audio-sub").innerHTML = '<span class="badge badge-off">Unavailable</span><br>No trained audio model yet';
      }
    } catch (e) {
      pill.className = "pill pill-bad"; txt.textContent = "Backend offline";
      pill.title = `Could not reach ${API || location.origin}/api/models/status`;
      $("audio-sub").textContent = "Backend offline";
    }
    updateHint();
  }

  // ------------------------------------------------------------------ inputs
  const text = $("text-input");
  text.addEventListener("input", () => { $("char-count").textContent = text.value.length; updateHint(); });

  function setFile(kind, file) {
    const drop = $("drop-" + kind);
    if (drop.classList.contains("disabled")) return;
    const prev = drop.querySelector(".drop-preview"), empty = drop.querySelector(".drop-empty");
    if (state[kind] && state[kind].url) URL.revokeObjectURL(state[kind].url);
    if (!file) {
      state[kind] = null;
      if (prev) { prev.hidden = true; const m = prev.querySelector("img,video"); if (m) m.removeAttribute("src"); }
      empty.hidden = false; $("file-" + kind).value = ""; updateHint(); return;
    }
    const url = URL.createObjectURL(file);
    state[kind] = { file, url };
    if (prev) {
      const m = prev.querySelector("img,video"); m.src = url;
      const label = `${file.name} · ${(file.size / 1048576).toFixed(1)} MB`;
      prev.querySelector(".fname").textContent = label;
      if (kind === "video") m.onerror = () => { prev.querySelector(".fname").textContent = label + " · no browser preview for this codec (it will still be analysed)"; };
      prev.hidden = false; empty.hidden = true;
    }
    hideError(); updateHint();
  }

  ["image", "video", "audio"].forEach((kind) => {
    const drop = $("drop-" + kind), input = $("file-" + kind);
    input.addEventListener("change", () => setFile(kind, input.files[0] || null));
    drop.addEventListener("dragover", (e) => { e.preventDefault(); if (!drop.classList.contains("disabled")) drop.classList.add("drag"); });
    drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
    drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("drag"); const f = e.dataTransfer.files[0]; if (f) setFile(kind, f); });
  });
  document.querySelectorAll("[data-remove]").forEach((b) => b.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); setFile(b.dataset.remove, null); }));

  function updateHint() {
    const t = text.value.trim(), i = !!state.image, v = !!state.video;
    const parts = [];
    if (i) parts.push(t ? "<b>Text + Image → ALIGN</b>" : "<b>Image → ALIGN</b> (no caption: outside validated setting)");
    else if (t) parts.push("<b>Text</b>");
    if (!i && t && !v) parts[parts.length - 1] = "<b>Text → unified text model → Fusion V2</b>";
    if (v) parts.push("<b>Video → Video GAT (visual anomaly) + OCR text → unified text model → Fusion V2</b>" + (t && !i ? " (typed text also sent to the text model)" : ""));
    $("route-hint").innerHTML = parts.length ? "Routing: " + parts.join(" · ") : "";
  }

  // ------------------------------------------------------------------ actions
  $("btn-clear").addEventListener("click", () => {
    text.value = ""; $("char-count").textContent = "0";
    ["image", "video", "audio"].forEach((k) => setFile(k, null));
    hideError();
    $("results-body").hidden = true; $("results-loading").hidden = true; $("results-empty").hidden = false;
    updateHint();
  });

  $("btn-analyze").addEventListener("click", analyze);

  function showError(msg) { const b = $("error-box"); b.textContent = msg; b.hidden = false; }
  function hideError() { $("error-box").hidden = true; }

  async function analyze() {
    if (state.busy) return;
    const t = text.value.trim();
    if (!t && !state.image && !state.video) { showError("Add text, an image or a video first."); return; }
    hideError();
    const fd = new FormData();
    if (t) fd.append("text", t);
    if (state.image) fd.append("image", state.image.file);
    if (state.video) fd.append("video", state.video.file);
    state.busy = true;
    const btn = $("btn-analyze"); btn.disabled = true; btn.querySelector("span").textContent = "Analyzing…";
    $("results-empty").hidden = true; $("results-body").hidden = true; $("results-loading").hidden = false;
    $("loading-detail").textContent = state.video
      ? "Video GAT (16 frames → CLIP + VideoMAE → graph → GAT), then OCR on 1 frame/s and the unified text model, then Fusion V2. Roughly 20–60 s on CPU (about a minute more the first time models load)."
      : (t && !state.image) ? "Unified text model: toxic-bert + RoBERTa features, 3 seeds. A few seconds (longer on first load)."
      : "ALIGN: CLIP ViT-L/14 features and 3 seed heads. A few seconds (about a minute on first load).";
    try {
      const r = await fetch(API + "/api/analyze/multimodal", { method: "POST", body: fd });
      let j; try { j = await r.json(); } catch { j = null; }
      if (!r.ok || !j || !j.ok) throw new Error(j && j.error ? `${j.error.message} (${j.error.code}, HTTP ${r.status})` : `HTTP ${r.status}`);
      render(j);
    } catch (e) {
      $("results-loading").hidden = true; $("results-empty").hidden = false;
      showError("Analysis failed: " + (e.message || e) + (String(e).includes("fetch") ? " — is the backend running on port 8000?" : ""));
    } finally {
      state.busy = false; btn.disabled = false; btn.querySelector("span").textContent = "Analyze";
      loadStatus();
    }
  }

  // ------------------------------------------------------------------ render
  // Every panel renders from j.report.display (the backend's single final-decision object). The browser makes no
  // decisions. Model cards use the raw model output and are shown only where display.cards allows.
  const verdictClass = (v) => (v === "HARMFUL" ? "harmful" : v === "SAFE" ? "safe" : "neutral");
  const verdictWord = (v) => String(v || "").replace(/_/g, " ");

  function render(j) {
    $("results-loading").hidden = true; $("results-body").hidden = false;
    const d = j.report.display;
    if (d.fusion_view) return renderFusion(j, d);
    $("policy-label").textContent = "Policy Status:";
    const cls = verdictClass(d.verdict);
    $("verdict-card").className = "verdict-card " + (cls === "safe" ? "" : cls);
    $("verdict-title").textContent = d.title + ":";
    const vt = $("verdict-text"); vt.className = cls; vt.textContent = verdictWord(d.verdict);
    $("verdict-icon").innerHTML = cls === "harmful" ? ICON_HARM : cls === "safe" ? ICON_SAFE : ICON_NA;
    $("verdict-sub").textContent = d.summary;
    const pt = $("policy-text");
    pt.textContent = d.policy_status; pt.className = d.policy_status === "FLAGGED" ? "flagged" : "";
    $("policy-sub").textContent = d.policy_status === "FLAGGED" ? "Needs review under the content policy."
      : d.policy_status === "CLEAR" ? "Content is within policy guidelines." : "Nothing could be evaluated.";
    $("rule-note").textContent = "";

    const order = ["text_image", "video", "audio"];
    $("model-results").innerHTML = order.filter((k) => j.results[k] && d.cards[k]).map((k) => modelCardInner(k, j.results[k]).replace("<!--SYS-->", "")).join("");
    $("category-body").innerHTML = riskPanel(d);
    $("graph-body").innerHTML = graphSVG(d.graph);
    $("explain-body").innerHTML = `<p style="margin:0 0 4px"><b>${esc(d.summary)}</b></p><ul>${d.bullets.map((b) => `<li>${esc(b)}</li>`).join("")}</ul>`;
  }

  // ------------------------------------------------------------------ Fusion V2 view (added 2026-12-09)
  const fmtT = (t) => (t == null ? "typed" : `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`);
  const span = (s) => (s.start_s == null ? "typed text" : s.end_s > s.start_s ? `${fmtT(s.start_s)}–${fmtT(s.end_s)}` : fmtT(s.start_s));

  function renderFusion(j, d) {
    const f = d.fusion, v = f.modalities.video, t = f.modalities.text;
    $("verdict-card").className = "verdict-card " + (d.tone === "safe" ? "" : d.tone);
    $("verdict-title").textContent = d.title + ":";
    const vt = $("verdict-text"); vt.className = d.tone; vt.textContent = d.verdict;
    $("verdict-icon").innerHTML = d.tone === "harmful" || d.tone === "elevated" ? ICON_HARM : d.tone === "safe" ? ICON_SAFE : ICON_NA;
    $("verdict-sub").textContent = d.summary;
    const rs = d.review_score;
    const pt = $("policy-text");
    if (rs) {
      const optA = rs.version === "optionA_v4";
      $("policy-label").textContent = optA ? "Combined Risk Ranking Score:" : "Provisional Multimodal Risk Score:";
      pt.textContent = rs.score == null ? "–" : `${rs.score.toFixed(1)} / 100`;
      pt.className = optA ? "" : d.tone === "harmful" ? "flagged" : d.tone === "safe" ? "safe" : "";
      $("policy-sub").textContent = optA ? "Ranking only; it does not determine the verdict" : "Heuristic, not a probability of harm";
    } else {
      $("policy-label").textContent = "Review priority:";
      pt.textContent = d.risk_level;
      pt.className = d.risk_level === "HIGH" ? "flagged" : d.risk_level === "ELEVATED" ? "elevated" : "";
      $("policy-sub").textContent = d.headline;
    }
    $("verdict-sub").textContent = rs ? d.summary : (d.headline ? d.headline + ". " : "") + d.summary;
    $("rule-note").textContent = rs && rs.version === "optionA_v4"
      ? "Verdict = original model decisions and thresholds. The ranking score is heuristic, not calibrated or validated, and not a probability of harm."
      : rs
      ? "Provisional heuristic score (dominant + boost): not trained, calibrated or validated, and not a probability of harm. Both models and their thresholds are unchanged."
      : "Fusion V2 is provisional: a fixed decision table, not trained or validated. Each model keeps its own threshold; scores are never averaged.";

    let h = rs ? `<div class="fusion-wide">${scorePanel(rs, d.tone)}</div>` : "";
    h += `<div class="fusion-wide">${videoEvidence(v, j)}</div><div class="fusion-wide">${textEvidence(t)}</div>`;
    h += `<div class="fusion-wide fx-card missing"><div class="mc-name">Missing or unavailable modalities</div><ul class="fx-list">${f.missing.map((m) => `<li><b>${esc(m.modality)}</b>: ${esc(m.note)}</li>`).join("")}</ul></div>`;
    const order = ["text_image", "audio"];
    h += order.filter((k) => j.results[k] && d.cards[k]).map((k) => modelCardInner(k, j.results[k]).replace("<!--SYS-->", "")).join("");
    $("model-results").innerHTML = h;
    $("category-body").innerHTML = riskPanel(d);
    $("graph-body").innerHTML = graphSVG(d.graph);
    // option A: calculation details are hidden from users (UI-only, 2026-12-10); the API still returns them
    const shown = rs && rs.version === "optionA_v4" ? d.bullets.filter((b) => !b.startsWith("How the verdict was reached")) : d.bullets;
    $("explain-body").innerHTML = `<p style="margin:0 0 4px"><b>${esc(d.headline)}${rs ? "" : "."}</b> ${rs ? "" : esc(d.summary)}</p><ul>${shown.map((b) => `<li>${esc(b)}</li>`).join("")}</ul>`;
  }

  // Provisional Multimodal Risk Score panel (dominant + boost, user UI spec 2026-12-10).
  // Every number shown comes from the backend review_score object (rs.calc / rs.components); nothing is recomputed here.
  // Option A (user-approved 2026-12-10): verdict from original model decisions; 0.70M + 0.30m is a ranking score only.
  function scorePanelA(rs) {
    const harm = rs.verdict === "HARMFUL", safe = rs.verdict === "SAFE";
    const vcls = harm ? "harmful" : safe ? "safe" : "neutral";
    const T = rs.components.text, V = rs.components.video, c = rs.calc, f1 = (x) => (x == null ? "–" : Number(x).toFixed(1));
    const crossTag = (hit) => hit ? '<span class="tag tag-harm">CROSSED ITS THRESHOLD</span>' : '<span class="tag tag-safe">BELOW ITS THRESHOLD</span>';
    const roleTag = (k) => !c ? "" : c.mode !== "both" ? '<span class="sc-role">only available modality</span>'
      : `<span class="sc-role">${c.dominant === k ? "M (higher score) × 0.70" : "m (lower score) × 0.30"}</span>`;
    const modBar = (kind, title, sub, comp, rows, k) => `<div class="sc-mod ${kind}">
        <div class="sc-mod-head"><div><div class="sc-mod-title">${title}</div><div class="mc-sub">${sub}</div></div>
          <div class="sc-mod-val">${comp == null ? '<span class="tag tag-na">UNAVAILABLE</span>' : `<b>${f1(comp.score)}</b><span>/100</span>`}</div></div>
        ${comp == null ? `<p class="mc-sub">${rows}</p>` : `
        <div class="sc-track"><div class="sc-fill ${comp.flagged ? "hot" : ""}" style="width:${Math.max(1, comp.score)}%"></div>
          <div class="sc-mark"><span>50 = model's original threshold</span></div></div>
        <dl class="sc-kv">${rows}</dl>
        <div class="sc-tags">${crossTag(comp.flagged)}${roleTag(k)}</div>`}</div>`;
    const vRows = V ? `<dt>Model output</dt><dd>${esc(V.label)} · P(anomaly) = ${Number(V.probability).toFixed(3)}</dd>
        <dt>Original threshold</dt><dd>${V.threshold} (unchanged) → shown at 50</dd>
        <dt>Crossed threshold?</dt><dd>${V.flagged ? "Yes" : "No"}</dd>
        <dt>Score mapping</dt><dd>${V.probability < V.threshold ? `50 × ${Number(V.probability).toFixed(3)} / ${V.threshold}` : `50 + 50 × (${Number(V.probability).toFixed(3)} − ${V.threshold}) / ${(1 - V.threshold).toFixed(2)}`} = ${f1(V.score)}</dd>`
      : "Video GAT produced no output (not submitted or failed). It is not counted as 0.";
    const tWhere = T ? (T.start_s != null ? ` · on-screen text at ${fmtT(T.start_s)}` : T.source === "typed" ? " · typed text" : "") : "";
    const tRows = !T ? "The text model produced no output (no text found, not submitted, or failed). It is not counted as 0."
      : T.detected ? `<dt>Model decision</dt><dd>harmful language: ${esc((T.detected_categories || [T.head]).join(", "))}${tWhere}</dd>
        <dt>Original thresholds</dt><dd>unchanged (each category's own; threat = argmax)</dd>
        <dt>Crossed threshold?</dt><dd>Yes</dd>
        <dt>Severity</dt><dd>${Number(T.severity).toFixed(2)} from ${esc(T.severity_source)}${T.hate_severity != null ? ` · hate severity ${Number(T.hate_severity).toFixed(2)} (model's severity head, vs flagged training texts)` : ""}${T.threat_explicitness != null ? ` · threat explicitness ${Number(T.threat_explicitness).toFixed(2)}` : ""}</dd>
        <dt>Score mapping</dt><dd>T = 50 + 50 × ${Number(T.severity).toFixed(2)} = ${f1(T.score)}</dd>`
      : `<dt>Model decision</dt><dd>no harmful language${tWhere}</dd>
        <dt>Strongest category</dt><dd>${esc(T.head)} · P = ${Number(T.probability).toFixed(3)} vs ${esc(String(T.boundary))}</dd>
        <dt>Crossed threshold?</dt><dd>No</dd>
        <dt>Score mapping</dt><dd>strongest confidence relative to its threshold = ${f1(T.score)} (below 50)</dd>`;
    let calc;
    if (c && c.mode === "both") {
      calc = `<ol class="sc-steps">
        <li><span>Higher score</span><code>M = max(V, T) = max(${f1(V.score)}, ${f1(T.score)}) = <b>${f1(c.M)}</b></code><em>${c.dominant === "video" ? "Video GAT" : "text model"}</em></li>
        <li><span>Lower score</span><code>m = min(V, T) = <b>${f1(c.m)}</b></code><em>${c.dominant === "video" ? "text model" : "Video GAT"}</em></li>
        <li><span>Ranking score</span><code>C = 0.70 × ${f1(c.M)} + 0.30 × ${f1(c.m)} = ${f1(c.part_M)} + ${f1(c.part_m)} = <b>${f1(c.C)}</b></code></li></ol>`;
    } else if (c) {
      calc = `<ol class="sc-steps"><li><span>Ranking score</span><code>only ${c.mode === "video_only" ? "V (Video GAT)" : "T (text model)"} available → C = <b>${f1(c.C)}</b></code><em>other modality not counted as 0</em></li></ol>`;
    } else calc = '<p class="mc-sub">No model produced an output, so no ranking score was calculated.</p>';
    const dec = (name, comp, yes, no) => comp == null ? `<li><span>${name}</span><code>unavailable</code><em>does not contribute</em></li>`
      : `<li><span>${name}</span><code>${comp.flagged ? yes : no}</code><em>${comp.flagged ? "harmful signal" : "below threshold"}</em></li>`;
    const verdictSteps = `<ol class="sc-steps">
        ${dec("Video GAT", V, `ANOMALY: P(anomaly) ${V ? Number(V.probability).toFixed(3) : ""} ≥ ${V ? V.threshold : ""}`, `NORMAL: P(anomaly) ${V ? Number(V.probability).toFixed(3) : ""} &lt; ${V ? V.threshold : ""}`)}
        ${dec("Text model", T, "HARMFUL LANGUAGE (a category crossed its own threshold)", "NO HARMFUL LANGUAGE")}
        <li><span>Verdict</span><code>HARMFUL if any model crossed its threshold, otherwise SAFE → <b class="${vcls}">${esc(rs.verdict)}</b></code><em>independent of C</em></li></ol>`;
    return `<div class="fx-card score sc-panel">
      <div class="sc-label">Final verdict · from the models' original decisions</div>
      <div class="sc-top ${vcls}">
        <div class="sc-verdict-wrap"><div class="sc-verdict ${vcls}" style="font-size:28px">${esc(rs.verdict)}</div>
          <div class="sc-why">${esc(rs.review_type)}</div>
          <div class="sc-expl">${esc(rs.explanation || "")}</div></div></div>
      ${harm && V && V.flagged && !(T && T.flagged) ? `<div class="warn"><b>Visual anomaly needs review.</b> ${esc(rs.video_note)}</div>` : ""}
      <div class="sc-rank">
        <div><div class="sc-label" style="color:var(--navy)">${esc(rs.label)}</div>
          <div class="mc-sub">${esc(rs.ranking_note)}</div></div>
        <div class="sc-rank-num">${rs.score == null ? "–" : f1(rs.score)}<span>/100</span></div>
        ${rs.score == null ? "" : `<div class="sc-rank-track"><div class="sc-rank-fill" style="width:${Math.max(1, rs.score)}%"></div></div>`}
      </div>
      <div class="sc-h">Individual model scores</div>
      <div class="mc-sub" style="margin-bottom:6px">Each output is put on a 0–100 scale against that model's own original threshold, which sits at 50.</div>
      <div class="sc-mods">
        ${modBar("vid", "Video GAT anomaly score (V)", "Visual-anomaly evidence: unusual, crime-like footage. Not a hate-speech or threat detector.", V, vRows, "video")}
        ${modBar("txt", "Unified text model harm score (T)", "Harmful-language evidence; above 50 the score reflects severity, not just confidence.", T, tRows, "text")}
      </div>
      <div class="sc-h">How the score and verdict were calculated</div>
      <div class="mc-sub" style="margin:2px 0 4px"><b>1. Final verdict</b> (original model decisions and thresholds only)</div>
      ${verdictSteps}
      <div class="mc-sub" style="margin:14px 0 4px"><b>2. Combined Risk Ranking Score</b> (ranking only; never changes the verdict)</div>
      <div class="sc-formula">M = max(V, T) &nbsp;·&nbsp; m = min(V, T) &nbsp;·&nbsp; C = 0.70 × M + 0.30 × m</div>
      ${calc}
      <details class="sc-norm"><summary>How each model output becomes a 0–100 score</summary>
        <div class="mc-sub"><b>Video:</b> for P(anomaly) p and threshold 0.23: p &lt; 0.23 → 50 × p / 0.23; p ≥ 0.23 → 50 + 50 × (p − 0.23) / 0.77.<br>
        <b>Text, harmful language detected:</b> T = 50 + 50 × severity. Severity is the larger of (a) hate severity: where the model's own severity-head prediction (trained on the Measuring Hate Speech severity scale) falls among training texts the model flags, and (b) threat explicitness: P(explicit) / (P(implicit) + P(explicit)). Explicitness measures how direct a threat is, not how severe the threatened harm is.<br>
        <b>Text, nothing detected:</b> the strongest category confidence relative to its own threshold, kept below 50.<br>
        Models, checkpoints and thresholds are unchanged.</div></details>
      <div class="fx-prov">${esc(rs.disclaimer)}</div></div>`;
  }

  // Simplified option A panel (user, 2026-12-10): verdict, ranking score, V, T and a short reason only.
  // No formulas, steps, M/m or intermediate values are shown. scorePanelA (detailed) is kept but unused.
  function scorePanelSimple(rs) {
    const harm = rs.verdict === "HARMFUL", safe = rs.verdict === "SAFE";
    const vcls = harm ? "harmful" : safe ? "safe" : "neutral";
    const T = rs.components.text, V = rs.components.video, f1 = (x) => (x == null ? "–" : Number(x).toFixed(1));
    const tile = (kind, title, sub, comp, missingText) => `<div class="sc-mod ${kind}">
        <div class="sc-mod-head"><div><div class="sc-mod-title">${title}</div><div class="mc-sub">${sub}</div></div>
          <div class="sc-mod-val">${comp == null ? '<span class="tag tag-na">UNAVAILABLE</span>' : `<b>${f1(comp.score)}</b><span>/100</span>`}</div></div>
        ${comp == null ? `<p class="mc-sub">${missingText}</p>` : `
        <div class="sc-track"><div class="sc-fill ${comp.flagged ? "hot" : ""}" style="width:${Math.max(1, comp.score)}%"></div>
          <div class="sc-mark"><span>model threshold</span></div></div>
        <div class="sc-tags">${comp.flagged ? '<span class="tag tag-harm">CROSSED ITS THRESHOLD</span>' : '<span class="tag tag-safe">BELOW ITS THRESHOLD</span>'}</div>`}</div>`;
    return `<div class="fx-card score sc-panel">
      <div class="sc-label">Final verdict</div>
      <div class="sc-top ${vcls}">
        <div class="sc-verdict-wrap"><div class="sc-verdict ${vcls}" style="font-size:28px">${esc(rs.verdict)}</div>
          <div class="sc-why">${esc(rs.review_type)}</div>
          <div class="sc-expl">${esc(rs.explanation || "")}</div></div></div>
      <div class="sc-rank">
        <div><div class="sc-label" style="color:var(--navy)">${esc(rs.label)}</div>
          <div class="mc-sub">${esc(rs.ranking_note)}</div></div>
        <div class="sc-rank-num">${rs.score == null ? "–" : f1(rs.score)}<span>/100</span></div>
        ${rs.score == null ? "" : `<div class="sc-rank-track"><div class="sc-rank-fill" style="width:${Math.max(1, rs.score)}%"></div></div>`}
      </div>
      <div class="sc-mods" style="margin-top:16px">
        ${tile("vid", "Video GAT score", "Visual-anomaly evidence. Not a hate-speech or threat detector.", V, "Video GAT produced no output.")}
        ${tile("txt", "Text Severity Score", "Harmful-language evidence from the unified text model.", T, "The text model produced no output.")}
      </div>
      <div class="fx-prov">Provisional, heuristic ranking score: not calibrated and not a probability of harm. The verdict comes only from each model's original decision.</div></div>`;
  }

  function scorePanel(rs, tone) {
    if (rs.version === "optionA_v4") return scorePanelSimple(rs);
    if (!rs.calc && rs.version !== "dominant_boost_v3") return scorePanelOld(rs, tone);
    const harm = rs.verdict === "HARMFUL", safe = rs.verdict === "SAFE";
    const vcls = harm ? "harmful" : safe ? "safe" : "neutral";
    const T = rs.components.text, V = rs.components.video, c = rs.calc, f1 = (x) => (x == null ? "–" : Number(x).toFixed(1));
    const crossTag = (sc) => sc >= 50 ? '<span class="tag tag-harm">CROSSED THRESHOLD</span>' : '<span class="tag tag-safe">BELOW THRESHOLD</span>';
    const roleTag = (k) => !c ? "" : c.mode !== "both" ? '<span class="sc-role">only available modality</span>'
      : `<span class="sc-role">${rs.driver === k ? "dominant (M)" : "boost (m)"}</span>`;
    const modBar = (kind, title, sub, sc, rows, k) => `<div class="sc-mod ${kind}">
        <div class="sc-mod-head"><div><div class="sc-mod-title">${title}</div><div class="mc-sub">${sub}</div></div>
          <div class="sc-mod-val">${sc == null ? '<span class="tag tag-na">UNAVAILABLE</span>' : `<b>${f1(sc)}</b><span>/100</span>`}</div></div>
        ${sc == null ? `<p class="mc-sub">${rows}</p>` : `
        <div class="sc-track"><div class="sc-fill ${sc >= 50 ? "hot" : ""}" style="width:${Math.max(1, sc)}%"></div>
          <div class="sc-mark"><span>50 = decision threshold</span></div></div>
        <dl class="sc-kv">${rows}</dl>
        <div class="sc-tags">${crossTag(sc)}${roleTag(k)}</div>`}</div>`;
    const vRows = V ? `<dt>Model output</dt><dd>${esc(V.label)} · P(anomaly) = ${Number(V.probability).toFixed(3)}</dd>
        <dt>Decision threshold</dt><dd>${V.threshold} (unchanged) → mapped to 50</dd>
        <dt>Crossed threshold?</dt><dd>${V.flagged ? "Yes" : "No"}</dd>`
      : "Video GAT produced no output (not submitted or failed). It is not counted as 0; the score uses only the text model.";
    const tWhere = T ? (T.start_s != null ? ` · on-screen text at ${fmtT(T.start_s)}` : T.source === "typed" ? " · typed text" : "") : "";
    const tRows = T ? `<dt>Model output</dt><dd>strongest category: ${esc(T.head)} · P = ${Number(T.probability).toFixed(3)}${tWhere}</dd>
        <dt>Decision threshold</dt><dd>${esc(String(T.boundary))} (this category's own, unchanged) → mapped to 50</dd>
        <dt>Crossed threshold?</dt><dd>${T.score >= 50 ? "Yes" : "No"}</dd>`
      : "The text model produced no output (no text found, not submitted, or failed). It is not counted as 0; the score uses only Video GAT.";

    let calc = "";
    if (c && c.mode === "both") {
      const dom = rs.driver === "video" ? "V" : "T", oth = dom === "V" ? "T" : "V";
      calc = `<ol class="sc-steps">
        <li><span>Dominant score</span><code>M = max(V, T) = max(${f1(V.score)}, ${f1(T.score)}) = <b>${f1(c.M)}</b></code><em>${dom}, ${rs.driver === "video" ? "Video GAT" : "text model"}</em></li>
        <li><span>Other score</span><code>m = min(V, T) = <b>${f1(c.m)}</b></code><em>${oth}</em></li>
        <li><span>Boost</span><code>0.3 × m × (100 − M) / 100 = 0.3 × ${f1(c.m)} × (100 − ${f1(c.M)}) / 100 = <b>${f1(c.boost)}</b></code></li>
        <li><span>Combined</span><code>C = M + boost = ${f1(c.M)} + ${f1(c.boost)} = <b>${f1(c.uncapped)}</b></code></li>
        <li><span>Safeguard</span><code>${c.M < 50 ? (c.capped ? `M = ${f1(c.M)} &lt; 50 → C capped at 49.9 → <b>${f1(c.C)}</b>` : `M = ${f1(c.M)} &lt; 50 → C must stay ≤ 49.9; ${f1(c.uncapped)} is already below → <b>${f1(c.C)}</b>`) : `M = ${f1(c.M)} ≥ 50 → no cap → <b>${f1(c.C)}</b>`}</code></li>
        <li><span>Verdict</span><code>C = ${f1(c.C)} ${c.C >= 50 ? "≥" : "&lt;"} 50 → <b class="${vcls}">${esc(rs.verdict)}</b></code></li></ol>`;
    } else if (c) {
      const nm = c.mode === "video_only" ? "V (Video GAT)" : "T (text model)";
      calc = `<ol class="sc-steps">
        <li><span>Available</span><code>only ${nm} = <b>${f1(c.M)}</b></code><em>other modality missing, not counted as 0, no boost</em></li>
        <li><span>Combined</span><code>C = ${f1(c.M)}</code></li>
        <li><span>Safeguard</span><code>${c.M < 50 ? `M &lt; 50 → C must stay ≤ 49.9 → <b>${f1(c.C)}</b>` : `M ≥ 50 → no cap → <b>${f1(c.C)}</b>`}</code></li>
        <li><span>Verdict</span><code>C = ${f1(c.C)} ${c.C >= 50 ? "≥" : "&lt;"} 50 → <b class="${vcls}">${esc(rs.verdict)}</b></code></li></ol>`;
    } else calc = '<p class="mc-sub">No model produced an output, so no score was calculated.</p>';

    return `<div class="fx-card score sc-panel">
      <div class="sc-label">Provisional Multimodal Risk Score</div>
      <div class="sc-top ${vcls}">
        <div class="sc-num">${rs.score == null ? "–" : f1(rs.score)}<span>/100</span></div>
        <div class="sc-verdict-wrap"><div class="sc-verdict ${vcls}">${esc(rs.verdict)}</div>
          <div class="sc-why">${esc(rs.review_type)}</div>
          <div class="sc-expl">${esc(rs.explanation || "")}</div></div></div>
      ${rs.score == null ? "" : `<div class="sc-scale"><div class="z safe">SAFE · below 50</div><div class="z harm">HARMFUL · 50 and above</div>
        <div class="sc-pin" style="left:${rs.score}%"><span>${f1(rs.score)}</span></div></div>`}
      ${harm && rs.driver === "video" && !(T && T.score >= 50) ? `<div class="warn"><b>Visual anomaly needs review.</b> ${esc(rs.video_note)}</div>` : ""}
      <div class="sc-h">Individual model scores</div>
      <div class="mc-sub" style="margin-bottom:6px">Each model is scored 0–100 against its own original threshold: the threshold maps to 50, so the marker at 50 is that model's decision boundary.</div>
      <div class="sc-mods">
        ${modBar("vid", "Video GAT anomaly score (V)", "Visual-anomaly evidence: unusual, crime-like footage. Not a hate-speech or threat detector.", V ? V.score : null, vRows, "video")}
        ${modBar("txt", "Unified text model harm score (T)", "Harmful-language evidence: threats, hate, insults, etc. in typed or on-screen text.", T ? T.score : null, tRows, "text")}
      </div>
      <div class="sc-h">How the score and verdict were calculated</div>
      <div class="sc-formula">M = max(V, T) &nbsp;·&nbsp; m = min(V, T) &nbsp;·&nbsp; C = M + 0.3 × m × (100 − M) / 100 &nbsp;·&nbsp; if M &lt; 50, C is capped at 49.9 &nbsp;·&nbsp; HARMFUL if C ≥ 50, otherwise SAFE</div>
      ${calc}
      <details class="sc-norm"><summary>How each model output becomes a 0–100 score</summary>
        <div class="mc-sub">For a model probability p and that model's original threshold t: if p &lt; t, score = 50 × p / t; if p ≥ t, score = 50 + 50 × (p − t) / (1 − t). For the text threat category, t is P(non-threat). Models, checkpoints and thresholds are unchanged.</div></details>
      <div class="fx-prov">${esc(rs.disclaimer)}</div></div>`;
  }

  function scorePanelOld(rs, tone) {
    const col = { harmful: "var(--red)", elevated: "var(--amber)", neutral: "var(--muted)" }[tone] || "var(--muted)";
    const s = rs.score, T = rs.components.text, Vc = rs.components.video, cutoff = rs.cutoff ?? 50;
    const bar = (label, kind, sc, note) => `<div class="fx-sub-score"><span class="fx-kind ${kind}">${label}</span>
      <div class="prob-track"><div class="prob-fill ${sc != null && sc >= 50 ? "harm" : ""}" style="width:${sc == null ? 0 : Math.max(1, sc)}%"></div><div class="prob-thr" style="left:50%"><span>model threshold = 50</span></div></div>
      <b>${sc == null ? "missing" : sc.toFixed(1) + "/100"}</b><div class="mc-sub">${note}</div></div>`;
    const role = (k) => rs.driver === k ? (rs.components.text && rs.components.video ? "dominant (M)" : "only available modality") : (rs.driver ? "boost (m)" : "");
    const tNote = T ? `${role("text")} · strongest category: ${esc(T.head)}, P ${T.probability} vs its own boundary ${esc(T.boundary)}${T.start_s != null ? " · at " + fmtT(T.start_s) : T.source === "typed" ? " · in typed text" : ""}` : "no text-model output — missing, not scored as 0";
    const vNote = Vc ? `${role("video")} · P(anomaly) ${Vc.probability} vs threshold ${Vc.threshold} → ${esc(Vc.label)} · visual anomaly evidence, not hate/threat` : "no Video GAT output — missing, not scored as 0";
    return `<div class="fx-card score">
      <div class="fx-score-top">
        <div class="fx-score-num" style="color:${col}">${s == null ? "–" : s.toFixed(1)}<span>/100</span></div>
        <div><div class="fx-score-verdict" style="color:${col}">${esc(rs.verdict)}</div>
          <div class="mc-sub" style="font-size:13px">${esc(rs.review_type)}</div>
          <div class="fx-kind k-review">${esc(rs.label)}</div></div></div>
      ${s == null ? "" : `<div class="fx-bands" style="grid-template-columns:${cutoff}% ${100 - cutoff}%"><div class="b low">SAFE &lt; ${cutoff}</div><div class="b high">HARMFUL ≥ ${cutoff}</div><div class="marker" style="left:${s}%"></div></div>`}
      <div class="mc-sub" style="margin-top:12px"><b>Individual model scores</b> (each scored against its own threshold; 50 = that model's decision line)</div>
      ${bar("Text harm score (T)", "k-lang", T ? T.score : null, tNote)}
      ${bar("Video GAT score (V)", "k-anom", Vc ? Vc.score : null, vNote)}
      ${rs.driver === "video" && rs.verdict === "HARMFUL" ? `<div class="warn">${esc(rs.video_note)}</div>` : ""}
      <div class="mc-sub" style="margin-top:8px">Formula: ${esc(rs.formula)}</div>
      <div class="mc-sub" style="margin-top:10px"><b>How the score and verdict were calculated</b></div>
      <ol class="fx-list">${rs.steps.map((x) => `<li>${esc(x)}</li>`).join("")}</ol>
      <div class="fx-legend"><span class="fx-kind k-review">Overall score: provisional heuristic 0–100</span><span class="fx-kind k-anom">Anomaly probability: Video GAT P(anomaly)</span><span class="fx-kind k-lang">Harmful-language confidence: text model P(category)</span><span class="fx-kind k-conf">Model confidence: P of each model's own predicted class</span></div>
      <div class="fx-prov">${esc(rs.disclaimer)}</div></div>`;
  }

  function videoEvidence(v, j) {
    const head = (tag) => `<div class="mc-head"><div><div class="mc-name">Visual anomaly evidence: Video GAT</div><div class="mc-sub">UCF-Crime normal vs anomaly · checkpoint baseline_video_gat.pt · not a hate or threat detector</div></div>${tag}</div>`;
    if (v.status === "not_submitted") return `<div class="fx-card video">${head('<span class="tag tag-na">NO VIDEO</span>')}<p class="mc-sub">No video was submitted.</p></div>`;
    if (!v.available) return `<div class="fx-card video">${head('<span class="tag tag-err">FAILED</span>')}<p class="mc-sub">${esc(v.error)}</p></div>`;
    const p = v.anomaly_probability, thr = v.threshold, an = v.anomaly;
    const raw = (j.results.video && j.results.video.result) || {};
    const top = (v.top_attention || []).slice(0, 3).map((n) => `${esc(n.kind)} ${n.clip_time_s != null ? "@" + n.clip_time_s + " s" : ""} (${n.attention_received})`).join(" · ");
    return `<div class="fx-card video">${head(`<span class="tag ${an ? "tag-elev" : "tag-safe"}">${esc(v.label)}</span>`)}
      <div class="fx-kind k-anom">Anomaly probability</div>
      <div class="prob"><div class="prob-label"><span>P(anomaly) · threshold ${thr} · model confidence in "${esc(v.label)}" ${pct(an ? p : 1 - p)}</span><b>${pct(p)}</b></div>
        <div class="prob-track"><div class="prob-fill ${an ? "harm" : ""}" style="width:${Math.max(1, 100 * p)}%"></div><div class="prob-thr" style="left:${100 * thr}%"><span>thr ${thr}</span></div></div></div>
      <dl class="kv"><dt>Result</dt><dd>${esc(v.label)} (${esc(v.decision_rule)})</dd>
        <dt>Video</dt><dd>${v.video ? `${v.video.duration_s ?? "?"} s · ${v.video.frames_total} frames · ${v.video.frames_sampled} sampled` : "–"}</dd>
        <dt>Most-attended nodes</dt><dd>${top || "–"} <span class="mc-sub">(model attention, not a cause)</span></dd>
        <dt>Time</dt><dd>${raw.inference_seconds ?? "–"} s</dd></dl>
      <div class="warn">${esc(v.meaning)}</div></div>`;
  }

  function textEvidence(t) {
    const head = (tag) => `<div class="mc-head"><div><div class="mc-name">Harmful-language evidence: unified text model</div><div class="mc-sub">toxic-bert + RoBERTa, 3-seed ensemble · own thresholds per category · text from typing and/or on-screen OCR</div></div>${tag}</div>`;
    const tag = !t.available ? `<span class="tag tag-na">${esc(t.status.replace(/_/g, " ").toUpperCase())}</span>`
      : t.harmful ? '<span class="tag tag-harm">HARMFUL LANGUAGE</span>' : '<span class="tag tag-safe">NO HARMFUL LANGUAGE</span>';
    let body = "";
    if (t.available) {
      const top = t.categories[0];
      body += `<div class="fx-kind k-lang">Harmful-language confidence</div><div class="prob"><div class="prob-label"><span>${top ? `strongest category: ${esc(top.category)}${top.threshold != null ? " · threshold " + top.threshold : " · top threat class"}${top.start_s != null ? " · at " + fmtT(top.start_s) : ""}` : "no category crossed its threshold"}</span><b>${top ? pct(top.probability) : "–"}</b></div>${top ? `<div class="prob-track"><div class="prob-fill harm" style="width:${Math.max(1, 100 * top.probability)}%"></div>${top.threshold != null ? `<div class="prob-thr" style="left:${100 * top.threshold}%"><span>thr ${top.threshold}</span></div>` : ""}</div>` : ""}</div><div style="height:12px"></div>`;
      body += t.categories.length
        ? `<div class="fx-cats">${t.categories.map((c) => `<span class="fx-chip">${esc(c.category)} ${pct(c.probability)}${c.threshold != null ? " ≥ " + c.threshold : ""} · ${esc(c.source)}${c.start_s != null ? " @" + fmtT(c.start_s) : ""}</span>`).join("")}</div>`
        : '<div class="fx-cats"><span class="fx-chip ok">no category crossed its threshold</span></div>';
    }
    for (const s of t.sources) {
      const label = s.source === "ocr" ? "On-screen text (OCR, Windows built-in, lowercased)" : "Typed text";
      let st = s.status.replace(/_/g, " ");
      if (s.source === "ocr" && s.details && s.details.frames_read != null) st += ` · ${s.details.frames_with_text}/${s.details.frames_read} sampled frames had text`;
      body += `<div class="mc-sub" style="margin-top:10px"><b>${esc(label)}</b>: ${esc(st)}${s.error ? " · " + esc(s.error) : ""}</div>`;
      for (const g of s.segments || []) {
        const cats = g.categories.length ? g.categories.map((c) => esc(c.category)).join(", ") : "none";
        body += `<div class="fx-seg"><span class="t">${esc(span(g))}</span><span class="q">“${esc(g.text)}”</span><span style="color:${g.categories.length ? "var(--red)" : "var(--green)"};font-weight:600">${cats}</span></div>`;
      }
    }
    if (!t.sources.length) body += '<p class="mc-sub">No text was submitted.</p>';
    return `<div class="fx-card text">${head(tag)}${body}</div>`;
  }

  function riskPanel(d) {
    let h = "";
    const toneColor = { harmful: "var(--red)", elevated: "var(--amber)", safe: "var(--green)", neutral: "var(--muted)" };
    for (const e of d.risk) {
      const c = e.tone ? toneColor[e.tone] : e.status === "HARMFUL" ? "var(--red)" : e.status === "SAFE" ? "var(--green)" : "var(--muted)";
      const mid = e.score == null ? "<span></span>"
        : `<div class="prob-track"><div class="prob-fill ${e.status === "HARMFUL" || e.tone === "harmful" || e.tone === "elevated" ? "harm" : ""}" style="width:${Math.max(1, 100 * e.score)}%"></div>${e.threshold == null ? "" : `<div class="prob-thr" style="left:${100 * e.threshold}%"></div>`}</div>`;
      const lab = e.label === d.title ? `<b>${esc(e.label)}</b>` : `<span>${esc(e.label)}</span>`;
      h += `<div class="cat-row" style="grid-template-columns:170px 1fr auto">${lab}${mid}<span style="color:${c};font-weight:700">${esc(verdictWord(e.status))}${e.score_text ? " " + esc(e.score_text) : e.score == null ? "" : " " + pct(e.score)}</span></div>`;
    }
    h += d.fusion_view
      ? `<div class="cat-na">Categories come from the unified text model only. Video GAT gives a visual anomaly score, not a category; no score is averaged across models.</div>`
      : `<div class="cat-na">Category-level scores are not produced by the current models.</div>`;
    return h;
  }

  const nameOf = (k) => ({ text_image: "ALIGN (text + image)", video: "Video GAT", audio: "Audio" }[k] || k);
  function modelCardInner(key, r) {
    if (r.status !== "analyzed") {
      const tag = r.status === "error" ? '<span class="tag tag-err">ERROR</span>' : '<span class="tag tag-na">' + (r.status === "unavailable" ? "UNAVAILABLE" : "NOT ANALYZED") + "</span>";
      const msg = r.status === "error" ? r.error.message : r.reason;
      return `<div class="model-card"><div class="mc-head"><div><div class="mc-name">${esc(nameOf(key))}</div><div class="mc-sub">Input: ${esc(r.inputs.join(" + "))}</div></div>${tag}</div><!--SYS--><p class="mc-sub" style="margin-top:10px;font-size:13px">${esc(msg)}</p></div>`;
    }
    const m = r.result, harm = m.prediction === "HARMFUL";
    const p = m.harmful_probability, thr = m.threshold;
    let kv = `<dt>Prediction</dt><dd>${esc(m.prediction)}${m.label_meaning ? " <span class='mc-sub'>(" + esc(m.label_meaning) + ")</span>" : ""}</dd>
      <dt>Confidence</dt><dd>${pct(m.confidence)} <span class="mc-sub">(probability of the predicted class)</span></dd>
      <dt>Decision rule</dt><dd>${esc(m.decision_rule)}</dd>`;
    let files = "";
    if (key === "text_image") {
      kv += `<dt>Seed probabilities</dt><dd>${Object.entries(m.seed_probabilities).map(([s, v]) => `${s}: ${pct(v)}`).join(" · ")} (${m.seed_agreement}/3 agree)</dd>
        <dt>Recorded val</dt><dd>acc ${pct(m.recorded_validation.accuracy)} · F1 ${m.recorded_validation.f1} · AUROC ${m.recorded_validation.auroc}</dd>`;
      const st = state.status && state.status.text_image;
      if (st) files = "Checkpoints: " + Object.keys(st.files.checkpoints).join(", ") + " · features: CLIP ViT-L/14 (same extraction as training)";
    } else if (key === "video") {
      kv += `<dt>Video</dt><dd>${m.video.duration_s ?? "?"} s · ${m.video.frames_total} frames · ${m.video.frames_sampled} sampled</dd>
        <dt>Graph</dt><dd>${m.graph.nodes} nodes · ${m.graph.edges} edges</dd>`;
      if (m.recorded_results) kv += `<dt>Recorded</dt><dd>val acc ${pct(m.recorded_results.validation.accuracy)} · test acc ${pct(m.recorded_results.test.accuracy)} (UCF-Crime)</dd>`;
      files = "Checkpoint: baseline_video_gat.pt (pre-v7 GAT architecture)";
    }
    kv += `<dt>Time</dt><dd>${m.inference_seconds} s</dd>`;
    return `<div class="model-card">
      <div class="mc-head"><div><div class="mc-name">${esc(m.model)}</div><div class="mc-sub">${esc(m.model_full_name)} · input: ${esc(m.modalities_used.join(" + "))}</div></div>
        <span class="tag ${harm ? "tag-harm" : "tag-safe"}">${esc(m.prediction)}</span></div><!--SYS-->
      <div class="prob"><div class="prob-label"><span>Harmful probability</span><b>${pct(p)}</b></div>
        <div class="prob-track"><div class="prob-fill ${harm ? "harm" : ""}" style="width:${Math.max(1, 100 * p)}%"></div>
        <div class="prob-thr" style="left:${100 * thr}%"><span>thr ${thr}</span></div></div></div>
      <dl class="kv">${kv}</dl>
      ${(m.warnings || []).map((w) => `<div class="warn">${esc(w)}</div>`).join("")}
      <div class="files">${esc(files)}</div></div>`;
  }

  function graphSVG(G) {
    const BAD = ["HARMFUL", "HARMFUL_LANGUAGE", "HIGH PRIORITY", "TEXT-BASED HARMFUL CONTENT", "HIGH RISK"];
    const AMBER = ["ANOMALY", "VISUAL ANOMALY", "MODERATE RISK"];
    const GOOD = ["SAFE", "NORMAL", "NO_HARMFUL_LANGUAGE"];
    const pal = (st, submitted) => {
      if (!submitted) return { fill: "#f1f0f6", stroke: "#dddbe8", text: "#a3a2b5" };
      if (BAD.includes(st)) return { fill: "#fde8eb", stroke: "#f1a7b3", text: "#b3263c" };
      if (AMBER.includes(st)) return { fill: "#fff2df", stroke: "#f0c98a", text: "#a0620c" };
      if (GOOD.includes(st)) return { fill: "#e3f6e8", stroke: "#a9dfb9", text: "#1c7a3d" };
      return { fill: "#f1f0f6", stroke: "#c9c7d8", text: "#6d6c80" };
    };
    const pos = { text: { x: 330, y: 40, label: "Text" }, image: { x: 120, y: 150, label: "Image" },
                  video: { x: 330, y: 250, label: "Video" }, audio: { x: 540, y: 150, label: "Audio" } };
    const C = { x: 330, y: 150 };
    let s = '<svg viewBox="0 0 660 300" role="img" aria-label="Content composition graph">';
    for (const [k, p] of Object.entries(pos)) {
      const n = G.nodes[k], on = n.submitted;
      const stroke = pal(n.status, on).stroke;
      s += `<path d="M${C.x} ${C.y} L${p.x} ${p.y}" stroke="${stroke}" stroke-width="${on ? 2.2 : 1.3}" ${on ? "" : 'stroke-dasharray="5 5"'} fill="none"/>`;
    }
    if (G.pair_link)
      s += `<path d="M${pos.text.x - 40} ${pos.text.y + 10} Q 170 60 ${pos.image.x + 10} ${pos.image.y - 20}" stroke="#7c63e8" stroke-width="2" fill="none" stroke-dasharray="3 4"/><text x="175" y="70" font-size="11" fill="#5b3fd9">ALIGN pairs text + image</text>`;
    const cc = pal(G.center.status, G.center.status !== "NOT_ANALYZED" && G.center.status !== "NOT ANALYSED");
    s += `<rect x="${C.x - 62}" y="${C.y - 21}" width="124" height="42" rx="21" fill="${cc.fill}" stroke="${cc.stroke}"/><text x="${C.x}" y="${C.y - 1}" text-anchor="middle" font-size="14" font-weight="600" fill="#141a46">${esc(G.center.label)}</text><text x="${C.x}" y="${C.y + 13}" text-anchor="middle" font-size="10" font-weight="700" fill="${cc.text}">${esc(verdictWord(G.center.status))}</text>`;
    for (const [k, p] of Object.entries(pos)) {
      const n = G.nodes[k], c = pal(n.status, n.submitted);
      s += `<rect x="${p.x - 52}" y="${p.y - 18}" width="104" height="36" rx="18" fill="${c.fill}" stroke="${c.stroke}"/>`;
      s += `<text x="${p.x}" y="${p.y + 5}" text-anchor="middle" font-size="13" font-weight="600" fill="${c.text}">${p.label}</text>`;
      if (n.caption) s += `<text x="${p.x}" y="${p.y + (k === "text" ? -25 : 33)}" text-anchor="middle" font-size="10.5" fill="#6a6f8f">${esc(n.caption)}</text>`;
      if (n.annotation) s += `<text x="${p.x}" y="${p.y + 47}" text-anchor="middle" font-size="10" fill="#6a6f8f">${esc(n.annotation)}</text>`;
    }
    return s + "</svg>";
  }

  loadStatus();
  setInterval(() => { if (!state.busy) loadStatus(); }, 30000);
})();
