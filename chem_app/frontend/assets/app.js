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
    if (v) parts.push("<b>Video → Video GAT</b>");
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
      ? "Video: sampling 16 frames, CLIP + VideoMAE features, graph, GAT. Roughly 10–30 s on CPU (longer on first load)."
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

  function riskPanel(d) {
    let h = "";
    for (const e of d.risk) {
      const c = e.status === "HARMFUL" ? "var(--red)" : e.status === "SAFE" ? "var(--green)" : "var(--muted)";
      const mid = e.score == null ? "<span></span>"
        : `<div class="prob-track"><div class="prob-fill ${e.status === "HARMFUL" ? "harm" : ""}" style="width:${Math.max(1, 100 * e.score)}%"></div><div class="prob-thr" style="left:${100 * e.threshold}%"></div></div>`;
      const lab = e.label === d.title ? `<b>${esc(e.label)}</b>` : `<span>${esc(e.label)}</span>`;
      h += `<div class="cat-row" style="grid-template-columns:140px 1fr auto">${lab}${mid}<span style="color:${c};font-weight:700">${esc(verdictWord(e.status))}${e.score == null ? "" : " " + pct(e.score)}</span></div>`;
    }
    h += `<div class="cat-na">Category-level scores are not produced by the current models.</div>`;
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
    const pal = (st, submitted) => {
      if (!submitted) return { fill: "#f1f0f6", stroke: "#dddbe8", text: "#a3a2b5" };
      if (st === "HARMFUL") return { fill: "#fde8eb", stroke: "#f1a7b3", text: "#b3263c" };
      if (st === "SAFE") return { fill: "#e3f6e8", stroke: "#a9dfb9", text: "#1c7a3d" };
      return { fill: "#f1f0f6", stroke: "#c9c7d8", text: "#6d6c80" };
    };
    const pos = { text: { x: 330, y: 40, label: "Text" }, image: { x: 120, y: 150, label: "Image" },
                  video: { x: 330, y: 250, label: "Video" }, audio: { x: 540, y: 150, label: "Audio" } };
    const C = { x: 330, y: 150 };
    let s = '<svg viewBox="0 0 660 300" role="img" aria-label="Content composition graph">';
    for (const [k, p] of Object.entries(pos)) {
      const n = G.nodes[k], on = n.submitted;
      const stroke = !on ? "#dddbe8" : n.status === "HARMFUL" ? "#f1a7b3" : n.status === "SAFE" ? "#a9dfb9" : "#c9c7d8";
      s += `<path d="M${C.x} ${C.y} L${p.x} ${p.y}" stroke="${stroke}" stroke-width="${on ? 2.2 : 1.3}" ${on ? "" : 'stroke-dasharray="5 5"'} fill="none"/>`;
    }
    if (G.pair_link)
      s += `<path d="M${pos.text.x - 40} ${pos.text.y + 10} Q 170 60 ${pos.image.x + 10} ${pos.image.y - 20}" stroke="#7c63e8" stroke-width="2" fill="none" stroke-dasharray="3 4"/><text x="175" y="70" font-size="11" fill="#5b3fd9">ALIGN pairs text + image</text>`;
    const cc = pal(G.center.status, G.center.status === "HARMFUL" || G.center.status === "SAFE");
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
