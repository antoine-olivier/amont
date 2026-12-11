/* Amont P3 Greybox Controller — strictly separated from CSS for P3 -> P4 mono gate. */
(function () {
  "use strict";

  const params = new URLSearchParams(window.location.search);
  if (params.get("nocss") === "1") {
    const c1 = document.getElementById("p3-css");
    const c2 = document.getElementById("p3-layout");
    if (c1) c1.remove();
    if (c2) c2.remove();
  }

  let lang = params.get("lang") === "fr" ? "fr" : "en";
  let damsList = [];
  let currentDamId = params.get("dam") || "";
  let selectedSealId = "";
  let cachedProof = null;
  let cachedOcr = null;
  let cachedVigicrues = null;
  let mediaRecorder = null;
  let recordedChunks = [];

  const I18N = {
    en: {
      ro: "READ-ONLY · Art. R. 214-122",
      damLabel: "Dam:",
      tabStation: "Dam Station",
      tabProof: "Proof Live",
      langBtn: "FR",
      z1: "Z1 · Hydraulic Synoptic & Physical Sensor Check",
      z2: "Z2 · Hydrograph (m³/s) + Inverted Rainfall (mm/h) + Timestral q10–q90",
      z3: "Z3 · Shift Handover (Mistral Large 4 / Human Log) & Public OCR Thresholds",
      stressBtn: "> Stress-Test (4)",
      exitSandbox: "Destroy Run & Exit to Live [Esc]",
      sandboxBanner: "/// SANDBOX SIMULATION — NON-LIVE (real dam telemetry untouched) ///",
      briefBtn: "Run Mistral Large 4 Brief",
      signBtn: "Sign Human Log",
      p1: "Z1 · Honest Model Duel (Timestral+Weather vs Alone vs Persistence)",
      p2: "Z2 · q10–q90 Calibration (Global vs Top-15% Surges)",
      p3: "Z3 · SHA-256 Forward-Sealed Ledger (Hashed Before Target Hour)",
      verifyBtn: "Verify Selected Seal (SHA-256 + Order)",
      emptyDam: "NO DATA / OFFLINE — no zero value extrapolated.",
    },
    fr: {
      ro: "LECTURE SEULE · Art. R. 214-122",
      damLabel: "Barrage :",
      tabStation: "Poste Barrage",
      tabProof: "Preuve Live",
      langBtn: "EN",
      z1: "Z1 · Synoptique Hydraulique & Contrôle Physique des Capteurs",
      z2: "Z2 · Hydrogramme (m³/s) + Pluie inversée (mm/h) + Timestral q10–q90",
      z3: "Z3 · Pupitre de Quart (Mistral Large 4 / Main Courante) & Seuils OCR",
      stressBtn: "> Stress-Test (4)",
      exitSandbox: "Détruire l'essai & Retour Direct [Esc]",
      sandboxBanner: "/// BAC À SABLE SIMULATION — NON-LIVE (télémétrie réelle intacte) ///",
      briefBtn: "Générer briefing Mistral Large 4",
      signBtn: "Signer main courante",
      p1: "Z1 · Duel Honnête 3 Modèles (Timestral+Météo vs Seul vs Persistance)",
      p2: "Z2 · Calibration q10–q90 (Global vs Top 15 % Montées)",
      p3: "Z3 · Registre Cryptographique SHA-256 Scellé Avant le Futur",
      verifyBtn: "Vérifier le scellé sélectionné (SHA-256 + Antériorité)",
      emptyDam: "AUCUNE DONNÉE / HORS LIGNE — aucun zéro inventé.",
    },
  };

  function t(key) {
    return (I18N[lang] && I18N[lang][key]) || I18N.en[key] || key;
  }

  function esc(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function applyLabels() {
    document.documentElement.lang = lang;
    document.getElementById("ro-badge").textContent = t("ro");
    document.getElementById("lbl-dam").textContent = t("damLabel");
    document.getElementById("tab-station").textContent = t("tabStation");
    document.getElementById("tab-proof").textContent = t("tabProof");
    document.getElementById("btn-lang").textContent = t("langBtn");
    document.getElementById("h-z1").textContent = t("z1");
    document.getElementById("h-z2").textContent = t("z2");
    document.getElementById("h-z3").textContent = t("z3");
    document.getElementById("btn-open-sandbox").textContent = t("stressBtn");
    document.getElementById("btn-exit-sandbox").textContent = t("exitSandbox");
    document.getElementById("sandbox-banner-text").textContent = t("sandboxBanner");
    document.getElementById("btn-mistral-brief").textContent = t("briefBtn");
    document.getElementById("btn-log-submit").textContent = t("signBtn");
    document.getElementById("h-p1").textContent = t("p1");
    document.getElementById("h-p2").textContent = t("p2");
    document.getElementById("h-p3").textContent = t("p3");
    document.getElementById("btn-verify-seal").textContent = t("verifyBtn");
  }

  function setView(viewName) {
    const isStation = viewName === "station";
    document.getElementById("view-station").classList.toggle("hidden", !isStation);
    document.getElementById("view-proof").classList.toggle("hidden", isStation);
    document.getElementById("tab-station").setAttribute("aria-pressed", String(isStation));
    document.getElementById("tab-proof").setAttribute("aria-pressed", String(!isStation));
    if (!isStation) {
      loadProof();
    }
  }

  function setSandbox(active) {
    document.getElementById("sandbox-bar").classList.toggle("hidden", !active);
    document.getElementById("z1-synoptic").classList.toggle("sandbox-active", active);
    document.getElementById("z2-hydrograph").classList.toggle("sandbox-active", active);
    if (!active) {
      document.getElementById("sandbox-output").textContent = "";
    }
  }

  function renderHydrographSVG(detail) {
    const wrap = document.getElementById("hydrograph-wrap");
    const dam = detail.dam;
    const targetSt = (dam.stations || []).find((s) => s.role === "target") || (dam.stations || [])[0];
    if (!targetSt) {
      wrap.innerHTML = `<div data-state="empty">${esc(t("emptyDam"))}</div>`;
      return;
    }
    const pts = (detail.stations[`${targetSt.code_station}_Q`] || []).slice(-72);
    const valid = pts.filter((p) => p.value != null && Number.isFinite(p.value));
    if (valid.length === 0) {
      wrap.innerHTML = `<div data-state="empty">${esc(t("emptyDam"))}</div>`;
      return;
    }

    // Grab latest T_FULL (or T_UNI / PERSIST) 12h forecast horizon
    const fcsAll = detail.latest_forecasts || [];
    const latestIssued = fcsAll.length ? fcsAll[0].issued_at : null;
    const armOrder = ["T_FULL", "T_METEO", "T_MULTI", "T_UNI", "PERSIST"];
    let fcArm = "";
    let fcPts = [];
    for (const a of armOrder) {
      const match = fcsAll.filter((f) => f.issued_at === latestIssued && f.arm === a);
      if (match.length) {
        fcArm = a;
        fcPts = match.sort((x, y) => x.horizon_h - y.horizon_h);
        break;
      }
    }

    const meteoPts = (detail.meteo || []).slice(-pts.length);
    const W = 860;
    const H = 260;
    const padL = 56;
    const padR = 16;
    const topRainH = 54;
    const flowTop = topRainH + 14;
    const flowBottom = H - 28;
    const totalCols = pts.length + fcPts.length;

    const allFlows = valid.map((p) => p.value);
    for (const f of fcPts) {
      allFlows.push(f.q10_conformal, f.q50, f.q90_conformal);
    }
    const minQ = Math.max(0, Math.min(...allFlows) * 0.9);
    const maxQ = Math.max(...allFlows) * 1.12 + 0.5;
    const maxRain = Math.max(2.0, ...meteoPts.map((m) => Number(m.precipitation || 0)));

    const xAt = (i) => padL + (i / Math.max(totalCols - 1, 1)) * (W - padL - padR);
    const yFlow = (q) => flowBottom - ((q - minQ) / Math.max(maxQ - minQ, 1e-6)) * (flowBottom - flowTop);

    // Inverted hyetograph bars from top ceiling
    let rainBars = "";
    const barW = Math.max(2, (W - padL - padR) / Math.max(totalCols, 1) - 1);
    meteoPts.forEach((m, i) => {
      const mm = Number(m.precipitation || 0);
      if (mm > 0) {
        const bh = (mm / maxRain) * (topRainH - 12);
        rainBars += `<rect x="${xAt(i).toFixed(1)}" y="10" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" fill="#555" />`;
      }
    });

    // Observed polyline
    const obsPath = pts
      .map((p, i) => (p.value == null ? null : `${xAt(i).toFixed(1)},${yFlow(p.value).toFixed(1)}`))
      .filter(Boolean)
      .join(" ");

    // Forecast conformal band + median polyline
    let fcPoly = "";
    let fcLine = "";
    if (fcPts.length) {
      const startIdx = pts.length - 1;
      const upper = fcPts.map((f, j) => `${xAt(startIdx + 1 + j).toFixed(1)},${yFlow(f.q90_conformal).toFixed(1)}`);
      const lower = fcPts
        .slice()
        .reverse()
        .map((f, j) => `${xAt(startIdx + fcPts.length - j).toFixed(1)},${yFlow(f.q10_conformal).toFixed(1)}`);
      fcPoly = `<polygon points="${upper.concat(lower).join(" ")}" fill="#cccccc" fill-opacity="0.7" stroke="#555" stroke-dasharray="3 2" />`;
      const lastObs = valid[valid.length - 1];
      const medPts = [`${xAt(startIdx).toFixed(1)},${yFlow(lastObs.value).toFixed(1)}`].concat(
        fcPts.map((f, j) => `${xAt(startIdx + 1 + j).toFixed(1)},${yFlow(f.q50).toFixed(1)}`)
      );
      fcLine = `<polyline points="${medPts.join(" ")}" fill="none" stroke="#000" stroke-width="2" stroke-dasharray="6 3" />`;
    }

    const nowX = xAt(pts.length - 1).toFixed(1);
    const svg = `
      <svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Hydrograph and inverted rainfall hyetograph">
        <line x1="${padL}" y1="10" x2="${W - padR}" y2="10" stroke="#333" />
        <text x="4" y="22" font-size="10">Rain mm/h (max ${maxRain.toFixed(1)})</text>
        ${rainBars}
        <line x1="${padL}" y1="${flowTop}" x2="${W - padR}" y2="${flowTop}" stroke="#aaa" stroke-dasharray="2 2" />
        <line x1="${padL}" y1="${flowBottom}" x2="${W - padR}" y2="${flowBottom}" stroke="#333" />
        <line x1="${nowX}" y1="10" x2="${nowX}" y2="${flowBottom}" stroke="#000" stroke-dasharray="4 4" />
        <text x="${padL + 2}" y="${flowTop + 10}" font-size="10">${maxQ.toFixed(1)} m³/s</text>
        <text x="${padL + 2}" y="${flowBottom - 4}" font-size="10">${minQ.toFixed(1)} m³/s</text>
        <text x="${Math.max(padL, Number(nowX) - 24)}" y="${H - 8}" font-size="10">NOW (UTC) -> +12h</text>
        ${fcPoly}
        <polyline points="${obsPath}" fill="none" stroke="#000" stroke-width="2.2" />
        ${fcLine}
      </svg>`;
    wrap.innerHTML = svg;
    document.getElementById("hydrograph-legend").textContent =
      `Target ${targetSt.code_station} (${targetSt.label}) · Solid = Hub'Eau Q (m³/s) · Top bars = Open-Meteo rain (mm/h) · Shaded/dashed = ${fcArm || "none"} conformal q10–q90 (+12 h, issued ${latestIssued || "n/a"})`;
  }

  async function loadDamDetail(damId) {
    currentDamId = damId;
    const resp = await fetch(`/api/dams/${encodeURIComponent(damId)}?hours=168`);
    if (!resp.ok) {
      document.getElementById("synoptic-chain").innerHTML = `<div data-state="error">HTTP ${resp.status} loading ${esc(damId)}</div>`;
      return;
    }
    const detail = await resp.json();
    const dam = detail.dam;
    const chk = detail.latest_sensor_check;

    document.getElementById("sensor-status-badge").textContent = chk ? `${chk.status} (${chk.reason_code})` : "NO CHECK";
    const vigiDam = (cachedVigicrues && cachedVigicrues.dams && cachedVigicrues.dams[dam.id]) || null;
    const vBadge = document.getElementById("vigicrues-badge");
    if (vigiDam && vigiDam.vigicrues_linked) {
      const lvl = lang === "fr" ? vigiDam.level.fr : vigiDam.level.en;
      vBadge.textContent = `VIGICRUES ${String(lvl).toUpperCase()} · ${vigiDam.spc_name || "SPC " + vigiDam.spc_id}`;
    } else {
      vBadge.textContent = "VIGICRUES: UNLINKED";
    }
    document.getElementById("dam-meta-line").textContent =
      `${dam.name} · ${dam.river} · ${dam.operator} · ${dam.dam_type} · ${dam.capacity_hm3} hm³ · regime=${dam.regime}`;

    // Z1 Synoptic chain
    const chainEl = document.getElementById("synoptic-chain");
    const cards = (dam.stations || []).map((st) => {
      const g = st.grandeur || "Q";
      const pts = (detail.stations[`${st.code_station}_${g}`] || []).filter((p) => p.value != null);
      const last = pts.length ? pts[pts.length - 1] : null;
      const unit = g === "H" ? "m" : "m³/s";
      const valStr = last ? `${Number(last.value).toFixed(2)} ${unit}` : "OFFLINE / N/A";
      const tsStr = last ? last.ts : "no sync";
      return `<div class="station-box">
        <div><strong>${esc(st.role)}</strong> · <code>${esc(st.code_station)}</code></div>
        <div>${esc(st.label)}</div>
        <div><strong>${esc(valStr)}</strong></div>
        <div class="muted">${esc(tsStr)}</div>
      </div>`;
    });
    chainEl.innerHTML = cards.length ? cards.join("") : `<div data-state="empty">${esc(t("emptyDam"))}</div>`;

    // Z2 Hydrograph
    renderHydrographSVG(detail);

    // Z3 Vigicrues live SPC bulletin + Regulations & OCR verbatim
    const vSpcEl = document.getElementById("vigi-spc-line");
    const vBulEl = document.getElementById("vigi-bulletin");
    if (vigiDam && vigiDam.vigicrues_linked) {
      const snap = (cachedVigicrues && cachedVigicrues.fetched_at_utc) || "unknown";
      vSpcEl.textContent = `Vigicrues ${vigiDam.spc_name || ""} (station ${vigiDam.matched_station}) · snapshot ${snap} · bulletin issue time ${vigiDam.bulletin_issued || "not provided"}`;
      vBulEl.textContent = `[generated reach list, not an official bulletin text] ${vigiDam.bulletin_excerpt || "No active vigilance warning text."}`;
    } else {
      vSpcEl.textContent = "Vigicrues: station outside Vigicrues network (Hub'Eau live telemetry remains active).";
      vBulEl.textContent = "—";
    }

    const reg = dam.regulation || {};
    document.getElementById("reg-source").textContent = reg.source_label || "No public regulation in registry.";
    const thrList = document.getElementById("reg-thresholds");
    const histItems = (vigiDam && vigiDam.historical_floods) || [];
    const thrHtml = (reg.thresholds || []).map(
      (x) => `<li><strong>${esc(lang === "fr" ? x.label_fr : x.label_en)}</strong>: ${esc(x.value)} (${esc(x.metric)})</li>`
    );
    const histHtml = histItems.map(
      (h) => `<li>[Vigicrues Ref] ${esc(h.label)}: ${h.flow_m3s != null ? esc(h.flow_m3s) + " m³/s" : ""} ${h.height_m != null ? "(" + esc(h.height_m) + " m)" : ""}</li>`
    );
    thrList.innerHTML = thrHtml.concat(histHtml).join("") ||
      `<li>${lang === "fr" ? "Aucune consigne publique publiée dans le registre." : "No public operating thresholds published."}</li>`;

    const ocrEl = document.getElementById("ocr-verbatim");
    const docsMap = (cachedOcr && cachedOcr.docs) || {};
    const matchingDocs = Object.values(docsMap).filter((d) => d && d.ok && (d.dam_ids || []).includes(dam.id));
    if (matchingDocs.length) {
      ocrEl.textContent = matchingDocs
        .map((d) => `[SOURCE FR · ${d.title} · Mistral OCR 4.1 · ${d.latency_ms} ms · ${d.pages} p.]\n${d.excerpt}`)
        .join("\n\n---\n\n");
    } else {
      ocrEl.textContent = lang === "fr"
        ? "Aucun PDF réglementaire OCR en cache pour cet ouvrage (3 PDF officiels EP Loire vérifiés par Mistral OCR 4.1 disponibles sur Villerest)."
        : "No cached OCR regulation PDF for this dam (3 live-verified Mistral OCR 4.1 EP Loire official PDFs available on Villerest).";
    }

    // Human operator logs
    const logUl = document.getElementById("log-list");
    logUl.innerHTML = (detail.operator_log || [])
      .map(
        (e) =>
          `<li><strong>${esc(e.decision)}</strong> · ${esc(e.operator_name)} (${esc(e.created_at.slice(0, 16))}) — ${esc(e.note)}</li>`
      )
      .join("") || `<li class="muted">No signed shift entries yet.</li>`;
  }

  async function loadProof() {
    const resp = await fetch("/api/proof");
    if (!resp.ok) return;
    cachedProof = await resp.json();

    const p2 = cachedProof.p2_benchmark;
    const duelBody = document.querySelector("#duel-table tbody");
    const calibBody = document.querySelector("#calib-table tbody");

    if (p2 && p2.aggregate) {
      document.getElementById("p2-caveat").textContent = lang === "fr" ? p2.caveat_fr : p2.caveat_en;
      const a = p2.aggregate;
      const rows = [
        ["1–6 h", a.scores_1_6h],
        ["7–12 h", a.scores_7_12h],
        ["Top 15% surges", a.scores_surge_top15pct],
      ];
      duelBody.innerHTML = rows
        .map(([lbl, obj]) => {
          const u = obj.T_UNI;
          const f = obj.T_FULL;
          return `<tr><td>${esc(lbl)}</td><td>${u.median_ratio_vs_persist} (${u.wins_vs_persist}/${u.n_dams})</td><td><strong>${f.median_ratio_vs_persist}</strong> (${f.wins_vs_persist}/${f.n_dams})</td></tr>`;
        })
        .join("");

      calibBody.innerHTML = `
        <tr><td>All hours (1–6 h)</td><td>${a.scores_1_6h.T_FULL.cov_q10_q90_pct || a.scores_1_6h.T_FULL.median_cov_q10_q90_pct}%</td><td>CALIBRATED (~80%)</td></tr>
        <tr><td>Top 15% flood surges</td><td>${a.scores_surge_top15pct.T_FULL.median_cov_q10_q90_pct}%</td><td>UNDER-COVERED -> Conformal widening active</td></tr>`;
      document.getElementById("calib-summary").textContent =
        `CPU latency (4 threads): ${a.cpu_probe_4v_3cov_ms} ms/dam (~1.3 s/h for 10 dams).`;
    }

    const live = cachedProof.live_scoreboard || {};
    document.getElementById("proof-sql").textContent = live.audit_sql || "";
    const liveBody = document.querySelector("#live-duel-table tbody");
    liveBody.innerHTML = (live.scored_duel || []).length
      ? live.scored_duel
          .map(
            (r) =>
              `<tr><td>${esc(r.band)}</td><td>${esc(r.arm)}</td><td>${esc(r.n_scored)}</td><td>${esc(r.mae_m3s)}</td><td>${esc(r.cov_raw_pct)}%</td><td><strong>${esc(r.cov_conformal_pct)}%</strong></td></tr>`
          )
          .join("")
      : `<tr><td colspan="6">Awaiting future target hours to realize.</td></tr>`;

    const ledgerBody = document.querySelector("#ledger-table tbody");
    const seals = live.recent_seals || [];
    if (seals.length && !selectedSealId) selectedSealId = seals[0].seal_id;
    ledgerBody.innerHTML = seals
      .map(
        (s) => `<tr>
          <td><input type="radio" name="seal-pick" value="${esc(s.seal_id)}" ${s.seal_id === selectedSealId ? "checked" : ""}></td>
          <td>${esc(s.issued_at)}</td>
          <td>${esc(s.target_time)}</td>
          <td>${esc(s.dam_id)}</td>
          <td>${esc(s.arm)}</td>
          <td>${Number(s.q10).toFixed(1)} / <strong>${Number(s.q50).toFixed(1)}</strong> / ${Number(s.q90).toFixed(1)}</td>
          <td><code>${esc(s.seal_id.slice(0, 12))}…</code></td>
        </tr>`
      )
      .join("");
    ledgerBody.querySelectorAll('input[name="seal-pick"]').forEach((el) => {
      el.addEventListener("change", (ev) => {
        selectedSealId = ev.target.value;
      });
    });
  }

  async function init() {
    applyLabels();
    try {
      const [damsResp, ocrResp, vigiResp] = await Promise.all([fetch("/api/dams"), fetch("/api/ocr-cache"), fetch("/api/vigicrues")]);
      if (ocrResp.ok) cachedOcr = await ocrResp.json();
      if (vigiResp.ok) cachedVigicrues = await vigiResp.json();
      const damsData = await damsResp.json();
      damsList = damsData.dams || [];
      const activeCount = damsList.filter((d) => d.latest_q_m3s != null).length;
      document.getElementById("scope-badge").textContent =
        activeCount < damsList.length ? `ACTIVE ${activeCount}/${damsList.length}` : `${damsList.length} DAMS LIVE`;

      const sel = document.getElementById("dam-select");
      if (!damsList.length) {
        sel.innerHTML = `<option value="">(0 dams)</option>`;
        document.getElementById("synoptic-chain").innerHTML = `<div data-state="empty">${esc(t("emptyDam"))}</div>`;
        return;
      }
      sel.innerHTML = damsList
        .map((d) => `<option value="${esc(d.id)}">${esc(d.name)} (${esc(d.river)})</option>`)
        .join("");
      if (!currentDamId || !damsList.some((d) => d.id === currentDamId)) {
        currentDamId = damsList[0].id;
      }
      sel.value = currentDamId;
      await loadDamDetail(currentDamId);
    } catch (err) {
      document.getElementById("synoptic-chain").innerHTML = `<div data-state="error">API error: ${esc(err)}</div>`;
    }
  }

  // Event bindings
  document.getElementById("dam-select").addEventListener("change", (e) => loadDamDetail(e.target.value));
  document.getElementById("tab-station").addEventListener("click", () => setView("station"));
  document.getElementById("tab-proof").addEventListener("click", () => setView("proof"));
  document.getElementById("btn-lang").addEventListener("click", () => {
    lang = lang === "en" ? "fr" : "en";
    applyLabels();
    if (currentDamId) loadDamDetail(currentDamId);
    if (cachedProof) loadProof();
  });
  document.getElementById("btn-open-sandbox").addEventListener("click", () => setSandbox(true));
  document.getElementById("btn-exit-sandbox").addEventListener("click", () => setSandbox(false));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") setSandbox(false);
  });

  document.querySelectorAll("#sandbox-bar button[data-scenario]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const scenario = btn.getAttribute("data-scenario");
      const outEl = document.getElementById("sandbox-output");
      outEl.textContent = `Running isolated sandbox scenario: ${scenario}...`;
      const r = await fetch("/api/stress-test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dam_id: currentDamId || "genissiat", scenario }),
      });
      const data = await r.json();
      outEl.textContent = JSON.stringify(data, null, 2);
    });
  });

  document.getElementById("btn-mistral-brief").addEventListener("click", async () => {
    const box = document.getElementById("brief-box");
    const meta = document.getElementById("brief-meta");
    box.textContent = "Calling Mistral Large 4 (read-only)...";
    const r = await fetch("/api/mistral/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dam_id: currentDamId, lang, use_large: true }),
    });
    const d = await r.json();
    if (!d.ok) {
      box.setAttribute("data-state", "error");
      const det = d.detail || {};
      box.textContent = `DEGRADED (${d.error_code || det.error_code}): ${d.error_detail || det.detail || ""}`;
      meta.textContent = `model=${d.model}`;
    } else {
      box.removeAttribute("data-state");
      box.textContent = d.brief;
      meta.textContent = `${d.model} · ${d.latency_ms} ms · €${d.estimated_cost_eur} · trace=${d.trace_id}`;
    }
  });

  document.getElementById("btn-voxtral-mic").addEventListener("click", async () => {
    const btn = document.getElementById("btn-voxtral-mic");
    const fb = document.getElementById("log-feedback");
    if (mediaRecorder && mediaRecorder.state === "recording") {
      mediaRecorder.stop();
      btn.textContent = "Mic: Voxtral Shift Note";
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      fb.textContent = "MIC_UNAVAILABLE: browser MediaRecorder not supported.";
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      recordedChunks = [];
      mediaRecorder = new MediaRecorder(stream);
      mediaRecorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) recordedChunks.push(ev.data);
      };
      mediaRecorder.onstop = async () => {
        stream.getTracks().forEach((tr) => tr.stop());
        const blob = new Blob(recordedChunks, { type: "audio/webm" });
        const buf = await blob.arrayBuffer();
        const bytes = new Uint8Array(buf);
        let bin = "";
        for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
        fb.textContent = "Transcribing via Voxtral Mini Transcribe 3...";
        const r = await fetch("/api/mistral/voice", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ dam_id: currentDamId, audio_b64: btoa(bin), file_name: "shift_note.webm" }),
        });
        const d = await r.json();
        if (!d.ok) {
          fb.textContent = `VOXTRAL_ERROR (${d.error_code}): ${d.error_detail}`;
        } else {
          document.getElementById("log-note").value = d.transcript || "";
          fb.textContent = `Voxtral OK (${d.latency_ms} ms) — review and click Sign Human Log.`;
        }
      };
      mediaRecorder.start();
      btn.textContent = "Stop Recording (Voxtral)";
      fb.textContent = "Recording French/English shift handover...";
    } catch (err) {
      fb.textContent = `MIC_DENIED: ${err}`;
    }
  });

  document.getElementById("log-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fb = document.getElementById("log-feedback");
    const r = await fetch("/api/log", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dam_id: currentDamId,
        operator_name: document.getElementById("log-operator").value,
        decision: document.getElementById("log-decision").value,
        note: document.getElementById("log-note").value,
      }),
    });
    const d = await r.json();
    if (!r.ok) {
      fb.textContent = `BLOCKED: ${(d.detail && d.detail.detail) || JSON.stringify(d)}`;
    } else {
      fb.textContent = `Signed (${d.entry_id.slice(0, 8)})`;
      document.getElementById("log-note").value = "";
      loadDamDetail(currentDamId);
    }
  });

  document.getElementById("btn-verify-seal").addEventListener("click", async () => {
    const box = document.getElementById("seal-verify-box");
    if (!selectedSealId) {
      box.textContent = "No seal selected.";
      return;
    }
    const r = await fetch(`/api/proof/verify/${encodeURIComponent(selectedSealId)}`);
    const d = await r.json();
    box.textContent = JSON.stringify(d, null, 2);
  });

  init();
})();
