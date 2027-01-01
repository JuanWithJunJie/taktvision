(() => {
  const HAND_CONNECTIONS = [
    [0,1],[1,2],[2,3],[3,4],
    [0,5],[5,6],[6,7],[7,8],
    [5,9],[9,10],[10,11],[11,12],
    [9,13],[13,14],[14,15],[15,16],
    [13,17],[17,18],[18,19],[19,20],[0,17]
  ];

  const el = (id) => document.getElementById(id);
  const esc = (value) => String(value).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const modal = el("configModal");
  const canvas = el("demoCanvas");
  const ctx = canvas.getContext("2d");
  const mjpeg = el("mjpegStream");

  let currentConfig = null;
  let mjpegActive = false;

  function showToast(msg) {
    const t = el("toast");
    (modal.open ? modal : document.body).append(t);
    t.textContent = msg;
    t.classList.remove("hidden");
    clearTimeout(t._timer);
    t._timer = setTimeout(() => t.classList.add("hidden"), 2600);
  }

  async function api(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(txt || `HTTP ${res.status}`);
    }
    return res.json();
  }

  function updateClock() {
    el("clockText").textContent = new Date().toLocaleTimeString("en-GB", { hour12: false });
  }
  setInterval(updateClock, 1000);
  updateClock();

  function statusLabel(st) {
    const map = {
      idle: "待机",
      active: "进行中",
      completed: "已完成",
      slow: "偏慢",
      timeout: "超时跳过",
    };
    return map[st] || st;
  }

  function drawDemoWorkstation(state) {
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Subtle precision grid
    ctx.strokeStyle = "rgba(56, 189, 248, 0.06)";
    ctx.lineWidth = 1;
    for (let x = 0; x < w; x += 48) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    }
    for (let y = 0; y < h; y += 48) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }

    const steps = state?.steps || [];
    const activeIdx = state?.active_index ?? 0;
    const n = Math.max(steps.length, 1);
    const padX = 56;
    const zoneW = (w - padX * 2 - (n - 1) * 18) / n;
    const zoneY = 92;
    const zoneH = 290;

    // Draw station zones matching dynamic N steps
    steps.forEach((s, idx) => {
      const zx = padX + idx * (zoneW + 18);
      const isAct = idx === activeIdx && state.running;
      ctx.fillStyle = isAct ? "rgba(245, 158, 11, 0.09)" : "rgba(15, 23, 36, 0.72)";
      ctx.strokeStyle =
        s.status === "completed" ? "rgba(16, 185, 129, 0.55)" :
        s.status === "slow" ? "rgba(245, 158, 11, 0.75)" :
        s.status === "timeout" ? "rgba(251, 113, 133, 0.75)" :
        isAct ? "rgba(34, 211, 238, 0.75)" : "rgba(56, 189, 248, 0.16)";
      ctx.lineWidth = isAct ? 2 : 1;
      ctx.beginPath();
      ctx.roundRect(zx, zoneY, zoneW, zoneH, 12);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = isAct ? "#22d3ee" : "#7f95b0";
      ctx.font = "700 13px ui-monospace, Consolas, monospace";
      ctx.fillText(s.code, zx + 12, zoneY + 24);
      ctx.fillStyle = "#dce7f5";
      ctx.font = "600 13px Inter, Microsoft YaHei, sans-serif";
      ctx.fillText(s.display_name || s.label, zx + 12, zoneY + 46, zoneW - 24);
    });

    // Top telemetry stamp
    ctx.fillStyle = "rgba(34, 211, 238, 0.85)";
    ctx.font = "600 12px ui-monospace, Consolas, monospace";
    ctx.fillText(
      state?.running
        ? `LIVE KINEMATICS · ${state.is_demo ? "WORKSTATION SIMULATOR (252-DIM)" : "CAMERA"} · FRAME #${state.frame?.frame_index ?? 0}`
        : "STANDBY · CLICK '开始监测' TO LAUNCH LIVE SOP TRACKING",
      24,
      36
    );

    // Draw articulated 21-point dual hands
    const hands = state?.running ? state.hands : [];
    hands.forEach((hand, hIdx) => {
      const lms = hand.landmarks || [];
      if (lms.length < 21) return;
      ctx.strokeStyle = hIdx === 0 ? "rgba(34, 211, 238, 0.9)" : "rgba(16, 185, 129, 0.9)";
      ctx.lineWidth = 2.4;
      HAND_CONNECTIONS.forEach(([a, b]) => {
        ctx.beginPath();
        ctx.moveTo(lms[a][0] * w, lms[a][1] * h);
        ctx.lineTo(lms[b][0] * w, lms[b][1] * h);
        ctx.stroke();
      });
      lms.forEach((pt, pIdx) => {
        ctx.beginPath();
        ctx.arc(pt[0] * w, pt[1] * h, pIdx === 0 ? 5.5 : 3.2, 0, Math.PI * 2);
        ctx.fillStyle = pIdx === 0 ? "#f59e0b" : "#e2ecf8";
        ctx.fill();
      });
    });
  }

  function renderCtChart(cycleTimes, taktTarget) {
    const wrap = el("ctChartWrap");
    if (!cycleTimes || cycleTimes.length === 0) {
      wrap.innerHTML = '<div class="empty-hint">完成首个周期后显示用时趋势</div>';
      return;
    }
    const w = 360, h = 135, padL = 34, padR = 14, padT = 16, padB = 22;
    const vmax = Math.max(...cycleTimes, taktTarget) * 1.18 || 1;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const yOf = (v) => padT + ((vmax - v) / vmax) * plotH;
    const ty = yOf(taktTarget);
    const recent = cycleTimes.slice(-16);
    const startIdx = cycleTimes.length - recent.length;
    const pts = [];
    const dots = [];
    recent.forEach((v, i) => {
      const x = padL + (recent.length === 1 ? plotW / 2 : (i * plotW) / (recent.length - 1));
      const y = yOf(v);
      pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
      const col = v <= taktTarget ? "#22d3ee" : "#fb7185";
      dots.push(`<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.5" fill="${col}"><title>C${startIdx + i + 1}: ${v}s</title></circle>`);
    });
    const poly = recent.length >= 2 ? `<polyline points="${pts.join(" ")}" fill="none" stroke="#22d3ee" stroke-width="2.2"/>` : "";
    wrap.innerHTML = `
      <svg width="100%" viewBox="0 0 ${w} ${h}">
        <line x1="${padL}" y1="${padT}" x2="${w - padR}" y2="${padT}" stroke="#1d2b3e" stroke-width="1"/>
        <line x1="${padL}" y1="${padT + plotH}" x2="${w - padR}" y2="${padT + plotH}" stroke="#1d2b3e" stroke-width="1"/>
        <text x="${padL - 5}" y="${padT + 4}" fill="#7f95b0" font-size="10" text-anchor="end">${vmax.toFixed(0)}s</text>
        <text x="${padL - 5}" y="${padT + plotH + 3}" fill="#7f95b0" font-size="10" text-anchor="end">0s</text>
        <line x1="${padL}" y1="${ty.toFixed(1)}" x2="${w - padR}" y2="${ty.toFixed(1)}" stroke="#f59e0b" stroke-dasharray="5,4" stroke-width="1.4"/>
        <text x="${w - padR}" y="${(ty - 4).toFixed(1)}" fill="#f59e0b" font-size="10" text-anchor="end">Takt ${taktTarget.toFixed(1)}s</text>
        ${poly}${dots.join("")}
      </svg>`;
  }

  function renderSteps(steps, activeIdx, frame) {
    const grid = el("stepsGrid");
    grid.innerHTML = steps.map((s, idx) => {
      const confPct = Math.round((s.confidence || 0) * 100);
      const cls = `step-card is-${s.status}`;
      let durText = s.target_sec ? `目标 ${s.target_sec}s` : "无目标限制";
      if (s.duration_sec != null) {
        durText = `耗时 ${s.duration_sec.toFixed(2)}s`;
      } else if (idx === activeIdx && frame) {
        durText = `已用 ${(frame.stage_elapsed_sec || 0).toFixed(1)}s`;
      }
      const badgeColor =
        s.status === "completed" ? "ok" :
        s.status === "active" || s.status === "slow" ? "warn" :
        s.status === "timeout" ? "danger" : "muted";
      return `
        <div class="${cls}">
          <div class="step-top">
            <span class="step-code">${esc(s.code)}</span>
            <span class="step-badge ${badgeColor}">${statusLabel(s.status)}</span>
          </div>
          <div class="step-name">${esc(s.display_name)}</div>
          <div class="step-meta">
            <span class="mono">${durText}</span>
            <span class="mono">${idx === activeIdx ? confPct + "%" : esc(s.label)}</span>
          </div>
          <div class="step-bar"><div class="step-bar-fill" style="width:${idx === activeIdx ? confPct : (s.status === "completed" || s.status === "slow" ? 100 : 0)}%"></div></div>
        </div>`;
    }).join("");
  }

  function renderBottlenecks(breakdown) {
    const box = el("bottleneckList");
    if (!breakdown || breakdown.length === 0) return;
    const maxSec = Math.max(...breakdown.map((b) => Math.max(b.avg_duration_sec || 0, b.target_sec || 0)), 1);
    box.innerHTML = breakdown.map((b) => {
      const avg = b.avg_duration_sec;
      const pct = avg != null ? Math.min(100, (avg / maxSec) * 100) : 0;
      const cls = b.timeout_count > 0 ? "is-bad" : (b.target_sec && avg && avg > b.target_sec ? "is-over" : "");
      return `
        <div class="bn-row">
          <div class="bn-head">
            <span><strong>${esc(b.code)}</strong> ${esc(b.display_name)}</span>
            <span class="mono">${avg != null ? avg.toFixed(2) + "s" : "--"}${b.target_sec ? " / " + b.target_sec + "s" : ""}${b.timeout_count ? ` · 超时×${b.timeout_count}` : ""}</span>
          </div>
          <div class="bn-track"><div class="bn-fill ${cls}" style="width:${pct.toFixed(1)}%"></div></div>
        </div>`;
    }).join("");
  }

  function renderEvents(events) {
    el("eventCount").textContent = `${events.length} 条`;
    const list = el("eventList");
    if (!events.length) {
      list.innerHTML = '<div class="empty-hint">暂无事件记录</div>';
      return;
    }
    list.innerHTML = events.map((e) => {
      const dot =
        e.kind === "cycle_completed" ? "ev-accent" :
        e.quality === "timeout" ? "ev-danger" :
        e.quality === "slow" ? "ev-warn" : "ev-ok";
      const tag =
        e.kind === "cycle_completed"
          ? `CT ${e.duration_sec.toFixed(2)}s (${e.quality === "on_takt" ? "达标" : "超拍"})`
          : `${e.duration_sec.toFixed(2)}s · ${e.quality}`;
      return `
        <div class="ev-row">
          <div class="ev-left">
            <span class="ev-dot ${dot}"></span>
            <span><strong>C${e.cycle}</strong> ${esc(e.step_code)} ${esc(e.step_name)}</span>
          </div>
          <span class="mono muted">${tag}</span>
        </div>`;
    }).join("");
  }

  function applyState(state) {
    const sum = state.summary;
    const st = sum.station;

    el("metaFactory").textContent = st.factory;
    el("metaLine").textContent = st.line;
    el("metaStation").textContent = st.station;
    el("metaTakt").textContent = `${Number(st.takt_target_sec).toFixed(1)}s`;
    el("backendBadge").textContent = `backend: ${state.backend}`;

    // Status pill & watchdog
    const pill = el("statusPill");
    pill.className = "status-pill";
    if (!state.watchdog_ok) {
      pill.textContent = "● WATCHDOG ALERT";
      pill.classList.add("status-failed");
    } else if (state.source_status === "failed") {
      pill.textContent = "● SOURCE ERROR";
      pill.classList.add("status-failed");
    } else if (state.paused) {
      pill.textContent = "● PAUSED";
      pill.classList.add("status-paused");
    } else if (state.running) {
      pill.textContent = state.is_demo ? "● LIVE · DEMO" : "● LIVE · STREAM";
      pill.classList.add("status-running");
    } else {
      pill.textContent = "● IDLE";
      pill.classList.add("status-idle");
    }

    // Error banner
    const errEl = el("errorBanner");
    if (state.last_error) {
      errEl.textContent = `错误：${state.last_error}`;
      errEl.classList.remove("hidden");
    } else {
      errEl.classList.add("hidden");
    }

    // Toggle MJPEG vs Demo Canvas
    if (state.has_video_stream && !state.is_demo) {
      if (!mjpegActive) {
        mjpeg.src = `/stream/video?t=${Date.now()}`;
        mjpegActive = true;
      }
      mjpeg.classList.remove("hidden");
      canvas.classList.add("hidden");
    } else {
      mjpegActive = false;
      mjpeg.classList.add("hidden");
      canvas.classList.remove("hidden");
      drawDemoWorkstation(state);
    }

    // HUD
    const f = state.running ? state.frame || {} : {};
    el("hudExpected").textContent = `${f.expected_code || ""} ${f.expected_name || "--"}`.trim();
    el("hudPred").textContent = f.top_label || "--";
    el("hudConf").textContent = `${((f.expected_confidence || 0) * 100).toFixed(1)}%`;
    el("hudHit").textContent = `${f.hit_streak ?? 0}/${f.confirm_frames ?? 4}`;
    el("hudTime").textContent = `${Number(f.t_sec || 0).toFixed(1)}s`;
    const top3 = (f.top_candidates || []).map((c) => `${c.label}:${(c.confidence * 100).toFixed(0)}%`).join(" | ");
    el("top3Text").textContent = `Top-3: ${top3 || "--"}`;

    // KPIs
    el("cycleLabel").textContent = `Cycle #${sum.current_cycle}`;
    el("kpiCycles").textContent = String(sum.completed_cycles);
    el("kpiLatestCt").textContent = sum.latest_ct_sec != null ? `${sum.latest_ct_sec.toFixed(2)}s` : "--";
    el("kpiAvgCt").textContent = sum.avg_ct_sec != null ? `${sum.avg_ct_sec.toFixed(2)}s` : "--";
    el("kpiTaktRate").textContent = sum.completed_cycles ? `${sum.takt_adherence_pct.toFixed(1)}%` : "—";
    el("kpiSlow").textContent = String(sum.slow_steps);
    el("kpiTimeout").textContent = String(sum.timeout_steps);
    const hasSteps = sum.pass_steps + sum.timeout_steps > 0;
    el("kpiPassRate").textContent = hasSteps ? `${Math.round(sum.pass_rate_pct)}%` : "—";

    const circ = 226.2;
    const offset = hasSteps ? circ * (1 - sum.pass_rate_pct / 100) : circ;
    el("ringProgress").style.strokeDashoffset = offset.toFixed(1);
    el("ringProgress").style.stroke =
      sum.pass_rate_pct >= 90 ? "#10b981" : sum.pass_rate_pct >= 70 ? "#f59e0b" : "#fb7185";

    el("btnStart").disabled = state.running;
    el("btnPause").disabled = el("btnStop").disabled = el("btnMarkSample").disabled = !state.running;
    el("btnPause").textContent = state.paused ? "继续" : "暂停";
    // Telemetry arrives every 80 ms. Keep the user's value while dragging.
    if (!el("thresholdSlider").matches(":active")) {
      el("thresholdSlider").value = String(state.confidence_threshold);
      el("thresholdVal").textContent = Number(state.confidence_threshold).toFixed(2);
    }

    renderSteps(state.steps || [], state.active_index, f);
    renderCtChart(sum.cycle_times_sec || [], sum.takt_target_sec || 12.0);
    renderBottlenecks(sum.step_breakdown || []);
    renderEvents(state.recent_events || []);
  }

  function connectTelemetry() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/telemetry`);
    ws.onmessage = (ev) => {
      applyState(JSON.parse(ev.data));
    };
    ws.onclose = () => {
      el("statusPill").className = "status-pill status-failed";
      el("statusPill").textContent = "连接中断，正在重连";
      setTimeout(connectTelemetry, 1500);
    };
  }

  // Controls
  el("sourcePreset").addEventListener("change", (e) => {
    const isRtsp = e.target.value === "rtsp";
    el("customSource").classList.toggle("hidden", !isRtsp);
  });

  el("btnStart").addEventListener("click", async () => {
    const preset = el("sourcePreset").value;
    const src = preset === "rtsp" ? el("customSource").value.trim() : preset;
    if (preset === "rtsp" && !src) {
      showToast("请先输入 RTSP 地址");
      return;
    }
    try {
      await api("/api/control/start", {
        method: "POST",
        body: JSON.stringify({
          source: src,
          confidence_threshold: parseFloat(el("thresholdSlider").value),
        }),
      });
      showToast("已启动监测");
    } catch (err) {
      showToast(`启动失败：${err.message}`);
    }
  });

  el("btnPause").addEventListener("click", async () => {
    await api("/api/control/pause", { method: "POST" });
  });

  el("btnStop").addEventListener("click", async () => {
    await api("/api/control/stop", { method: "POST" });
    showToast("已停止监测");
  });

  el("btnReset").addEventListener("click", async () => {
    await api("/api/control/reset", { method: "POST" });
    showToast("统计数据已重置");
  });

  el("btnMarkSample").addEventListener("click", async () => {
    try {
      const res = await api("/api/control/mark-sample", { method: "POST" });
      showToast(`已标记困难样本：${res.label}`);
    } catch (err) {
      showToast("请先启动监测再标记样本");
    }
  });

  el("thresholdSlider").addEventListener("input", (e) => {
    el("thresholdVal").textContent = Number(e.target.value).toFixed(2);
  });
  el("thresholdSlider").addEventListener("change", async (e) => {
    await api("/api/control/threshold", {
      method: "POST",
      body: JSON.stringify({ confidence_threshold: parseFloat(e.target.value) }),
    });
  });

  el("videoUpload").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await fetch("/api/control/upload-video", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      await api("/api/control/start", {
        method: "POST",
        body: JSON.stringify({ source: data.path }),
      });
      showToast(`已上传并启动视频：${data.filename}`);
    } catch (err) {
      showToast(`上传失败：${err.message}`);
    } finally {
      e.target.value = "";
    }
  });

  function renderSimpleMarkdown(md) {
    const inline = (s) => esc(s)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*(.+?)\*/g, "<em>$1</em>");
    const lines = String(md || "").split(/\r?\n/);
    let html = "";
    let inList = false;
    for (const raw of lines) {
      const line = raw.trim();
      if (!line) {
        if (inList) { html += "</ul>"; inList = false; }
        continue;
      }
      if (line.startsWith("- ") || line.startsWith("* ")) {
        if (!inList) { html += "<ul>"; inList = true; }
        html += `<li>${inline(line.slice(2))}</li>`;
      } else if (line.startsWith("> ")) {
        if (inList) { html += "</ul>"; inList = false; }
        html += `<blockquote>${inline(line.slice(2))}</blockquote>`;
      } else {
        if (inList) { html += "</ul>"; inList = false; }
        html += `<p>${inline(line)}</p>`;
      }
    }
    if (inList) html += "</ul>";
    return html;
  }

  // Grok Diagnostics
  el("btnDiagnose").addEventListener("click", async () => {
    const out = el("grokOutput");
    out.textContent = "正在分析工位节拍与异常事件...";
    try {
      const key = el("grokKeyInput").value.trim() || null;
      const res = await api("/api/diagnose", {
        method: "POST",
        body: JSON.stringify({ api_key: key }),
      });
      out.classList.remove("muted");
      out.innerHTML =
        `<div class="grok-meta"><span>${esc(res.provider)} · ${esc(res.model)}</span>` +
        `<span>${res.bottleneck_step ? "瓶颈工序 " + esc(res.bottleneck_step) : ""}</span></div>` +
        `<div class="grok-headline">${esc(res.headline)}</div>` +
        renderSimpleMarkdown(res.analysis_markdown);
    } catch (err) {
      out.textContent = `诊断失败：${err.message}`;
    }
  });

  // Dynamic N-step Config Modal
  function appendStep(step, index) {
    const list = el("stepsEditorList");
    const row = el("stepTemplate").content.firstElementChild.cloneNode(true);
    if (index != null) row.dataset.idx = index;
    row.querySelector(".se-code").value = step.code;
    row.querySelector(".se-label").value = step.label;
    row.querySelector(".se-name").value = step.display_name;
    row.querySelector(".se-target").value = step.target_sec ?? "";
    row.querySelector(".se-del").addEventListener("click", () => {
      if (list.children.length <= 1) return showToast("至少保留 1 个 SOP 步骤");
      row.remove();
    });
    list.appendChild(row);
  }

  async function openConfigModal() {
    currentConfig = await api("/api/config");
    el("cfgFactory").value = currentConfig.station.factory;
    el("cfgLine").value = currentConfig.station.line;
    el("cfgStation").value = currentConfig.station.station;
    el("cfgTakt").value = currentConfig.station.takt_target_sec;
    el("cfgTimeout").value = currentConfig.engine.step_timeout_sec;
    el("cfgMesUrl").value = currentConfig.mes.endpoint || "";
    el("cfgMesEnabled").checked = currentConfig.mes.enabled;
    el("stepsEditorList").replaceChildren();
    currentConfig.steps.forEach(appendStep);
    modal.showModal();
  }

  el("btnOpenConfig").addEventListener("click", () => {
    openConfigModal().catch((err) => showToast(`配置加载失败：${err.message}`));
  });
  el("btnCloseConfig").addEventListener("click", () => modal.close());
  el("btnCancelConfig").addEventListener("click", () => modal.close());

  el("btnAddStep").addEventListener("click", () => {
    const list = el("stepsEditorList");
    const codes = new Set(Array.from(list.querySelectorAll(".se-code"), (input) => input.value.trim()));
    let n = list.children.length + 1;
    while (codes.has(`OP${n}`)) n++;
    appendStep({ code: `OP${n}`, label: `step_${n}`, display_name: `工序 ${n}`, target_sec: 2.5 });
    list.lastElementChild.querySelector(".se-code").focus();
  });

  el("btnSaveConfig").addEventListener("click", async () => {
    el("cfgMesUrl").required = el("cfgMesEnabled").checked;
    for (const input of modal.querySelectorAll("input")) {
      if (!input.reportValidity()) return;
    }
    const rows = Array.from(el("stepsEditorList").querySelectorAll(".step-edit-row"));
    const steps = rows.map((r) => {
      const targetVal = r.querySelector(".se-target").value.trim();
      return {
        ...currentConfig.steps[r.dataset.idx],
        code: r.querySelector(".se-code").value.trim(),
        label: r.querySelector(".se-label").value.trim(),
        display_name: r.querySelector(".se-name").value.trim(),
        target_sec: targetVal ? parseFloat(targetVal) : null,
      };
    });
    if (steps.some((s) => !s.code || !s.label || !s.display_name)) {
      return showToast("请填写每道工序的编号、标签和显示名称");
    }

    const updated = structuredClone(currentConfig);
    updated.station.factory = el("cfgFactory").value.trim() || updated.station.factory;
    updated.station.line = el("cfgLine").value.trim() || updated.station.line;
    updated.station.station = el("cfgStation").value.trim() || updated.station.station;
    updated.station.takt_target_sec = parseFloat(el("cfgTakt").value) || 12.0;
    updated.engine.step_timeout_sec = parseFloat(el("cfgTimeout").value) || 6.5;
    updated.mes.endpoint = el("cfgMesUrl").value.trim();
    updated.mes.enabled = el("cfgMesEnabled").checked;
    updated.steps = steps;

    try {
      await api("/api/config", { method: "PUT", body: JSON.stringify(updated) });
      modal.close();
      showToast("工位配置已更新");
    } catch (err) {
      showToast(`保存失败：${err.message}`);
    }
  });

  // Boot
  api("/api/state").then(applyState).catch(() => showToast("正在等待实时数据"));
  connectTelemetry();
})();
