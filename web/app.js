/* WasteProcessor Web App — Vanilla JS Client */
(() => {
  "use strict";

  const SVG_ICONS = {
    cpu: `<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>`,
    wrench: `<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/>`,
    "battery-warning": `<path d="M14 7h2a2 2 0 0 1 2 2v6a2 2 0 0 1-2 2h-2M6 7H4a2 2 0 0 0-2 2v6a2 2 0 0 0 2 2h2M22 11v2M10 7v6M10 17h.01"/>`,
    package: `<path d="m7.5 4.27 9 5.15M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/><path d="m3.3 7 8.7 5 8.7-5M12 22V12"/>`,
    "trash-2": `<path d="M3 6h18M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/><line x1="10" x2="10" y1="11" y2="17"/><line x1="14" x2="14" y1="11" y2="17"/>`,
    wine: `<path d="M8 22h8M7 10h10M12 15v7M12 15a5 5 0 0 0 5-5c0-2-.5-4-2-8H9c-1.5 4-2 6-2 8a5 5 0 0 0 5 5Z"/>`,
    lightbulb: `<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6M10 22h4"/>`,
    cylinder: `<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/>`,
    leaf: `<path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/><path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>`,
    "file-text": `<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4M10 9H8M16 13H8M16 17H8"/>`,
    milk: `<path d="M8 2h8M9 2v2.789a4 4 0 0 1-.672 2.219l-.656.984A4 4 0 0 0 7 10.212V20a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2v-9.789a4 4 0 0 0-.672-2.219l-.656-.984A4 4 0 0 1 15 4.788V2"/>`,
    shirt: `<path d="M20.38 3.46 16 2a4 4 0 0 1-8 0L3.62 3.46a2 2 0 0 0-1.34 2.23l.58 3.47a1 1 0 0 0 .99.84H6v10c0 1.1.9 2 2 2h8a2 2 0 0 0 2-2V10h2.15a1 1 0 0 0 .99-.84l.58-3.47a2 2 0 0 0-1.34-2.23z"/>`,
    "help-circle": `<circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3M12 17h.01"/>`,
  };

  function iconSvg(key) {
    const inner = SVG_ICONS[key] || SVG_ICONS["help-circle"];
    return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${inner}</svg>`;
  }

  function esc(val) {
    const d = document.createElement("div");
    d.textContent = val == null ? "" : String(val);
    return d.innerHTML;
  }

  function catColorVar(groupKey) {
    const map = {
      recyclable: "var(--cat-recyclable)",
      organic: "var(--cat-organic)",
      hazardous: "var(--cat-hazardous)",
      ewaste: "var(--cat-ewaste)",
      industrial: "var(--cat-industrial)",
      textile: "var(--cat-textile)",
      general: "var(--cat-general)",
    };
    return map[groupKey] || "var(--cat-unknown)";
  }

  function fmtPct(val, digits = 1) {
    if (val == null || Number.isNaN(Number(val))) return "N/A";
    return `${(Number(val) * 100).toFixed(digits)}%`;
  }

  const state = {
    activeTab: "analyze",
    status: { loaded: false, metadata: {}, guide: [] },
    selectedFile: null,
    selectedPreviewUrl: null,
    batchFiles: [],
    batchRows: [],
    guideFilter: "all",
    guideSearch: "",
    // Live camera
    liveStream: null,
    liveTimer: null,
    liveBusy: false,
    emaProbs: null,
    sessionCounts: {},
    lastCounted: null,
  };

  const $ = (id) => document.getElementById(id);

  // ---------- Theme ----------
  function initTheme() {
    const saved = localStorage.getItem("wp-theme");
    const theme = saved === "dark" || saved === "light" ? saved : "light";
    applyTheme(theme);
    $("theme-toggle").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
      localStorage.setItem("wp-theme", next);
    });
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    $("theme-icon-moon").classList.toggle("hidden", theme === "dark");
    $("theme-icon-sun").classList.toggle("hidden", theme !== "dark");
  }

  // ---------- Tabs ----------
  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".view").forEach((sec) => {
      sec.classList.toggle("is-active", sec.id === `view-${tabName}`);
    });
    if (tabName !== "live") {
      stopLiveCamera();
    }
    if (history.replaceState) {
      history.replaceState(null, "", `#${tabName}`);
    }
  }

  function initNav() {
    document.querySelectorAll("[data-tab]").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    document.querySelectorAll("[data-nav], [data-jump]").forEach((el) => {
      el.addEventListener("click", (e) => {
        e.preventDefault();
        switchTab(el.dataset.nav || el.dataset.jump);
      });
    });
    const hash = window.location.hash.replace("#", "");
    if (["analyze", "live", "batch", "guide"].includes(hash)) {
      switchTab(hash);
    }
    document.addEventListener("visibilitychange", () => {
      if (document.hidden && state.liveStream) {
        stopLiveCamera();
      }
    });
  }

  // ---------- Status & Guide ----------
  async function loadStatus() {
    try {
      const res = await fetch("/api/status");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.status = data;
      renderStatus();
      renderGuide();
      renderModelSpec();
    } catch (err) {
      $("status-pill").className = "status-pill is-missing";
      $("status-pill-text").textContent = "Mất kết nối API";
    }
  }

  function renderStatus() {
    const pill = $("status-pill");
    const txt = $("status-pill-text");
    const banner = $("model-banner");
    const m = state.status.metadata || {};
    if (state.status.loaded) {
      pill.className = "status-pill is-ready";
      const dev = String(m.device || "cpu").toUpperCase();
      txt.textContent = `Sẵn sàng · ${dev}`;
      banner.classList.add("hidden");
    } else {
      pill.className = "status-pill is-missing";
      txt.textContent = "Chưa có model";
      banner.classList.remove("hidden");
    }
  }

  function renderModelSpec() {
    const container = $("model-spec-card");
    const m = state.status.metadata || {};
    if (!state.status.loaded) {
      container.innerHTML = `
        <div class="spec-empty">
          Chưa tìm thấy tệp trọng số <code>waste_classifier.pth</code>.
          Hãy huấn luyện mô hình trên GPU Google Colab bằng <code>notebooks/train_waste_colab.ipynb</code>
          hoặc chạy <code>python train_model.py</code> sau khi chuẩn bị dữ liệu, rồi khởi động lại ứng dụng.
        </div>`;
      return;
    }
    const rows = [
      ["Tệp trọng số", `<code class="mono">${esc(m.model_path || "waste_classifier.pth")}</code>`],
      ["Kiến trúc", `<code class="mono">${esc(m.arch || "N/A")}</code>`],
      ["Thiết bị suy luận", `<code class="mono">${esc(String(m.device || "cpu").toUpperCase())}</code>`],
      ["Kích thước đầu vào", `<span class="mono">${esc(m.img_size || 224)} × ${esc(m.img_size || 224)} px</span>`],
      ["Số nhóm rác", `<span class="mono">${esc(m.num_classes || 0)}</span>`],
      ["Val Acc / Macro F1", `<span class="mono">${fmtPct(m.val_acc)} / ${fmtPct(m.val_macro_f1)}</span>`],
      ["Test Acc / Macro F1", `<span class="mono">${fmtPct(m.test_acc)} / ${fmtPct(m.test_macro_f1)}</span>`],
      ["Test TTA (3x) Acc", `<span class="mono">${fmtPct(m.test_tta_acc)}</span>`],
      ["Thời điểm huấn luyện (UTC)", `<span class="mono">${esc(m.trained_at || "Không rõ")}</span>`],
    ];
    container.innerHTML = `<table class="spec-table"><tbody>${rows
      .map(([k, v]) => `<tr><th>${k}</th><td>${v}</td></tr>`)
      .join("")}</tbody></table>`;
  }

  function renderGuide() {
    const entries = state.status.guide || [];
    const q = state.guideSearch.trim().toLowerCase();
    const filter = state.guideFilter;
    const filtered = entries.filter((item) => {
      if (filter === "other") {
        if (!["industrial", "textile", "general"].includes(item.group_key)) return false;
      } else if (filter !== "all" && item.group_key !== filter) {
        return false;
      }
      if (!q) return true;
      const hay = `${item.name} ${item.label_en} ${item.type} ${item.bin_color} ${item.disposal}`.toLowerCase();
      return hay.includes(q);
    });

    $("guide-count").textContent = `Hiển thị ${filtered.length} / ${entries.length} nhóm rác`;
    const grid = $("guide-grid");
    if (!filtered.length) {
      grid.innerHTML = `<div class="panel" style="grid-column: 1 / -1; text-align:center; color:var(--text-muted);">Không tìm thấy nhóm rác phù hợp với từ khóa "${esc(state.guideSearch)}".</div>`;
      return;
    }

    grid.innerHTML = filtered
      .map((item) => {
        const c = catColorVar(item.group_key);
        return `
          <article class="guide-card" style="--card-color:${c};">
            <div class="guide-card-head">
              <div class="cat-icon-box" style="--result-color:${c};">${iconSvg(item.icon_key)}</div>
              <div>
                <h3 class="guide-card-title">${esc(item.name)}</h3>
                <span class="cat-pill" style="--pill-color:${c};">${esc(item.type)}</span>
              </div>
            </div>
            <div class="guide-bin">${esc(item.bin_color)}</div>
            <p class="guide-desc">${esc(item.disposal)}</p>
            <p class="guide-tip">${esc(item.eco_tip)}</p>
          </article>`;
      })
      .join("");
  }

  function initGuideControls() {
    $("guide-search").addEventListener("input", (e) => {
      state.guideSearch = e.target.value;
      renderGuide();
    });
    document.querySelectorAll(".filter-chips .chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        document.querySelectorAll(".filter-chips .chip").forEach((c) => c.classList.remove("is-active"));
        chip.classList.add("is-active");
        state.guideFilter = chip.dataset.filter;
        renderGuide();
      });
    });
  }

  // ---------- Result Renderer ----------
  function buildResultHtml(guidance, confidence, topK, metaNote, lowThreshold = 0.55) {
    const color = catColorVar(guidance.group_key);
    const pct = Math.max(0, Math.min(100, Number(confidence) * 100));
    const lowWarn =
      confidence < lowThreshold
        ? `<div class="warn-box">Độ tin cậy thấp (${pct.toFixed(1)}% &lt; ${(lowThreshold * 100).toFixed(0)}%). Hãy thử chụp gần hơn, đủ ánh sáng và trên nền đơn giản.</div>`
        : "";
    const topRows = (topK || [])
      .map((item) => {
        const p = Math.max(0, Math.min(100, Number(item.confidence) * 100));
        const ic = catColorVar(item.group_key);
        return `
          <div class="topk-row">
            <span class="topk-name" title="${esc(item.name)}">${esc(item.name)}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${p.toFixed(1)}%;background:${ic};"></div></div>
            <span class="topk-pct mono">${p.toFixed(1)}%</span>
          </div>`;
      })
      .join("");

    return `
      <div class="result-card" style="--result-color:${color};">
        <div class="result-head">
          <div class="result-title-group">
            <div class="cat-icon-box" style="--result-color:${color};">${iconSvg(guidance.icon_key)}</div>
            <div>
              <h2 class="result-name">${esc(guidance.name)}</h2>
              <span class="cat-pill" style="--pill-color:${color};">${esc(guidance.type)}</span>
            </div>
          </div>
          ${metaNote ? `<span class="latency-chip mono">${esc(metaNote)}</span>` : ""}
        </div>

        <div class="conf-row">
          <span>Độ tin cậy</span>
          <span class="conf-val mono">${pct.toFixed(1)}%</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${color};"></div>
        </div>

        ${lowWarn}

        <div class="guidance-grid">
          <div class="guidance-item">
            <span class="guidance-label">Thùng rác khuyến nghị</span>
            <span>${esc(guidance.bin_color)}</span>
          </div>
          <div class="guidance-item">
            <span class="guidance-label">Cách xử lý</span>
            <span>${esc(guidance.disposal)}</span>
          </div>
          <div class="guidance-item">
            <span class="guidance-label">Ghi chú môi trường</span>
            <span>${esc(guidance.eco_tip)}</span>
          </div>
        </div>

        ${
          topRows
            ? `<div class="topk-section">
                <h3 class="sub-title">Phân bố xác suất Top-${topK.length}</h3>
                <div class="topk-list">${topRows}</div>
              </div>`
            : ""
        }
      </div>`;
  }

  // ---------- View 1: Static Analyzer ----------
  function setStaticFile(file) {
    if (!file || !file.type.startsWith("image/")) return;
    if (state.selectedPreviewUrl) URL.revokeObjectURL(state.selectedPreviewUrl);
    state.selectedFile = file;
    state.selectedPreviewUrl = URL.createObjectURL(file);

    const img = $("preview-img");
    img.onload = () => {
      $("file-dims").textContent = `${img.naturalWidth} × ${img.naturalHeight} px · ${(file.size / 1024).toFixed(0)} KB`;
    };
    img.src = state.selectedPreviewUrl;
    $("file-name").textContent = file.name || "clipboard-image.png";
    $("dropzone-empty").classList.add("hidden");
    $("dropzone-preview").classList.remove("hidden");
    $("file-meta").classList.remove("hidden");
    $("btn-analyze").disabled = false;
    $("analyze-error").classList.add("hidden");
  }

  function clearStaticFile() {
    if (state.selectedPreviewUrl) URL.revokeObjectURL(state.selectedPreviewUrl);
    state.selectedFile = null;
    state.selectedPreviewUrl = null;
    $("file-input").value = "";
    $("preview-img").src = "";
    $("dropzone-empty").classList.remove("hidden");
    $("dropzone-preview").classList.add("hidden");
    $("file-meta").classList.add("hidden");
    $("btn-analyze").disabled = true;
    $("analyze-result").classList.add("hidden");
    $("analyze-error").classList.add("hidden");
    $("analyze-empty").classList.remove("hidden");
  }

  async function runStaticPredict() {
    if (!state.selectedFile) return;
    $("analyze-empty").classList.add("hidden");
    $("analyze-result").classList.add("hidden");
    $("analyze-error").classList.add("hidden");
    $("analyze-loading").classList.remove("hidden");
    $("btn-analyze").disabled = true;

    const fd = new FormData();
    fd.append("file", state.selectedFile);
    fd.append("use_tta", $("chk-tta-static").checked ? "true" : "false");

    try {
      const res = await fetch("/api/predict", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `Lỗi máy chủ (${res.status})`);
      const note = `${data.inference_ms} ms · ${String(data.device || "").toUpperCase()}${data.use_tta ? " · TTA" : ""}`;
      $("analyze-result").innerHTML = buildResultHtml(data.guidance, data.prediction.confidence, data.top_k, note);
      $("analyze-result").classList.remove("hidden");
    } catch (err) {
      $("analyze-error-text").textContent = err.message || "Không thể phân tích ảnh.";
      $("analyze-error").classList.remove("hidden");
    } finally {
      $("analyze-loading").classList.add("hidden");
      $("btn-analyze").disabled = !state.selectedFile;
    }
  }

  function initStaticAnalyzer() {
    const dz = $("dropzone");
    const fi = $("file-input");

    dz.addEventListener("click", () => fi.click());
    dz.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fi.click();
      }
    });
    fi.addEventListener("change", (e) => {
      if (e.target.files?.[0]) setStaticFile(e.target.files[0]);
    });

    ["dragenter", "dragover"].forEach((evt) => {
      dz.addEventListener(evt, (e) => {
        e.preventDefault();
        dz.classList.add("is-dragover");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      dz.addEventListener(evt, (e) => {
        e.preventDefault();
        dz.classList.remove("is-dragover");
      });
    });
    dz.addEventListener("drop", (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (file) setStaticFile(file);
    });

    document.addEventListener("paste", (e) => {
      if (state.activeTab !== "analyze") return;
      const items = e.clipboardData?.items || [];
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const blob = item.getAsFile();
          if (blob) {
            setStaticFile(blob);
            break;
          }
        }
      }
    });

    $("btn-replace").addEventListener("click", () => fi.click());
    $("btn-clear").addEventListener("click", clearStaticFile);
    $("btn-analyze").addEventListener("click", runStaticPredict);
  }

  // ---------- View 2: Live Camera ----------
  function renderSessionLog() {
    const total = Object.values(state.sessionCounts).reduce((a, b) => a + b, 0);
    $("live-total").textContent = `${total} lượt`;
    const log = $("live-log");
    if (!total) {
      log.innerHTML = `<span class="muted-text">Chưa ghi nhận vật thể ổn định nào.</span>`;
      return;
    }
    const guideByEn = Object.fromEntries((state.status.guide || []).map((g) => [g.label_en, g]));
    log.innerHTML = Object.entries(state.sessionCounts)
      .sort((a, b) => b[1] - a[1])
      .map(([lbl, cnt]) => {
        const g = guideByEn[lbl] || { name: lbl, group_key: "unknown" };
        return `<span class="cat-pill" style="--pill-color:${catColorVar(g.group_key)};">${esc(g.name)} · <span class="mono">${cnt}</span></span>`;
      })
      .join("");
  }

  async function captureLiveFrame() {
    if (state.liveBusy || !state.liveStream || state.activeTab !== "live") return;
    const video = $("live-video");
    if (!video.videoWidth || !video.videoHeight) return;

    state.liveBusy = true;
    const canvas = $("live-canvas");
    const targetW = 320;
    const targetH = Math.round((video.videoHeight / video.videoWidth) * targetW);
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, targetW, targetH);

    try {
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.8));
      if (!blob) return;
      const fd = new FormData();
      fd.append("file", blob, "frame.jpg");
      fd.append("use_tta", "false");
      const res = await fetch("/api/predict", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) {
        $("live-overlay-badge").textContent = data.detail || "Chưa có model";
        return;
      }

      // Temporal EMA smoothing
      const alpha = 0.45;
      const raw = data.probs || {};
      if (!state.emaProbs) {
        state.emaProbs = { ...raw };
      } else {
        Object.keys(raw).forEach((k) => {
          state.emaProbs[k] = (1 - alpha) * (state.emaProbs[k] || 0) + alpha * raw[k];
        });
      }
      const sum = Object.values(state.emaProbs).reduce((a, b) => a + b, 0) || 1;
      const ranked = Object.entries(state.emaProbs)
        .map(([label, p]) => [label, p / sum])
        .sort((a, b) => b[1] - a[1]);

      const [topLabel, topConf] = ranked[0];
      const threshold = Number($("live-threshold").value) / 100;
      const guideByEn = Object.fromEntries((state.status.guide || []).map((g) => [g.label_en, g]));
      const topGuide = guideByEn[topLabel] || data.guidance;
      const top3 = ranked.slice(0, 3).map(([lbl, conf]) => {
        const g = guideByEn[lbl] || { name: lbl, group_key: "unknown" };
        return { label_en: lbl, name: g.name, group_key: g.group_key, confidence: conf };
      });

      $("live-overlay-badge").textContent = `${data.inference_ms} ms · EMA`;

      if (topConf < threshold) {
        $("live-result").innerHTML = `
          <div class="empty-state">
            <h2 class="empty-title">Đang ổn định nhận diện...</h2>
            <p class="empty-desc">Độ tin cậy hiện tại <span class="mono">${(topConf * 100).toFixed(0)}%</span> (thấp hơn ngưỡng ${(threshold * 100).toFixed(0)}%).</p>
          </div>`;
        return;
      }

      if (topLabel !== state.lastCounted) {
        state.sessionCounts[topLabel] = (state.sessionCounts[topLabel] || 0) + 1;
        state.lastCounted = topLabel;
        renderSessionLog();
      }
      $("live-result").innerHTML = buildResultHtml(topGuide, topConf, top3, "EMA trực tiếp", threshold);
    } catch {
      $("live-overlay-badge").textContent = "Lỗi kết nối";
    } finally {
      state.liveBusy = false;
    }
  }

  async function startLiveCamera() {
    if (!navigator.mediaDevices?.getUserMedia) {
      $("live-result").innerHTML = `<div class="error-state">Trình duyệt không hỗ trợ truy cập camera.</div>`;
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
      state.liveStream = stream;
      const video = $("live-video");
      video.srcObject = stream;
      $("live-placeholder").classList.add("hidden");
      $("live-overlay-badge").classList.remove("hidden");
      $("live-overlay-badge").textContent = "Đang quét...";
      $("btn-live-toggle").innerHTML = `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect width="4" height="16" x="6" y="4"/><rect width="4" height="16" x="14" y="4"/></svg><span>Tạm dừng</span>`;
      state.liveTimer = setInterval(captureLiveFrame, 420);
    } catch (err) {
      $("live-result").innerHTML = `<div class="error-state">Không thể mở camera: ${esc(err.message)}</div>`;
    }
  }

  function stopLiveCamera() {
    if (state.liveTimer) {
      clearInterval(state.liveTimer);
      state.liveTimer = null;
    }
    if (state.liveStream) {
      state.liveStream.getTracks().forEach((t) => t.stop());
      state.liveStream = null;
    }
    $("live-video").srcObject = null;
    $("live-placeholder").classList.remove("hidden");
    $("live-overlay-badge").classList.add("hidden");
    $("btn-live-toggle").innerHTML = `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="5 3 19 12 5 21 5 3"/></svg><span>Bật camera</span>`;
  }

  function initLive() {
    $("btn-live-toggle").addEventListener("click", () => {
      if (state.liveStream) stopLiveCamera();
      else startLiveCamera();
    });
    $("live-threshold").addEventListener("input", (e) => {
      $("live-threshold-val").textContent = `${e.target.value}%`;
    });
    $("btn-live-reset").addEventListener("click", () => {
      state.emaProbs = null;
      state.sessionCounts = {};
      state.lastCounted = null;
      renderSessionLog();
    });
  }

  // ---------- View 3: Batch ----------
  function setBatchFiles(fileList) {
    state.batchFiles = Array.from(fileList || []).filter((f) => f.type.startsWith("image/"));
    $("batch-selection-text").textContent = state.batchFiles.length
      ? `Đã chọn ${state.batchFiles.length} ảnh — nhấn để chọn lại`
      : "Chọn hoặc kéo thả nhiều ảnh rác vào đây";
    $("btn-batch-run").disabled = state.batchFiles.length === 0;
  }

  async function runBatch() {
    if (!state.batchFiles.length) return;
    $("batch-progress").classList.remove("hidden");
    $("btn-batch-run").disabled = true;

    const fd = new FormData();
    state.batchFiles.forEach((f) => fd.append("files", f));
    fd.append("use_tta", $("chk-tta-batch").checked ? "true" : "false");

    try {
      const res = await fetch("/api/predict-batch", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `Lỗi máy chủ (${res.status})`);

      state.batchRows = data.items || [];
      $("kpi-total").textContent = data.summary.total;
      $("kpi-recyclable").textContent = data.summary.recyclable;
      $("kpi-hazardous").textContent = data.summary.hazardous;
      $("kpi-organic").textContent = data.summary.organic;
      $("batch-kpis").classList.remove("hidden");

      const tbody = $("batch-tbody");
      tbody.innerHTML = state.batchRows
        .map((row, idx) => {
          const thumbUrl = state.batchFiles[idx] ? URL.createObjectURL(state.batchFiles[idx]) : "";
          const c = catColorVar(row.group_key);
          return `
            <tr>
              <td>${thumbUrl ? `<img class="thumb-img" src="${thumbUrl}" alt="${esc(row.filename)}" />` : ""}</td>
              <td class="mono">${esc(row.filename)}</td>
              <td><strong>${esc(row.name)}</strong></td>
              <td><span class="cat-pill" style="--pill-color:${c};">${esc(row.type)}</span></td>
              <td class="num-col mono">${fmtPct(row.confidence)}</td>
              <td>${esc(row.bin_color)}</td>
            </tr>`;
        })
        .join("");
      $("batch-table-wrap").classList.remove("hidden");
      $("btn-export-csv").classList.remove("hidden");
    } catch (err) {
      alert(err.message || "Không thể xử lý hàng loạt.");
    } finally {
      $("batch-progress").classList.add("hidden");
      $("btn-batch-run").disabled = state.batchFiles.length === 0;
    }
  }

  function exportCsv() {
    if (!state.batchRows.length) return;
    const header = ["filename", "name", "type", "confidence", "bin_color"];
    const lines = [
      header.join(","),
      ...state.batchRows.map((r) =>
        [r.filename, r.name, r.type, (Number(r.confidence) * 100).toFixed(1) + "%", r.bin_color]
          .map((v) => `"${String(v ?? "").replace(/"/g, '""')}"`)
          .join(",")
      ),
    ];
    const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "waste_classification_report.csv";
    a.click();
    URL.revokeObjectURL(a.href);
  }

  function initBatch() {
    const dz = $("batch-dropzone");
    const bi = $("batch-input");
    dz.addEventListener("click", () => bi.click());
    bi.addEventListener("change", (e) => setBatchFiles(e.target.files));
    ["dragenter", "dragover"].forEach((evt) => {
      dz.addEventListener(evt, (e) => {
        e.preventDefault();
        dz.classList.add("is-dragover");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      dz.addEventListener(evt, (e) => {
        e.preventDefault();
        dz.classList.remove("is-dragover");
      });
    });
    dz.addEventListener("drop", (e) => setBatchFiles(e.dataTransfer?.files));
    $("btn-batch-run").addEventListener("click", runBatch);
    $("btn-export-csv").addEventListener("click", exportCsv);
  }

  // ---------- Boot ----------
  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initNav();
    initStaticAnalyzer();
    initLive();
    initBatch();
    initGuideControls();
    loadStatus();
  });
})();
