(() => {
  const numFmt = new Intl.NumberFormat("id-ID");
  const decFmt = new Intl.NumberFormat("id-ID", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  const dec1Fmt = new Intl.NumberFormat("id-ID", {
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  });

  const CLASS_META = {
    Cyst: {
      idLabel: "Kista",
      badge: "bg-blue-50 text-blue-800 border-blue-200",
      bar: "bg-blue-600",
    },
    Normal: {
      idLabel: "Normal",
      badge: "bg-emerald-50 text-emerald-800 border-emerald-200",
      bar: "bg-emerald-600",
    },
    Stone: {
      idLabel: "Batu",
      badge: "bg-amber-50 text-amber-900 border-amber-200",
      bar: "bg-amber-600",
    },
    Tumor: {
      idLabel: "Tumor",
      badge: "bg-rose-50 text-rose-800 border-rose-200",
      bar: "bg-rose-600",
    },
  };

  // Asymmetric 6-column Bento span map so 7 plots form 3 complete rows (2+4, 3+3, 2+2+2)
  const PLOT_BENTO_SPANS = {
    "01_class_distribution.png": "lg:col-span-2",
    "03_training_curves.png": "lg:col-span-4",
    "04_confusion_matrices.png": "lg:col-span-3",
    "05_per_class_f1_comparison.png": "lg:col-span-3",
    "02_sample_ct_grid.png": "lg:col-span-2",
    "06_gradcam_comparison.png": "lg:col-span-2",
    "07_misclassified_examples.png": "lg:col-span-2",
  };

  const PLOT_DISPLAY_ORDER = [
    "01_class_distribution.png",
    "03_training_curves.png",
    "04_confusion_matrices.png",
    "05_per_class_f1_comparison.png",
    "02_sample_ct_grid.png",
    "06_gradcam_comparison.png",
    "07_misclassified_examples.png",
  ];

  const state = {
    selectedFile: null,
    selectedSampleId: null,
    modelsReady: false,
    metricsLoaded: false,
    opacity: 0.45,
    previewObjectUrl: null,
  };

  const els = {
    tabInference: document.getElementById("tab-inference"),
    tabBenchmark: document.getElementById("tab-benchmark"),
    panelInference: document.getElementById("panel-inference"),
    panelBenchmark: document.getElementById("panel-benchmark"),
    healthDot: document.getElementById("health-dot"),
    healthText: document.getElementById("health-text"),
    degradedBanner: document.getElementById("degraded-banner"),
    degradedDetail: document.getElementById("degraded-detail"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("file-input"),
    previewEmpty: document.getElementById("preview-empty"),
    previewFilled: document.getElementById("preview-filled"),
    previewImg: document.getElementById("input-preview-img"),
    selectedLabel: document.getElementById("selected-label"),
    samplesCount: document.getElementById("samples-count"),
    samplesGrid: document.getElementById("samples-grid"),
    analyzeBtn: document.getElementById("analyze-btn"),
    analyzeBtnLabel: document.getElementById("analyze-btn-label"),
    predictError: document.getElementById("predict-error"),
    opacitySlider: document.getElementById("opacity-slider"),
    opacityValue: document.getElementById("opacity-value"),
    opacityPresets: Array.from(document.querySelectorAll(".opacity-preset")),
    resultsEmpty: document.getElementById("results-empty"),
    consensusTile: document.getElementById("consensus-tile"),
    consensusBadge: document.getElementById("consensus-badge"),
    consensusTitle: document.getElementById("consensus-title"),
    consensusSubtitle: document.getElementById("consensus-subtitle"),
    resultMeta: document.getElementById("result-meta"),
    modelCards: document.getElementById("model-cards"),
    metricsEmpty: document.getElementById("metrics-empty"),
    metricsEmptyMsg: document.getElementById("metrics-empty-msg"),
    metricsBody: document.getElementById("metrics-body"),
    kpiWinner: document.getElementById("kpi-winner"),
    kpiDataset: document.getElementById("kpi-dataset"),
    kpiSplitPill: document.getElementById("kpi-split-pill"),
    sliceNote: document.getElementById("slice-note"),
    summaryTableBody: document.getElementById("summary-table-body"),
    perClassTableBody: document.getElementById("per-class-table-body"),
    plotsSection: document.getElementById("plots-section"),
    plotsGrid: document.getElementById("plots-grid"),
    lightbox: document.getElementById("lightbox"),
    lightboxTitle: document.getElementById("lightbox-title"),
    lightboxImg: document.getElementById("lightbox-img"),
    lightboxClose: document.getElementById("lightbox-close"),
  };

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatPct(value) {
    return `${decFmt.format(value * 100)}%`;
  }

  function updateAnalyzeButton() {
    const hasInput = Boolean(state.selectedFile || state.selectedSampleId);
    els.analyzeBtn.disabled = !hasInput || !state.modelsReady;
  }

  function showError(msg) {
    els.predictError.textContent = msg;
    els.predictError.classList.remove("hidden");
  }

  function clearError() {
    els.predictError.classList.add("hidden");
    els.predictError.textContent = "";
  }

  function setTab(tab, pushUrl = true) {
    const isInf = tab === "inference";
    els.panelInference.classList.toggle("hidden", !isInf);
    els.panelBenchmark.classList.toggle("hidden", isInf);

    els.tabInference.setAttribute("aria-selected", String(isInf));
    els.tabBenchmark.setAttribute("aria-selected", String(!isInf));

    const activeCls = ["bg-white", "text-ink", "shadow-xs", "border-slate-200/80"];
    const idleCls = ["text-muted", "hover:text-ink", "border-transparent"];
    [els.tabInference, els.tabBenchmark].forEach((btn, idx) => {
      const active = (idx === 0) === isInf;
      activeCls.forEach((c) => btn.classList.toggle(c, active));
      idleCls.forEach((c) => btn.classList.toggle(c, !active));
    });

    if (pushUrl && window.history && window.history.replaceState) {
      const url = new URL(window.location.href);
      url.searchParams.set("tab", isInf ? "inferensi" : "evaluasi");
      window.history.replaceState({}, "", url.toString());
    }

    if (!isInf && !state.metricsLoaded) {
      loadMetrics();
    }
  }

  function setOpacityPercent(pct) {
    const clamped = Math.max(0, Math.min(85, Number(pct)));
    state.opacity = clamped / 100;
    els.opacitySlider.value = String(clamped);
    els.opacityValue.textContent = `${clamped}%`;

    document.querySelectorAll(".gradcam-layer").forEach((img) => {
      img.style.opacity = String(state.opacity);
    });

    els.opacityPresets.forEach((btn) => {
      const active = Number(btn.dataset.opacityPreset) === clamped;
      btn.classList.toggle("border-cobalt-700", active);
      btn.classList.toggle("bg-cobalt-50", active);
      btn.classList.toggle("text-cobalt-700", active);
      btn.classList.toggle("border-slate-200", !active);
      btn.classList.toggle("bg-slate-50", !active);
      btn.classList.toggle("text-muted", !active);
    });
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      state.modelsReady = Boolean(data.models_loaded);

      if (state.modelsReady) {
        els.healthDot.className = "w-2 h-2 rounded-full bg-emerald-600";
        els.healthText.textContent = "Model siap (2/2)";
        els.degradedBanner.classList.add("hidden");
      } else {
        els.healthDot.className = "w-2 h-2 rounded-full bg-amber-600";
        els.healthText.textContent = `Bobot belum siap (${data.loaded_models.length}/2)`;
        els.degradedBanner.classList.remove("hidden");
        const missing = (data.missing_models || []).join(", ");
        if (missing) {
          els.degradedDetail.textContent =
            `Bobot belum tersedia (${missing}). Jalankan notebook Colab lalu ekstrak kidney_ct_artifacts.zip ke direktori proyek, atau jalankan melalui kontainer Docker dengan TensorFlow 2.22+.`;
        }
      }
    } catch {
      els.healthDot.className = "w-2 h-2 rounded-full bg-rose-600";
      els.healthText.textContent = "API tidak terjangkau";
    }
    updateAnalyzeButton();
  }

  async function loadSamples() {
    try {
      const res = await fetch("/api/samples");
      const data = await res.json();
      els.samplesCount.textContent = `${data.count || 0} kelas`;

      if (!data.samples || data.samples.length === 0) {
        els.samplesGrid.innerHTML =
          '<p class="col-span-2 text-xs text-muted">Belum ada preset sampel uji di direktori sampel.</p>';
        return;
      }

      els.samplesGrid.innerHTML = data.samples
        .map((s) => {
          const meta = CLASS_META[s.label] || { idLabel: s.label };
          return `
            <button
              type="button"
              data-sample-id="${escapeHtml(s.id)}"
              data-sample-url="${escapeHtml(s.url)}"
              data-sample-label="${escapeHtml(s.label)}"
              class="sample-btn bento-interactive btn-press focus-ring cursor-pointer min-h-[52px] flex items-center gap-2.5 p-2 rounded-xl border border-slate-200 bg-slate-50/70 text-left"
            >
              <img
                src="${escapeHtml(s.url)}"
                alt="Sampel CT ${escapeHtml(s.label)}"
                width="38"
                height="38"
                class="w-9 h-9 rounded-lg object-cover bg-ctstage shrink-0 border border-slate-200"
              />
              <span class="min-w-0 block">
                <span class="block text-xs font-semibold text-ink truncate" translate="no">${escapeHtml(s.label)}</span>
                <span class="block text-[11px] text-muted truncate">${escapeHtml(meta.idLabel)}</span>
              </span>
            </button>`;
        })
        .join("");

      els.samplesGrid.querySelectorAll(".sample-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.selectedFile = null;
          state.selectedSampleId = btn.dataset.sampleId;
          els.fileInput.value = "";
          showInputPreview(btn.dataset.sampleUrl, `Sampel uji: ${btn.dataset.sampleLabel}`);
          highlightSelectedSample(state.selectedSampleId);
          clearError();
          updateAnalyzeButton();
        });
      });
    } catch {
      els.samplesGrid.innerHTML =
        '<p class="col-span-2 text-xs text-rose-700">Gagal memuat daftar sampel uji.</p>';
    }
  }

  function highlightSelectedSample(sampleId) {
    els.samplesGrid.querySelectorAll(".sample-btn").forEach((btn) => {
      const selected = btn.dataset.sampleId === sampleId;
      btn.classList.toggle("border-cobalt-700", selected);
      btn.classList.toggle("bg-cobalt-50", selected);
      btn.classList.toggle("border-slate-200", !selected);
      btn.classList.toggle("bg-slate-50/70", !selected);
      btn.setAttribute("aria-pressed", String(selected));
    });
  }

  function showInputPreview(src, label) {
    els.previewImg.src = src;
    els.selectedLabel.textContent = label;
    els.previewEmpty.classList.add("hidden");
    els.previewFilled.classList.remove("hidden");
  }

  function handleFileSelection(file) {
    if (!file) return;
    if (state.previewObjectUrl) {
      URL.revokeObjectURL(state.previewObjectUrl);
    }
    state.selectedFile = file;
    state.selectedSampleId = null;
    highlightSelectedSample(null);
    state.previewObjectUrl = URL.createObjectURL(file);
    const kb = dec1Fmt.format(file.size / 1024);
    showInputPreview(state.previewObjectUrl, `${file.name} (${kb} KB)`);
    clearError();
    updateAnalyzeButton();
  }

  function renderPredictionResults(data) {
    els.resultsEmpty.classList.add("hidden");
    els.modelCards.classList.remove("hidden");

    const mob = data.models.mobilenetv2;
    const res = data.models.resnet50;

    if (data.agreement) {
      els.consensusTile.className =
        "md:col-span-7 rounded-2xl border border-emerald-200 bg-emerald-50/60 p-4 flex flex-col justify-between gap-2";
      els.consensusBadge.className =
        "inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-100 text-emerald-900 border border-emerald-200";
      els.consensusBadge.textContent = "Konsensus model";
      els.consensusTitle.innerHTML = `Kedua model sepakat: <span translate="no">${escapeHtml(data.consensus_class)}</span> (${escapeHtml(mob.predicted_class_id)})`;
      els.consensusSubtitle.textContent = mob.visual_cue;
    } else {
      els.consensusTile.className =
        "md:col-span-7 rounded-2xl border border-amber-200 bg-amber-50/70 p-4 flex flex-col justify-between gap-2";
      els.consensusBadge.className =
        "inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold bg-amber-100 text-amber-900 border border-amber-200";
      els.consensusBadge.textContent = "Perbedaan prediksi";
      els.consensusTitle.innerHTML = `<span translate="no">MobileNetV2</span> → <span translate="no">${escapeHtml(mob.predicted_class)}</span> · <span translate="no">ResNet50</span> → <span translate="no">${escapeHtml(res.predicted_class)}</span>`;
      els.consensusSubtitle.textContent =
        "Bandingkan wilayah aktivasi Grad-CAM di bawah untuk meninjau alasan perbedaan fokus kedua arsitektur.";
    }

    els.resultMeta.textContent = `${data.image_size.width}×${data.image_size.height}px`;

    const origSrc = `data:image/png;base64,${data.original_image_b64}`;
    const order = ["mobilenetv2", "resnet50"];

    els.modelCards.innerHTML = order
      .map((key) => {
        const m = data.models[key];
        const meta = CLASS_META[m.predicted_class] || CLASS_META.Cyst;
        const heatSrc = `data:image/png;base64,${m.gradcam_heatmap_b64}`;

        const probRows = Object.entries(m.probabilities)
          .sort((a, b) => b[1] - a[1])
          .map(([cls, prob]) => {
            const cMeta = CLASS_META[cls] || CLASS_META.Cyst;
            const scaleX = Math.max(0, Math.min(1, prob)).toFixed(4);
            return `
              <div class="space-y-1">
                <div class="flex items-center justify-between text-xs">
                  <span class="text-muted"><span class="font-medium text-ink" translate="no">${escapeHtml(cls)}</span> (${escapeHtml(cMeta.idLabel)})</span>
                  <span class="font-mono tabular-nums text-ink">${dec1Fmt.format(prob * 100)}%</span>
                </div>
                <div class="h-1.5 w-full rounded-full bg-slate-100 overflow-hidden">
                  <div class="prob-fill h-full w-full rounded-full ${cMeta.bar}" style="transform: scaleX(${scaleX})"></div>
                </div>
              </div>`;
          })
          .join("");

        return `
          <article class="bento-tile p-4 space-y-4 flex flex-col justify-between">
            <div class="space-y-3.5">
              <!-- Card Header -->
              <div class="flex items-start justify-between gap-2">
                <div class="min-w-0">
                  <h3 class="text-sm font-semibold text-ink truncate" translate="no">${escapeHtml(m.display_name)}</h3>
                  <p class="text-[11px] font-mono text-muted truncate">Lapisan: <span translate="no">${escapeHtml(m.last_conv_layer)}</span></p>
                </div>
                <span class="px-2 py-0.5 rounded-md bg-slate-100 border border-slate-200 text-[11px] font-mono tabular-nums text-ink shrink-0">
                  ${dec1Fmt.format(m.inference_ms)}&nbsp;ms
                </span>
              </div>

              <!-- Dark Radiological CT Light-Box -->
              <div class="relative rounded-xl overflow-hidden bg-ctstage border border-slate-200 aspect-square flex items-center justify-center">
                <img
                  src="${origSrc}"
                  alt="Irisan CT asli"
                  width="400"
                  height="400"
                  class="w-full h-full object-contain"
                />
                <img
                  src="${heatSrc}"
                  alt="Peta panas Grad-CAM ${escapeHtml(m.display_name)}"
                  width="400"
                  height="400"
                  class="gradcam-layer heatmap-blend absolute inset-0 w-full h-full object-contain pointer-events-none"
                  style="opacity: ${state.opacity}"
                />
              </div>

              <!-- Class Badge + Confidence -->
              <div class="flex items-center justify-between gap-2">
                <span class="inline-flex items-center px-2.5 py-1 rounded-lg text-xs font-semibold border ${meta.badge}">
                  <span translate="no">${escapeHtml(m.predicted_class)}</span>&nbsp;·&nbsp;${escapeHtml(m.predicted_class_id)}
                </span>
                <span class="text-lg font-mono font-semibold tabular-nums text-ink">${dec1Fmt.format(m.confidence * 100)}%</span>
              </div>

              <!-- 4-Class Probability Distribution -->
              <div class="space-y-2">${probRows}</div>
            </div>

            <p class="text-[11px] text-muted leading-relaxed border-t border-slate-100 pt-2.5">
              ${escapeHtml(m.clinical_note)}
            </p>
          </article>`;
      })
      .join("");
  }

  async function runPrediction() {
    clearError();
    const form = new FormData();
    form.append("alpha", String(state.opacity));
    if (state.selectedFile) {
      form.append("file", state.selectedFile);
    } else if (state.selectedSampleId) {
      form.append("sample_id", state.selectedSampleId);
    } else {
      return;
    }

    els.analyzeBtn.disabled = true;
    els.analyzeBtnLabel.textContent = "Menganalisis CT & Grad-CAM…";
    try {
      const res = await fetch("/api/predict", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) {
        showError(data.detail || `Permintaan gagal (kode ${res.status}). Periksa berkas gambar lalu coba lagi.`);
        return;
      }
      renderPredictionResults(data);
    } catch {
      showError("Gangguan jaringan saat menghubungi /api/predict. Pastikan server aktif lalu coba lagi.");
    } finally {
      els.analyzeBtnLabel.textContent = "Analisis CT Scan";
      updateAnalyzeButton();
    }
  }

  function openLightbox(url, title) {
    els.lightboxTitle.textContent = title;
    els.lightboxImg.src = url;
    els.lightboxImg.alt = title;
    if (typeof els.lightbox.showModal === "function") {
      els.lightbox.showModal();
    } else {
      els.lightbox.setAttribute("open", "");
    }
  }

  function closeLightbox() {
    if (typeof els.lightbox.close === "function" && els.lightbox.open) {
      els.lightbox.close();
    } else {
      els.lightbox.removeAttribute("open");
    }
  }

  async function loadMetrics() {
    state.metricsLoaded = true;
    try {
      const res = await fetch("/api/metrics");
      const data = await res.json();

      if (data.plots && data.plots.length > 0) {
        els.plotsSection.classList.remove("hidden");
        const orderedPlots = [...data.plots].sort((a, b) => {
          const ia = PLOT_DISPLAY_ORDER.indexOf(a.filename);
          const ib = PLOT_DISPLAY_ORDER.indexOf(b.filename);
          return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
        });

        els.plotsGrid.innerHTML = orderedPlots
          .map((p) => {
            const spanCls = PLOT_BENTO_SPANS[p.filename] || "lg:col-span-2";
            return `
              <button
                type="button"
                data-url="${escapeHtml(p.url)}"
                data-title="${escapeHtml(p.title)}"
                class="${spanCls} plot-tile bento-tile bento-interactive focus-ring cursor-pointer overflow-hidden text-left flex flex-col"
              >
                <span class="block bg-white p-3 flex-1 flex items-center justify-center">
                  <img
                    src="${escapeHtml(p.url)}"
                    alt="${escapeHtml(p.title)}"
                    width="640"
                    height="360"
                    loading="lazy"
                    class="w-full h-56 object-contain"
                  />
                </span>
                <span class="block px-4 py-2.5 text-xs font-medium text-ink bg-slate-50/80 border-t border-slate-200 truncate">
                  ${escapeHtml(p.title)}
                </span>
              </button>`;
          })
          .join("");

        els.plotsGrid.querySelectorAll(".plot-tile").forEach((card) => {
          card.addEventListener("click", () => {
            openLightbox(card.dataset.url, card.dataset.title);
          });
        });
      }

      if (!data.available) {
        els.metricsEmpty.classList.remove("hidden");
        els.metricsEmptyMsg.textContent = data.message || "Berkas artifacts/metrics.json belum ditemukan.";
        els.metricsBody.classList.add("hidden");
        return;
      }

      els.metricsEmpty.classList.add("hidden");
      els.metricsBody.classList.remove("hidden");

      const ds = data.dataset;
      const mob = data.models.mobilenetv2;
      const resM = data.models.resnet50;
      const accDelta = (resM.accuracy - mob.accuracy) * 100;
      const sizeRatio = resM.model_size_mb / Math.max(0.1, mob.model_size_mb);

      // Winner / Tradeoff Bento Tile
      els.kpiWinner.innerHTML = `
        <div class="flex items-center justify-between gap-2">
          <h2 class="text-xs font-semibold text-ink">Ringkasan Komparasi Model</h2>
          <span class="px-2 py-0.5 rounded-md text-[11px] font-semibold bg-emerald-50 text-emerald-800 border border-emerald-200">
            <span translate="no">ResNet50</span> unggul +${decFmt.format(accDelta)}%
          </span>
        </div>
        <div class="grid grid-cols-2 gap-3">
          <div class="rounded-xl bg-slate-50 border border-slate-200/80 p-3">
            <p class="text-[11px] font-mono text-muted" translate="no">ResNet50 · Macro-F1</p>
            <p class="text-2xl font-mono font-semibold text-cobalt-700 tabular-nums mt-0.5">${formatPct(resM.macro_f1)}</p>
            <p class="text-[11px] text-muted mt-1">Akurasi ${formatPct(resM.accuracy)}</p>
          </div>
          <div class="rounded-xl bg-slate-50 border border-slate-200/80 p-3">
            <p class="text-[11px] font-mono text-muted" translate="no">MobileNetV2 · Efisiensi</p>
            <p class="text-2xl font-mono font-semibold text-ink tabular-nums mt-0.5">${dec1Fmt.format(sizeRatio)}×</p>
            <p class="text-[11px] text-muted mt-1">Lebih ringkas (${dec1Fmt.format(mob.model_size_mb)}&nbsp;MB)</p>
          </div>
        </div>`;

      // Dataset Hygiene Bento Tile
      els.kpiDataset.innerHTML = `
        <h2 class="text-xs font-semibold text-ink">Integritas Dataset</h2>
        <div class="space-y-2">
          <div>
            <p class="text-2xl font-mono font-semibold text-ink tabular-nums">${numFmt.format(ds.total_clean)}</p>
            <p class="text-xs text-muted">Irisan CT unik pasca-deduplikasi</p>
          </div>
          <div class="pt-2 border-t border-slate-100 flex items-center justify-between text-xs">
            <span class="text-muted">Mentah: ${numFmt.format(ds.total_raw)}</span>
            <span class="font-mono text-amber-800 bg-amber-50 border border-amber-200 px-1.5 py-0.5 rounded">−${numFmt.format(ds.duplicates_removed)} MD5</span>
          </div>
        </div>`;

      els.kpiSplitPill.textContent = `${numFmt.format(ds.split_counts.train)} / ${numFmt.format(ds.split_counts.val)} / ${numFmt.format(ds.split_counts.test)}`;
      const supportBadge = document.getElementById("test-support-badge");
      if (supportBadge) {
        supportBadge.textContent = `n = ${numFmt.format(ds.split_counts.test)} uji`;
      }
      els.sliceNote.textContent =
        ds.slice_level_note ||
        "Evaluasi menggunakan pembagian berbasis grup sesi pasien agar 0 grup bocor lintas split.";

      // Summary Table
      const models = ["mobilenetv2", "resnet50"].filter((k) => data.models && data.models[k]);
      els.summaryTableBody.innerHTML = models
        .map((k) => {
          const m = data.models[k];
          const isBest = k === "resnet50";
          return `
            <tr class="${isBest ? "bg-cobalt-50/40" : ""}">
              <td class="px-4 py-3 font-sans font-semibold text-ink" translate="no">${escapeHtml(m.display_name)}</td>
              <td class="px-3 py-3 text-right">${formatPct(m.accuracy)}</td>
              <td class="px-3 py-3 text-right font-semibold ${isBest ? "text-cobalt-700" : "text-ink"}">${formatPct(m.macro_f1)}</td>
              <td class="px-3 py-3 text-right">${formatPct(m.macro_recall)}</td>
              <td class="px-3 py-3 text-right">${decFmt.format(m.macro_roc_auc * 100)}%</td>
              <td class="px-3 py-3 text-right">${dec1Fmt.format(m.model_size_mb)}&nbsp;MB</td>
              <td class="px-4 py-3 text-right">${dec1Fmt.format(m.inference_ms_mean)}&nbsp;ms</td>
            </tr>`;
        })
        .join("");

      // Per-Class Table
      els.perClassTableBody.innerHTML = (ds.class_names || [])
        .map((cls) => {
          const mc = mob.per_class[cls];
          const rc = resM.per_class[cls];
          const meta = CLASS_META[cls] || { idLabel: cls, badge: "bg-slate-100 text-ink border-slate-200" };
          return `
            <tr>
              <td class="px-4 py-2.5 font-sans">
                <span class="inline-flex items-center px-2 py-0.5 rounded-md text-xs font-semibold border ${meta.badge}" translate="no">
                  ${escapeHtml(cls)}
                </span>
              </td>
              <td class="px-2.5 py-2.5 text-right text-muted">${numFmt.format(mc.support)}</td>
              <td class="px-2.5 py-2.5 text-right">${formatPct(mc.f1)}</td>
              <td class="px-2.5 py-2.5 text-right">${formatPct(rc.recall)}</td>
              <td class="px-4 py-2.5 text-right font-semibold text-cobalt-700">${formatPct(rc.f1)}</td>
            </tr>`;
        })
        .join("");
    } catch {
      els.metricsEmpty.classList.remove("hidden");
      els.metricsEmptyMsg.textContent = "Gagal mengambil data dari /api/metrics.";
    }
  }

  // Event Bindings
  els.tabInference.addEventListener("click", () => setTab("inference"));
  els.tabBenchmark.addEventListener("click", () => setTab("benchmark"));

  els.dropzone.addEventListener("click", () => els.fileInput.click());
  els.fileInput.addEventListener("change", (e) => handleFileSelection(e.target.files[0]));

  ["dragenter", "dragover"].forEach((evt) => {
    els.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropzone.classList.add("border-cobalt-700", "bg-cobalt-50/60");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    els.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropzone.classList.remove("border-cobalt-700", "bg-cobalt-50/60");
    });
  });
  els.dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer && e.dataTransfer.files[0];
    handleFileSelection(file);
  });

  els.opacitySlider.addEventListener("input", (e) => setOpacityPercent(e.target.value));
  els.opacityPresets.forEach((btn) => {
    btn.addEventListener("click", () => setOpacityPercent(btn.dataset.opacityPreset));
  });

  els.analyzeBtn.addEventListener("click", runPrediction);

  els.lightboxClose.addEventListener("click", closeLightbox);
  els.lightbox.addEventListener("click", (e) => {
    if (e.target === els.lightbox) closeLightbox();
  });

  // Restore tab from URL query param
  const initialTab = new URLSearchParams(window.location.search).get("tab");
  if (initialTab === "evaluasi") {
    setTab("benchmark", false);
  }

  loadHealth();
  loadSamples();
})();
