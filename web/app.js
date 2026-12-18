(() => {
  "use strict";

  const MODEL_COLORS = {
    actual_cnt: "#0f172a",
    Ensemble: "#4f46e5",
    XGBoost: "#10b981",
    GRU: "#0ea5e9",
    RandomForest: "#f59e0b",
    LSTM: "#8b5cf6",
    LinearRegression: "#ec4899",
    Naive_last_week: "#64748b",
  };

  const state = {
    charts: {},
    horizon: 24,
    lastRealtime: null,
    fetchedWeather: null,
    comparison: null,
    lastTestRecords: [],
    testActiveModels: new Set(["actual_cnt", "Ensemble", "XGBoost", "GRU"]),
    activeFiModel: "XGBoost",
    reportLoaded: false,
    edaLoaded: false,
  };

  const $ = (id) => document.getElementById(id);

  async function apiGet(url) {
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `Lỗi API (${res.status})`);
    return data;
  }

  async function apiPost(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `Lỗi API (${res.status})`);
    return data;
  }

  function destroyChart(key) {
    if (state.charts[key]) {
      state.charts[key].destroy();
      delete state.charts[key];
    }
  }

  function themeGridColor() {
    return document.documentElement.getAttribute("data-theme") === "dark"
      ? "rgba(148, 163, 184, 0.14)"
      : "rgba(15, 23, 42, 0.08)";
  }

  function themeTextColor() {
    return document.documentElement.getAttribute("data-theme") === "dark"
      ? "#cbd5e1"
      : "#475569";
  }

  function fmt(num, digits = 1) {
    if (num === null || num === undefined || Number.isNaN(num)) return "--";
    return Number(num).toLocaleString("vi-VN", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function pad2(n) {
    return String(n).padStart(2, "0");
  }

  function localDateISO(d = new Date()) {
    return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}`;
  }

  function updateClock() {
    const now = new Date();
    const dateStr = `${pad2(now.getDate())}/${pad2(now.getMonth() + 1)}/${now.getFullYear()}`;
    const timeStr = `${pad2(now.getHours())}:${pad2(now.getMinutes())}:${pad2(now.getSeconds())}`;
    const hm = `${pad2(now.getHours())}:${pad2(now.getMinutes())}`;
    $("liveClockText").textContent = `${dateStr} ${timeStr}`;
    $("rtAutoHourPreview").textContent = `${hm} → ${pad2(now.getHours())}:00`;
    $("btnClock").textContent = $("rtAutoNow").checked ? hm : `${pad2($("rtCustomHour").value)}:00`;
  }

  // ---------- Navigation & Theme ----------
  function setupTabs() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tab = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        $(`tab-${tab}`).classList.add("active");

        if (tab === "report" && !state.reportLoaded) loadReportTab();
        if (tab === "eda" && !state.edaLoaded) loadEdaTab();
      });
    });

    $("themeToggleBtn").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme");
      const next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      $("themeToggleBtn").textContent = next === "dark" ? "☀️" : "🌙";
      MODEL_COLORS.actual_cnt = next === "dark" ? "#f8fafc" : "#0f172a";
      if (state.lastRealtime) renderRealtimeChart();
      if (state.reportLoaded) renderTestSeriesChart();
    });
  }

  // ---------- Tab 1: Real-Time Forecast ----------
  function setupRealtimeForm() {
    // Default date = today
    $("rtStartDate").value = localDateISO();

    // Populate custom hour selector 0..23
    for (let h = 0; h < 24; h++) {
      const opt = document.createElement("option");
      opt.value = String(h);
      opt.textContent = `${pad2(h)}:00`;
      if (h === new Date().getHours()) opt.selected = true;
      $("rtCustomHour").appendChild(opt);
    }

    $("rtAutoNow").addEventListener("change", () => {
      $("rtCustomHour").classList.toggle("hidden", $("rtAutoNow").checked);
      updateClock();
    });
    $("rtCustomHour").addEventListener("change", updateClock);

    // Horizon buttons
    document.querySelectorAll("#horizonGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#horizonGroup .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.horizon = Number(btn.dataset.horizon);
      });
    });

    // Saved OWM key in localStorage
    const savedKey = localStorage.getItem("bikeflow_owm_key");
    if (savedKey) $("rtOwmKey").value = savedKey;
    const savedCity = localStorage.getItem("bikeflow_city");
    if (savedCity) $("rtCity").value = savedCity;

    $("rtWeatherSource").addEventListener("change", () => {
      const src = $("rtWeatherSource").value;
      $("weatherApiBar").classList.toggle("hidden", src === "default");
      $("rtOwmKey").classList.toggle("hidden", src !== "openweathermap");
      state.fetchedWeather = null;
      if (src === "openmeteo") {
        $("weatherPreviewStatus").textContent = "Open-Meteo miễn phí không cần API key. Nhấn 'Lấy thời tiết' hoặc bấm Dự đoán ngay.";
      } else if (src === "openweathermap") {
        $("weatherPreviewStatus").textContent = "Nhập thành phố và API Key OpenWeatherMap rồi nhấn 'Lấy thời tiết'.";
      }
    });

    $("fetchWeatherBtn").addEventListener("click", fetchLiveWeatherPreview);

    $("realtimeForm").addEventListener("submit", (e) => {
      e.preventDefault();
      runRealtimeForecast();
    });

    $("resetDefaultBtn").addEventListener("click", () => {
      $("rtStartDate").value = localDateISO();
      $("rtAutoNow").checked = true;
      $("rtCustomHour").classList.add("hidden");
      $("rtWeatherSource").value = "default";
      $("weatherApiBar").classList.add("hidden");
      state.fetchedWeather = null;
      $("rtWeathersit").value = "";
      $("rtTemp").value = "";
      $("rtAtemp").value = "";
      $("rtHum").value = "";
      $("rtWind").value = "";
      $("rtDayType").value = "auto";
      $("rtFleetScale").value = "1.0";
      updateClock();
      runRealtimeForecast();
    });

    $("backtestDemoBtn").addEventListener("click", () => {
      $("rtStartDate").value = "2012-10-22";
      $("rtAutoNow").checked = false;
      $("rtCustomHour").classList.remove("hidden");
      $("rtCustomHour").value = "0";
      $("rtWeatherSource").value = "default";
      $("weatherApiBar").classList.add("hidden");
      state.fetchedWeather = null;
      $("rtWeathersit").value = "";
      $("rtTemp").value = "";
      $("rtAtemp").value = "";
      $("rtHum").value = "";
      $("rtWind").value = "";
      $("rtDayType").value = "auto";
      updateClock();
      runRealtimeForecast();
    });

    ["toggleCiBand", "toggleBaselineLine", "toggleTempOverlay"].forEach((id) => {
      $(id).addEventListener("change", () => {
        if (state.lastRealtime) renderRealtimeChart();
      });
    });

    $("rtTableFilter").addEventListener("input", () => {
      if (state.lastRealtime) renderRealtimeTable();
    });

    $("downloadChartPngBtn").addEventListener("click", () => {
      const canvas = $("realtimeChart");
      const url = canvas.toDataURL("image/png");
      const a = document.createElement("a");
      a.href = url;
      a.download = `du_bao_thue_xe_${$("rtStartDate").value}.png`;
      a.click();
    });

    $("exportRealtimeCsvBtn").addEventListener("click", () => {
      if (!state.lastRealtime) return;
      const r = state.lastRealtime;
      const models = r.compare_models;
      const headers = [
        "datetime",
        "weekday",
        "temp_c",
        "hum_pct",
        "windspeed_kmh",
        "weathersit_label",
        "primary_pred",
        "ci_low",
        "ci_high",
        "historical_baseline",
        "actual_cnt",
        ...models,
        "level",
        "advice",
      ];
      const lines = [headers.join(",")];
      r.hourly.forEach((row) => {
        const flat = {
          ...row,
          ...row.predictions,
        };
        lines.push(headers.map((h) => JSON.stringify(flat[h] ?? "")).join(","));
      });
      const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `du_bao_24h_${r.forecast_start.replace(/[: ]/g, "_")}.csv`;
      a.click();
      URL.revokeObjectURL(url);
    });
  }

  async function fetchLiveWeatherPreview() {
    const src = $("rtWeatherSource").value;
    const city = $("rtCity").value.trim() || "Hanoi";
    const key = $("rtOwmKey").value.trim();
    localStorage.setItem("bikeflow_city", city);
    if (key) localStorage.setItem("bikeflow_owm_key", key);

    const now = new Date();
    const startHour = $("rtAutoNow").checked ? now.getHours() : Number($("rtCustomHour").value);

    $("weatherPreviewStatus").textContent = "Đang lấy dữ liệu thời tiết theo giờ...";
    try {
      const res = await apiPost("/api/weather/preview", {
        source: src,
        city,
        owm_api_key: key || null,
        start_date: $("rtStartDate").value,
        start_hour: startHour,
        horizon: state.horizon,
      });
      state.fetchedWeather = res;
      const cur = res.current;
      $("weatherPreviewStatus").innerHTML =
        `✅ <strong>${res.location}</strong> (${res.source}): ${cur.temp_c}°C (cảm nhận ${cur.atemp_c}°C), ẩm ${cur.hum_pct}%, gió ${cur.windspeed_kmh} km/h — <em>${cur.description}</em>`;
    } catch (err) {
      state.fetchedWeather = null;
      $("weatherPreviewStatus").innerHTML = `<span style="color:var(--danger)">⚠️ ${err.message}</span>`;
    }
  }

  async function runRealtimeForecast() {
    const now = new Date();
    const clickedTime = `${pad2(now.getHours())}:${pad2(now.getMinutes())}:${pad2(now.getSeconds())}`;
    const startDate = $("rtStartDate").value || localDateISO(now);
    const startHour = $("rtAutoNow").checked ? now.getHours() : Number($("rtCustomHour").value);

    const primaryModel = $("rtPrimaryModel").value;
    const compare = Array.from($("rtCompareModels").querySelectorAll("input:checked")).map((c) => c.value);
    const weatherSource = $("rtWeatherSource").value;

    const city = $("rtCity").value.trim() || "Hanoi";
    const key = $("rtOwmKey").value.trim();
    if (city) localStorage.setItem("bikeflow_city", city);
    if (key) localStorage.setItem("bikeflow_owm_key", key);

    const dayType = $("rtDayType").value;
    let holiday = null;
    let workingday = null;
    if (dayType === "workingday") { holiday = 0; workingday = 1; }
    else if (dayType === "weekend") { holiday = 0; workingday = 0; }
    else if (dayType === "holiday") { holiday = 1; workingday = 0; }

    const payload = {
      start_date: startDate,
      clicked_time: clickedTime,
      start_hour: startHour,
      horizon: state.horizon,
      primary_model: primaryModel,
      compare_models: compare,
      weather_source: weatherSource,
      city,
      owm_api_key: key || null,
      weather_location: state.fetchedWeather ? state.fetchedWeather.location : null,
      hourly_weather: state.fetchedWeather ? state.fetchedWeather.hourly : null,
      temp_c: $("rtTemp").value !== "" ? Number($("rtTemp").value) : null,
      atemp_c: $("rtAtemp").value !== "" ? Number($("rtAtemp").value) : null,
      hum_pct: $("rtHum").value !== "" ? Number($("rtHum").value) : null,
      windspeed_kmh: $("rtWind").value !== "" ? Number($("rtWind").value) : null,
      weathersit: $("rtWeathersit").value !== "" ? Number($("rtWeathersit").value) : null,
      holiday,
      workingday,
      fleet_scale: Number($("rtFleetScale").value || 1.0),
    };

    $("predictNowBtn").disabled = true;
    $("actionFeedback").textContent = "Đang tính toán dự báo chuỗi thời gian...";

    try {
      const res = await apiPost("/api/predict/realtime", payload);
      state.lastRealtime = res;
      renderRealtimeSummary(res);
      renderRealtimeChart();
      renderRealtimeTable();
      $("actionFeedback").textContent = `Hoàn tất lúc ${res.clicked_time}`;
    } catch (err) {
      $("actionFeedback").textContent = "";
      alert(`Không thể dự báo: ${err.message}`);
    } finally {
      $("predictNowBtn").disabled = false;
    }
  }

  function renderRealtimeSummary(res) {
    const banner = $("rtContextBanner");
    banner.classList.remove("hidden");
    banner.innerHTML = `
      <span><strong>🕒 Thời điểm bấm dự đoán:</strong> ${res.clicked_timestamp}</span>
      <span><strong>📅 Khung dự báo (${res.horizon}h):</strong> ${res.forecast_start} → ${res.forecast_end}</span>
      <span><strong>🌦️ Thời tiết:</strong> ${res.weather_meta.location}</span>
      <span><strong>🔗 Chuỗi lịch sử:</strong> ${res.anchor_info}</span>
    `;

    const s = res.summary;
    const diffSign = s.diff_vs_baseline_pct >= 0 ? "+" : "";
    $("rtKpis").innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Tổng nhu cầu dự kiến (${res.horizon}h — ${res.primary_model})</div>
        <div class="kpi-value">${Number(s.total_predicted).toLocaleString("vi-VN")} lượt</div>
        <div class="kpi-sub">So với TB lịch sử cùng tháng/thứ: <strong>${diffSign}${s.diff_vs_baseline_pct}%</strong></div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Trung bình mỗi giờ</div>
        <div class="kpi-value">${fmt(s.avg_hourly, 1)} xe/giờ</div>
        <div class="kpi-sub">Quy mô đội xe: ${res.fleet_scale}x | Tổng lịch sử TB: ${Number(s.historical_total).toLocaleString("vi-VN")}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Giờ cao điểm dự kiến</div>
        <div class="kpi-value">${fmt(s.peak_value, 1)} lượt</div>
        <div class="kpi-sub">Lúc <strong>${s.peak_datetime}</strong> &nbsp;<span class="badge ${s.peak_badge}">${s.peak_level}</span></div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Giờ thấp điểm &amp; Khuyến nghị</div>
        <div class="kpi-value">${fmt(s.trough_value, 1)} lượt</div>
        <div class="kpi-sub">Thấp nhất lúc ${s.trough_datetime}. ${s.peak_advice}</div>
      </div>
    `;

    // Backtest strip if ground truth exists
    const bm = res.backtest_metrics || {};
    $("rtBacktestStrip").innerHTML = Object.keys(bm).length
      ? Object.entries(bm)
          .map(
            ([m, v]) =>
              `<div class="metric-chip"><strong>Backtest ${m}:</strong> MAE=${v.MAE} | RMSE=${v.RMSE} | sMAPE=${v["sMAPE_%"]}% | R²=${v.R2}</div>`
          )
          .join("")
      : `<div class="metric-chip">Đang chạy chế độ dự báo thời gian thực (tương lai). Dải mờ thể hiện khoảng tin cậy 80% theo độ lệch chuẩn sai số từng giờ.</div>`;
  }

  function renderRealtimeChart() {
    const res = state.lastRealtime;
    if (!res) return;
    destroyChart("realtime");

    const rows = res.hourly;
    const labels = rows.map((r) => `${r.date_label} ${r.time_label}`);
    const datasets = [];

    const showCi = $("toggleCiBand").checked;
    const showBase = $("toggleBaselineLine").checked;
    const showTemp = $("toggleTempOverlay").checked;

    if (showCi) {
      datasets.push({
        label: "Biên trên 80% CI",
        data: rows.map((r) => r.ci_high),
        borderColor: "transparent",
        backgroundColor: "rgba(79, 70, 229, 0.14)",
        pointRadius: 0,
        fill: "+1",
        tension: 0.28,
      });
      datasets.push({
        label: "Biên dưới 80% CI",
        data: rows.map((r) => r.ci_low),
        borderColor: "transparent",
        backgroundColor: "rgba(79, 70, 229, 0.14)",
        pointRadius: 0,
        fill: false,
        tension: 0.28,
      });
    }

    // Primary model curve
    datasets.push({
      label: `${res.primary_model} (Chính)`,
      data: rows.map((r) => r.primary_pred),
      borderColor: MODEL_COLORS[res.primary_model] || "#4f46e5",
      backgroundColor: "transparent",
      borderWidth: 2.8,
      pointRadius: rows.length <= 48 ? 3 : 0,
      tension: 0.28,
    });

    // Comparison models
    res.compare_models.forEach((m) => {
      if (m === res.primary_model) return;
      datasets.push({
        label: m,
        data: rows.map((r) => r.predictions[m]),
        borderColor: MODEL_COLORS[m] || "#64748b",
        borderWidth: 1.7,
        pointRadius: 0,
        tension: 0.28,
      });
    });

    if (showBase) {
      datasets.push({
        label: "TB lịch sử cùng tháng/thứ",
        data: rows.map((r) => r.historical_baseline),
        borderColor: "#94a3b8",
        borderDash: [5, 4],
        borderWidth: 1.6,
        pointRadius: 0,
        tension: 0.28,
      });
    }

    if (rows.some((r) => r.actual_cnt !== null)) {
      datasets.push({
        label: "Thực tế UCI (Backtest)",
        data: rows.map((r) => r.actual_cnt),
        borderColor: MODEL_COLORS.actual_cnt,
        borderWidth: 2.2,
        pointRadius: rows.length <= 48 ? 2.5 : 0,
        tension: 0.28,
      });
    }

    if (showTemp) {
      datasets.push({
        label: "Nhiệt độ (°C)",
        data: rows.map((r) => r.temp_c),
        borderColor: "#f97316",
        borderDash: [3, 3],
        borderWidth: 1.6,
        pointRadius: 0,
        yAxisID: "yTemp",
        tension: 0.3,
      });
    }

    const scales = {
      x: { ticks: { color: themeTextColor(), maxTicksLimit: 16 }, grid: { color: themeGridColor() } },
      y: {
        beginAtZero: true,
        title: { display: true, text: "Số lượt thuê xe (cnt)", color: themeTextColor() },
        ticks: { color: themeTextColor() },
        grid: { color: themeGridColor() },
      },
    };
    if (showTemp) {
      scales.yTemp = {
        position: "right",
        title: { display: true, text: "Nhiệt độ (°C)", color: "#f97316" },
        ticks: { color: "#f97316" },
        grid: { drawOnChartArea: false },
      };
    }

    state.charts.realtime = new Chart($("realtimeChart"), {
      type: "line",
      data: { labels, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: {
            labels: {
              color: themeTextColor(),
              filter: (item) => !item.text.startsWith("Biên "),
            },
          },
        },
        scales,
      },
    });
  }

  function renderRealtimeTable() {
    const res = state.lastRealtime;
    if (!res) return;
    const query = ($("rtTableFilter").value || "").trim().toLowerCase();
    const otherModels = res.compare_models.filter((m) => m !== res.primary_model);
    const hasActual = res.hourly.some((r) => r.actual_cnt !== null);

    $("rtDetailTable").querySelector("thead").innerHTML = `
      <tr>
        <th>#</th>
        <th>Thời gian</th>
        <th>Thứ</th>
        <th>Thời tiết đầu vào</th>
        <th>${res.primary_model} (Dự báo)</th>
        <th>Khoảng 80% CI</th>
        ${otherModels.map((m) => `<th>${m}</th>`).join("")}
        ${hasActual ? "<th>Thực tế UCI</th>" : ""}
        <th>Mức nhu cầu</th>
        <th>Gợi ý điều phối</th>
      </tr>
    `;

    const filtered = res.hourly.filter((r) => {
      if (!query) return true;
      return (
        r.datetime.toLowerCase().includes(query) ||
        r.weekday.toLowerCase().includes(query) ||
        r.level.toLowerCase().includes(query) ||
        r.weather_desc.toLowerCase().includes(query)
      );
    });

    $("rtDetailTable").querySelector("tbody").innerHTML = filtered
      .map(
        (r) => `
      <tr>
        <td>${r.step}</td>
        <td><strong>${r.date_label} ${r.time_label}</strong></td>
        <td>${r.weekday}</td>
        <td>${r.temp_c}°C · ${r.hum_pct}% · ${r.windspeed_kmh}km/h <span class="muted">(${r.weather_desc || r.weathersit_label})</span></td>
        <td><strong style="color:var(--primary)">${fmt(r.primary_pred, 1)}</strong></td>
        <td class="muted">${fmt(r.ci_low, 0)} – ${fmt(r.ci_high, 0)}</td>
        ${otherModels.map((m) => `<td>${fmt(r.predictions[m], 1)}</td>`).join("")}
        ${hasActual ? `<td><strong>${r.actual_cnt !== null ? fmt(r.actual_cnt, 0) : "--"}</strong></td>` : ""}
        <td><span class="badge ${r.badge}">${r.level}</span></td>
        <td class="muted">${r.advice}</td>
      </tr>`
      )
      .join("");
  }

  // ---------- Tab 2: Report / Model Comparison ----------
  async function loadReportTab() {
    state.reportLoaded = true;
    const comp = await apiGet("/api/models/comparison");
    state.comparison = comp;

    const rows = comp.models;
    const minCols = ["Val_MAE", "Val_RMSE", "Val_sMAPE_%", "Test_MAE", "Test_RMSE", "Test_sMAPE_%"];
    const maxCols = ["Val_R2", "Test_R2"];
    const best = {};
    minCols.forEach((c) => (best[c] = Math.min(...rows.map((r) => r[c]))));
    maxCols.forEach((c) => (best[c] = Math.max(...rows.map((r) => r[c]))));

    $("comparisonTable").querySelector("tbody").innerHTML = rows
      .map((r) => {
        const td = (c, d = 2) => `<td class="${Math.abs(r[c] - best[c]) < 1e-9 ? "best-cell" : ""}">${fmt(r[c], d)}</td>`;
        return `<tr>
          <td><strong>${r.Model}</strong></td>
          ${td("Val_MAE")}${td("Val_RMSE")}${td("Val_sMAPE_%")}${td("Val_R2", 4)}
          ${td("Test_MAE")}${td("Test_RMSE")}${td("Test_sMAPE_%")}${td("Test_R2", 4)}
        </tr>`;
      })
      .join("");

    buildTestModelToggles();
    await fetchAndRenderTestSeries();
    renderFeatureImportance(state.activeFiModel);
    await loadResiduals($("residualModelSelect").value);
  }

  function buildTestModelToggles() {
    const items = [
      ["actual_cnt", "Thực tế (Actual)"],
      ["Ensemble", "Ensemble"],
      ["XGBoost", "XGBoost"],
      ["GRU", "GRU"],
      ["RandomForest", "RandomForest"],
      ["LSTM", "LSTM"],
      ["LinearRegression", "LinearRegression"],
    ];
    $("testModelToggles").innerHTML = items
      .map(([k, label]) => `
        <label class="model-pill">
          <input type="checkbox" value="${k}" ${state.testActiveModels.has(k) ? "checked" : ""} />
          <span class="swatch" style="background:${MODEL_COLORS[k]}"></span>
          <span>${label}</span>
        </label>`)
      .join("");

    $("testModelToggles").querySelectorAll("input").forEach((cb) => {
      cb.addEventListener("change", () => {
        if (cb.checked) state.testActiveModels.add(cb.value);
        else state.testActiveModels.delete(cb.value);
        renderTestSeriesChart();
      });
    });
  }

  async function fetchAndRenderTestSeries() {
    const limit = $("testLimitSelect").value;
    const data = await apiGet(`/api/models/test-series?limit=${limit}`);
    state.lastTestRecords = data.records;
    $("testRangeMeta").textContent = `Hiển thị ${data.count} / ${data.total_test_rows} giờ tập Test (${data.min_datetime} → ${data.max_datetime})`;
    renderTestSeriesChart();
  }

  function renderTestSeriesChart() {
    const records = state.lastTestRecords;
    if (!records.length) return;
    destroyChart("testSeries");

    const labels = records.map((r) => r.datetime.slice(5, 16));
    const datasets = [];
    for (const k of state.testActiveModels) {
      const col = k === "actual_cnt" ? "actual_cnt" : `pred_${k}`;
      datasets.push({
        label: k === "actual_cnt" ? "Thực tế (cnt)" : k,
        data: records.map((r) => r[col]),
        borderColor: MODEL_COLORS[k] || "#64748b",
        borderWidth: k === "actual_cnt" ? 2.4 : 1.7,
        pointRadius: 0,
        tension: 0.25,
      });
    }

    state.charts.testSeries = new Chart($("testSeriesChart"), {
      type: "line",
      data: { labels, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: { legend: { labels: { color: themeTextColor() } } },
        scales: {
          x: { ticks: { color: themeTextColor(), maxTicksLimit: 14 }, grid: { color: themeGridColor() } },
          y: { beginAtZero: true, ticks: { color: themeTextColor() }, grid: { color: themeGridColor() } },
        },
      },
    });
  }

  function renderFeatureImportance(modelName) {
    if (!state.comparison) return;
    const list = (state.comparison.feature_importances[modelName] || []).slice(0, 12).reverse();
    destroyChart("fi");
    state.charts.fi = new Chart($("featureImportanceChart"), {
      type: "bar",
      data: {
        labels: list.map((x) => x.feature),
        datasets: [{
          label: modelName,
          data: list.map((x) => x.importance),
          backgroundColor: modelName === "XGBoost" ? "#10b981" : "#f59e0b",
          borderRadius: 4,
        }],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { color: themeTextColor() }, grid: { color: themeGridColor() } },
          y: { ticks: { color: themeTextColor() }, grid: { display: false } },
        },
      },
    });
  }

  async function loadResiduals(modelName) {
    const res = await apiGet(`/api/models/residuals?model=${encodeURIComponent(modelName)}`);
    $("residualSummaryText").textContent =
      `Bias TB: ${res.bias_mean} | P95 |Error|: ${res.p95_abs_error} | Test R²: ${fmt(res.metrics.R2, 4)}`;

    destroyChart("resHour");
    state.charts.resHour = new Chart($("resHourChart"), {
      type: "line",
      data: {
        labels: res.by_hour.map((h) => `${h.hr}h`),
        datasets: [
          { label: "MAE theo giờ", data: res.by_hour.map((h) => h.mae), borderColor: "#f59e0b", tension: 0.25 },
          { label: "Bias (Pred - Actual)", data: res.by_hour.map((h) => h.bias), borderColor: "#0ea5e9", tension: 0.25 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: themeTextColor() } } },
        scales: {
          x: { ticks: { color: themeTextColor() }, grid: { color: themeGridColor() } },
          y: { ticks: { color: themeTextColor() }, grid: { color: themeGridColor() } },
        },
      },
    });
  }

  // ---------- Tab 3: EDA ----------
  async function loadEdaTab() {
    state.edaLoaded = true;
    const params = new URLSearchParams({
      year: $("edaYear").value,
      season: $("edaSeason").value,
      workingday: $("edaWorkingday").value,
    });
    const eda = await apiGet(`/api/eda?${params.toString()}`);
    const sm = eda.summary;

    $("edaSummaryKpis").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Số giờ lọc được</div><div class="kpi-value">${eda.filtered_rows.toLocaleString("vi-VN")}</div><div class="kpi-sub">Nhiệt độ TB: ${sm.avg_temp_c}°C | Độ ẩm TB: ${sm.avg_hum_pct}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Trung bình / Trung vị</div><div class="kpi-value">${sm.mean} / ${sm.median}</div><div class="kpi-sub">Độ lệch chuẩn: ${sm.std}</div></div>
      <div class="kpi-card"><div class="kpi-label">Khoảng Q25–Q75 &amp; Max</div><div class="kpi-value">${sm.q25} – ${sm.q75}</div><div class="kpi-sub">Cao nhất: ${sm.max} xe/giờ</div></div>
    `;

    destroyChart("edaHourly");
    state.charts.edaHourly = new Chart($("edaHourlyChart"), {
      type: "line",
      data: {
        labels: eda.hourly_profile.map((h) => `${h.hr}h`),
        datasets: [
          { label: "Ngày làm việc", data: eda.hourly_profile.map((h) => h.workingday), borderColor: "#4f46e5", tension: 0.25 },
          { label: "Cuối tuần / Lễ", data: eda.hourly_profile.map((h) => h.weekend_holiday), borderColor: "#f59e0b", tension: 0.25 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: themeTextColor() } } },
        scales: {
          x: { ticks: { color: themeTextColor() }, grid: { color: themeGridColor() } },
          y: { beginAtZero: true, ticks: { color: themeTextColor() }, grid: { color: themeGridColor() } },
        },
      },
    });

    destroyChart("edaWeather");
    state.charts.edaWeather = new Chart($("edaWeatherChart"), {
      type: "bar",
      data: {
        labels: eda.weather_profile.map((w) => w.label),
        datasets: [{ label: "TB lượt thuê", data: eda.weather_profile.map((w) => w.avg_cnt), backgroundColor: ["#10b981", "#0ea5e9", "#f59e0b", "#ef4444"], borderRadius: 6 }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { color: themeTextColor() }, grid: { display: false } },
          y: { beginAtZero: true, ticks: { color: themeTextColor() }, grid: { color: themeGridColor() } },
        },
      },
    });

    // Heatmap
    const maxVal = Math.max(...eda.heatmap.flatMap((r) => r.hours), 1);
    let hmHtml = `<table class="hm-table"><thead><tr><th>Thứ \\ Giờ</th>${Array.from({ length: 24 }, (_, h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>`;
    eda.heatmap.forEach((row) => {
      hmHtml += `<tr><td class="hm-row-label">${row.label}</td>`;
      row.hours.forEach((v, h) => {
        const ratio = v / maxVal;
        const alpha = (0.08 + ratio * 0.85).toFixed(2);
        const textCol = ratio > 0.58 ? "#fff" : "inherit";
        hmHtml += `<td title="${row.label} ${h}h: ${v} xe" style="background:rgba(79,70,229,${alpha});color:${textCol}">${Math.round(v)}</td>`;
      });
      hmHtml += `</tr>`;
    });
    hmHtml += `</tbody></table>`;
    $("edaHeatmapGrid").innerHTML = hmHtml;

    // Correlation
    const corr = eda.correlation;
    let cHtml = `<table class="hm-table"><thead><tr><th></th>${corr.columns.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>`;
    corr.columns.forEach((col, i) => {
      cHtml += `<tr><td class="hm-row-label">${col}</td>`;
      corr.matrix[i].forEach((val) => {
        const bg = val >= 0
          ? `rgba(16, 185, 129, ${(Math.abs(val) * 0.78).toFixed(2)})`
          : `rgba(239, 68, 68, ${(Math.abs(val) * 0.78).toFixed(2)})`;
        const fg = Math.abs(val) > 0.55 ? "#fff" : "inherit";
        cHtml += `<td style="background:${bg};color:${fg}">${val.toFixed(2)}</td>`;
      });
      cHtml += `</tr>`;
    });
    cHtml += `</tbody></table>`;
    $("edaCorrGrid").innerHTML = cHtml;
  }

  function bindReportAndEdaEvents() {
    $("testLimitSelect").addEventListener("change", fetchAndRenderTestSeries);
    document.querySelectorAll(".fi-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".fi-tab").forEach((b) => {
          b.classList.remove("btn-primary");
          b.classList.add("btn-outline");
        });
        btn.classList.remove("btn-outline");
        btn.classList.add("btn-primary");
        state.activeFiModel = btn.dataset.fi;
        renderFeatureImportance(state.activeFiModel);
      });
    });
    $("residualModelSelect").addEventListener("change", (e) => loadResiduals(e.target.value));
    $("applyEdaBtn").addEventListener("click", loadEdaTab);
  }

  window.addEventListener("DOMContentLoaded", async () => {
    setupTabs();
    setupRealtimeForm();
    bindReportAndEdaEvents();
    updateClock();
    setInterval(updateClock, 1000);
    await runRealtimeForecast();
  });
})();
