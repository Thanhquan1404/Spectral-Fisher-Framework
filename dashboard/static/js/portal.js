let chartInstance = null;
let currentFilter = "ALL";

document.addEventListener("DOMContentLoaded", () => {
  initChart();
  connectWebSocket();
  setupLogFilters();
});

function initChart() {
  const ctx = document.getElementById("progressionChart").getContext("2d");
  chartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels: [],
      datasets: [
        { label: "AUCROC", data: [], borderColor: "#2563eb", backgroundColor: "rgba(37,99,235,0.08)", tension: 0.1, fill: true },
        { label: "AUCPR", data: [], borderColor: "#059669", backgroundColor: "rgba(5,150,105,0.08)", tension: 0.1, fill: true }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: { y: { min: 0.0, max: 1.0 } }
    }
  });
}

function connectWebSocket() {
  const wsUrl = `ws://${window.location.host}/ws/stream`;
  const ws = new WebSocket(wsUrl);
  const badge = document.getElementById("conn-badge");

  ws.onopen = () => {
    badge.textContent = "Connected";
    badge.className = "badge badge-connected";
  };

  ws.onmessage = (event) => {
    try {
      const packet = JSON.parse(event.data);
      if (packet.type === "telemetry") {
        updateTelemetry(packet.data);
      } else if (packet.type === "trial_result") {
        updateMetrics(packet.data);
      } else if (packet.type === "log") {
        appendLog(packet.data);
      }
    } catch (e) {
      console.error("Error parsing WebSocket message:", e);
    }
  };

  ws.onclose = () => {
    badge.textContent = "Disconnected (Reconnecting...)";
    badge.className = "badge badge-disconnected";
    setTimeout(connectWebSocket, 3000);
  };
}

function updateTelemetry(data) {
  if (!data) return;
  document.getElementById("cpu-bar").style.width = `${data.cpu_percent || 0}%`;
  document.getElementById("cpu-val").textContent = `${data.cpu_percent || 0}%`;

  document.getElementById("ram-bar").style.width = `${data.ram_percent || 0}%`;
  document.getElementById("ram-val").textContent = `${data.ram_used_gb || 0} / ${data.ram_total_gb || 0} GB`;

  if (data.gpu_available) {
    document.getElementById("vram-bar").style.width = `${data.vram_percent || 0}%`;
    document.getElementById("vram-val").textContent = `${data.vram_used_gb || 0} / ${data.vram_total_gb || 0} GB (${data.gpu_name || ''})`;
  } else {
    document.getElementById("vram-bar").style.width = "0%";
    document.getElementById("vram-val").textContent = "No GPU Attached (CPU Mode)";
  }
}

function updateMetrics(data) {
  if (!data) return;
  document.getElementById("run-context").textContent = `Run: ${data.rq_name} | Dataset: ${data.dataset} | Model: ${data.model} | Fold ${data.fold}`;
  
  if (data.aucroc !== undefined && data.aucroc !== null) {
    document.getElementById("m-aucroc").textContent = Number(data.aucroc).toFixed(4);
  }
  if (data.aucpr !== undefined && data.aucpr !== null) {
    document.getElementById("m-aucpr").textContent = Number(data.aucpr).toFixed(4);
  }
  if (data.mcc !== undefined && data.mcc !== null) {
    document.getElementById("m-mcc").textContent = Number(data.mcc).toFixed(4);
  }
  if (data.accuracy !== undefined && data.accuracy !== null) {
    document.getElementById("m-acc").textContent = (Number(data.accuracy) * 100).toFixed(1) + "%";
  }
  if (data.f1_score !== undefined && data.f1_score !== null) {
    document.getElementById("m-f1").textContent = Number(data.f1_score).toFixed(4);
  }

  // Distance tiers
  if (data.recall_near_5_15pct !== undefined && data.recall_near_5_15pct !== null) {
    const val = Number(data.recall_near_5_15pct);
    document.getElementById("tier-subtle-bar").style.width = `${val * 100}%`;
    document.getElementById("tier-subtle-val").textContent = `Recall: ${(val * 100).toFixed(1)}%`;
  }
  if (data.recall_near_15_30pct !== undefined && data.recall_near_15_30pct !== null) {
    const val = Number(data.recall_near_15_30pct);
    document.getElementById("tier-near-bar").style.width = `${val * 100}%`;
    document.getElementById("tier-near-val").textContent = `Recall: ${(val * 100).toFixed(1)}%`;
  }
  if (data.recall_far_60pct_plus !== undefined && data.recall_far_60pct_plus !== null) {
    const val = Number(data.recall_far_60pct_plus);
    document.getElementById("tier-far-bar").style.width = `${val * 100}%`;
    document.getElementById("tier-far-val").textContent = `Recall: ${(val * 100).toFixed(1)}%`;
  }

  // Chart update
  if (chartInstance && data.fold !== undefined) {
    chartInstance.data.labels.push(`F${data.fold} ${data.model}`);
    chartInstance.data.datasets[0].data.push(data.aucroc || 0);
    chartInstance.data.datasets[1].data.push(data.aucpr || 0);
    chartInstance.update();
  }
}

function appendLog(log) {
  if (!log) return;
  const container = document.getElementById("terminal-logs");
  const el = document.createElement("div");
  const level = (log.level || "INFO").toUpperCase();
  el.className = `log-line log-${level.toLowerCase()}`;
  el.dataset.level = level;
  el.textContent = `[${log.timestamp || new Date().toLocaleTimeString()}] [${level}] ${log.message || log}`;
  
  if (currentFilter !== "ALL" && el.dataset.level !== currentFilter) {
    el.style.display = "none";
  }
  container.appendChild(el);
  container.scrollTop = container.scrollHeight;
}

function setupLogFilters() {
  document.querySelectorAll(".filter-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      currentFilter = btn.dataset.filter;
      document.querySelectorAll(".log-line").forEach(line => {
        line.style.display = (currentFilter === "ALL" || line.dataset.level === currentFilter) ? "block" : "none";
      });
    });
  });
}
