// CardioAgent-Ops web UI. Every call goes through the API gateway (nginx proxies /api/ to it).
const API = "api";
const MODEL_KEYS = { random_forest: "Random Forest", svm: "SVM", xgboost: "XGBoost", cnn_1d: "1D-CNN", cnn_2d: "2D-CNN" };
const WINDOW_S = 5;
const HOP_S = 2.5;

const $ = (selector, root = document) => root.querySelector(selector);

function escapeHtml(text) {
  return String(text ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function percent(value, digits = 0) {
  return `${(value * 100).toFixed(digits)}%`;
}

async function getJson(url, options) {
  const response = await fetch(url, options);
  let body = null;

  try { body = await response.json(); } catch { /* not JSON */ }

  if (!response.ok) {
    const detail = body?.detail ?? `${response.status} ${response.statusText}`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }

  return body;
}

// ---------------------------------------------------------------- minimal Markdown (report.md, LLM note)

function inline(text, { images = true, base = "" } = {}) {
  let html = escapeHtml(text);

  html = html.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, (_, alt, src) =>
    images && !/^[a-z]+:/i.test(src) ? `<img alt="${alt}" src="${base}${src}">` : alt);
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, href) =>
    /^(https?:|[\w./-]+$)/.test(href) && !/^javascript:/i.test(href)
      ? `<a href="${href}" target="_blank" rel="noopener">${label}</a>` : label);

  return html;
}

function renderMarkdown(markdown, options = {}) {
  const lines = markdown.replace(/\r/g, "").split("\n");
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    if (line.startsWith("```")) {
      const code = [];
      for (i++; i < lines.length && !lines[i].startsWith("```"); i++) code.push(lines[i]);
      out.push(`<pre><code>${escapeHtml(code.join("\n"))}</code></pre>`);
      i++;
    } else if (/^#{1,4}\s/.test(line)) {
      const level = line.match(/^#+/)[0].length;
      out.push(`<h${level}>${inline(line.slice(level).trim(), options)}</h${level}>`);
      i++;
    } else if (line.trim().startsWith("|")) {
      const rows = [];
      for (; i < lines.length && lines[i].trim().startsWith("|"); i++) rows.push(lines[i]);
      const cells = row => row.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());
      const body = rows.filter((_, k) => k !== 1 || !/^[\s|:-]+$/.test(rows[1]));
      const [head, ...rest] = body;
      out.push(`<div class="table-wrap"><table><thead><tr>${cells(head).map(c => `<th>${inline(c, options)}</th>`).join("")}</tr></thead>`
        + `<tbody>${rest.map(r => `<tr>${cells(r).map(c => `<td>${inline(c, options)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`);
    } else if (/^\s*([-*]|\d+\.)\s/.test(line)) {
      const ordered = /^\s*\d+\./.test(line);
      const items = [];
      for (; i < lines.length && /^\s*([-*]|\d+\.)\s/.test(lines[i]); i++) items.push(lines[i].replace(/^\s*([-*]|\d+\.)\s/, ""));
      const tag = ordered ? "ol" : "ul";
      out.push(`<${tag}>${items.map(item => `<li>${inline(item, options)}</li>`).join("")}</${tag}>`);
    } else if (line.trim() === "") {
      i++;
    } else {
      const paragraph = [];
      for (; i < lines.length && lines[i].trim() !== "" && !/^(#|```|\s*\||\s*([-*]|\d+\.)\s)/.test(lines[i]); i++) paragraph.push(lines[i]);
      out.push(`<p>${paragraph.map(p => inline(p, options)).join("<br>")}</p>`);
    }
  }

  return out.join("\n");
}

// ---------------------------------------------------------------- tabs

const loaded = {};

document.querySelectorAll(".tab").forEach(tab => tab.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t === tab));
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === `view-${tab.dataset.view}`));

  if (tab.dataset.view === "benchmark" && !loaded.benchmark) { loaded.benchmark = true; loadBenchmark(); }
  if (tab.dataset.view === "status") loadStatus();
}));

// ---------------------------------------------------------------- status

const SERVICES = {
  api_gateway: "API gateway",
  audio_engine: "Audio engine (model)",
  agent_orchestrator: "Agent orchestrator (LLM + RAG)"
};

function serviceState(service) {
  if (!service?.reachable) return "down";
  return service.ok ? "ok" : "warn";
}

async function loadStatus() {
  let status;

  try {
    status = await getJson(`${API}/status`);
  } catch (error) {
    status = { api_gateway: { reachable: false, detail: error.message } };
  }

  $("#status-pills").innerHTML = Object.entries(SERVICES).map(([key, name]) =>
    `<span class="pill ${serviceState(status[key])}" title="${escapeHtml(name)}">${escapeHtml(name.split(" (")[0])}</span>`).join("");

  $("#status-list").innerHTML = Object.entries(SERVICES).map(([key, name]) => {
    const service = status[key];
    const state = serviceState(service);
    const label = { ok: "OK", warn: "degraded", down: "unreachable" }[state];
    const detail = service?.detail ? `<pre>${escapeHtml(JSON.stringify(service.detail, null, 2))}</pre>` : "";
    return `<div class="service"><div class="service-head"><span class="pill ${state}">${label}</span>${escapeHtml(name)}</div>${detail}</div>`;
  }).join("");

  return status;
}

$("#refresh-status").addEventListener("click", loadStatus);
loadStatus();
setInterval(loadStatus, 30000);

// ---------------------------------------------------------------- analyze

let selectedFile = null;
const dropzone = $("#dropzone");

function selectFile(file) {
  if (!file) return;

  if (!file.name.toLowerCase().endsWith(".wav")) {
    showError("Only .wav files are accepted.");
    return;
  }

  selectedFile = file;
  $("#file-name").textContent = `${file.name} · ${(file.size / 1024).toFixed(0)} KB`;
  $("#player").src = URL.createObjectURL(file);
  $("#file-info").hidden = false;
  $("#analyze-btn").disabled = false;
}

$("#file-input").addEventListener("change", event => selectFile(event.target.files[0]));
["dragenter", "dragover"].forEach(type => dropzone.addEventListener(type, event => { event.preventDefault(); dropzone.classList.add("over"); }));
["dragleave", "drop"].forEach(type => dropzone.addEventListener(type, () => dropzone.classList.remove("over")));
dropzone.addEventListener("drop", event => { event.preventDefault(); selectFile(event.dataTransfer.files[0]); });

function showError(message) {
  $("#result").innerHTML = `<div class="card"><div class="notice error">${escapeHtml(message)}</div></div>`;
}

$("#analyze-form").addEventListener("submit", async event => {
  event.preventDefault();
  if (!selectedFile) return;

  const withReport = $("#with-report").checked;
  const form = new FormData();
  form.append("file", selectedFile);
  form.append("patient", $("#patient").value.trim());
  form.append("with_report", withReport ? "true" : "false");

  $("#analyze-btn").disabled = true;
  $("#result").innerHTML = `<div class="card"><div class="loading"><div class="spinner"></div>
    <span>${withReport ? "Analyzing the recording, then writing the clinical note (the local LLM can take a few minutes)…" : "Analyzing the recording…"}</span></div></div>`;

  try {
    renderResult(await getJson(`${API}/analyze_pcg`, { method: "POST", body: form }), withReport);
  } catch (error) {
    showError(`Analysis failed: ${error.message}`);
  } finally {
    $("#analyze-btn").disabled = false;
  }
});

function seconds(value) {
  return `${Number.isInteger(value) ? value : value.toFixed(1)} s`;
}

function windowStarts(n, duration) {
  if (n <= 1) return [0];
  return Array.from({ length: n }, (_, i) => (i === n - 1 ? Math.max(duration - WINDOW_S, 0) : i * HOP_S));
}

function windowChart(probabilities, threshold, duration) {
  const width = 720, height = 200, left = 40, right = 64, top = 10, bottom = 28;
  const plotW = width - left - right, plotH = height - top - bottom;
  const n = probabilities.length;
  const slot = plotW / n;
  const barW = Math.max(Math.min(slot * 0.75, 40), 2);
  const y = p => top + plotH * (1 - p);
  const starts = windowStarts(n, duration);
  const labelEvery = Math.ceil(n / 12);

  const bars = probabilities.map((p, i) => {
    const x = left + i * slot + (slot - barW) / 2;
    const color = p >= threshold ? "var(--abnormal)" : "var(--normal)";
    const title = `Window ${i + 1}: ${starts[i].toFixed(1)}–${(starts[i] + WINDOW_S).toFixed(1)} s · ${percent(p, 1)}`;
    const label = i % labelEvery === 0 ? `<text x="${x + barW / 2}" y="${height - 8}" text-anchor="middle">${seconds(starts[i])}</text>` : "";
    return `<rect x="${x}" y="${y(p)}" width="${barW}" height="${Math.max(plotH * p, 1)}" rx="2" fill="${color}"><title>${title}</title></rect>${label}`;
  }).join("");

  const grid = [0, 0.5, 1].map(v => `<line class="axis" x1="${left}" x2="${width - right}" y1="${y(v)}" y2="${y(v)}"/>`
    + `<text x="${left - 6}" y="${y(v) + 4}" text-anchor="end">${percent(v)}</text>`).join("");

  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Probability of abnormal per window">
    ${grid}${bars}
    <line class="threshold" x1="${left}" x2="${width - right}" y1="${y(threshold)}" y2="${y(threshold)}"/>
    <text x="${width - right + 6}" y="${y(threshold) + 4}">threshold</text>
  </svg>`;
}

function renderNote(result, withReport) {
  if (!withReport) return `<p class="muted">Not requested (tick "Write the clinical note" to get one).</p>`;
  if (!result.report) return `<div class="notice">The clinical note is not available: ${escapeHtml(result.report_error)}.<br>The prediction above is still valid.</div>`;

  const report = result.report;
  const passages = (report.passages || []).map(p => `<details class="passage">
      <summary>${escapeHtml(p.source)}, p. ${escapeHtml(p.page)}${p.score != null ? ` · relevance ${Number(p.score).toFixed(2)}` : ""}</summary>
      <p>${escapeHtml(p.text)}</p></details>`).join("");

  return `<article class="markdown">${renderMarkdown(report.report || "", { images: false })}</article>
    ${report.query ? `<p class="query">Guideline search: “${escapeHtml(report.query)}”</p>` : ""}
    ${passages ? `<h3 style="margin-top:16px">ESC guideline excerpts used</h3>${passages}` : ""}
    ${report.trace_id ? `<p class="query">MLflow trace: <code>${escapeHtml(report.trace_id)}</code></p>` : ""}`;
}

function renderResult(result, withReport) {
  const prediction = result.prediction;

  if (!prediction) {
    showError(result.report_error || "No prediction: no model is available in the MLflow registry.");
    return;
  }

  const view = $("#result-template").content.cloneNode(true);
  const field = name => $(`[data-field="${name}"]`, view);
  const threshold = prediction.threshold ?? 0.5;
  const abnormal = prediction.label === "abnormal";

  field("label").textContent = prediction.label;
  field("label").classList.add(abnormal ? "abnormal" : "normal");
  field("file").textContent = result.filename;
  field("probability").textContent = percent(prediction.probability_abnormal, 1);
  field("threshold").textContent = `threshold ${percent(threshold)}`;
  field("threshold").style.left = percent(threshold);

  const fill = $(".meter-fill", view);
  fill.style.width = percent(prediction.probability_abnormal, 1);
  fill.style.background = abnormal ? "var(--abnormal)" : "var(--normal)";
  $(".meter-threshold", view).style.left = percent(threshold);

  const details = {
    "Duration": result.duration_s != null ? `${result.duration_s} s` : "–",
    "Windows analyzed": prediction.n_windows,
    "Model": `${MODEL_KEYS[prediction.model_type] ?? prediction.model_type ?? "?"} · ${prediction.model_name} v${prediction.version}`,
    "MLflow run": prediction.run_id ?? "–"
  };
  field("details").innerHTML = Object.entries(details).map(([k, v]) => `<dt>${k}</dt><dd>${escapeHtml(v)}</dd>`).join("");

  field("chart").innerHTML = windowChart(prediction.window_probabilities || [prediction.probability_abnormal], threshold, result.duration_s || WINDOW_S);
  field("note").innerHTML = renderNote(result, withReport);
  $('[data-action="print"]', view).addEventListener("click", () => window.print());

  $("#result").replaceChildren(view);
}

// ---------------------------------------------------------------- model & benchmark

async function loadBenchmark() {
  // Production model (live, from the audio-engine)
  let productionType = null;

  try {
    const model = await getJson(`${API}/model`);
    productionType = MODEL_KEYS[model.model_type] ?? model.model_type;
    const rows = model.loaded ? {
      "Status": "loaded",
      "Model": productionType,
      "Registry": `${model.model_uri} (version ${model.version})`,
      "Decision threshold": model.threshold,
      "MLflow run": model.run_id
    } : { "Status": "not loaded", "Registry": model.model_uri, "Error": model.error ?? "–" };
    $("#model-info").innerHTML = Object.entries(rows).map(([k, v]) => `<span class="k">${k}</span><span class="v">${escapeHtml(v)}</span>`).join("");
  } catch (error) {
    $("#model-info").innerHTML = `<div class="notice error">${escapeHtml(error.message)}</div>`;
  }

  // Benchmark table (static, generated by benchmark/generate_report.py)
  try {
    const csv = (await (await fetch("benchmark/benchmark_table.csv")).text()).trim().split(/\r?\n/);
    const header = csv[0].split(",");
    const rows = csv.slice(1).map(line => Object.fromEntries(line.split(",").map((v, i) => [header[i], v])));
    const metrics = { macc: "MAcc", sensitivity: "Sensitivity", specificity: "Specificity", accuracy: "Accuracy", f1: "F1", roc_auc: "ROC-AUC" };

    $("#benchmark-table").innerHTML = `<thead><tr><th>#</th><th>Model</th><th>Family</th>${Object.values(metrics).map(m => `<th>${m}</th>`).join("")}<th>CV time</th></tr></thead>
      <tbody>${rows.map((row, i) => `<tr class="${row.model === productionType ? "best" : ""}">
        <td>${i + 1}</td><td>${escapeHtml(row.model)}${row.model === productionType ? " · production" : ""}</td><td>${escapeHtml(row.family)}</td>
        ${Object.keys(metrics).map(m => `<td>${Number(row[m]).toFixed(3)} <span class="std">± ${Number(row[`${m}_std`]).toFixed(3)}</span></td>`).join("")}
        <td>${Number(row.cv_time_min).toFixed(1)} min</td></tr>`).join("")}</tbody>`;
  } catch (error) {
    $("#benchmark-table").innerHTML = `<tr><td><div class="notice error">Benchmark table unavailable: ${escapeHtml(error.message)}</div></td></tr>`;
  }

  // Full report with its figures
  try {
    const response = await fetch("benchmark/report.md");
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    $("#report").innerHTML = renderMarkdown(await response.text(), { base: "benchmark/" });
  } catch (error) {
    $("#report").innerHTML = `<div class="notice error">Report unavailable: ${escapeHtml(error.message)}</div>`;
  }
}
