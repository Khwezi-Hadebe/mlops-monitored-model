// Dashboard logic: fetch the API, render cards and charts, score a client on demand.
"use strict";

const REFRESH_MS = 30000;
const SVG_NS = "http://www.w3.org/2000/svg";

// Fields the form does not expose take these values (a typical 2009 call).
const BASE_CUSTOMER = {
  job: "technician", marital: "married", education: "university.degree", default: "no",
  housing: "yes", loan: "no", contact: "cellular", month: "may", day_of_week: "thu",
  poutcome: "nonexistent", age: 41, campaign: 2, pdays: 999, previous: 0,
  emp_var_rate: -1.8, cons_price_idx: 92.893, cons_conf_idx: -46.2, euribor3m: 1.3,
  nr_employed: 5099.1,
};

const $ = (id) => document.getElementById(id);
const pct = (x) => `${Math.round(x * 100)}%`;
const fmt = (x, digits = 3) => (x === null || x === undefined ? "n/a" : Number(x).toFixed(digits));
const num = (x) => Number(x).toLocaleString("en-ZA");

function el(tag, attrs = {}, text = "") {
  const node = document.createElement(tag);
  Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
  if (text) node.textContent = text;
  return node;
}

function svg(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
  return node;
}

async function getJson(path) {
  const response = await fetch(path);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const error = new Error(body.detail || `${path} returned ${response.status}`);
    error.status = response.status;
    throw error;
  }
  return response.json();
}

function clearSkeletons() {
  document.querySelectorAll(".skeleton").forEach((node) => node.classList.remove("skeleton"));
}

function showError(message) {
  const banner = $("error");
  banner.textContent = message;
  banner.classList.toggle("show", Boolean(message));
}

function setStatus(latest) {
  const pill = $("status");
  pill.classList.remove("ok", "alert");
  if (!latest) {
    $("status-text").textContent = "No checks yet";
  } else if (latest.retrain) {
    pill.classList.add("alert");
    $("status-text").textContent = "Retrain recommended";
  } else if (latest.reasons.some((r) => r.startsWith("Waiting"))) {
    pill.classList.add("alert");
    $("status-text").textContent = "Alarm, waiting for outcomes";
  } else {
    pill.classList.add("ok");
    $("status-text").textContent = "Healthy";
  }
}

function renderModel(model) {
  $("kpi-version").textContent = `v${model.version}`;
  $("kpi-trigger").textContent = model.tags.trigger === "initial" ? "Initial training" : "Promoted after retrain";
  $("model-name").textContent = `${model.name} @${model.alias}`;

  const table = el("table");
  const rows = [
    ["Version", `v${model.version}`],
    ["Trained on", model.tags.train_periods || `${model.tags.new_labelled_rows || "?"} new labelled rows + parent's data`],
    ["Parent version", model.tags.parent_version ? `v${model.tags.parent_version}` : "none"],
    ["Holdout ROC AUC", fmt(model.holdout_metrics.roc_auc)],
    ["Holdout Brier score", fmt(model.holdout_metrics.brier)],
    ["Holdout rows", num(model.holdout_metrics.rows || 0)],
  ];
  rows.forEach(([label, value]) => {
    const tr = el("tr");
    tr.append(el("th", {}, label), el("td", { class: "num" }, value));
    table.append(tr);
  });
  $("model-card").replaceChildren(table);
}

function renderTraffic(traffic) {
  $("kpi-total").textContent = num(traffic.total);
  $("kpi-labelled").textContent = num(traffic.labelled);
  $("kpi-labelled-share").textContent = traffic.total ? `${pct(traffic.labelled / traffic.total)} of predictions` : "No predictions yet";

  const entries = Object.entries(traffic.by_version);
  if (!entries.length) {
    $("traffic").replaceChildren(el("div", { class: "empty" }, "No predictions logged yet."));
    return;
  }
  const max = Math.max(...entries.map(([, n]) => n));
  const table = el("table");
  const head = el("tr");
  head.append(el("th", {}, "Version"), el("th", {}, "Share"), el("th", { class: "num" }, "Predictions"));
  table.append(head);
  entries.forEach(([version, n]) => {
    const tr = el("tr");
    const bar = el("div", { class: "version-bar" });
    const fill = el("span");
    fill.style.width = `${(n / max) * 100}%`;
    bar.append(fill);
    const barCell = el("td");
    barCell.style.width = "55%";
    barCell.append(bar);
    tr.append(el("td", {}, `v${version}`), barCell, el("td", { class: "num" }, num(n)));
    table.append(tr);
  });
  $("traffic").replaceChildren(table);
}

function renderLatestCheck(latest, thresholds, reportAvailable) {
  const link = $("report-link");
  link.setAttribute("aria-disabled", String(!reportAvailable));
  if (!latest) return;

  $("check-time").textContent = new Date(latest.checked_at).toLocaleString("en-ZA");
  const drift = latest.drift;
  const auc = latest.live_metrics ? latest.live_metrics.roc_auc : null;

  $("kpi-drift").textContent = drift ? pct(drift.drift_share) : "n/a";
  $("kpi-drift-sub").textContent = `Threshold ${pct(thresholds.drift_share)}`;
  $("kpi-drift-card").classList.toggle("highlight", Boolean(drift && drift.drift_share >= thresholds.drift_share));
  $("kpi-auc").textContent = fmt(auc, 2);
  $("kpi-auc-sub").textContent = `Floor ${fmt(thresholds.roc_auc_floor, 2)}, model v${latest.model_version}`;

  const container = el("div");
  const list = el("ul", { class: "reasons" });
  latest.reasons.forEach((reason) => list.append(el("li", {}, reason)));
  container.append(list);

  if (drift && drift.drifted_columns.length) {
    container.append(el("p", { class: "hint" }, "Drifted columns (Jensen-Shannon or Wasserstein distance)"));
    const chips = el("div", { class: "chips" });
    const scores = drift.column_scores;
    drift.drifted_columns
      .sort((a, b) => scores[b] - scores[a])
      .forEach((column) => chips.append(el("span", { class: "chip hot" }, `${column} ${fmt(scores[column], 2)}`)));
    container.append(chips);
  }
  $("latest-check").replaceChildren(container);
}

function renderHistory(checks, thresholds) {
  const points = [...checks].reverse();
  if (!points.length) return;

  const width = 640, height = 220, pad = { top: 12, right: 12, bottom: 28, left: 36 };
  const plotW = width - pad.left - pad.right, plotH = height - pad.top - pad.bottom;
  const step = plotW / points.length;
  const y = (v) => pad.top + plotH * (1 - v);
  const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Drift share and live ROC AUC per monitoring check" });

  [0, 0.5, 1].forEach((tick) => {
    chart.append(svg("line", { class: "axis", x1: pad.left, x2: width - pad.right, y1: y(tick), y2: y(tick) }));
    const label = svg("text", { x: pad.left - 8, y: y(tick) + 4, "text-anchor": "end" });
    label.textContent = tick.toFixed(1);
    chart.append(label);
  });

  points.forEach((check, i) => {
    const share = check.drift ? check.drift.drift_share : 0;
    const over = share >= thresholds.drift_share;
    const bar = svg("rect", {
      class: over ? "bar over" : "bar",
      x: pad.left + i * step + step * 0.18,
      y: y(share),
      width: step * 0.64,
      height: plotH * share,
      rx: 3,
    });
    const title = svg("title");
    title.textContent = `Check ${i + 1}, v${check.model_version}: drift ${pct(share)}`;
    bar.append(title);
    chart.append(bar);
  });

  chart.append(svg("line", { class: "threshold", x1: pad.left, x2: width - pad.right, y1: y(thresholds.drift_share), y2: y(thresholds.drift_share) }));

  const aucPoints = points
    .map((check, i) => ({ i, auc: check.live_metrics ? check.live_metrics.roc_auc : null }))
    .filter((p) => p.auc !== null);
  const cx = (i) => pad.left + i * step + step / 2;
  if (aucPoints.length > 1) {
    const d = aucPoints.map((p, k) => `${k ? "L" : "M"}${cx(p.i)},${y(p.auc)}`).join(" ");
    chart.append(svg("path", { class: "line", d }));
  }
  aucPoints.forEach((p) => {
    const dot = svg("circle", { class: "point", cx: cx(p.i), cy: y(p.auc), r: 4 });
    const title = svg("title");
    title.textContent = `Live ROC AUC ${fmt(p.auc)}`;
    dot.append(title);
    chart.append(dot);
  });

  const first = svg("text", { x: pad.left, y: height - 8 });
  first.textContent = "first check";
  const last = svg("text", { x: width - pad.right, y: height - 8, "text-anchor": "end" });
  last.textContent = "latest";
  chart.append(first, last);

  $("history-chart").replaceChildren(chart);
}

async function refresh() {
  try {
    const summary = await getJson("/monitoring/summary");
    renderTraffic(summary.traffic);
    const latest = summary.checks[0];
    setStatus(latest);
    renderLatestCheck(latest, summary.thresholds, summary.report_available);
    renderHistory(summary.checks, summary.thresholds);
    showError("");
  } catch (error) {
    showError(`Could not load monitoring data: ${error.message}`);
  }
  try {
    renderModel(await getJson("/model"));
  } catch (error) {
    $("kpi-version").textContent = "none";
    $("kpi-trigger").textContent = error.status === 503 ? "Run make train" : "Registry unavailable";
  }
  clearSkeletons();
}

async function scoreClient(event) {
  event.preventDefault();
  const form = event.target;
  const button = $("score-button");
  const data = Object.fromEntries(new FormData(form).entries());
  const customer = {
    ...BASE_CUSTOMER,
    ...data,
    age: Number(data.age),
    campaign: Number(data.campaign),
    euribor3m: Number(data.euribor3m),
  };
  button.disabled = true;
  button.textContent = "Scoring";
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(customer),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : "Check the inputs");
    $("meter-fill").style.width = pct(body.probability);
    $("prob").textContent = pct(body.probability);
    $("prob-sub").textContent = `Model v${body.model_version}, ${body.will_subscribe ? "likely to subscribe" : "unlikely to subscribe"}`;
    refresh();
  } catch (error) {
    $("prob").textContent = "";
    $("prob-sub").textContent = `Could not score: ${error.message}`;
  } finally {
    button.disabled = false;
    button.textContent = "Score client";
  }
}

$("score-form").addEventListener("submit", scoreClient);
refresh();
setInterval(refresh, REFRESH_MS);
