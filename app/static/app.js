// Shared helpers for the dashboard pages.

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || `${r.status} ${r.statusText}`);
  return j;
}

function post(path, body) {
  return api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
}

function plot(id, fig) {
  const el = document.getElementById(id);
  if (!el || !fig) return;
  const layout = Object.assign({}, fig.layout, { autosize: true });
  delete layout.width;
  Plotly.react(el, fig.data, layout, { responsive: true, displaylogo: false });
}

const fmt = (x, d = 3) => (x === null || x === undefined ? "–" : Number(x).toFixed(d));
const pct = (x, d = 1) => (x === null || x === undefined ? "–" : (100 * x).toFixed(d) + "%");
const int = (x) => Number(x).toLocaleString();

function showError(e) {
  const b = document.getElementById("error");
  b.textContent = e.message || String(e);
  b.hidden = false;
}

function busy(el, on, text = "Working…") {
  if (on) {
    el.dataset.label = el.textContent;
    el.textContent = text;
    el.disabled = true;
  } else {
    el.textContent = el.dataset.label;
    el.disabled = false;
  }
}

function table(el, rows, cols) {
  // cols: [{key, label, fmt?, cls?}]
  const head = "<tr>" + cols.map((c) => `<th>${c.label}</th>`).join("") + "</tr>";
  const body = rows
    .map((r, i) =>
      `<tr data-i="${i}">` +
      cols.map((c) => `<td class="${c.cls || ""}">${c.fmt ? c.fmt(r[c.key], r) : r[c.key]}</td>`).join("") +
      "</tr>")
    .join("");
  el.innerHTML = `<table>${head}${body}</table>`;
}

function kpis(el, items) {
  el.innerHTML = items
    .map(([label, value, note]) =>
      `<div class="kpi"><div class="kpi-v">${value}</div><div class="kpi-l">${label}</div>` +
      (note ? `<div class="kpi-n">${note}</div>` : "") + "</div>")
    .join("");
}

async function loadStatus() {
  const s = document.getElementById("status");
  try {
    const h = await api("/api/health");
    s.textContent = h.ingested ? `data ${h.data_hash}` : "no data ingested";
    s.classList.toggle("warn", !h.ingested);
  } catch (e) {
    s.textContent = "API offline";
    s.classList.add("warn");
  }
}
