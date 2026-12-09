// Cliente web del servicio Shipping Delay AI – consume todos los endpoints de /api/v1
const $ = (s) => document.querySelector(s);
const defaultApi = location.protocol.startsWith("http") ? `${location.origin}/api/v1` : "http://localhost:8001/api/v1";
let API = localStorage.getItem("apiUrl") || defaultApi;
const PAGE = 15;
let histOffset = 0;
let hasModel = false;
let lastPredictionId = null;
let detailId = null;

// ---------------------------------------------------------------- utilidades
async function api(path, opts = {}) {
  const res = await fetch(`${API}${path}`, opts);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(body.detail)
      ? body.detail.map((d) => `${d.loc.slice(-1)}: ${d.msg}`).join("; ")
      : body.detail || res.statusText;
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  return body;
}
const jsonOpts = (method, data) => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
const fmtDate = (s) => new Date(s + (s.endsWith("Z") ? "" : "Z")).toLocaleString("es-BO");
const pct = (v) => `${(v * 100).toFixed(1)}%`;
const num = (n) => Number(n).toLocaleString("es-BO");
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function toast(msg, err = false) {
  const t = $("#toast");
  t.textContent = msg; t.className = `toast${err ? " err" : ""}`; t.hidden = false;
  clearTimeout(t._h); t._h = setTimeout(() => (t.hidden = true), 4000);
}
function showMsg(el, html, kind) { el.innerHTML = html; el.className = `msg ${kind}`; el.hidden = false; }
const LABELS = { 0: "A tiempo", 1: "Con retraso" };
const labelPill = (cls) => (cls === null || cls === undefined)
  ? `<span class="pill none">Sin registrar</span>`
  : `<span class="pill ${cls ? "late" : "ontime"}">${LABELS[cls]}</span>`;

// ---------------------------------------------------------------- estado  (GET /health)
async function checkHealth() {
  try {
    const h = await api("/health");
    ["#statusDot", "#statusDot2"].forEach((d) => $(d).classList.add("on"));
    $("#statusText").textContent = h.active_model ? `Conectado · ${h.active_model}` : "Conectado · sin modelo";
    setHasModel(!!h.active_model, h.total_records);
  } catch {
    ["#statusDot", "#statusDot2"].forEach((d) => $(d).classList.remove("on"));
    $("#statusText").textContent = "Sin conexión";
  }
}

// Sin modelo: el formulario se desactiva y se invita a cargar un CSV y entrenar
function setHasModel(value, totalRecords) {
  hasModel = value;
  $("#noModelBanner").hidden = value;
  $("#noModelText").textContent = totalRecords
    ? `Hay ${num(totalRecords)} registros en la base de datos: entrena el primer modelo.`
    : "La base de datos está vacía: carga un archivo CSV y entrena el primer modelo.";
  $("#predictBtn").disabled = !value;
  $("#retrainBtn").textContent = value ? "Reentrenar" : "Entrenar primer modelo";
  $("#trainTitle").textContent = value ? "2 · Reentrenar el modelo" : "2 · Entrenar el primer modelo";
}

// ---------------------------------------------------------------- pestañas
const loaders = { history: loadHistory, metrics: loadMetrics, data: loadData };
const titles = {
  predict: ["Predecir retrasos", "Shipping Delay AI · Predicción de retrasos en envíos de e-commerce"],
  history: ["Historial", "Predicciones: resultado de la IA y resultado real"],
  metrics: ["Métricas del modelo", "Rendimiento del modelo activo y de sus versiones"],
  data: ["Carga de datos y entrenamiento", "Carga archivos CSV a la base de datos y entrena el modelo"],
};
function goTo(tab) {
  document.querySelectorAll(".tab").forEach((b) => {
    const on = b.dataset.tab === tab;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", String(on));
    b.tabIndex = on ? 0 : -1;                 // tabindex itinerante: solo la pestaña activa entra en el orden de foco
  });
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
  [$("#pageTitle").textContent, $("#pageSubtitle").textContent] = titles[tab];
  $(".kpi-row").hidden = tab !== "predict";
  loaders[tab]?.();
}
document.querySelectorAll(".tab").forEach((btn) => btn.addEventListener("click", () => goTo(btn.dataset.tab)));
$(".side-nav").addEventListener("keydown", (e) => {
  const tabs = [...document.querySelectorAll(".tab")];
  const i = tabs.indexOf(document.activeElement);
  if (i < 0) return;
  const next = { ArrowDown: i + 1, ArrowRight: i + 1, ArrowUp: i - 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
  if (next === undefined) return;
  e.preventDefault();
  const t = tabs[(next + tabs.length) % tabs.length];
  goTo(t.dataset.tab);
  t.focus();
});
document.querySelectorAll("[data-goto]").forEach((btn) => btn.addEventListener("click", () => goTo(btn.dataset.goto)));

// ---------------------------------------------------------------- resumen  (GET /metrics, /records/summary, /predictions)
let overviewSeq = 0;
async function loadOverview() {
  const seq = ++overviewSeq;
  const [m, sum, recent] = await Promise.allSettled([
    api("/metrics"), api("/records/summary"), api("/predictions?limit=4"),
  ]);
  if (seq !== overviewSeq) return;
  const failed = [];
  if (m.status === "fulfilled") {
    const v = m.value, th = v.quality_thresholds;
    $("#kAuc").textContent = v.roc_auc.toFixed(3);
    $("#kAucSub").textContent = `Umbral ≥ ${th.roc_auc} ${v.roc_auc >= th.roc_auc ? "✓" : "✗"}`;
    $("#kAcc").textContent = pct(v.accuracy);
    $("#kAccSub").textContent = `Umbral ≥ ${pct(th.accuracy)} ${v.accuracy >= th.accuracy ? "✓" : "✗"}`;
    $("#kModel").textContent = v.algorithm;
    $("#kModelSub").textContent = v.version;
    $("#mAlgo").textContent = v.algorithm;
    $("#mVersion").textContent = `${v.version} · entrenado con ${num(v.records_used)} registros`;
    $("#mPrec").textContent = v.precision.toFixed(2);
    $("#mRec").textContent = v.recall.toFixed(2);
    $("#mF1").textContent = v.f1_score.toFixed(2);
  } else {
    // 404 = todavía no hay modelo (estado normal al inicio); otro error = falla real
    const none = m.reason.status === 404;
    ["#kAuc", "#kAcc", "#kModel", "#mAlgo", "#mPrec", "#mRec", "#mF1"].forEach((id) => ($(id).textContent = "—"));
    ["#kAucSub", "#kAccSub", "#kModelSub"].forEach((id) => ($(id).textContent = none ? "Sin modelo entrenado" : "No disponible"));
    $("#mVersion").textContent = none ? "Todavía no hay un modelo entrenado" : "Métricas no disponibles";
    if (!none) failed.push("métricas");
  }
  if (sum.status === "fulfilled") {
    const s = sum.value;
    $("#kTotal").textContent = num(s.total);
    $("#kTotalSub").textContent = s.total ? `${num(s.from_csv)} de CSV · ${num(s.predictions)} ${s.predictions === 1 ? "predicción" : "predicciones"}` : "Base de datos vacía";
  } else {
    $("#kTotal").textContent = "—"; $("#kTotalSub").textContent = "No disponible"; failed.push("registros");
  }
  if (recent.status === "fulfilled") {
    const h = recent.value;
    $("#recentList").innerHTML = h.items.length ? h.items.map((p) => `<li class="${p.predicted_class ? "late" : ""}">
        <div><div class="r-title">Envío #${p.id} · ${esc(p.mode_of_shipment)}, almacén ${esc(p.warehouse_block)}</div>
        <div class="r-sub">IA: ${LABELS[p.predicted_class]} (${pct(p.probability_delay)}) · Real: ${p.real_class === null ? "sin registrar" : LABELS[p.real_class]}</div></div>
        <span class="pill ${p.predicted_class ? "late" : "ontime"}">${pct(p.probability_delay)}</span></li>`).join("")
      : `<li class="muted">Aún no hay predicciones.</li>`;
  } else {
    $("#recentList").innerHTML = `<li class="muted">No se pudieron cargar las predicciones.</li>`;
    failed.push("predicciones");
  }
  if (failed.length) toast(`No se pudieron cargar: ${failed.join(", ")}`, true);
}

// ---------------------------------------------------------------- predicción  (POST /predictions)
function renderReal(cls) {
  $("#rReal").outerHTML = labelPill(cls).replace("<span", '<span id="rReal"');
  document.querySelectorAll("[data-real]").forEach((b) => b.classList.toggle("chosen", String(cls) === b.dataset.real));
}
$("#predictForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!hasModel) { toast("Primero carga un CSV y entrena el modelo", true); return; }
  const payload = Object.fromEntries(new FormData(e.target).entries());
  ["customer_care_calls", "customer_rating", "prior_purchases"].forEach((k) => (payload[k] = parseInt(payload[k], 10)));
  ["cost_of_the_product", "discount_offered", "weight_in_gms"].forEach((k) => (payload[k] = parseFloat(payload[k])));
  payload.real_class = payload.real_class === "" ? null : parseInt(payload.real_class, 10);
  try {
    const r = await api("/predictions", jsonOpts("POST", payload));
    lastPredictionId = r.id;
    $("#resultEmpty").hidden = true; $("#resultBody").hidden = false;
    const lbl = $("#resultLabel");
    lbl.textContent = `IA: ${r.predicted_label}`;
    lbl.className = `big-label ${r.predicted_class ? "late" : "ontime"}`;
    const arc = $("#gaugeArc"), len = arc.getTotalLength();
    arc.style.strokeDasharray = `${len * r.probability_delay} ${len}`;
    arc.classList.toggle("late", !!r.predicted_class);
    $("#probText").textContent = pct(r.probability_delay);
    $("#rId").textContent = r.id; $("#rVersion").textContent = r.model_version; $("#rDate").textContent = fmtDate(r.created_at);
    renderReal(r.real_class);
    e.target.real_class.value = "";
    loadOverview();
  } catch (err) {
    if (err.status === 503) checkHealth();
    toast(`Error: ${err.message}`, true);
  }
});

// Resultado real de la última predicción  (PATCH /predictions/{id})
document.querySelectorAll("[data-real]").forEach((b) => b.addEventListener("click", async () => {
  if (!lastPredictionId) return;
  try {
    const r = await api(`/predictions/${lastPredictionId}`, jsonOpts("PATCH", { real_class: parseInt(b.dataset.real, 10) }));
    renderReal(r.real_class);
    toast(`Resultado real guardado: ${r.real_label}`);
    loadOverview();
  } catch (err) { toast(`Error: ${err.message}`, true); }
}));

$("#randomBtn").addEventListener("click", () => {
  const f = $("#predictForm");
  const pick = (a) => a[Math.floor(Math.random() * a.length)];
  const rnd = (a, b) => Math.floor(a + Math.random() * (b - a + 1));
  f.warehouse_block.value = pick(["A", "B", "C", "D", "F"]);
  f.mode_of_shipment.value = pick(["Ship", "Flight", "Road"]);
  f.product_importance.value = pick(["low", "medium", "high"]);
  f.gender.value = pick(["F", "M"]);
  f.customer_care_calls.value = rnd(2, 7);
  f.customer_rating.value = rnd(1, 5);
  f.cost_of_the_product.value = rnd(96, 310);
  f.prior_purchases.value = rnd(2, 10);
  f.discount_offered.value = Math.random() < 0.25 ? rnd(11, 65) : rnd(1, 10);
  f.weight_in_gms.value = rnd(1001, 7846);
});

// ---------------------------------------------------------------- historial  (GET /predictions)
let histSeq = 0, versionSeq = 0, detailSeq = 0;

async function loadHistory() {
  const seq = ++histSeq;
  loadVersionOptions();
  const params = new URLSearchParams({ limit: PAGE, offset: histOffset });
  if ($("#histFilter").value !== "") params.set("predicted_class", $("#histFilter").value);
  if ($("#histReal").value !== "") params.set("has_real", $("#histReal").value);
  if ($("#histVersion").value) params.set("model_version", $("#histVersion").value);
  try {
    const h = await api(`/predictions?${params}`);
    if (seq !== histSeq) return;
    $("#histTable tbody").innerHTML = h.items.length ? h.items.map((p) => `<tr data-id="${p.id}">
      <td><button type="button" class="link-btn" data-id="${p.id}" aria-label="Ver detalle de la predicción ${p.id}">${p.id}</button></td>
      <td>${fmtDate(p.created_at)}</td><td>${esc(p.warehouse_block)}</td><td>${esc(p.mode_of_shipment)}</td>
      <td class="num">${p.customer_care_calls}</td><td class="num">${p.customer_rating}</td>
      <td class="num">${p.cost_of_the_product}</td><td class="num">${p.prior_purchases}</td>
      <td>${esc(p.product_importance)}</td><td>${esc(p.gender)}</td><td class="num">${p.discount_offered}</td>
      <td class="num">${p.weight_in_gms}</td><td>${labelPill(p.predicted_class)}</td>
      <td class="num">${pct(p.probability_delay)}</td><td>${labelPill(p.real_class)}</td>
      <td><code>${esc(p.model_version)}</code></td></tr>`).join("")
      : `<tr><td colspan="16" class="empty">Aún no hay predicciones.</td></tr>`;
    const page = Math.floor(histOffset / PAGE) + 1, pages = Math.max(1, Math.ceil(h.total / PAGE));
    $("#pageInfo").textContent = `Página ${page} de ${pages} · ${h.total} predicciones`;
    $("#prevPage").disabled = histOffset === 0;
    $("#nextPage").disabled = histOffset + PAGE >= h.total;
  } catch (err) { if (seq === histSeq) toast(`Error: ${err.message}`, true); }
}

// Opciones del filtro de versión  (GET /models)
async function loadVersionOptions() {
  const seq = ++versionSeq;
  try {
    const all = await api("/models");
    if (seq !== versionSeq) return;
    const sel = $("#histVersion"), current = sel.value;
    sel.innerHTML = `<option value="">Todas las versiones</option>` +
      all.map((m) => `<option value="${esc(m.version)}">${esc(m.version)} · ${esc(m.status)}</option>`).join("");
    sel.value = all.some((m) => m.version === current) ? current : "";
  } catch (err) {
    if (seq === versionSeq) toast(`No se pudieron cargar las versiones: ${err.message}`, true);
  }
}

// Detalle de una predicción  (GET /predictions/{id})
async function showDetail(id) {
  const seq = ++detailSeq;
  try {
    const p = await api(`/predictions/${id}`);
    if (seq !== detailSeq) return;
    detailId = p.id;
    document.querySelectorAll("#histTable tbody tr").forEach((tr) => tr.classList.toggle("selected", tr.dataset.id === String(id)));
    $("#detailTitle").textContent = `Detalle de la predicción #${p.id}`;
    const rows = [
      ["Resultado IA", labelPill(p.predicted_class)],
      ["Probabilidad de retraso", pct(p.probability_delay)],
      ["Resultado real", labelPill(p.real_class) + (p.real_source ? ` <small class="muted">(${esc(p.real_source)})</small>` : "")],
      ["Versión del modelo", `<code>${esc(p.model_version)}</code>`],
      ["Fecha", fmtDate(p.created_at)], ["Bloque de almacén", esc(p.warehouse_block)],
      ["Modo de envío", esc(p.mode_of_shipment)], ["Llamadas a atención", p.customer_care_calls],
      ["Calificación del cliente", p.customer_rating], ["Costo del producto (USD)", p.cost_of_the_product],
      ["Compras previas", p.prior_purchases], ["Importancia del producto", esc(p.product_importance)],
      ["Género", esc(p.gender)], ["Descuento ofrecido (%)", p.discount_offered], ["Peso (g)", p.weight_in_gms],
    ];
    $("#detailBody").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
    $("#detailCard").hidden = false;
    $("#detailCard").scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) { if (seq === detailSeq) toast(`Error: ${err.message}`, true); }
}
$("#histTable tbody").addEventListener("click", (e) => {
  const el = e.target.closest("[data-id]");
  if (el) showDetail(el.dataset.id);
});
document.querySelectorAll("[data-detail-real]").forEach((b) => b.addEventListener("click", async () => {
  if (!detailId) return;
  try {
    await api(`/predictions/${detailId}`, jsonOpts("PATCH", { real_class: parseInt(b.dataset.detailReal, 10) }));
    toast("Resultado real guardado");
    await loadHistory();
    showDetail(detailId);
  } catch (err) { toast(`Error: ${err.message}`, true); }
}));
$("#detailClose").addEventListener("click", () => {
  detailSeq++;
  const selected = document.querySelector("#histTable tbody tr.selected .link-btn");
  $("#detailCard").hidden = true;
  document.querySelectorAll("#histTable tbody tr.selected").forEach((tr) => tr.classList.remove("selected"));
  (selected || $("#histRefresh")).focus();
});
["#histVersion", "#histFilter", "#histReal"].forEach((id) => $(id).addEventListener("change", () => { histOffset = 0; loadHistory(); }));
$("#histRefresh").addEventListener("click", loadHistory);
$("#prevPage").addEventListener("click", () => { histOffset = Math.max(0, histOffset - PAGE); loadHistory(); });
$("#nextPage").addEventListener("click", () => { histOffset += PAGE; loadHistory(); });

// ---------------------------------------------------------------- métricas  (GET /metrics, GET /models)
async function loadMetrics() {
  let m;
  try {
    m = await api("/metrics");
  } catch (err) {
    const msg = err.status === 404 ? "Todavía no hay un modelo entrenado. Carga un CSV y entrena el modelo." : `Error: ${esc(err.message)}`;
    $("#kpis").innerHTML = `<div class="kpi"><div class="k">Sin modelo</div><div class="muted">${msg}</div></div>`;
    ["#cmatrix", "#fimp", "#compTable", "#modelsTable"].forEach((id) => ($(id).innerHTML = ""));
    return;
  }
  try {
    const all = await api("/models");
    const th = m.quality_thresholds;
    const kpi = (k, v, key) => {
      const t = th[key];
      const gate = t === undefined ? "" : `<div class="t ${v >= t ? "pass" : "fail"}">${v >= t ? "✓" : "✗"} umbral ≥ ${t}</div>`;
      return `<div class="kpi"><div class="k">${k}</div><div class="v">${v.toFixed(3)}</div>${gate}</div>`;
    };
    $("#kpis").innerHTML =
      kpi("ROC-AUC", m.roc_auc, "roc_auc") + kpi("Accuracy", m.accuracy, "accuracy") + kpi("F1", m.f1_score, "f1") +
      kpi("Precision", m.precision) + kpi("Recall", m.recall) +
      `<div class="kpi info"><div class="k">Modelo activo</div><div class="v">${esc(m.algorithm)}</div>
       <div class="t">${esc(m.version)} · ${num(m.records_used)} registros (${m.train_rows}/${m.test_rows})</div></div>`;

    const cm = m.confusion_matrix, tot = cm.tn + cm.fp + cm.fn + cm.tp;
    const cell = (v, good, name) => {
      const a = 0.15 + 0.75 * (v / tot) * 2;
      const bg = good ? `rgba(93,125,104,${a})` : `rgba(192,98,63,${a * 0.8})`;
      return `<div class="cell" style="background:${bg}">${v}<small>${name}</small></div>`;
    };
    $("#cmatrix").innerHTML = `<div class="cm">
      <div></div><div class="h">Pred. a tiempo</div><div class="h">Pred. retraso</div>
      <div class="h">Real a tiempo</div>${cell(cm.tn, true, "VN")}${cell(cm.fp, false, "FP")}
      <div class="h">Real retraso</div>${cell(cm.fn, false, "FN")}${cell(cm.tp, true, "VP")}</div>
      <p class="muted">Clase positiva = <b>con retraso</b>. ${cm.tp + cm.tn} de ${tot} aciertos en el conjunto de prueba.</p>`;

    const fi = m.feature_importance.slice(0, 10), max = Math.max(...fi.map((f) => f.importance), 1e-9);
    $("#fimp").innerHTML = `<div class="bars">${fi.map((f) => `<div class="bar-row"><span>${esc(f.feature)}</span>
      <div class="track"><div class="fill" style="width:${(f.importance / max) * 100}%"></div></div>
      <span class="val">${f.importance.toFixed(3)}</span></div>`).join("")}</div>`;

    $("#compTable").innerHTML = `<thead><tr><th>Algoritmo</th><th class="num">CV ROC-AUC</th><th class="num">ROC-AUC test</th>
      <th class="num">Accuracy</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th>Hiperparámetros</th></tr></thead>
      <tbody>${m.comparison.map((c) => `<tr${c.algorithm === m.algorithm ? ' style="font-weight:600"' : ""}>
      <td>${esc(c.algorithm)}${c.algorithm === m.algorithm ? " ★" : ""}</td><td class="num">${c.cv_roc_auc.toFixed(3)}</td>
      <td class="num">${c.roc_auc.toFixed(3)}</td><td class="num">${c.accuracy.toFixed(3)}</td><td class="num">${c.precision.toFixed(3)}</td>
      <td class="num">${c.recall.toFixed(3)}</td><td class="num">${c.f1.toFixed(3)}</td><td><code>${esc(JSON.stringify(c.params))}</code></td></tr>`).join("")}</tbody>`;

    $("#modelsTable").innerHTML = `<thead><tr><th>Versión</th><th>Estado</th><th>Algoritmo</th><th class="num">Registros</th>
      <th class="num">ROC-AUC</th><th class="num">Accuracy</th><th class="num">F1</th><th>Entrenado</th><th>Notas de calidad</th></tr></thead>
      <tbody>${all.map((v) => `<tr><td><code>${esc(v.version)}</code></td><td><span class="pill ${v.status}">${v.status}</span></td>
      <td>${esc(v.algorithm)}</td><td class="num">${num(v.records_used)}</td><td class="num">${v.roc_auc.toFixed(3)}</td>
      <td class="num">${v.accuracy.toFixed(3)}</td><td class="num">${v.f1_score.toFixed(3)}</td>
      <td>${fmtDate(v.trained_at)}</td><td>${esc(v.quality_notes || "")}</td></tr>`).join("")}</tbody>`;
  } catch (err) { toast(`Error: ${err.message}`, true); }
}

// ---------------------------------------------------------------- carga de datos  (GET /records/summary, GET/POST /uploads)
async function loadData() {
  const [sum, ups] = await Promise.allSettled([api("/records/summary"), api("/uploads")]);
  if (sum.status === "fulfilled") {
    const s = sum.value;
    $("#dbTotal").textContent = num(s.total);
    $("#dbCsv").textContent = num(s.from_csv);
    $("#dbPred").textContent = `${num(s.predictions)} (${num(s.predictions_with_real)} con real)`;
    $("#dbReady").textContent = num(s.training_ready);
    $("#trainInfo").innerHTML = s.training_ready >= s.min_training_rows
      ? `Se entrenará con las <b>${num(s.training_ready)}</b> filas de la base de datos que tienen resultado real (CSV + predicciones confirmadas).`
      : `Hay <b>${num(s.training_ready)}</b> filas con resultado real; se necesitan al menos <b>${s.min_training_rows}</b>. Carga un archivo CSV primero.`;
  } else toast(`No se pudo cargar el resumen: ${sum.reason.message}`, true);
  if (ups.status === "fulfilled") {
    const u = ups.value;
    $("#dsTable").innerHTML = u.length ? `<thead><tr><th>#</th><th>Archivo</th><th class="num">Enviadas</th><th class="num">Cargadas</th>
      <th class="num">Duplicadas</th><th class="num">Inválidas</th><th>Fecha</th></tr></thead>
      <tbody>${u.map((d) => `<tr><td>${d.id}</td><td>${esc(d.filename)}</td><td class="num">${num(d.rows_sent)}</td>
      <td class="num ok-t">${num(d.rows_loaded)}</td><td class="num warn-t">${num(d.rows_duplicate)}</td>
      <td class="num err-t">${num(d.rows_invalid)}</td><td>${fmtDate(d.uploaded_at)}</td></tr>`).join("")}</tbody>`
      : `<tbody><tr><td class="empty">Todavía no se cargó ningún archivo. La base de datos está vacía.</td></tr></tbody>`;
  } else toast(`No se pudieron cargar las cargas: ${ups.reason.message}`, true);
}

$("#uploadForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = $("#fileInput").files[0];
  if (!file) return;
  const fd = new FormData(); fd.append("file", file);
  const btn = $("#uploadBtn");
  btn.disabled = true; btn.textContent = "Validando filas…";
  $("#invalidBox").hidden = true;
  try {
    const d = await api("/uploads", { method: "POST", body: fd });
    showMsg($("#uploadMsg"), `<b>${esc(d.message)}</b>
      <div class="counts"><span class="c-sent">${num(d.rows_sent)} enviadas</span><span class="c-ok">${num(d.rows_loaded)} cargadas</span>
      <span class="c-dup">${num(d.rows_duplicate)} duplicadas</span><span class="c-bad">${num(d.rows_invalid)} inválidas</span></div>
      Filas en la base de datos ahora: <b>${num(d.total_records)}</b>`, d.rows_loaded ? "ok" : "warn");
    if (d.invalid_rows.length) {
      $("#invalidSummary").textContent = `Ver filas inválidas (${d.rows_invalid}${d.rows_invalid > d.invalid_rows.length ? `, se muestran ${d.invalid_rows.length}` : ""})`;
      $("#invalidTable").innerHTML = `<thead><tr><th class="num">Línea</th><th>Motivo</th></tr></thead><tbody>${d.invalid_rows
        .map((r) => `<tr><td class="num">${r.line}</td><td>${esc(r.reason)}</td></tr>`).join("")}</tbody>`;
      $("#invalidBox").hidden = false;
    }
    $("#fileInput").value = "";
    loadData(); checkHealth();
  } catch (err) { showMsg($("#uploadMsg"), `✗ ${esc(err.message)}`, "err"); }
  finally { btn.disabled = false; btn.textContent = "Cargar CSV"; }
});

// ---------------------------------------------------------------- entrenamiento  (POST /retrain)
$("#retrainBtn").addEventListener("click", async () => {
  const btn = $("#retrainBtn");
  btn.disabled = true; btn.textContent = "Entrenando… (puede tardar ~30 s)";
  try {
    const r = await api("/retrain", jsonOpts("POST", { algorithm: $("#retrainAlgo").value }));
    const m = r.new_model;
    showMsg($("#retrainMsg"), `<b>${r.status}</b> · ${esc(r.message)}<br>ROC-AUC ${m.roc_auc.toFixed(3)} · Accuracy ${m.accuracy.toFixed(3)} · F1 ${m.f1_score.toFixed(3)}` +
      (r.previous_model_version ? `<br>Modelo anterior: <code>${esc(r.previous_model_version)}</code>` : "<br>Es el primer modelo del sistema."),
      r.status === "COMPLETADO" ? "ok" : "warn");
  } catch (err) { showMsg($("#retrainMsg"), `✗ ${esc(err.message)}`, "err"); }
  finally { btn.disabled = false; await checkHealth(); loadOverview(); loadData(); }
});

// ---------------------------------------------------------------- inicio
const docsUrl = () => API.replace(/\/api\/v1\/?$/, "") + "/docs";
$("#apiUrl").value = API;
$("#docsLink").href = docsUrl();
$("#pingBtn").addEventListener("click", () => { checkHealth(); loadOverview(); });
$("#apiUrl").addEventListener("change", (e) => {
  API = e.target.value.replace(/\/$/, ""); localStorage.setItem("apiUrl", API);
  $("#docsLink").href = docsUrl(); checkHealth(); loadOverview();
});
checkHealth();
loadOverview();
setInterval(checkHealth, 15000);
