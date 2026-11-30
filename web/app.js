/* ACDF dashboard — vanilla JS, no build step. */
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, c =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtDuration = (value) => {
  if (value === null || value === undefined || value === "") return "—";
  const s = Math.max(0, Math.round(Number(value) || 0));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60), rem = s % 60;
  return m < 60 ? `${m}m ${rem}s` : `${Math.floor(m / 60)}h ${m % 60}m`;
};

let state = {
  experts: [], clusters: [], metrics: {}, pipeline: {}, active: null, mode: "Natural",
  index: { children: [] }, index_meta: {},
};
let lastPrompt = "";
let lastDomain = "";
let latencyHistory = [];
let settingsSignature = "";
let pendingProfile = null;
const SETTINGS_HINT = "The “Python 38K” profile applies 2 epochs, effective batch 16, lr 2e-4, r64/alpha128, dropout 0.05, 3% warmup and validation every 200 steps. Changing model/rank/alpha rebuilds the index.";

/* ---------- explorer state ---------- */
let selectedNodeId = "root";
let explorerView = "tree";
let indexSearch = "";
let graphTransform = { x: 0, y: 0, k: 1 };
let graphDrag = null;
let graphEventsBound = false;

/* ---------- SSE connection ---------- */
const source = new EventSource("/events");
["snapshot", "stage", "token", "expert", "metric", "error", "log", "knowledge_map", "result"]
  .forEach((type) => source.addEventListener(type, (ev) => {
    // Tokens and results arrive on the /api/chat stream; do not duplicate them.
    if (type === "token" || type === "result") return;
    let payload = {}, id = null;
    try { const obj = JSON.parse(ev.data); payload = obj.payload || {}; id = obj.id; } catch (_) { /* ignore */ }
    handle(type, payload, id);
  }));
source.onopen = () => { $("st-live").textContent = "connected"; };
source.onerror = () => { $("st-live").textContent = "reconnecting…"; };

const seenIds = new Set();
function handle(type, payload, id = null) {
  if (id !== null && seenIds.has(id)) return;
  if (id !== null) {
    seenIds.add(id);
    if (seenIds.size > 500) seenIds.delete(seenIds.values().next().value);
  }
  if (type === "snapshot") {
    state = payload;
    if (!nodeIndex().has(selectedNodeId)) selectedNodeId = "root";
    renderAll();
  }
  else if (type === "knowledge_map") {
    state.index = payload.tree || { children: [] };
    state.clusters = payload.clusters || [];
    state.index_meta = payload.meta || {};
    if (!nodeIndex().has(selectedNodeId)) selectedNodeId = "root";
    renderExplorer(); renderDomainOptions();
  }
  else if (type === "expert") {
    state.experts = payload.list || state.experts;
    if (payload.active) state.active = payload.active;
    renderRegistry(); renderStatus(); renderDomainOptions();
  }
  else if (type === "metric") { state.metrics = { ...state.metrics, ...payload }; renderMetrics(); renderStatus(); }
  else if (type === "stage") { updateStage(payload); }
  else if (type === "token") { appendToken(payload.text); }
  else if (type === "result") { renderResult(payload.rendered); }
  else if (type === "error") { appendLog("error", payload.message || "error"); }
  else if (type === "log") { appendLog("log", payload.message || ""); }
  const message = summarize(type, payload);
  if (message) appendLog(type, message);
}

function summarize(type, p) {
  if (type === "log" || type === "error") return "";
  if (type === "expert") return p.message || `expert: ${p.active?.domain || "registry"}`;
  if (type === "metric") return `latency p50=${p.token_ms_p50}ms mem=${p.memory_mb}MB`;
  if (type === "stage") return `${p.name} → ${p.status}`;
  if (type === "result") return `response ${p.domain}/${p.mode}`;
  if (type === "knowledge_map") return `index: ${(p.clusters || []).length} clusters`;
  return "";
}

/* ---------- rendering ---------- */
function renderAll() {
  renderStatus(); renderPipeline(); renderExplorer(); renderRegistry();
  renderDomainOptions(); renderMetrics(); renderSettings();
  if (!$("log").childNodes.length && Array.isArray(state.history)) {
    state.history.forEach(ev => {
      const message = summarize(ev.type, ev.payload || {});
      if (message) appendLog(ev.type, message);
    });
  }
}

function renderStatus() {
  const m = state.model || {}, a = state.active || {}, mt = state.metrics || {};
  $("st-model").textContent = m.loaded ? (m.id || "").split("/").pop() : "loading…";
  $("st-device").textContent = state.device_active || "—";
  $("st-expert").textContent = a.domain ? `${a.domain} v${a.version}` : "—";
  $("st-memory").textContent = `${m.memory_mb || mt.memory_mb || 0} MB`;
  $("st-uptime").textContent = `${Math.floor((mt.uptime_s || 0) / 60)}m ${(mt.uptime_s || 0) % 60}s`;
  const running = !!state.eval?.running;
  $("eval-btn").disabled = running;
  $("eval-stop-btn").disabled = !running;
}

function renderPipeline() {
  const steps = [
    { n: 1, name: "Domain selection", key: "1" },
    { n: 2, name: "Competence identification", key: "2" },
    { n: 3, name: "Expert construction", key: "3" },
  ];
  $("pipeline").innerHTML = steps.map(s => {
    const info = (state.pipeline || {})[s.key] || {};
    const status = info.status || "idle";
    const details = info.domain ? `domain: ${esc(info.domain)}`
      : info.features ? `${info.features.documents || 0} documents · ${(info.features.top_terms || []).slice(0, 3).join(", ")}`
      : info.expert ? esc(info.expert.id || "") : "—";
    return `<div class="step ${esc(status)}" id="step-${s.n}">
      <div class="badge">${status === "done" ? "✓" : s.n}</div>
      <div><b>${s.name}</b><small>${details}</small></div></div>`;
  }).join("");
}

function stageTiming(p) {
  const d = p.details || {};
  return { elapsed_s: p.elapsed_s ?? d.elapsed_s, eta_s: p.eta_s ?? d.eta_s };
}

function setProgress(label, done, total, detail, status = "running", timing = {}) {
  const d = Math.max(0, Number(done) || 0);
  const t = Math.max(0, Number(total) || 0);
  const percent = t ? Math.min(100, Math.round(d / t * 100))
    : (["done", "stopped"].includes(status) ? 100 : 0);
  $("progress-label").textContent = label;
  $("progress-bar").style.width = `${percent}%`;
  $("progress-bar").dataset.status = status;
  $("progress-percent").textContent = `${percent}%`;
  $("progress-detail").textContent = detail || (t ? `${d}/${t}` : "—");
  $("progress-elapsed").textContent = `elapsed ${fmtDuration(timing.elapsed_s)}`;
  $("progress-eta").textContent = timing.eta_s === undefined || timing.eta_s === null
    ? "remaining —"
    : ["done", "stopped"].includes(status) ? "finished"
      : `remaining ~${fmtDuration(timing.eta_s)}`;
}

function updateStage(p) {
  if (p.name === "index_rebuild") {
    const active = p.status === "running";
    $("index-rebuild-btn").disabled = active;
    const label = active ? "Rebuilding index…" : p.status === "done" ? "Index ready" : "Index rebuild";
    setProgress(label, active ? 0 : 1, active ? 0 : 1,
      active ? "embeddings → clusters → labels" : "model-derived map updated",
      active ? "running" : p.status === "done" ? "done" : p.status, stageTiming(p));
    return;
  }
  if (p.step === 4) {
    const d = p.details || {};
    const progress = d.total ? ` ${d.done || 0}/${d.total}` : "";
    const acc = d.accuracy !== undefined ? ` · accuracy ${(d.accuracy * 100).toFixed(1)}%` : "";
    const quality = d.quality_score === undefined ? ""
      : ` · quality ${(d.quality_score * 100).toFixed(1)}%${d.quality_scope === "partial" ? " (partial)" : ""}`;
    const timing = stageTiming(p);
    appendLog("stage", `evaluate/${d.dataset || "?"} → ${p.status}${progress}${acc}${quality}`
      + (timing.elapsed_s === undefined ? "" : ` · ${fmtDuration(timing.elapsed_s)} elapsed`));
    $("eval-btn").disabled = p.status === "running" || p.status === "progress";
    $("eval-stop-btn").disabled = !["running", "progress"].includes(p.status);
    const active = ["running", "progress"].includes(p.status);
    let detail = d.total ? `${d.done || 0}/${d.total} examples` : "—";
    if (d.accuracy !== undefined) detail += ` · accuracy ${(d.accuracy * 100).toFixed(1)}%`;
    if (d.quality_score !== undefined) detail += ` · quality ${(d.quality_score * 100).toFixed(1)}%`;
    setProgress(`Benchmark ${p.status}`, d.done || 0, d.total || 0, detail,
      active ? "running" : p.status, timing);
    return;
  }
  const step = $("step-" + p.step);
  if (!step) return;
  step.className = `step ${p.status}`;
  step.querySelector(".badge").textContent = p.status === "done" ? "✓" : p.step;
  const small = step.querySelector("small");
  if (p.details?.documents !== undefined) small.textContent = `${p.details.documents} documents · ${(p.details.top_terms || []).slice(0, 3).join(", ")}`;
  else if (p.details?.expert) small.textContent = p.details.expert.id;
  else if (p.domain) small.textContent = `domain: ${p.domain}`;
  else if (p.status === "progress") small.textContent = `step ${p.iteration ?? "?"} · loss ${p.loss ?? "?"}`;
  if (p.step === 3 && p.name === "tune") {
    const total = Number(p.total || p.details?.total || 0);
    const done = Number(p.iteration ?? p.details?.iteration ?? 0);
    let detail = total ? `${done}/${total} optimizer steps` : `iteration ${done}`;
    if (p.loss !== undefined) detail += ` · loss ${p.loss}`;
    setProgress(p.status === "progress" ? "Expert training"
      : p.status === "done" ? "Training complete"
      : p.status === "error" ? "Training failed" : "Training",
      done, total, detail, p.status === "progress" ? "running" : p.status, stageTiming(p));
  }
}

/* ---------- semantic explorer ---------- */
function nodeIndex() {
  const map = new Map();
  const walk = (node, path) => {
    if (!node || !node.id) return;
    map.set(String(node.id), { node, path: [...path, String(node.id)] });
    (node.children || []).forEach(child => walk(child, [...path, String(node.id)]));
  };
  walk(state.index, []);
  return map;
}

function nodeMatches(node) {
  if (!indexSearch) return true;
  return JSON.stringify(node).toLowerCase().includes(indexSearch);
}

function renderExplorer() {
  const meta = state.index_meta || {};
  $("index-meta").textContent = meta.documents
    ? `${meta.documents} documents · ${meta.clusters} clusters · ${meta.fingerprint || "live"} · ${meta.built_at || ""}`
    : "Model-derived index · loading…";
  renderBreadcrumb();
  renderTree();
  if (explorerView === "graph") renderGraph();
  renderNodeDetail();
}

function renderBreadcrumb() {
  const record = nodeIndex().get(selectedNodeId);
  if (!record) { $("node-breadcrumb").innerHTML = ""; return; }
  const map = nodeIndex();
  $("node-breadcrumb").innerHTML = record.path.map((id, i) => {
    const item = map.get(id);
    const label = item?.node?.label || id;
    return `${i ? '<span class="sep">/</span>' : ""}<button data-crumb="${esc(id)}">${esc(label)}</button>`;
  }).join("");
}

function renderTree() {
  const root = state.index;
  const row = (node, path) => {
    const id = String(node.id);
    const kind = node.type || (node.children?.length ? "cluster" : "document");
    const count = node.size || node.children?.length || "";
    const children = node.children || [];
    return `<li>
      <div class="tree-row ${id === selectedNodeId ? "selected" : ""} ${nodeMatches(node) ? "match" : ""}"
           data-node-id="${esc(id)}" title="${esc(node.label || id)}">
        <span class="kind ${esc(kind)}"></span>
        <span class="label">${esc(node.label || id)}</span>
        <span class="count">${esc(count)}</span>
      </div>
      ${children.length ? `<div class="tree-children"><ul>${children.map(c => row(c, [...path, id])).join("")}</ul></div>` : ""}
    </li>`;
  };
  $("tree-view").innerHTML = root?.id ? `<ul>${row(root, [])}</ul>` : "";
}

function renderGraph() {
  const svg = $("map");
  if (!svg || explorerView !== "graph") return;
  const root = state.index || {};
  const clusters = root.children || [];
  const focusCluster = selectedNodeId === "root"
    ? null
    : (clusters.find(c => c.id === selectedNodeId)?.id
       || clusters.find(c => (c.children || []).some(l => String(l.id) === selectedNodeId))?.id);

  const nodes = [{ id: "root", label: root.label || "KnowledgeMap", type: "root", x: 230, y: 190 }];
  const links = [];
  clusters.forEach((cluster, i) => {
    const angle = -Math.PI / 2 + i * 2 * Math.PI / Math.max(1, clusters.length);
    const x = 230 + 132 * Math.cos(angle), y = 190 + 132 * Math.sin(angle);
    nodes.push({ id: cluster.id, label: cluster.label, type: "cluster", x, y,
                 size: cluster.size || 0, domains: cluster.domains || [] });
    links.push({ a: "root", b: cluster.id });
    const leaves = focusCluster === cluster.id ? (cluster.children || []) : (cluster.children || []).slice(0, 3);
    leaves.forEach((leaf, j) => {
      const spread = focusCluster === cluster.id ? 0.42 : 0.24;
      const a2 = angle + (j - (leaves.length - 1) / 2) * spread;
      const radius = focusCluster === cluster.id ? 56 : 42;
      const leafId = String(leaf.id);
      nodes.push({ id: leafId, label: leaf.label, type: "document",
                   x: x + radius * Math.cos(a2), y: y + radius * Math.sin(a2),
                   domain: leaf.domain || "", score: leaf.score || 0 });
      links.push({ a: cluster.id, b: leafId });
    });
  });

  const visible = new Set(nodes.filter(n => !indexSearch || nodeMatches(n)).map(n => String(n.id)));
  const NS = "http://www.w3.org/2000/svg";
  const make = (tag, attrs, text) => {
    const el = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, v));
    if (text) el.textContent = text;
    return el;
  };
  const layer = make("g", { id: "graph-layer" });
  links.filter(l => visible.has(String(l.a)) && visible.has(String(l.b))).forEach(l => {
    const a = nodes.find(n => String(n.id) === String(l.a));
    const b = nodes.find(n => String(n.id) === String(l.b));
    layer.appendChild(make("line", { x1: a.x, y1: a.y, x2: b.x, y2: b.y, class: "link" }));
  });
  nodes.filter(n => visible.has(String(n.id))).forEach(n => {
    const r = n.type === "root" ? 20 : n.type === "cluster" ? 14 : 4.5;
    layer.appendChild(make("circle", {
      cx: n.x, cy: n.y, r, class: `${n.type} ${String(n.id) === selectedNodeId ? "selected" : ""}`,
      "data-node-id": esc(String(n.id)),
    }));
    if (n.type !== "document" || focusCluster) {
      layer.appendChild(make("text", { x: n.x + r + 4, y: n.y + 3 }, String(n.label || "").slice(0, 18)));
    }
  });
  svg.innerHTML = "";
  svg.appendChild(layer);
  applyGraphTransform();
  bindGraphEvents();
}

function applyGraphTransform() {
  const layer = $("map")?.querySelector("#graph-layer");
  if (!layer) return;
  const { x, y, k } = graphTransform;
  layer.setAttribute("transform", `translate(${x} ${y}) scale(${k})`);
}

function bindGraphEvents() {
  if (graphEventsBound) return;
  graphEventsBound = true;
  const svg = $("map");
  svg.addEventListener("click", (ev) => {
    if (graphDrag?.moved) return;
    const node = ev.target.closest("[data-node-id]");
    if (node) selectNode(node.dataset.nodeId);
  });
  svg.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    graphTransform.k = Math.min(2.4, Math.max(0.55, graphTransform.k * (ev.deltaY < 0 ? 1.12 : 0.89)));
    applyGraphTransform();
  }, { passive: false });
  svg.addEventListener("pointerdown", (ev) => {
    if (ev.target.closest("[data-node-id]")) return;
    graphDrag = { x: ev.clientX, y: ev.clientY, ox: graphTransform.x, oy: graphTransform.y, moved: false };
    svg.setPointerCapture(ev.pointerId);
  });
  svg.addEventListener("pointermove", (ev) => {
    if (!graphDrag) return;
    const dx = ev.clientX - graphDrag.x, dy = ev.clientY - graphDrag.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) graphDrag.moved = true;
    graphTransform.x = graphDrag.ox + dx;
    graphTransform.y = graphDrag.oy + dy;
    applyGraphTransform();
  });
  const stop = () => { graphDrag = null; };
  svg.addEventListener("pointerup", stop);
  svg.addEventListener("pointercancel", stop);
}

function selectNode(id) {
  const key = String(id || "root");
  if (!nodeIndex().has(key)) return;
  selectedNodeId = key;
  renderBreadcrumb(); renderTree();
  if (explorerView === "graph") renderGraph();
  renderNodeDetail();
}

function renderNodeDetail() {
  const record = nodeIndex().get(selectedNodeId);
  const panel = $("node-detail");
  if (!record) { panel.innerHTML = '<div class="muted">Select a node to inspect it.</div>'; return; }
  const node = record.node;
  const meta = state.index_meta || {};
  const stats = [];
  if (node.type === "cluster" || node.children?.length) {
    stats.push(["Documents", node.size ?? node.children.length]);
    stats.push(["Purity", node.purity !== undefined ? `${(node.purity * 100).toFixed(0)}%` : "—"]);
    stats.push(["Best match", node.children?.[0]?.score ?? "—"]);
    stats.push(["Source", meta.model || "foundation"]);
  } else if (node.id === "root") {
    stats.push(["Documents", meta.documents ?? "—"]);
    stats.push(["Clusters", meta.clusters ?? "—"]);
    stats.push(["Fingerprint", meta.fingerprint || "—"]);
    stats.push(["Built", meta.built_at || "—"]);
  } else {
    stats.push(["Domain", node.domain || "—"]);
    stats.push(["Source", node.source || "seed"]);
    stats.push(["Cluster score", node.score ?? "—"]);
    stats.push(["Characters", String(node.text || "").length]);
  }

  const documents = node.id === "root"
    ? (node.children || []).flatMap(c => (c.children || []).slice(0, 3))
    : (node.children?.length ? node.children : [node]);
  const chips = (node.domains || []).slice(0, 6).map(d => `<span class="chip">${esc(d)}</span>`).join("");
  const terms = (node.top_terms || []).slice(0, 8).map(t => `<span class="chip">${esc(t)}</span>`).join("");
  const docs = documents.slice(0, 14).map(doc => `
    <div class="doc">
      <small>${esc(doc.domain || "")} · ${esc(doc.source || "seed")} · ${doc.score !== undefined ? `score ${doc.score}` : ""}</small>
      <p>${esc(String(doc.text || doc.label || "").slice(0, 240))}</p>
      <button class="mini ghost" data-open-node="${esc(doc.id)}">Open</button>
      <button class="mini ghost" data-activate-domain="${esc(doc.domain || "")}">Activate expert</button>
    </div>`).join("");

  panel.innerHTML = `
    <div class="node-type">${esc(record.node.type || (record.node.children?.length ? "cluster" : "document"))}</div>
    <h3>${esc(node.label || node.id)}</h3>
    ${chips ? `<div class="chip-row">${chips}</div>` : ""}
    ${terms ? `<div class="chip-row">${terms}</div>` : ""}
    <div class="detail-grid">${stats.map(([k, v]) => `<div class="detail-item"><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join("")}</div>
    ${docs || '<div class="muted">No documents at this level.</div>'}
  `;
}

function setExplorerView(view) {
  explorerView = view;
  $("view-switch").querySelectorAll("button").forEach(b => b.classList.toggle("active", b.dataset.view === view));
  $("tree-view").hidden = view !== "tree";
  $("map").hidden = view !== "graph";
  if (view === "graph") renderGraph();
}

/* ---------- domain options / settings ---------- */
function renderDomainOptions() {
  const sel = $("domain");
  const previous = sel.value;
  const domains = new Set((state.experts || []).map(e => e.domain));
  (state.clusters || []).forEach(c => (c.domains || []).forEach(d => domains.add(d)));
  sel.innerHTML = [...domains].sort().map(d => `<option value="${esc(d)}">${esc(d)}</option>`).join("");
  if (previous && domains.has(previous)) sel.value = previous;
  else if (state.active?.domain) sel.value = state.active.domain;
}

function fillSelect(el, options, value) {
  if (!el) return;
  el.innerHTML = Object.entries(options || {})
    .map(([key, label]) => `<option value="${esc(key)}">${esc(label)}</option>`).join("");
  if (value !== undefined && value !== null && options?.[value] !== undefined) el.value = value;
}

function renderSettings() {
  const s = state.settings || {};
  const options = {
    profile: state.train_profiles || {},
    profileDetails: state.train_profile_details || {},
    model: Object.fromEntries((state.models || []).map(m => [m.key, m.label])),
    device: state.devices || { gpu: "GPU / Metal", cpu: "CPU" },
    trainDataset: state.train_sources || {},
    evalDataset: state.eval_datasets || {},
  };
  // The first renderAll() runs before the SSE snapshot arrives. Do not lock in
  // empty option lists — wait until every dropdown has its real options.
  const complete = ["profile", "profileDetails", "model", "trainDataset", "evalDataset"]
    .every(key => Object.keys(options[key]).length > 0);
  if (!complete) { settingsSignature = ""; return; }

  const signature = JSON.stringify(options);
  const active = document.activeElement;
  // The profile select stays refreshable so its preview is visible while it has
  // focus; other focused fields keep any in-progress user edits across SSE ticks.
  const editing = !!active?.closest?.(".settings-panel")
    && ["INPUT", "SELECT", "TEXTAREA"].includes(active.tagName)
    && active.type !== "button"
    && active.id !== "set-profile";
  // A freshly chosen profile is previewed locally until Apply settings is clicked.
  const preview = pendingProfile ? (options.profileDetails[pendingProfile] || {}) : {};
  const view = { ...s, ...preview };

  if (signature !== settingsSignature) {
    fillSelect($("set-profile"), options.profile, pendingProfile || s.profile);
    fillSelect($("set-model"), options.model, state.model_key);
    fillSelect($("set-device"), options.device, s.device || "gpu");
    fillSelect($("set-train-dataset"), options.trainDataset, view.train_dataset);
    fillSelect($("set-eval-dataset"), options.evalDataset, s.eval_dataset);
    settingsSignature = signature;
  } else if (!editing) {
    if (pendingProfile || s.profile) $("set-profile").value = pendingProfile || s.profile;
    if (state.model_key) $("set-model").value = state.model_key;
    if (s.device) $("set-device").value = s.device;
    if (view.train_dataset) $("set-train-dataset").value = view.train_dataset;
    if (s.eval_dataset) $("set-eval-dataset").value = s.eval_dataset;
  }
  if (pendingProfile) $("set-profile").value = pendingProfile;

  if (!editing) {
    const fields = {
      "set-epochs": view.epochs, "set-iters": view.iters, "set-batch-size": view.batch_size,
      "set-grad-accum": view.grad_accumulation_steps, "set-seq": view.max_seq_length,
      "set-lr": view.learning_rate, "set-rank": view.lora_rank, "set-alpha": view.lora_alpha,
      "set-dropout": view.lora_dropout, "set-warmup": view.warmup_ratio,
      "set-eval-every": view.eval_every, "set-temp": s.temperature,
      "set-max-tokens": s.max_tokens,
    };
    Object.entries(fields).forEach(([id, value]) => { if (value !== undefined) $(id).value = value; });
  }

  $("settings-hint").textContent = pendingProfile
    ? `Profile “${options.profile[pendingProfile] || pendingProfile}” previewed. Click Apply settings to activate it (rank/alpha/dropout changes reload the model).`
    : SETTINGS_HINT;
  const p = state.train_plan || {};
  $("train-plan").textContent = p.examples
    ? `${p.examples} examples · batch ${p.effective_batch} · ${p.steps_per_epoch} steps/epoch · ${p.iters} steps (scale ${state.lora_scale})`
    : "—";
}

function renderRegistry() {
  $("registry").innerHTML = (state.experts || []).map(e => `
    <div class="expert ${state.active?.id === e.id ? "active" : ""}" data-id="${esc(e.id)}">
      ${e.adapter ? `<input type="checkbox" class="compose-pick" value="${esc(e.id)}" title="Include in composition" />` : `<span class="compose-pick"></span>`}
      <span class="status-dot ${esc(e.status)}"></span>
      <span class="name"><b>${esc(e.domain)}</b><small>${esc(e.source)} · ${e.size_bytes ? Math.round(e.size_bytes / 1024) + " KB" : "profile"} · ${e.hits} uses</small></span>
      <span class="badge-version">v${e.version}</span>
      <button class="ghost small tune-btn" data-id="${esc(e.id)}">Tune</button>
    </div>`).join("");
  $("registry").querySelectorAll(".expert").forEach(el => {
    el.addEventListener("click", (ev) => {
      if (ev.target.closest("button,input")) return;
      const expert = state.experts.find(e => e.id === el.dataset.id);
      if (expert) { $("domain").value = expert.domain; selectDomain(expert.domain); }
    });
  });
  $("registry").querySelectorAll(".tune-btn").forEach(btn => {
    btn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      setProgress("Starting training…", 0, 0, btn.dataset.id, "running",
        { elapsed_s: 0, eta_s: null });
      const r = await post(`/api/experts/${encodeURIComponent(btn.dataset.id)}/tune`, {});
      appendLog("log", r.started ? `training started: ${btn.dataset.id}` : JSON.stringify(r));
    });
  });
}

/* ---------- metrics / output ---------- */
function renderMetrics() {
  const m = state.metrics || {};
  const items = [
    ["Latency p50", `${m.token_ms_p50 ?? 0} ms`],
    ["TTFT p50", `${m.ttft_ms_p50 ?? 0} ms`],
    ["Accuracy", m.accuracy !== undefined ? `${(m.accuracy * 100).toFixed(1)}%` : "—"],
    ["OOD refusal", m.ood_refusal !== undefined ? `${(m.ood_refusal * 100).toFixed(0)}%` : "—"],
    ["Memory", `${m.memory_mb ?? 0} MB`],
    ["Quality score", m.quality_score === undefined ? "—"
      : `${(m.quality_score * 100).toFixed(1)}%${m.quality_scope === "partial" ? " (partial)" : ""}`],
    ["Benchmark time", m.elapsed_s === undefined ? "—" : fmtDuration(m.elapsed_s)],
    ["Report file", m.report_file ? m.report_file.split("/").pop() : "—"],
  ];
  $("metrics").innerHTML = items.map(([k, v]) => `<div class="metric"><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join("");
  renderSpark();
}

function renderSpark() {
  const canvas = $("spark");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const values = latencyHistory.slice(-60);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (values.length < 2) return;
  const max = Math.max(...values, 1);
  ctx.beginPath();
  values.forEach((v, i) => {
    const x = i / (values.length - 1) * canvas.width;
    const y = canvas.height - (v / max) * (canvas.height - 6) - 3;
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.strokeStyle = "#5ce1b9";
  ctx.lineWidth = 2;
  ctx.stroke();
}

function appendToken(text) {
  const out = $("output");
  if (out.querySelector(".muted")) out.innerHTML = "";
  const span = document.createElement("span");
  span.className = "token-new";
  span.textContent = text;
  out.appendChild(span);
  out.scrollTop = out.scrollHeight;
}

function renderResult(rendered) {
  if (!rendered) return;
  const out = $("output");
  if (rendered.kind === "code") out.innerHTML = `<pre>${esc(rendered.text)}</pre>`;
  else if (rendered.kind === "tree") out.innerHTML = `<pre>${esc(rendered.text)}</pre>`;
  else if (rendered.kind === "graph" && rendered.parsed) {
    out.innerHTML = `<pre>${esc(JSON.stringify(rendered.parsed, null, 2))}</pre>`;
  }
}

function appendLog(type, message) {
  if (!message) return;
  const el = $("log");
  const row = document.createElement("div");
  row.className = type;
  row.innerHTML = `<span class="ts">${new Date().toLocaleTimeString()}</span> <span class="type">${esc(type)}</span> ${esc(message)}`;
  el.prepend(row);
  while (el.childNodes.length > 160) el.removeChild(el.lastChild);
}

/* ---------- actions ---------- */
async function post(path, body) {
  const res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body) });
  return res.json();
}

async function applySettings() {
  const body = {
    profile: $("set-profile").value,
    model: $("set-model").value,
    device: $("set-device").value,
    train_dataset: $("set-train-dataset").value,
    eval_dataset: $("set-eval-dataset").value,
    epochs: Number($("set-epochs").value),
    iters: Number($("set-iters").value),
    batch_size: Number($("set-batch-size").value),
    grad_accumulation_steps: Number($("set-grad-accum").value),
    max_seq_length: Number($("set-seq").value),
    learning_rate: Number($("set-lr").value),
    lora_rank: Number($("set-rank").value),
    lora_alpha: Number($("set-alpha").value),
    lora_dropout: Number($("set-dropout").value),
    warmup_ratio: Number($("set-warmup").value),
    eval_every: Number($("set-eval-every").value),
    temperature: Number($("set-temp").value),
    max_tokens: Number($("set-max-tokens").value),
  };
  $("apply-settings").disabled = true;
  try {
    const r = await post("/api/settings", body);
    if (r.error) appendLog("error", r.error);
    else {
      const planText = r.applied?.plan ? ` · ${r.applied.plan.iters} steps` : "";
      const reloadText = r.reloading === "device" ? `switching device: ${r.applied.device}`
        : r.reloading ? `switching model: ${body.model}` : "";
      appendLog("log", reloadText || `settings applied${planText}`);
      state.settings = { ...(state.settings || {}), ...body, ...(r.settings || {}) };
      if (r.applied?.plan) state.train_plan = r.applied.plan;
      if (!r.reloading) state.model_key = body.model;
      pendingProfile = null;
      renderSettings();
    }
  } catch (e) { appendLog("error", String(e)); }
  finally { $("apply-settings").disabled = false; }
}

async function selectDomain(domain) {
  if (!domain) return;
  await post("/api/experts/select", { domain });
  $("domain").value = domain;
  lastDomain = domain;
}

async function streamChat(domain, mode, message) {
  lastPrompt = message; lastDomain = domain;
  $("output").innerHTML = "";
  const res = await fetch("/api/chat", { method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ domain, mode, message }) });
  const reader = res.body.getReader(), decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, idx); buffer = buffer.slice(idx + 2);
      let type = "message", data = null;
      frame.split("\n").forEach(line => {
        if (line.startsWith("event: ")) type = line.slice(7);
        if (line.startsWith("data: ")) { try { data = JSON.parse(line.slice(6)); } catch (_) {} }
      });
      if (data) handle(type, data.payload || data, data.id);
    }
  }
}

/* ---------- event wiring ---------- */
$("send-btn").addEventListener("click", async () => {
  const message = $("prompt").value.trim();
  if (!message) return;
  const domain = $("domain").value || state.active?.domain || "Python";
  $("send-btn").disabled = true;
  try { await streamChat(domain, state.mode, message); }
  catch (e) { appendLog("error", String(e)); }
  finally { $("send-btn").disabled = false; }
});
$("prompt").addEventListener("keydown", e => { if (e.key === "Enter") $("send-btn").click(); });
$("select-btn").addEventListener("click", () => selectDomain($("domain").value));
$("apply-settings").addEventListener("click", applySettings);
$("set-profile").addEventListener("change", e => {
  pendingProfile = e.target.value;
  renderSettings();
});

$("view-switch").addEventListener("click", e => {
  const btn = e.target.closest("button[data-view]");
  if (btn) setExplorerView(btn.dataset.view);
});
$("tree-view").addEventListener("click", e => {
  const row = e.target.closest("[data-node-id]");
  if (row) selectNode(row.dataset.nodeId);
});
$("node-breadcrumb").addEventListener("click", e => {
  const btn = e.target.closest("[data-crumb]");
  if (btn) selectNode(btn.dataset.crumb);
});
$("node-detail").addEventListener("click", e => {
  const open = e.target.closest("[data-open-node]");
  if (open) { selectNode(open.dataset.openNode); return; }
  const activate = e.target.closest("[data-activate-domain]");
  if (activate?.dataset.activateDomain) {
    $("domain").value = activate.dataset.activateDomain;
    selectDomain(activate.dataset.activateDomain);
  }
});
$("index-search").addEventListener("input", e => {
  indexSearch = e.target.value.trim().toLowerCase();
  renderTree();
  if (explorerView === "graph") renderGraph();
});
$("index-rebuild-btn").addEventListener("click", async () => {
  $("index-rebuild-btn").disabled = true;
  setProgress("Rebuilding index…", 0, 0, "embeddings → clusters → labels", "running",
    { elapsed_s: 0, eta_s: null });
  try {
    const r = await post("/api/index/rebuild", { force: true });
    if (r.error) {
      appendLog("error", r.error);
      $("index-rebuild-btn").disabled = false;
    } else {
      appendLog("log", r.started ? "index rebuild started" : "index rebuild already queued");
    }
  } catch (e) {
    appendLog("error", String(e));
    $("index-rebuild-btn").disabled = false;
  }
});

$("modes").addEventListener("click", e => {
  const btn = e.target.closest("button[data-mode]");
  if (!btn) return;
  state.mode = btn.dataset.mode;
  $("modes").querySelectorAll("button").forEach(b => b.classList.toggle("active", b === btn));
  post("/api/mode", { mode: state.mode });
});

$("compose-btn").addEventListener("click", async () => {
  const ids = [...$("registry").querySelectorAll(".compose-pick:checked")].map(el => el.value);
  if (ids.length < 2) { appendLog("error", "Select at least two trained experts to compose."); return; }
  const r = await post("/api/experts/compose", { ids });
  appendLog("expert", r.expert ? `composed: ${r.expert.domain}` : JSON.stringify(r));
});

$("correct-btn").addEventListener("click", async () => {
  const correction = $("correction").value.trim();
  if (!correction) return;
  const r = await post("/api/correct", { domain: lastDomain || $("domain").value,
    prompt: lastPrompt, correction });
  appendLog("log", `corrections collected: ${r.collected} · index refresh queued`);
  $("correction").value = "";
});

$("eval-btn").addEventListener("click", async () => {
  const dataset = $("set-eval-dataset").value || state.settings?.eval_dataset || "acdf-demo";
  $("eval-btn").disabled = true;
  $("eval-stop-btn").disabled = false;
  setProgress("Starting benchmark…", 0, 0, dataset, "running",
    { elapsed_s: 0, eta_s: null });
  appendLog("log", `benchmark started: ${dataset}…`);
  try {
    const r = await post("/api/evaluate", { dataset });
    if (r.error) appendLog("error", r.error);
    else if (r.started) {
      state.eval = { ...(state.eval || {}), running: true, dataset };
      appendLog("log", `running ALL examples in ${dataset}; progress appears in the live bar`);
    }
    else appendLog("metric", `dataset=${r.dataset || dataset} accuracy=${(r.accuracy * 100).toFixed(1)}% OOD=${(r.ood_refusal * 100).toFixed(0)}%`);
  } catch (e) { appendLog("error", String(e)); }
  finally {
    if (!state.eval?.running) { $("eval-btn").disabled = false; $("eval-stop-btn").disabled = true; }
  }
});

$("eval-stop-btn").addEventListener("click", async () => {
  const r = await post("/api/evaluate/stop", {});
  appendLog("log", r.stopped ? "benchmark stop requested" : "no active benchmark");
});

renderAll();
