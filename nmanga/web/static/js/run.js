// Live run panel: one socket per workspace, so step, page and log events land as they happen instead
// of being polled out of the event log once a second.

const PANEL = "#run";
const PAGE = "[data-stream]";
const MAX_ROWS = 200;
const MAX_LOG = 400;
const HEARTBEAT = 15000;
const SILENCE = 45000;

let socket = null;
let socketUrl = "";
let model = freshModel();
let fetched = "";
let settled = "";
let pending = 0;
let titleNode = null;
let titleMap = {};

function freshModel() {
  return { run: "", state: "", steps: { done: 0, total: 0, label: "" }, pages: { done: 0, total: 0 }, before: 0, after: 0, rows: [], log: [] };
}

function formatBytes(size) {
  let value = size;
  for (const unit of ["B", "KB", "MB", "GB"]) {
    if (value < 1024 || unit === "GB") return unit === "B" ? `${Math.round(value)} B` : `${value.toFixed(1)} ${unit}`;
    value /= 1024;
  }
  return `${value.toFixed(1)} GB`;
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// The server fragment carries these blocks only when it has something to show, so make room for them
// in the order it uses: bar, gauges, table, log.
function slot(root, selector, tag, className, after) {
  const existing = root.querySelector(selector);
  if (existing) return existing;
  const node = element(tag, className);
  let anchor = null;
  for (const candidate of after) {
    const found = root.querySelector(candidate);
    if (found) anchor = found;
  }
  if (anchor) anchor.after(node);
  else root.append(node);
  return node;
}

function apply(event) {
  switch (event.type) {
    case "state":
      if (event.run && event.run !== model.run) {
        // A new run on the same channel starts from nothing.
        model = freshModel();
        model.run = String(event.run);
      }
      model.state = String(event.state || "");
      break;
    case "step":
      model.steps.total = Math.max(model.steps.total, Number(event.total) || 0);
      model.steps.done = Math.max(model.steps.done, (Number(event.index) || 0) + 1);
      if (event.kind) model.steps.label = String(event.kind);
      break;
    case "progress":
      model.pages.total = Number(event.total) || model.pages.total;
      model.pages.done = Number(event.completed) || 0;
      break;
    case "page":
      model.before += Number(event.before) || 0;
      model.after += Number(event.after) || 0;
      model.rows.push({
        step: String(event.kind || ""),
        name: String(event.name || ""),
        before: Number(event.before) || 0,
        after: Number(event.after) || 0,
      });
      if (model.rows.length > MAX_ROWS) model.rows.splice(0, model.rows.length - MAX_ROWS);
      break;
    case "log":
    case "error":
      model.log.push({ level: String(event.level || event.type || "log"), message: String(event.message || "") });
      if (model.log.length > MAX_LOG) model.log.splice(0, model.log.length - MAX_LOG);
      break;
    default:
      return false;
  }
  return true;
}

// The page carries the op titles so a live step reads the same as the server-rendered one.
function readTitles() {
  const node = document.querySelector("#op-titles");
  if (node && node !== titleNode) {
    titleNode = node;
    try {
      titleMap = JSON.parse(node.textContent || "{}");
    } catch {
      titleMap = {};
    }
  }
  return titleMap;
}

function gauge(label, fraction) {
  const row = element("div", "gauge-row");
  row.append(element("span", "gauge-label", label));
  const bar = element("div", "gauge");
  const fill = element("span");
  fill.style.width = `${Math.round(Math.min(1, Math.max(0, fraction)) * 100)}%`;
  bar.append(fill);
  row.append(bar);
  return row;
}

function render(root) {
  const chip = root.querySelector(".run-bar > .muted");
  if (chip && model.state) chip.textContent = model.state;

  const titles = readTitles();
  const acc = slot(root, ".run-gauges", "div", "run-gauges", [".run-bar"]);
  acc.replaceChildren();
  if (model.steps.total) {
    const step = titles[model.steps.label] || model.steps.label;
    const label = step ? ` · ${step}` : "";
    acc.append(gauge(`${model.steps.done}/${model.steps.total} steps${label}`, model.steps.done / model.steps.total));
  }
  if (model.pages.total) acc.append(gauge(`${model.pages.done}/${model.pages.total} pages`, model.pages.done / model.pages.total));
  if (model.before) {
    const percent = ((model.after - model.before) / model.before) * 100;
    const row = element("div", "gauge-row totals");
    row.append(element("span", "gauge-label", `${formatBytes(model.before)} → ${formatBytes(model.after)} (${percent >= 0 ? "+" : ""}${percent.toFixed(1)}%)`));
    acc.append(row);
  }

  const table = slot(root, ".stat-table", "table", "stat-table", [".run-bar", ".run-gauges"]);
  const head = table.querySelector("thead") || table.appendChild(element("thead"));
  if (!head.children.length) {
    const tr = element("tr");
    tr.append(element("th", "", "Page"), element("th", "", "Before"), element("th", "", "After"), element("th"));
    head.append(tr);
  }
  const body = table.querySelector("tbody") || table.appendChild(element("tbody"));
  body.replaceChildren();
  let previous = "";
  for (const row of model.rows.slice(-12)) {
    const step = titles[row.step] || row.step;
    if (step !== previous) {
      // Two steps work on the same pages, so each block of rows is named after the step that made it.
      previous = step;
      const head = element("tr", "stat-step");
      const cell = element("td", "", step);
      cell.colSpan = 4;
      head.append(cell);
      body.append(head);
    }
    const percent = row.before ? `${((row.after - row.before) / row.before * 100).toFixed(1)}%` : "—";
    const tr = element("tr");
    tr.append(element("td", "stat-name", row.name), element("td", "muted", formatBytes(row.before)), element("td", "", formatBytes(row.after)), element("td", "muted", percent));
    body.append(tr);
  }

  const log = slot(root, "pre.log", "pre", "log", [".run-bar", ".run-gauges", ".stat-table"]);
  log.replaceChildren();
  for (const line of model.log.slice(-120)) {
    const level = line.level === "error" ? "err" : line.level === "warning" ? "warn" : "";
    log.append(element("span", level, `[${line.level}] ${line.message}\n`));
  }
  log.scrollTop = log.scrollHeight;
}

function paint() {
  pending = 0;
  const root = document.querySelector(PANEL);
  if (root) render(root);
}

function schedule() {
  if (pending) return;
  // requestAnimationFrame does not fire in a background tab, and a run keeps going there.
  if (document.hidden) pending = setTimeout(paint, 250);
  else pending = requestAnimationFrame(paint);
}

function status(state) {
  const chip = document.querySelector("#conn");
  if (!chip) return;
  chip.dataset.state = state;
  chip.textContent = state === "on" ? "Live" : state === "off" ? "Offline · retrying" : "Connecting";
  chip.title =
    state === "on"
      ? "Connected to the server; runs update as they happen"
      : state === "off"
        ? "The connection dropped, reconnecting"
        : "Opening the connection";
}

function panelState() {
  return document.querySelector(`${PANEL} .run-bar > .muted`)?.textContent ?? "";
}

function fetchPanel(runId) {
  const url = `/app/runs/${runId}`;
  if (document.querySelector(PANEL)) htmx.ajax("GET", url, { target: PANEL, swap: "outerHTML" });
  else htmx.ajax("GET", url, { target: "#pipeline", swap: "beforeend" });
}

function settle(runId) {
  // One fetch at the end: the server knows the final buttons, the error and the reset target, and the
  // replay above can be a truncated tail of the events.
  if (!runId || settled === runId) return;
  settled = runId;
  fetchPanel(runId);
}

function connect(url) {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  let retries = 0;
  const open = () => {
    let opening;
    try {
      opening = new WebSocket(`${scheme}://${location.host}${url}`);
    } catch {
      return;
    }
    socket = opening;
    status("wait");
    let beat = 0;
    let heard = 0;
    opening.addEventListener("open", () => {
      retries = 0;
      status("on");
      // The server replays the newest run from its start, so count from nothing.
      model = freshModel();
      fetched = "";
      settled = "";
      heard = Date.now();
      // Idle workspaces send nothing, and a proxy will drop a connection that looks abandoned.
      beat = setInterval(() => {
        if (Date.now() - heard > SILENCE) {
          opening.close();
          return;
        }
        if (opening.readyState === 1) opening.send(JSON.stringify({ type: "ping" }));
      }, HEARTBEAT);
    });
    opening.addEventListener("message", (event) => {
      let payload;
      try {
        payload = JSON.parse(event.data);
      } catch {
        return;
      }
      heard = Date.now();
      if (!apply(payload)) return;
      if (["running", "queued"].includes(model.state) && model.run && fetched !== model.run) {
        // The run was started from another tab or before this page existed: pull the panel in once,
        // unless the response that started it already swapped the panel into this state.
        if (panelState() !== model.state) {
          fetched = model.run;
          fetchPanel(model.run);
        }
      }
      if (["done", "failed", "cancelled"].includes(model.state)) settle(model.run);
      schedule();
    });
    opening.addEventListener("close", () => {
      clearInterval(beat);
      if (socket !== opening || socketUrl !== url) return;
      status("off");
      // A server restart or a dropped connection: back off, then replay from the newest run.
      retries += 1;
      if (retries <= 6) setTimeout(open, Math.min(8000, 300 * 2 ** retries));
    });
  };
  open();
}

export function initRun() {
  const attach = () => {
    const page = document.querySelector(PAGE);
    const url = page?.dataset.stream;
    if (!url) {
      if (socket) socket.close();
      socket = null;
      socketUrl = "";
      return;
    }
    if (socketUrl === url && socket && socket.readyState <= 1) return;
    if (socket) socket.close();
    socketUrl = url;
    connect(url);
  };
  document.addEventListener("htmx:afterSwap", attach);
  document.addEventListener("htmx:load", attach);
  attach();
}
