// The Web UI shell: auth, workspaces, uploads, the pipeline editor, runs and downloads.

import { PipelineEditor } from "./pipeline.js";
import { openPreview } from "./preview.js";

const el = {
  login: document.getElementById("login"),
  loginForm: document.getElementById("login-form"),
  loginKey: document.getElementById("login-key"),
  loginError: document.getElementById("login-error"),
  app: document.getElementById("app"),
  whoName: document.getElementById("who-name"),
  logout: document.getElementById("logout"),
  version: document.getElementById("version"),
  newWs: document.getElementById("new-ws"),
  wsList: document.getElementById("ws-list"),
  wsTitle: document.getElementById("ws-title"),
  empty: document.getElementById("empty"),
  workspace: document.getElementById("workspace"),
  fileInput: document.getElementById("file-input"),
  download: document.getElementById("download"),
  palette: document.getElementById("palette"),
  pipelineList: document.getElementById("pipeline-list"),
  run: document.getElementById("run"),
  cancel: document.getElementById("cancel"),
  runState: document.getElementById("run-state"),
  runProgress: document.getElementById("run-progress"),
  log: document.getElementById("log"),
  pages: document.getElementById("pages"),
  analysis: document.getElementById("analysis"),
  toast: document.getElementById("toast"),
};

const state = {
  me: null,
  ops: [],
  workspaces: [],
  current: null,
  kind: "upload",
  color: false,
  eventSource: null,
  runId: null,
  doneRuns: new Set(),
};

let toastTimer;
let frame = 0;

function notify(message) {
  el.toast.textContent = message;
  el.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    el.toast.hidden = true;
  }, 4000);
}

async function api(path, options = {}) {
  const headers = { "X-Nmanga": "1", ...(options.headers || {}) };
  const response = await fetch(path, { credentials: "same-origin", ...options, headers });
  if (response.status === 401) {
    if (path !== "/api/login") showLogin();
    let detail = path === "/api/login" ? "invalid key" : "Please sign in again.";
    try {
      const body = await response.json();
      detail = body.detail || detail;
    } catch {
      // keep the fallback
    }
    throw new Error(detail);
  }
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = body.detail || detail;
    } catch {
      // keep the status text
    }
    throw new Error(detail);
  }
  return response.status === 204 ? null : response.json();
}

function showLogin() {
  state.eventSource?.close();
  state.eventSource = null;
  state.runId = null;
  el.app.hidden = true;
  el.login.hidden = false;
  el.loginError.hidden = true;
  el.loginKey.focus();
}

function showEmpty() {
  state.current = null;
  el.workspace.hidden = true;
  el.empty.hidden = false;
  el.wsTitle.textContent = "No workspace";
  el.download.removeAttribute("href");
  el.download.setAttribute("aria-disabled", "true");
}

function pipelineKey(id) {
  return `nmanga:pipeline:${id}`;
}

function readPipeline(id) {
  try {
    const raw = localStorage.getItem(pipelineKey(id));
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

const editor = new PipelineEditor({
  palette: el.palette,
  list: el.pipelineList,
  onChange: (pipeline) => {
    if (!state.current) return;
    localStorage.setItem(pipelineKey(state.current.id), JSON.stringify(pipeline));
  },
});

function renderWorkspaces() {
  const rows = state.workspaces.map((workspace) => {
    const row = document.createElement("div");
    row.className = `ws${state.current?.id === workspace.id ? " on" : ""}`;
    const pick = document.createElement("button");
    pick.type = "button";
    pick.className = "pick";
    pick.textContent = workspace.name;
    pick.addEventListener("click", () => selectWorkspace(workspace.id));
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "drop";
    remove.textContent = "×";
    remove.title = "Delete workspace";
    remove.addEventListener("click", () => removeWorkspace(workspace));
    row.append(pick, remove);
    return row;
  });
  el.wsList.replaceChildren(...rows);
}

function updateDownload() {
  if (!state.current) {
    el.download.removeAttribute("href");
    el.download.setAttribute("aria-disabled", "true");
    return;
  }
  el.download.href = `/api/ws/${state.current.id}/download`;
  el.download.setAttribute("aria-disabled", state.current.output?.length ? "false" : "true");
}

function stem(name) {
  return name.replace(/\.[^.]+$/, "").toLowerCase();
}

function openPage(name) {
  if (!state.current) return;
  const upload = (state.current.upload || []).find((file) => stem(file.name) === stem(name));
  if (state.kind === "upload") {
    openPreview({ workspace: state.current.id, kind: "upload", name, before: null, title: name });
    return;
  }
  openPreview({
    workspace: state.current.id,
    kind: "output",
    name,
    before: upload?.name || null,
    title: name,
  });
}

function renderPages() {
  if (!state.current) return;
  const files = state.current[state.kind] || [];
  const cards = files.map((file) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "page";
    const image = document.createElement("img");
    image.loading = "lazy";
    image.alt = file.name;
    image.src = `/api/ws/${state.current.id}/thumb?kind=${state.kind}&name=${encodeURIComponent(file.name)}&size=256`;
    const caption = document.createElement("span");
    caption.textContent = file.name;
    card.append(image, caption);
    card.addEventListener("click", () => openPage(file.name));
    return card;
  });
  if (!cards.length) {
    const note = document.createElement("p");
    note.className = "muted";
    note.textContent = state.kind === "upload" ? "Drop pages here, or use Upload." : "Run a pipeline to produce output.";
    el.pages.replaceChildren(note);
    return;
  }
  el.pages.replaceChildren(...cards);
}

function analysisNote(text) {
  const note = document.createElement("p");
  note.className = "muted";
  note.textContent = text;
  return note;
}

function resetAnalysis() {
  for (const button of document.querySelectorAll("[data-analysis]")) button.classList.remove("on");
  el.analysis.replaceChildren(analysisNote("Pick a report for the current folder."));
}

function renderAnalysis(kind, rows) {
  if (!rows.length) {
    const empty = {
      nongray: "Every page is grayscale.",
      broken: "No broken pages.",
      color: "No color pages.",
    }[kind];
    el.analysis.replaceChildren(analysisNote(empty || "No pages."));
    return;
  }
  if (kind !== "sizes") {
    const list = document.createElement("ul");
    for (const name of rows) {
      const item = document.createElement("li");
      item.textContent = name;
      list.append(item);
    }
    el.analysis.replaceChildren(list);
    return;
  }
  const table = document.createElement("table");
  const head = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const label of ["Page", "Size", "Mode", "Bits", "Bytes"]) {
    const cell = document.createElement("th");
    cell.textContent = label;
    headRow.append(cell);
  }
  head.append(headRow);
  const body = document.createElement("tbody");
  for (const row of rows) {
    const line = document.createElement("tr");
    const name = document.createElement("td");
    name.textContent = row.name;
    const size = document.createElement("td");
    size.className = "num";
    size.textContent = row.error ? "—" : `${row.width}×${row.height}`;
    const mode = document.createElement("td");
    mode.textContent = row.error || row.mode;
    const bits = document.createElement("td");
    bits.className = "num";
    bits.textContent = row.bits ?? "—";
    const bytes = document.createElement("td");
    bytes.className = "num";
    bytes.textContent = row.bytes == null ? "—" : row.bytes.toLocaleString();
    line.append(name, size, mode, bits, bytes);
    body.append(line);
  }
  table.append(head, body);
  el.analysis.replaceChildren(table);
}

async function runAnalysis(kind) {
  if (!state.current) return;
  if (kind === "color" && !state.color) {
    el.analysis.replaceChildren(analysisNote("Start the server with --color-model <pack.mclrpack> to enable this."));
    return;
  }
  for (const button of document.querySelectorAll("[data-analysis]")) {
    button.classList.toggle("on", button.dataset.analysis === kind);
  }
  el.analysis.replaceChildren(analysisNote("Running…"));
  try {
    const data = await api(`/api/ws/${state.current.id}/analyze?kind=${kind}&folder=${state.kind}`);
    renderAnalysis(kind, data.rows);
  } catch (error) {
    el.analysis.replaceChildren(analysisNote(error.message));
  }
}

function appendLine(message, level) {
  const line = document.createElement("span");
  if (level === "error") line.className = "err";
  else if (level === "warning") line.className = "warn";
  line.textContent = `[${level || "log"}] ${message}\n`;
  el.log.append(line);
  el.log.scrollTop = el.log.scrollHeight;
}

function finishRun(runId) {
  state.doneRuns.add(runId);
  state.eventSource?.close();
  state.eventSource = null;
  state.runId = null;
  el.cancel.hidden = true;
  el.runProgress.hidden = true;
  setTimeout(refresh, 600);
}

function handleEvent(payload, runId) {
  switch (payload.type) {
    case "log":
      appendLine(payload.message, payload.level);
      break;
    case "step":
      appendLine(`${payload.index + 1}/${payload.total} ${payload.kind} ${payload.state}`);
      break;
    case "progress": {
      el.runProgress.hidden = false;
      if (typeof payload.total === "number" && payload.total > 0) {
        el.runProgress.max = payload.total;
        el.runProgress.value = payload.completed || 0;
      } else {
        el.runProgress.removeAttribute("value");
      }
      break;
    }
    case "error":
      appendLine(payload.message, "error");
      el.runState.textContent = "failed";
      el.cancel.hidden = true;
      break;
    case "state":
      el.runState.textContent = payload.state;
      break;
    case "done":
      el.runState.textContent = "done";
      appendLine(`Done: ${payload.files} page(s)`);
      finishRun(runId);
      break;
    default:
      break;
  }
}

function watchRun(runId) {
  state.eventSource?.close();
  state.runId = runId;
  el.log.textContent = "";
  el.cancel.hidden = false;
  el.runState.textContent = "queued";
  el.runProgress.hidden = true;
  const source = new EventSource(`/api/runs/${runId}/events`);
  state.eventSource = source;
  source.onmessage = (event) => {
    let payload;
    try {
      payload = JSON.parse(event.data);
    } catch {
      return;
    }
    handleEvent(payload, runId);
  };
  source.onerror = () => {
    source.close();
    if (state.eventSource === source) {
      state.eventSource = null;
      setTimeout(refresh, 600);
    }
  };
}

function renderRuns() {
  if (!state.current) return;
  const runs = state.current.runs || [];
  const active = runs.find((run) => run.state === "queued" || run.state === "running");
  if (active && !state.doneRuns.has(active.id)) {
    el.cancel.hidden = false;
    el.runState.textContent = active.state;
    if (!state.eventSource) watchRun(active.id);
    return;
  }
  el.cancel.hidden = true;
  el.runState.textContent = runs[0]?.state || "Idle";
}

async function refresh() {
  if (!state.current) return;
  const detail = await api(`/api/ws/${state.current.id}`);
  state.current = detail;
  updateDownload();
  renderPages();
  renderRuns();
}

async function selectWorkspace(id) {
  const detail = await api(`/api/ws/${id}`);
  state.current = detail;
  state.kind = "upload";
  state.doneRuns.clear();
  el.empty.hidden = true;
  el.workspace.hidden = false;
  el.wsTitle.textContent = detail.name;
  for (const button of el.pages.parentElement.querySelectorAll(".seg button")) {
    button.classList.toggle("on", button.dataset.kind === "upload");
  }
  editor.setPipeline(readPipeline(id));
  updateDownload();
  renderWorkspaces();
  renderPages();
  renderRuns();
  resetAnalysis();
}

async function reloadWorkspaces() {
  const listing = await api("/api/ws");
  state.workspaces = listing.workspaces;
  renderWorkspaces();
}

async function removeWorkspace(workspace) {
  if (!window.confirm(`Delete "${workspace.name}" and its pages?`)) return;
  await api(`/api/ws/${workspace.id}`, { method: "DELETE" });
  state.workspaces = state.workspaces.filter((entry) => entry.id !== workspace.id);
  if (state.current?.id === workspace.id) showEmpty();
  renderWorkspaces();
}

async function uploadFiles(files) {
  if (!state.current || !files.length) return;
  const id = state.current.id;
  let done = 0;
  for (const file of files) {
    el.runState.textContent = `Uploading ${done + 1}/${files.length}`;
    try {
      const response = await fetch(`/api/ws/${id}/upload?name=${encodeURIComponent(file.name)}`, {
        method: "PUT",
        credentials: "same-origin",
        headers: { "X-Nmanga": "1" },
        body: file,
      });
      if (!response.ok) {
        const body = await response.json().catch(() => null);
        notify(body?.detail || `Upload failed: ${file.name}`);
        break;
      }
      done += 1;
    } catch (error) {
      notify(error.message);
      break;
    }
  }
  el.runState.textContent = "Idle";
  await refresh();
}

async function enter() {
  el.login.hidden = true;
  el.app.hidden = false;
  el.empty.hidden = false;
  const [ops, listing, version] = await Promise.all([api("/api/ops"), api("/api/ws"), api("/api/version")]);
  state.ops = ops.ops;
  state.color = Boolean(ops.color);
  state.workspaces = listing.workspaces;
  editor.setOps(state.ops);
  const colorButton = document.querySelector('[data-analysis="color"]');
  colorButton.title = state.color ? "Classify pages with the goresan pack" : "Needs --color-model";
  el.whoName.textContent = state.me.name;
  el.version.textContent = `v${version.version}`;
  renderWorkspaces();
  if (state.workspaces.length) {
    await selectWorkspace(state.workspaces[0].id);
  } else {
    showEmpty();
  }
}

el.loginForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  el.loginError.hidden = true;
  try {
    state.me = await api("/api/login", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ key: el.loginKey.value }),
    });
    el.loginKey.value = "";
    await enter();
  } catch (error) {
    el.loginError.textContent = error.message;
    el.loginError.hidden = false;
  }
});

el.logout.addEventListener("click", async () => {
  try {
    await api("/api/logout", { method: "POST" });
  } catch {
    // the session is over either way
  }
  state.me = null;
  state.workspaces = [];
  state.current = null;
  showLogin();
});

el.newWs.addEventListener("click", async () => {
  const name = window.prompt("Workspace name");
  if (!name || !name.trim()) return;
  try {
    await api("/api/ws", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ name: name.trim() }),
    });
    await reloadWorkspaces();
    await selectWorkspace(state.workspaces[0].id);
  } catch (error) {
    notify(error.message);
  }
});

el.fileInput.addEventListener("change", async () => {
  await uploadFiles([...el.fileInput.files]);
  el.fileInput.value = "";
});

el.pages.addEventListener("dragover", (event) => {
  event.preventDefault();
  el.pages.classList.add("drop");
});

el.pages.addEventListener("dragleave", () => el.pages.classList.remove("drop"));

el.pages.addEventListener("drop", async (event) => {
  event.preventDefault();
  el.pages.classList.remove("drop");
  await uploadFiles([...event.dataTransfer.files]);
});

el.run.addEventListener("click", async () => {
  if (!state.current) return;
  const actions = editor.toActions();
  if (!actions.length) {
    notify("Add at least one step first.");
    return;
  }
  el.run.disabled = true;
  try {
    const run = await api(`/api/ws/${state.current.id}/runs`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ actions }),
    });
    watchRun(run.id);
  } catch (error) {
    notify(error.message);
  } finally {
    el.run.disabled = false;
  }
});

el.cancel.addEventListener("click", async () => {
  if (!state.runId) return;
  try {
    await api(`/api/runs/${state.runId}/cancel`, { method: "POST" });
  } catch (error) {
    notify(error.message);
  }
});

for (const button of document.querySelectorAll(".seg button")) {
  button.addEventListener("click", () => {
    state.kind = button.dataset.kind;
    for (const peer of document.querySelectorAll(".seg button")) peer.classList.toggle("on", peer === button);
    renderPages();
    resetAnalysis();
  });
}

for (const button of document.querySelectorAll("[data-analysis]")) {
  button.addEventListener("click", () => runAnalysis(button.dataset.analysis));
}

async function boot() {
  try {
    state.me = await api("/api/me");
    await enter();
  } catch {
    showLogin();
  }
}

boot();
