// The Web UI shell: auth, first-run setup, workspaces, uploads, runs and analysis.
//
// The login view is static; the app, settings and preview DOM are cloned from <template> only when
// that view is active, so nothing from the signed-in shell exists in the document before login.

import { PipelineEditor } from "./pipeline.js";
import { closePreview, openPreview } from "./preview.js";

const login = {
  root: document.getElementById("login"),
  form: document.getElementById("login-form"),
  key: document.getElementById("login-key"),
  error: document.getElementById("login-error"),
  bootstrapForm: document.getElementById("bootstrap-form"),
  bootstrapName: document.getElementById("bootstrap-name"),
  bootstrapError: document.getElementById("bootstrap-error"),
  bootstrapKey: document.getElementById("bootstrap-key"),
  bootstrapKeyValue: document.getElementById("bootstrap-key-value"),
  bootstrapCopy: document.getElementById("bootstrap-copy"),
  bootstrapContinue: document.getElementById("bootstrap-continue"),
};

const app = {
  root: null,
  whoName: null,
  logout: null,
  version: null,
  newWs: null,
  settingsOpen: null,
  wsList: null,
  wsTitle: null,
  empty: null,
  workspace: null,
  fileInput: null,
  download: null,
  palette: null,
  pipelineList: null,
  run: null,
  cancel: null,
  runState: null,
  runProgress: null,
  log: null,
  pages: null,
  analysis: null,
};

const view = document.getElementById("view");
const templates = {
  app: document.getElementById("app-template"),
  settings: document.getElementById("settings-template"),
};
const toast = document.getElementById("toast");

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

let editor = null;
let toastTimer;

function notify(message) {
  toast.textContent = message;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toast.hidden = true;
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

function closeOverlays() {
  closePreview();
  document.getElementById("settings")?.remove();
}

function showLogin() {
  closeOverlays();
  state.eventSource?.close();
  state.eventSource = null;
  state.runId = null;
  state.me = null;
  state.current = null;
  view.replaceChildren();
  login.root.hidden = false;
  login.form.hidden = false;
  login.bootstrapForm.hidden = true;
  login.bootstrapKey.hidden = true;
  login.error.hidden = true;
  login.key.focus();
}

function showBootstrap() {
  closeOverlays();
  view.replaceChildren();
  login.root.hidden = false;
  login.form.hidden = true;
  login.bootstrapKey.hidden = true;
  login.bootstrapForm.hidden = false;
  login.bootstrapError.hidden = true;
  login.bootstrapName.focus();
}

function showBootstrapKey(key) {
  login.bootstrapForm.hidden = true;
  login.bootstrapKey.hidden = false;
  login.bootstrapKeyValue.textContent = key;
}

function cacheApp() {
  app.root = document.getElementById("app");
  app.whoName = document.getElementById("who-name");
  app.logout = document.getElementById("logout");
  app.version = document.getElementById("version");
  app.newWs = document.getElementById("new-ws");
  app.settingsOpen = document.getElementById("settings-open");
  app.wsList = document.getElementById("ws-list");
  app.wsTitle = document.getElementById("ws-title");
  app.empty = document.getElementById("empty");
  app.workspace = document.getElementById("workspace");
  app.fileInput = document.getElementById("file-input");
  app.download = document.getElementById("download");
  app.palette = document.getElementById("palette");
  app.pipelineList = document.getElementById("pipeline-list");
  app.run = document.getElementById("run");
  app.cancel = document.getElementById("cancel");
  app.runState = document.getElementById("run-state");
  app.runProgress = document.getElementById("run-progress");
  app.log = document.getElementById("log");
  app.pages = document.getElementById("pages");
  app.analysis = document.getElementById("analysis");
}

function mountApp() {
  view.replaceChildren(templates.app.content.cloneNode(true));
  cacheApp();
  editor = new PipelineEditor({
    palette: app.palette,
    list: app.pipelineList,
    onChange: (pipeline) => {
      if (state.current) localStorage.setItem(pipelineKey(state.current.id), JSON.stringify(pipeline));
    },
  });
  bindApp();
}

function bindApp() {
  app.logout.addEventListener("click", doLogout);
  app.newWs.addEventListener("click", doCreateWorkspace);
  app.settingsOpen.addEventListener("click", openSettings);
  app.fileInput.addEventListener("change", async () => {
    await uploadFiles([...app.fileInput.files]);
    app.fileInput.value = "";
  });
  app.pages.addEventListener("dragover", (event) => {
    event.preventDefault();
    app.pages.classList.add("drop");
  });
  app.pages.addEventListener("dragleave", () => app.pages.classList.remove("drop"));
  app.pages.addEventListener("drop", async (event) => {
    event.preventDefault();
    app.pages.classList.remove("drop");
    await uploadFiles([...event.dataTransfer.files]);
  });
  app.run.addEventListener("click", doRun);
  app.cancel.addEventListener("click", doCancel);

  for (const button of app.root.querySelectorAll(".seg button")) {
    button.addEventListener("click", () => {
      state.kind = button.dataset.kind;
      for (const peer of app.root.querySelectorAll(".seg button")) peer.classList.toggle("on", peer === button);
      renderPages();
      resetAnalysis();
    });
  }

  for (const button of app.root.querySelectorAll("[data-analysis]")) {
    button.addEventListener("click", () => runAnalysis(button.dataset.analysis));
  }
}

function showEmpty() {
  state.current = null;
  if (!app.empty) return;
  app.workspace.hidden = true;
  app.empty.hidden = false;
  app.wsTitle.textContent = "No workspace";
  app.download.removeAttribute("href");
  app.download.setAttribute("aria-disabled", "true");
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

function renderWorkspaces() {
  app.wsList.replaceChildren(
    ...state.workspaces.map((workspace) => {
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
    }),
  );
}

function updateDownload() {
  if (!app.download) return;
  if (!state.current) {
    app.download.removeAttribute("href");
    app.download.setAttribute("aria-disabled", "true");
    return;
  }
  app.download.href = `/api/ws/${state.current.id}/download`;
  app.download.setAttribute("aria-disabled", state.current.output?.length ? "false" : "true");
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
  openPreview({ workspace: state.current.id, kind: "output", name, before: upload?.name || null, title: name });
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
    app.pages.replaceChildren(note);
    return;
  }
  app.pages.replaceChildren(...cards);
}

function analysisNote(text) {
  const note = document.createElement("p");
  note.className = "muted";
  note.textContent = text;
  return note;
}

function resetAnalysis() {
  for (const button of app.root.querySelectorAll("[data-analysis]")) button.classList.remove("on");
  app.analysis.replaceChildren(analysisNote("Pick a report for the current folder."));
}

function renderAnalysis(kind, rows) {
  if (!rows.length) {
    const empty = {
      nongray: "Every page is grayscale.",
      broken: "No broken pages.",
      color: "No color pages.",
    }[kind];
    app.analysis.replaceChildren(analysisNote(empty || "No pages."));
    return;
  }
  if (kind !== "sizes") {
    const list = document.createElement("ul");
    for (const name of rows) {
      const item = document.createElement("li");
      item.textContent = name;
      list.append(item);
    }
    app.analysis.replaceChildren(list);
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
  app.analysis.replaceChildren(table);
}

async function runAnalysis(kind) {
  if (!state.current) return;
  if (kind === "color" && !state.color) {
    app.analysis.replaceChildren(analysisNote("Start the server with --color-model <pack.mclrpack> to enable this."));
    return;
  }
  for (const button of app.root.querySelectorAll("[data-analysis]")) {
    button.classList.toggle("on", button.dataset.analysis === kind);
  }
  app.analysis.replaceChildren(analysisNote("Running…"));
  try {
    const data = await api(`/api/ws/${state.current.id}/analyze?kind=${kind}&folder=${state.kind}`);
    renderAnalysis(kind, data.rows);
  } catch (error) {
    app.analysis.replaceChildren(analysisNote(error.message));
  }
}

function appendLine(message, level) {
  const line = document.createElement("span");
  if (level === "error") line.className = "err";
  else if (level === "warning") line.className = "warn";
  line.textContent = `[${level || "log"}] ${message}\n`;
  app.log.append(line);
  app.log.scrollTop = app.log.scrollHeight;
}

function finishRun(runId) {
  state.doneRuns.add(runId);
  state.eventSource?.close();
  state.eventSource = null;
  state.runId = null;
  app.cancel.hidden = true;
  app.runProgress.hidden = true;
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
      app.runProgress.hidden = false;
      if (typeof payload.total === "number" && payload.total > 0) {
        app.runProgress.max = payload.total;
        app.runProgress.value = payload.completed || 0;
      } else {
        app.runProgress.removeAttribute("value");
      }
      break;
    }
    case "error":
      appendLine(payload.message, "error");
      app.runState.textContent = "failed";
      app.cancel.hidden = true;
      break;
    case "state":
      app.runState.textContent = payload.state;
      break;
    case "done":
      app.runState.textContent = "done";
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
  app.log.textContent = "";
  app.cancel.hidden = false;
  app.runState.textContent = "queued";
  app.runProgress.hidden = true;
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
    app.cancel.hidden = false;
    app.runState.textContent = active.state;
    if (!state.eventSource) watchRun(active.id);
    return;
  }
  app.cancel.hidden = true;
  app.runState.textContent = runs[0]?.state || "Idle";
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
  app.empty.hidden = true;
  app.workspace.hidden = false;
  app.wsTitle.textContent = detail.name;
  for (const button of app.root.querySelectorAll(".seg button")) {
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
    app.runState.textContent = `Uploading ${done + 1}/${files.length}`;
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
  app.runState.textContent = "Idle";
  await refresh();
}

function openSettings() {
  document.getElementById("settings")?.remove();
  document.body.append(templates.settings.content.cloneNode(true));
  const root = document.getElementById("settings");
  const form = document.getElementById("settings-form");
  const fields = {
    error: document.getElementById("settings-error"),
    colorModel: document.getElementById("set-color-model"),
    colorFast: document.getElementById("set-color-fast"),
    colorThreads: document.getElementById("set-color-threads"),
    storage: document.getElementById("set-storage"),
    workspaces: document.getElementById("set-workspaces"),
    ttl: document.getElementById("set-ttl"),
  };
  const close = () => root.remove();
  document.getElementById("settings-close").addEventListener("click", close);
  root.addEventListener("click", (event) => {
    if (event.target === root) close();
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    fields.error.hidden = true;
    const body = {
      max_storage_gb: Number(fields.storage.value),
      max_workspaces: Number(fields.workspaces.value),
      ttl_hours: Number(fields.ttl.value),
      color_model: fields.colorModel.value.trim() || null,
      color_fast: fields.colorFast.checked,
      color_threads: Number(fields.colorThreads.value),
    };
    try {
      const data = await api("/api/settings", {
        method: "PUT",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
      });
      state.color = Boolean(data.color_model);
      const colorButton = app.root.querySelector('[data-analysis="color"]');
      colorButton.title = state.color ? "Classify pages with the goresan pack" : "Needs --color-model";
      close();
      notify("Settings saved.");
    } catch (error) {
      fields.error.textContent = error.message;
      fields.error.hidden = false;
    }
  });
  api("/api/settings")
    .then((data) => {
      fields.colorModel.value = data.color_model || "";
      fields.colorFast.checked = Boolean(data.color_fast);
      fields.colorThreads.value = String(data.color_threads);
      fields.storage.value = String(data.max_storage_gb);
      fields.workspaces.value = String(data.max_workspaces);
      fields.ttl.value = String(data.ttl_hours);
    })
    .catch((error) => {
      notify(error.message);
      close();
    });
}

async function doLogout() {
  try {
    await api("/api/logout", { method: "POST" });
  } catch {
    // the session is over either way
  }
  showLogin();
}

async function doCreateWorkspace() {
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
}

async function doRun() {
  if (!state.current) return;
  const actions = editor.toActions();
  if (!actions.length) {
    notify("Add at least one step first.");
    return;
  }
  app.run.disabled = true;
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
    app.run.disabled = false;
  }
}

async function doCancel() {
  if (!state.runId) return;
  try {
    await api(`/api/runs/${state.runId}/cancel`, { method: "POST" });
  } catch (error) {
    notify(error.message);
  }
}

async function enter() {
  login.root.hidden = true;
  closeOverlays();
  mountApp();
  app.empty.hidden = false;
  const [ops, listing, version] = await Promise.all([api("/api/ops"), api("/api/ws"), api("/api/version")]);
  state.ops = ops.ops;
  state.color = Boolean(ops.color);
  state.workspaces = listing.workspaces;
  editor.setOps(state.ops);
  const colorButton = app.root.querySelector('[data-analysis="color"]');
  colorButton.title = state.color ? "Classify pages with the goresan pack" : "Needs --color-model";
  app.whoName.textContent = state.me.name;
  app.version.textContent = `v${version.version}`;
  app.settingsOpen.hidden = !state.me.is_admin;
  renderWorkspaces();
  if (state.workspaces.length) {
    await selectWorkspace(state.workspaces[0].id);
  } else {
    showEmpty();
  }
}

login.form.addEventListener("submit", async (event) => {
  event.preventDefault();
  login.error.hidden = true;
  try {
    state.me = await api("/api/login", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ key: login.key.value }),
    });
    login.key.value = "";
    await enter();
  } catch (error) {
    login.error.textContent = error.message;
    login.error.hidden = false;
  }
});

login.bootstrapForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  login.bootstrapError.hidden = true;
  try {
    const payload = await api("/api/bootstrap", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ name: login.bootstrapName.value }),
    });
    state.me = { id: payload.id, name: payload.name, is_admin: true };
    showBootstrapKey(payload.key);
  } catch (error) {
    login.bootstrapError.textContent = error.message;
    login.bootstrapError.hidden = false;
  }
});

login.bootstrapCopy.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(login.bootstrapKeyValue.textContent);
    notify("Key copied.");
  } catch {
    notify("Could not copy the key.");
  }
});

login.bootstrapContinue.addEventListener("click", async () => {
  try {
    await enter();
  } catch (error) {
    notify(error.message);
  }
});

async function boot() {
  try {
    const status = await api("/api/bootstrap");
    if (status.needed) {
      showBootstrap();
      return;
    }
    state.me = await api("/api/me");
    await enter();
  } catch {
    showLogin();
  }
}

boot();
