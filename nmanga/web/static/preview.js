// Device-pixel-correct preview for the HTMX-swapped #preview modal.

const MAX_PIXELS = 16_000_000;
const toast = document.getElementById("toast");

let current = null;
let toastTimer;
let resizeWorker;
let workerFailed = false;
let densityQuery;
let frame = 0;

function notify(message) {
  toast.textContent = message;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toast.hidden = true;
  }, 4000);
}

function schedule() {
  if (frame) return;
  frame = requestAnimationFrame(() => {
    frame = 0;
    layout();
  });
}

function canvasFor(pane) {
  return pane === "after" ? current.ui.after : current.ui.before;
}

function onResize(event) {
  const { token, pane, bitmap } = event.data;
  if (!current || token !== current.state.tokens[pane] || !bitmap) return;
  draw(canvasFor(pane), bitmap);
}

function worker() {
  if (resizeWorker !== undefined) return resizeWorker;
  if (workerFailed || typeof Worker !== "function") {
    resizeWorker = null;
    return null;
  }
  try {
    resizeWorker = new Worker("/static/preview-resize.js");
    resizeWorker.onmessage = onResize;
    resizeWorker.onerror = () => {
      workerFailed = true;
      resizeWorker = null;
    };
  } catch {
    workerFailed = true;
    resizeWorker = null;
  }
  return resizeWorker;
}

function draw(canvas, bitmap) {
  canvas.width = bitmap.width;
  canvas.height = bitmap.height;
  canvas.getContext("2d").drawImage(bitmap, 0, 0);
  bitmap.close?.();
}

function cap(width, height) {
  if (width * height <= MAX_PIXELS) return [Math.max(1, Math.round(width)), Math.max(1, Math.round(height))];
  const scale = Math.sqrt(MAX_PIXELS / (width * height));
  return [Math.max(1, Math.round(width * scale)), Math.max(1, Math.round(height * scale))];
}

function paint(pane, blob, deviceWidth, deviceHeight) {
  const canvas = canvasFor(pane);
  const density = current.state.density;
  canvas.style.width = `${deviceWidth / density}px`;
  canvas.style.height = `${deviceHeight / density}px`;
  const token = (current.state.tokens[pane] += 1);
  const active = worker();
  if (active) {
    active.postMessage({ token, pane, blob, width: deviceWidth, height: deviceHeight });
    return;
  }
  createImageBitmap(blob, {
    resizeWidth: deviceWidth,
    resizeHeight: deviceHeight,
    resizeQuality: "high",
  })
    .then((bitmap) => {
      if (!current || current.state.tokens[pane] !== token) {
        bitmap.close?.();
        return;
      }
      draw(canvas, bitmap);
    })
    .catch(() => {});
}

function layout() {
  if (!current?.state.bitmaps.after) return;
  const state = current.state;
  const ui = current.ui;
  const density = (window.devicePixelRatio || 1) * (window.visualViewport?.scale || 1);
  const box = ui.stage.getBoundingClientRect();
  const availableWidth = Math.max(64, box.width - 24);
  const availableHeight = Math.max(64, box.height - 24);
  const after = state.bitmaps.after;
  const fit = Math.min(1, (availableWidth * density) / after.width, (availableHeight * density) / after.height);
  const scale = state.zoom === null ? fit : state.zoom * density;
  const [deviceWidth, deviceHeight] = cap(after.width * scale, after.height * scale);
  state.density = density;
  // The content box carries the page size, so the stage can scroll when zoomed past the viewport.
  ui.content.style.width = `${deviceWidth / density}px`;
  ui.content.style.height = `${deviceHeight / density}px`;
  paint("after", state.blobs.after, deviceWidth, deviceHeight);
  if (state.bitmaps.before) {
    const before = state.bitmaps.before;
    const fitBefore = Math.min(deviceWidth / before.width, deviceHeight / before.height);
    const [beforeWidth, beforeHeight] = cap(before.width * fitBefore, before.height * fitBefore);
    paint("before", state.blobs.before, beforeWidth, beforeHeight);
  }
  ui.stage.style.setProperty("--reveal", `${ui.divider.value}%`);
}

function onDensityChange() {
  watchDensity();
  schedule();
}

function watchDensity() {
  densityQuery?.removeEventListener("change", onDensityChange);
  densityQuery = window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
  densityQuery.addEventListener("change", onDensityChange);
}

async function fetchBlob(workspace, kind, name, volume = "") {
  const query = new URLSearchParams({ kind, name, volume });
  const response = await fetch(`/api/ws/${workspace}/file?${query}`, { credentials: "same-origin" });
  if (!response.ok) throw new Error(`cannot load ${name}`);
  return response.blob();
}

function closePreview() {
  if (current) {
    current.state.tokens.after += 1;
    current.state.tokens.before += 1;
    current.state.bitmaps.after?.close?.();
    current.state.bitmaps.before?.close?.();
    current.observer?.disconnect();
    current.ui.root.remove();
    current = null;
  }
  densityQuery?.removeEventListener("change", onDensityChange);
  densityQuery = undefined;
}

function bind() {
  const root = document.getElementById("preview");
  if (!root || root.dataset.ready === "1") return;
  root.dataset.ready = "1";
  const state = {
    workspace: root.dataset.workspace,
    kind: root.dataset.kind,
    name: root.dataset.name,
    volume: root.dataset.volume || "",
    before: root.dataset.before || null,
    mode: root.dataset.before ? "slider" : "single",
    zoom: null,
    density: 1,
    blobs: {},
    bitmaps: {},
    tokens: { after: 0, before: 0 },
  };
  const ui = {
    root,
    stage: root.querySelector("#preview-stage"),
    content: root.querySelector("#preview-content"),
    compare: root.querySelector("#preview-compare"),
    actual: root.querySelector("#preview-actual"),
    close: root.querySelector("#preview-close"),
    divider: root.querySelector("#preview-divider"),
    after: root.querySelector("#pane-after canvas"),
    before: root.querySelector("#pane-before canvas"),
    observer: null,
  };
  current = { ui, state, observer: null };
  root.classList.toggle("comparing", Boolean(state.before));
  ui.compare.disabled = !state.before;
  ui.compare.textContent = state.before ? "Compare" : "No upload";
  ui.actual.textContent = "1:1";
  ui.divider.value = "50";
  ui.divider.hidden = !state.before;
  ui.stage.style.setProperty("--reveal", "50%");

  ui.compare.addEventListener("click", () => {
    if (!current?.state.bitmaps.before) return;
    current.state.mode = current.state.mode === "slider" ? "single" : "slider";
    ui.root.classList.toggle("comparing", current.state.mode === "slider");
    ui.divider.hidden = current.state.mode !== "slider";
    layout();
  });
  ui.actual.addEventListener("click", () => {
    if (!current) return;
    current.state.zoom = current.state.zoom === null ? 1 : null;
    ui.actual.textContent = current.state.zoom === null ? "1:1" : "Fit";
    layout();
  });
  ui.close.addEventListener("click", closePreview);
  ui.divider.addEventListener("input", () => {
    ui.stage.style.setProperty("--reveal", `${ui.divider.value}%`);
  });

  // Drag anywhere on the stage to pan, once the page is larger than the viewport.
  let pan = null;
  ui.stage.addEventListener("pointerdown", (event) => {
    if (event.target === ui.divider || event.button !== 0) return;
    pan = { x: event.clientX, y: event.clientY, left: ui.stage.scrollLeft, top: ui.stage.scrollTop };
    ui.stage.setPointerCapture(event.pointerId);
    ui.stage.classList.add("panning");
  });
  ui.stage.addEventListener("pointermove", (event) => {
    if (!pan) return;
    ui.stage.scrollLeft = pan.left - (event.clientX - pan.x);
    ui.stage.scrollTop = pan.top - (event.clientY - pan.y);
  });
  const endPan = () => {
    pan = null;
    ui.stage.classList.remove("panning");
  };
  ui.stage.addEventListener("pointerup", endPan);
  ui.stage.addEventListener("pointercancel", endPan);

  load(ui, state);
}

async function load(ui, state) {
  try {
    state.blobs.after = await fetchBlob(state.workspace, state.kind, state.name, state.volume);
    state.bitmaps.after = await createImageBitmap(state.blobs.after);
  } catch {
    notify("Could not load this page.");
  }
  if (!current) return;
  if (state.before) {
    try {
      state.blobs.before = await fetchBlob(state.workspace, "upload", state.before, state.volume);
      state.bitmaps.before = await createImageBitmap(state.blobs.before);
    } catch {
      state.mode = "single";
      ui.root.classList.remove("comparing");
      ui.compare.disabled = true;
      ui.compare.textContent = "No upload";
      ui.divider.hidden = true;
    }
  }
  if (!current) return;
  ui.observer = new ResizeObserver(() => schedule());
  current.observer = ui.observer;
  ui.observer.observe(ui.stage);
  watchDensity();
  schedule();
}

document.addEventListener("htmx:afterSwap", () => bind());
document.addEventListener("htmx:load", () => bind());

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && current) closePreview();
});

document.addEventListener("click", async (event) => {
  const button = event.target.closest?.("[data-copy]");
  if (!button) return;
  try {
    await navigator.clipboard.writeText(button.dataset.copy);
    notify("Key copied.");
  } catch {
    notify("Could not copy the key.");
  }
});
