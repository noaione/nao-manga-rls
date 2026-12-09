// Device-pixel-correct preview with zoom, panning and a draggable comparison line.

import { notify } from "./core.js";

const MAX_PIXELS = 16_000_000;
const STAGE_PAD = 16;
const PAINT_DELAY = 90;
const MAX_ZOOM = 8;
const WHEEL_STEP = 0.0025;
const ZOOM_STEP = 1.25;

let current = null;
let resizeWorker;
let workerFailed = false;
let densityQuery;

function onResize(event) {
  const { token, pane, bitmap } = event.data;
  if (!current || token !== current.state.tokens[pane] || !bitmap) return;
  draw(current.ui[pane], bitmap);
}

function worker() {
  if (resizeWorker !== undefined) return resizeWorker;
  if (workerFailed || typeof Worker !== "function") {
    resizeWorker = null;
    return null;
  }
  try {
    resizeWorker = new Worker("/static/js/preview-worker.js");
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
  const token = (current.state.tokens[pane] += 1);
  const active = worker();
  if (active) {
    const key = `${current.state.name}:${pane}`;
    active.postMessage({ token, pane, key, blob, width: deviceWidth, height: deviceHeight });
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
      draw(current.ui[pane], bitmap);
    })
    .catch(() => {});
}

function stageBox(ui) {
  return ui.stage.getBoundingClientRect();
}

function fitZoom(ui, state) {
  const after = state.bitmaps.after;
  if (!after) return 1;
  const box = stageBox(ui);
  const width = Math.max(64, box.width - STAGE_PAD * 2);
  const height = Math.max(64, box.height - STAGE_PAD * 2);
  return Math.min(1, width / after.width, height / after.height);
}

function zoomOf(ui, state) {
  return state.zoom ?? fitZoom(ui, state);
}

// Where the page sits when it is centred in the stage, before any panning.
function centred(ui, state, zoom) {
  const box = stageBox(ui);
  return {
    x: (box.width - state.bitmaps.after.width * zoom) / 2,
    y: (box.height - state.bitmaps.after.height * zoom) / 2,
  };
}

function clampPan(ui, state, zoom) {
  const box = stageBox(ui);
  const maxX = Math.max(0, (state.bitmaps.after.width * zoom - box.width) / 2);
  const maxY = Math.max(0, (state.bitmaps.after.height * zoom - box.height) / 2);
  state.pan.x = Math.min(maxX, Math.max(-maxX, state.pan.x));
  state.pan.y = Math.min(maxY, Math.max(-maxY, state.pan.y));
}

function applyView(ui, state) {
  const after = state.bitmaps.after;
  if (!after) return;
  const zoom = zoomOf(ui, state);
  clampPan(ui, state, zoom);
  const width = after.width * zoom;
  const height = after.height * zoom;
  const origin = centred(ui, state, zoom);
  ui.content.style.width = `${width}px`;
  ui.content.style.height = `${height}px`;
  ui.content.style.transform = `translate(${origin.x + state.pan.x}px, ${origin.y + state.pan.y}px)`;
  ui.after.style.width = `${width}px`;
  ui.after.style.height = `${height}px`;
  if (state.bitmaps.before) {
    const before = state.bitmaps.before;
    const fit = Math.min(width / before.width, height / before.height);
    ui.before.style.width = `${before.width * fit}px`;
    ui.before.style.height = `${before.height * fit}px`;
  }
  ui.zoom.textContent = `${Math.round(zoom * 100)}%`;
  ui.actual.textContent = Math.abs(zoom - 1) < 0.001 ? "Fit" : "1:1";
}

function applyReveal(ui, state) {
  ui.content.style.setProperty("--reveal", `${state.reveal * 100}%`);
}

// Repainting decodes and resamples the page, so it waits for a zoom gesture to settle; the
// canvas is stretched by CSS in the meantime.
function schedulePaint(ui, state) {
  clearTimeout(state.paintTimer);
  const delay = state.painted == null ? 0 : PAINT_DELAY;
  state.paintTimer = setTimeout(() => {
    if (current?.state !== state || !state.bitmaps.after) return;
    const zoom = zoomOf(ui, state);
    const density = (window.devicePixelRatio || 1) * (window.visualViewport?.scale || 1);
    state.painted = zoom;
    const [deviceWidth, deviceHeight] = cap(
      state.bitmaps.after.width * zoom * density,
      state.bitmaps.after.height * zoom * density,
    );
    paint("after", state.blobs.after, deviceWidth, deviceHeight);
    if (state.bitmaps.before) {
      const before = state.bitmaps.before;
      const fit = Math.min(deviceWidth / before.width, deviceHeight / before.height);
      const [beforeWidth, beforeHeight] = cap(before.width * fit, before.height * fit);
      paint("before", state.blobs.before, beforeWidth, beforeHeight);
    }
  }, delay);
}

function render(ui, state, repaint = true) {
  applyView(ui, state);
  applyReveal(ui, state);
  if (repaint) schedulePaint(ui, state);
}

function zoomAbout(ui, state, point, factor) {
  const before = zoomOf(ui, state);
  const fit = fitZoom(ui, state);
  const zoom = Math.min(MAX_ZOOM, Math.max(fit, before * factor));
  if (Math.abs(zoom - before) < 0.0001) return;
  const origin = centred(ui, state, before);
  const imageX = (point.x - origin.x - state.pan.x) / before;
  const imageY = (point.y - origin.y - state.pan.y) / before;
  state.zoom = Math.abs(zoom - fit) < 0.0001 ? null : zoom;
  const next = centred(ui, state, zoom);
  state.pan.x = point.x - imageX * zoom - next.x;
  state.pan.y = point.y - imageY * zoom - next.y;
  render(ui, state);
}

function zoomCentre(ui, state, factor) {
  const box = stageBox(ui);
  zoomAbout(ui, state, { x: box.width / 2, y: box.height / 2 }, factor);
}

function resetView(ui, state) {
  state.zoom = null;
  state.pan = { x: 0, y: 0 };
  render(ui, state);
}

function onDensityChange() {
  watchDensity();
  if (current) schedulePaint(current.ui, current.state);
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
    const { ui, state } = current;
    clearTimeout(state.paintTimer);
    state.tokens.after += 1;
    state.tokens.before += 1;
    state.bitmaps.after?.close?.();
    state.bitmaps.before?.close?.();
    ui.observer?.disconnect();
    worker()?.postMessage({ clear: true });
    ui.root.remove();
    current = null;
  }
  document.documentElement.classList.remove("preview-open");
  densityQuery?.removeEventListener("change", onDensityChange);
  densityQuery = undefined;
}

function setComparing(ui, state, on) {
  state.mode = on ? "slider" : "single";
  ui.root.classList.toggle("comparing", on);
  ui.wiper.hidden = !on;
  ui.centre.disabled = !on;
}

function bind() {
  const root = document.getElementById("preview");
  if (!root) {
    // A swap can drop the modal without running the close path; never leave the page locked.
    if (current) closePreview();
    document.documentElement.classList.remove("preview-open");
    return;
  }
  if (root.dataset.ready === "1") return;
  root.dataset.ready = "1";
  const state = {
    workspace: root.dataset.workspace,
    kind: root.dataset.kind,
    name: root.dataset.name,
    volume: root.dataset.volume || "",
    before: root.dataset.before || null,
    mode: root.dataset.before ? "slider" : "single",
    zoom: null,
    pan: { x: 0, y: 0 },
    reveal: 0.5,
    painted: null,
    paintTimer: 0,
    blobs: {},
    bitmaps: {},
    tokens: { after: 0, before: 0 },
  };
  const ui = {
    root,
    stage: root.querySelector("#preview-stage"),
    content: root.querySelector("#preview-content"),
    wiper: root.querySelector("#preview-wiper"),
    zoom: root.querySelector("#preview-zoom"),
    zoomIn: root.querySelector("#preview-zoom-in"),
    zoomOut: root.querySelector("#preview-zoom-out"),
    fit: root.querySelector("#preview-fit"),
    compare: root.querySelector("#preview-compare"),
    actual: root.querySelector("#preview-actual"),
    centre: root.querySelector("#preview-centre"),
    close: root.querySelector("#preview-close"),
    after: root.querySelector("#pane-after canvas"),
    before: root.querySelector("#pane-before canvas"),
    observer: null,
  };
  current = { ui, state, observer: null };
  document.documentElement.classList.add("preview-open");

  ui.compare.textContent = state.before ? "Compare" : "No upload";
  ui.compare.disabled = !state.before;
  setComparing(ui, state, Boolean(state.before));

  ui.compare.addEventListener("click", () => {
    if (!current?.state.bitmaps.before) return;
    const { ui: view, state: model } = current;
    setComparing(view, model, model.mode !== "slider");
    applyReveal(view, model);
  });
  ui.zoomIn.addEventListener("click", () => current && zoomCentre(current.ui, current.state, ZOOM_STEP));
  ui.zoomOut.addEventListener("click", () => current && zoomCentre(current.ui, current.state, 1 / ZOOM_STEP));
  ui.fit.addEventListener("click", () => current && resetView(current.ui, current.state));
  ui.actual.addEventListener("click", () => {
    if (!current) return;
    const { ui: view, state: model } = current;
    if (Math.abs(zoomOf(view, model) - 1) < 0.001) {
      resetView(view, model);
      return;
    }
    const box = stageBox(view);
    zoomAbout(view, model, { x: box.width / 2, y: box.height / 2 }, 1 / zoomOf(view, model));
  });
  ui.centre.addEventListener("click", () => {
    if (!current) return;
    current.state.reveal = 0.5;
    applyReveal(current.ui, current.state);
  });
  ui.close.addEventListener("click", closePreview);

  ui.stage.addEventListener(
    "wheel",
    (event) => {
      if (!current?.state.bitmaps.after) return;
      event.preventDefault();
      const box = stageBox(current.ui);
      const point = { x: event.clientX - box.left, y: event.clientY - box.top };
      zoomAbout(current.ui, current.state, point, Math.exp(-event.deltaY * WHEEL_STEP));
    },
    { passive: false },
  );

  let drag = null;
  ui.stage.addEventListener("pointerdown", (event) => {
    if (!current || !current.state.bitmaps.after || event.button !== 0) return;
    const { ui: view, state: model } = current;
    if (event.target.closest("#preview-wiper")) {
      drag = { kind: "wiper", pointer: event.pointerId };
      ui.wiper.setPointerCapture(event.pointerId);
      return;
    }
    drag = { kind: "pan", pointer: event.pointerId, x: event.clientX, y: event.clientY };
    ui.stage.setPointerCapture(event.pointerId);
    ui.stage.classList.add("panning");
  });
  ui.stage.addEventListener("pointermove", (event) => {
    if (!drag || !current?.state.bitmaps.after) return;
    const { ui: view, state: model } = current;
    if (drag.kind === "wiper") {
      const rect = view.content.getBoundingClientRect();
      const ratio = rect.width ? (event.clientX - rect.left) / rect.width : 0.5;
      model.reveal = Math.min(1, Math.max(0, ratio));
      applyReveal(view, model);
      return;
    }
    model.pan.x += event.clientX - drag.x;
    model.pan.y += event.clientY - drag.y;
    drag.x = event.clientX;
    drag.y = event.clientY;
    applyView(view, model);
  });
  const endDrag = () => {
    if (!drag) return;
    drag = null;
    ui.stage.classList.remove("panning");
  };
  ui.stage.addEventListener("pointerup", endDrag);
  ui.stage.addEventListener("pointercancel", endDrag);

  // Double-clicking the line is the quickest way back to a centred wipe.
  ui.wiper.addEventListener("dblclick", (event) => {
    event.preventDefault();
    if (!current) return;
    current.state.reveal = 0.5;
    applyReveal(current.ui, current.state);
  });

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
      setComparing(ui, state, false);
      ui.compare.disabled = true;
      ui.compare.textContent = "No upload";
    }
  }
  if (!current) return;
  ui.observer = new ResizeObserver(() => render(ui, state));
  current.observer = ui.observer;
  ui.observer.observe(ui.stage);
  state.pan = { x: 0, y: 0 };
  render(ui, state);
  watchDensity();
}

export function initPreview() {
  document.addEventListener("htmx:afterSwap", () => bind());
  document.addEventListener("htmx:load", () => bind());
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      // Close even when the modal was inserted without a bound state, so it cannot trap the page.
      if (current) closePreview();
      document.querySelector("#preview")?.remove();
      document.documentElement.classList.remove("preview-open");
      return;
    }
    if (!current) return;
    const { ui, state } = current;
    if (event.key === "+" || event.key === "=") {
      zoomCentre(ui, state, ZOOM_STEP);
    } else if (event.key === "-") {
      zoomCentre(ui, state, 1 / ZOOM_STEP);
    } else if (event.key === "0") {
      resetView(ui, state);
    } else if (event.key === "1") {
      const box = stageBox(ui);
      zoomAbout(ui, state, { x: box.width / 2, y: box.height / 2 }, 1 / zoomOf(ui, state));
    }
  });
}
