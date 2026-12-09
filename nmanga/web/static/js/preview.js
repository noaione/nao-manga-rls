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

// The page the box is built around: the wipe always uses the output, a lone page uses its side.
function shown(state) {
  if (state.mode !== "slider" && state.side === "before" && state.bitmaps.before) return state.bitmaps.before;
  return state.bitmaps.after ?? state.bitmaps.before ?? null;
}

function fitZoom(ui, state) {
  const primary = shown(state);
  if (!primary) return 1;
  const box = stageBox(ui);
  const width = Math.max(64, box.width - STAGE_PAD * 2);
  const height = Math.max(64, box.height - STAGE_PAD * 2);
  return Math.min(1, width / primary.width, height / primary.height);
}

function zoomOf(ui, state) {
  return state.zoom ?? fitZoom(ui, state);
}

// Where the page sits when it is centred in the stage, before any panning.
function centred(ui, state, zoom) {
  const box = stageBox(ui);
  const primary = shown(state);
  return {
    x: (box.width - primary.width * zoom) / 2,
    y: (box.height - primary.height * zoom) / 2,
  };
}

function clampPan(ui, state, zoom) {
  const box = stageBox(ui);
  const primary = shown(state);
  const maxX = Math.max(0, (primary.width * zoom - box.width) / 2);
  const maxY = Math.max(0, (primary.height * zoom - box.height) / 2);
  state.pan.x = Math.min(maxX, Math.max(-maxX, state.pan.x));
  state.pan.y = Math.min(maxY, Math.max(-maxY, state.pan.y));
}

// The page in the box fills it exactly; the other side is letterboxed inside it for the wipe.
// Returns false when the modal has no layout yet, so the caller can try again on the next frame.
function applyView(ui, state) {
  const primary = shown(state);
  if (!primary) return false;
  const box = stageBox(ui);
  if (!box.width || !box.height) return false;
  const zoom = zoomOf(ui, state);
  clampPan(ui, state, zoom);
  const width = primary.width * zoom;
  const height = primary.height * zoom;
  const origin = centred(ui, state, zoom);
  ui.content.style.width = `${width}px`;
  ui.content.style.height = `${height}px`;
  ui.content.style.transform = `translate(${origin.x + state.pan.x}px, ${origin.y + state.pan.y}px)`;
  sizePane(ui.after, state.bitmaps.after, primary, width, height);
  sizePane(ui.before, state.bitmaps.before, primary, width, height);
  ui.zoom.textContent = `${Math.round(zoom * 100)}%`;
  ui.actualLabel.textContent = Math.abs(zoom - 1) < 0.001 ? "Fit" : "1:1";
  return true;
}

function sizePane(canvas, bitmap, primary, width, height) {
  if (!bitmap) return;
  if (bitmap === primary) {
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    return;
  }
  const scale = Math.min(width / bitmap.width, height / bitmap.height);
  canvas.style.width = `${bitmap.width * scale}px`;
  canvas.style.height = `${bitmap.height * scale}px`;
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
    const primary = shown(state);
    if (current?.state !== state || !primary) return;
    const zoom = zoomOf(ui, state);
    const density = (window.devicePixelRatio || 1) * (window.visualViewport?.scale || 1);
    state.painted = zoom;
    const [deviceWidth, deviceHeight] = cap(primary.width * zoom * density, primary.height * zoom * density);
    for (const pane of ["after", "before"]) {
      const bitmap = state.bitmaps[pane];
      if (!bitmap) continue;
      const scale = bitmap === primary ? 1 : Math.min(deviceWidth / bitmap.width, deviceHeight / bitmap.height);
      const [paneWidth, paneHeight] = cap(bitmap.width * scale, bitmap.height * scale);
      paint(pane, state.blobs[pane], paneWidth, paneHeight);
    }
  }, delay);
}

function render(ui, state, repaint = true, attempt = 0) {
  const placed = applyView(ui, state);
  applyReveal(ui, state);
  if (repaint) schedulePaint(ui, state);
  if (!placed && attempt < 8) {
    requestAnimationFrame(() => {
      if (current?.ui === ui) render(ui, state, repaint, attempt + 1);
    });
  }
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

async function fetchBlob(workspace, kind, page, volume = "", step = "") {
  const query = new URLSearchParams({ kind, page, volume, step });
  const response = await fetch(`/api/ws/${workspace}/file?${query}`, { credentials: "same-origin" });
  if (!response.ok) throw new Error(`cannot load ${page}`);
  return response.blob();
}

// HTMX can hand over the modal before it has a box; sizing the page against nothing leaves an
// unsized content box that paints at the stage's top-left, so wait for a real layout first.
function whenLaidOut(ui, run, attempt = 0) {
  const box = stageBox(ui);
  if ((box.width && box.height) || attempt > 300) {
    run();
    return;
  }
  requestAnimationFrame(() => {
    if (current?.ui === ui) whenLaidOut(ui, run, attempt + 1);
  });
}

// Paging to the next page keeps the zoom and the wipe where you had them.
let carry = null;

function pageTo(url) {
  const root = document.getElementById("preview");
  if (!root || !url) return;
  carry = current
    ? {
        zoom: current.state.zoom,
        reveal: current.state.reveal,
        side: current.state.side,
        mode: current.state.mode,
      }
    : null;
  const target = document.getElementById("modal");
  if (target) htmx.ajax("GET", url, { target: "#modal", swap: "innerHTML" });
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
  ui.swap.disabled = on;
  if (on) setSide(ui, state, "after");
}

function setSide(ui, state, side) {
  state.side = side;
  ui.root.classList.toggle("flipped", side === "before");
  ui.swapLabel.textContent = side === "after" ? "Input" : "Output";
  ui.swap.title = side === "after" ? "Show the input page (S)" : "Show the output page (S)";
  if (state.bitmaps.after || state.bitmaps.before) render(ui, state);
}

// The wipe lands where you are looking, which is not the page's middle once you zoom or pan.
function centreWiper(ui, state) {
  const box = stageBox(ui);
  const rect = ui.content.getBoundingClientRect();
  const ratio = rect.width ? (box.left + box.width / 2 - rect.left) / rect.width : 0.5;
  state.reveal = Math.min(1, Math.max(0, ratio));
  applyReveal(ui, state);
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
    name: root.dataset.label || root.dataset.page,
    page: root.dataset.page,
    volume: root.dataset.volume || "",
    step: root.dataset.step || "",
    previous: root.dataset.previous || "",
    following: root.dataset.next || "",
    before: root.dataset.before || null,
    mode: root.dataset.before ? "slider" : "single",
    zoom: null,
    pan: { x: 0, y: 0 },
    reveal: 0.5,
    side: "after",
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
    previous: root.querySelector("#preview-previous"),
    next: root.querySelector("#preview-next"),
    swap: root.querySelector("#preview-swap"),
    actual: root.querySelector("#preview-actual"),
    actualLabel: root.querySelector("#preview-actual .preview-label"),
    compareLabel: root.querySelector("#preview-compare .preview-label"),
    swapLabel: root.querySelector("#preview-swap .preview-label"),
    centre: root.querySelector("#preview-centre"),
    close: root.querySelector("#preview-close"),
    after: root.querySelector("#pane-after canvas"),
    before: root.querySelector("#pane-before canvas"),
    observer: null,
  };
  current = { ui, state, observer: null };
  document.documentElement.classList.add("preview-open");

  ui.compareLabel.textContent = state.before ? "Compare" : "No upload";
  ui.compare.disabled = !state.before;
  ui.swap.disabled = !state.before;
  setSide(ui, state, "after");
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
    if (current) centreWiper(current.ui, current.state);
  });
  ui.swap.addEventListener("click", () => {
    if (!current) return;
    const { ui: view, state: model } = current;
    if (!model.bitmaps.before) return;
    setSide(view, model, model.side === "after" ? "before" : "after");
  });
  ui.sources = [...root.querySelectorAll(".preview-source")];
  for (const chip of ui.sources) {
    chip.addEventListener("click", (event) => {
      event.preventDefault();
      if (!chip.classList.contains("on")) pageTo(chip.dataset.url);
    });
  }
  for (const entry of root.querySelectorAll(".strip-page")) {
    entry.addEventListener("click", (event) => {
      event.preventDefault();
      if (!entry.classList.contains("on")) pageTo(entry.dataset.url);
    });
  }
  ui.previous.addEventListener("click", () => pageTo(state.previous));
  ui.next.addEventListener("click", () => pageTo(state.following));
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
    if (current) centreWiper(current.ui, current.state);
  });

  whenLaidOut(ui, () => load(ui, state));
}

async function load(ui, state) {
  try {
    state.blobs.after = await fetchBlob(state.workspace, state.kind, state.page, state.volume, state.step);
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
      ui.compareLabel.textContent = "No upload";
    }
  }
  if (!current) return;
  if (carry) {
    state.zoom = carry.zoom;
    state.pan = { x: 0, y: 0 };
    state.reveal = carry.reveal;
    state.side = carry.side;
    setComparing(ui, state, carry.mode === "slider" && Boolean(state.bitmaps.before));
    carry = null;
  }
  ui.observer = new ResizeObserver(() => render(ui, state));
  current.observer = ui.observer;
  ui.observer.observe(ui.stage);
  state.pan = { x: 0, y: 0 };
  render(ui, state);
  requestAnimationFrame(() => render(ui, state));
  watchDensity();
}

export function initPreview() {
  document.addEventListener("htmx:afterSwap", () => bind());
  document.addEventListener("htmx:load", () => bind());
  // A last pass once the swap has settled, in case the first render found no layout.
  document.addEventListener("htmx:afterSettle", () => {
    if (current) render(current.ui, current.state, false);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      // Close even when the modal was inserted without a bound state, so it cannot trap the page.
      if (current) closePreview();
      document.querySelector("#preview")?.remove();
      document.documentElement.classList.remove("preview-open");
      return;
    }
    if (!current || event.ctrlKey || event.metaKey || event.altKey) return;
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
    } else if (event.key === "c" && state.bitmaps.before) {
      setComparing(ui, state, state.mode !== "slider");
    } else if (event.key === "C" && state.mode === "slider") {
      centreWiper(ui, state);
    } else if (event.key === "s" && state.bitmaps.before) {
      setComparing(ui, state, false);
      setSide(ui, state, state.side === "after" ? "before" : "after");
    } else if (event.key === "{" || event.key === "}") {
      const chips = [...document.querySelectorAll(".preview-source")];
      const index = chips.findIndex((chip) => chip.classList.contains("on"));
      const step = event.key === "{" ? -1 : 1;
      const target = chips[index + step];
      if (target) pageTo(target.dataset.url);
    } else if (event.key === "[" || event.key === "ArrowLeft") {
      pageTo(state.previous);
    } else if (event.key === "]" || event.key === "ArrowRight") {
      pageTo(state.following);
    }
  });
}
