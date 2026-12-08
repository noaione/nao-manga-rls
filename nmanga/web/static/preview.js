// Device-pixel-correct page preview with a before/after slider.

const root = document.getElementById("preview");
const stage = document.getElementById("preview-stage");
const titleEl = document.getElementById("preview-title");
const compareBtn = document.getElementById("preview-compare");
const actualBtn = document.getElementById("preview-actual");
const closeBtn = document.getElementById("preview-close");
const divider = document.getElementById("preview-divider");
const afterCanvas = document.querySelector("#pane-after canvas");
const beforeCanvas = document.querySelector("#pane-before canvas");
const toast = document.getElementById("toast");

const MAX_PIXELS = 16_000_000;
let toastTimer;
let state = null;
let resizeWorker;
let workerFailed = false;
let observer;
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

function onResize(event) {
  const { token, pane, bitmap } = event.data;
  if (!state || token !== state.tokens[pane] || !bitmap) return;
  draw(pane === "after" ? afterCanvas : beforeCanvas, bitmap);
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
  const canvas = pane === "after" ? afterCanvas : beforeCanvas;
  const density = state.density;
  canvas.style.width = `${deviceWidth / density}px`;
  canvas.style.height = `${deviceHeight / density}px`;
  const token = (state.tokens[pane] += 1);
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
      if (!state || state.tokens[pane] !== token) {
        bitmap.close?.();
        return;
      }
      draw(canvas, bitmap);
    })
    .catch(() => {});
}

function layout() {
  if (!state?.bitmaps.after) return;
  const density = (window.devicePixelRatio || 1) * (window.visualViewport?.scale || 1);
  const box = stage.getBoundingClientRect();
  const availableWidth = Math.max(64, box.width - 24);
  const availableHeight = Math.max(64, box.height - 24);
  const after = state.bitmaps.after;
  const fit = Math.min(1, (availableWidth * density) / after.width, (availableHeight * density) / after.height);
  const scale = state.zoom === null ? fit : state.zoom * density;
  const [deviceWidth, deviceHeight] = cap(after.width * scale, after.height * scale);
  state.density = density;
  paint("after", state.blobs.after, deviceWidth, deviceHeight);
  if (state.bitmaps.before) {
    const before = state.bitmaps.before;
    const fitBefore = Math.min(deviceWidth / before.width, deviceHeight / before.height);
    const [beforeWidth, beforeHeight] = cap(before.width * fitBefore, before.height * fitBefore);
    paint("before", state.blobs.before, beforeWidth, beforeHeight);
  }
  stage.style.setProperty("--reveal", `${divider.value}%`);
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

async function fetchBlob(workspace, kind, name) {
  const response = await fetch(
    `/api/ws/${workspace}/file?kind=${kind}&name=${encodeURIComponent(name)}`,
    { credentials: "same-origin" },
  );
  if (!response.ok) throw new Error(`cannot load ${name}`);
  return response.blob();
}

function setMode(mode) {
  if (!state) return;
  state.mode = mode;
  root.classList.toggle("comparing", mode === "slider");
  divider.hidden = mode !== "slider";
  layout();
}

function close() {
  if (!state) return;
  state.tokens.after += 1;
  state.tokens.before += 1;
  state.bitmaps.after?.close?.();
  state.bitmaps.before?.close?.();
  state = null;
  observer?.disconnect();
  observer = undefined;
  root.hidden = true;
}

export async function openPreview({ workspace, kind, name, before, title }) {
  close();
  state = {
    workspace,
    mode: before ? "slider" : "single",
    zoom: null,
    density: 1,
    blobs: {},
    bitmaps: {},
    tokens: { after: 0, before: 0 },
  };
  root.hidden = false;
  root.classList.toggle("comparing", Boolean(before));
  titleEl.textContent = title;
  compareBtn.disabled = !before;
  compareBtn.textContent = before ? "Compare" : "No upload";
  actualBtn.textContent = "1:1";
  divider.value = "50";
  divider.hidden = !before;
  stage.style.setProperty("--reveal", "50%");

  try {
    state.blobs.after = await fetchBlob(workspace, kind, name);
    state.bitmaps.after = await createImageBitmap(state.blobs.after);
  } catch {
    notify("Could not load this page.");
  }

  if (before) {
    try {
      state.blobs.before = await fetchBlob(workspace, "upload", before);
      state.bitmaps.before = await createImageBitmap(state.blobs.before);
    } catch {
      state.mode = "single";
      root.classList.remove("comparing");
      compareBtn.disabled = true;
      compareBtn.textContent = "No upload";
      divider.hidden = true;
    }
  }

  observer = new ResizeObserver(() => schedule());
  observer.observe(stage);
  watchDensity();
  schedule();
}

compareBtn.addEventListener("click", () => {
  if (!state?.bitmaps.before) return;
  setMode(state.mode === "slider" ? "single" : "slider");
});

actualBtn.addEventListener("click", () => {
  if (!state) return;
  state.zoom = state.zoom === null ? 1 : null;
  actualBtn.textContent = state.zoom === null ? "1:1" : "Fit";
  layout();
});

closeBtn.addEventListener("click", close);

divider.addEventListener("input", () => {
  stage.style.setProperty("--reveal", `${divider.value}%`);
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !root.hidden) close();
});
