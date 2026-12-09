// Shell behaviour: drop-to-upload, and the node canvas (pan, zoom, drag, wires).

const toast = document.getElementById("toast");
const SVG_NS = "http://www.w3.org/2000/svg";
const MIN_ZOOM = 0.2;
const MAX_ZOOM = 2.5;

let toastTimer;

function notify(message) {
  toast.textContent = message;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toast.hidden = true;
  }, 4000);
}

// ---- pages: drop files onto the grid ----------------------------------------

function refreshPages() {
  const pages = document.getElementById("pages");
  const url = pages?.getAttribute("hx-get");
  if (url) htmx.ajax("GET", url, { target: "#pages", swap: "outerHTML" });
}

async function uploadFiles(url, files) {
  const form = new FormData();
  for (const file of files) form.append("file", file, file.name);
  try {
    const response = await fetch(url, {
      method: "POST",
      credentials: "same-origin",
      headers: { "X-Nmanga": "1" },
      body: form,
    });
    if (!response.ok) {
      const detail = await response.json().catch(() => null);
      notify(detail?.detail || `Upload failed (${response.status})`);
      return;
    }
    refreshPages();
  } catch (error) {
    notify(error.message);
  }
}

document.addEventListener("dragover", (event) => {
  if (event.dataTransfer?.types?.includes("Files") && event.target.closest?.("#pages-panel")) {
    event.preventDefault();
  }
});

document.addEventListener("drop", (event) => {
  const files = event.dataTransfer?.files ?? [];
  const panel = event.target.closest?.("#pages-panel");
  if (!files.length || !panel) return;
  event.preventDefault();
  const url = panel.dataset.upload;
  if (url) uploadFiles(url, [...files]);
});

// ---- canvas: view state -----------------------------------------------------

const view = { x: 0, y: 0, z: 1 };
let viewKey = null;
let fitted = false;

function parts() {
  const viewport = document.getElementById("graph-viewport");
  const world = document.getElementById("graph-world");
  const svg = document.getElementById("graph-wires");
  const data = document.getElementById("graph-edges");
  if (!viewport || !world || !svg) return null;
  return { viewport, world, svg, data, workspace: viewport.dataset.ws };
}

function applyView() {
  const p = parts();
  if (!p) return;
  p.world.style.transform = `translate(${view.x}px, ${view.y}px) scale(${view.z})`;
  p.viewport.style.backgroundPosition = `${view.x}px ${view.y}px`;
  p.viewport.style.backgroundSize = `${20 * view.z}px ${20 * view.z}px`;
  const label = document.getElementById("graph-zoom-label");
  if (label) label.textContent = `${Math.round(view.z * 100)}%`;
  if (viewKey) localStorage.setItem(viewKey, JSON.stringify(view));
}

function clampZoom(value) {
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, value));
}

function saveView() {
  if (viewKey) localStorage.setItem(viewKey, JSON.stringify(view));
}

function zoomAt(clientX, clientY, factor) {
  const p = parts();
  if (!p) return;
  const rect = p.viewport.getBoundingClientRect();
  const worldX = (clientX - rect.left - view.x) / view.z;
  const worldY = (clientY - rect.top - view.y) / view.z;
  view.z = clampZoom(view.z * factor);
  view.x = clientX - rect.left - worldX * view.z;
  view.y = clientY - rect.top - worldY * view.z;
  applyView();
  saveView();
}

function zoomCentre(factor) {
  const p = parts();
  if (!p) return;
  const rect = p.viewport.getBoundingClientRect();
  zoomAt(rect.left + rect.width / 2, rect.top + rect.height / 2, factor);
}

function fit() {
  const p = parts();
  if (!p) return;
  const nodes = [...p.world.querySelectorAll(".gnode")];
  if (!nodes.length) return;
  let left = Infinity;
  let top = Infinity;
  let right = -Infinity;
  let bottom = -Infinity;
  for (const node of nodes) {
    left = Math.min(left, node.offsetLeft);
    top = Math.min(top, node.offsetTop);
    right = Math.max(right, node.offsetLeft + node.offsetWidth);
    bottom = Math.max(bottom, node.offsetTop + node.offsetHeight);
  }
  const pad = 40;
  const rect = p.viewport.getBoundingClientRect();
  const scale = Math.min(
    MAX_ZOOM,
    Math.max(MIN_ZOOM, Math.min((rect.width - pad * 2) / (right - left), (rect.height - pad * 2) / (bottom - top), 1)),
  );
  view.z = scale;
  view.x = (rect.width - (right - left) * scale) / 2 - left * scale;
  view.y = (rect.height - (bottom - top) * scale) / 2 - top * scale;
  applyView();
  saveView();
}

// ---- canvas: wires ----------------------------------------------------------

function edgeList() {
  const p = parts();
  if (!p?.data) return [];
  try {
    return JSON.parse(p.data.textContent || "[]");
  } catch {
    return [];
  }
}

function outAnchor(node, port) {
  return {
    x: node.offsetLeft + node.offsetWidth,
    y: node.offsetTop + 28 + Number(port || 0) * 18,
  };
}

function inAnchor(node, port) {
  return {
    x: node.offsetLeft,
    y: node.offsetTop + 28 + Number(port || 0) * 18,
  };
}

function curve(from, to) {
  const bend = Math.max(30, Math.abs(to.x - from.x) / 2);
  return `M${from.x},${from.y} C${from.x + bend},${from.y} ${to.x - bend},${to.y} ${to.x},${to.y}`;
}

function drawWires() {
  const p = parts();
  if (!p) return;
  const nodes = new Map([...p.world.querySelectorAll("[data-node]")].map((el) => [el.dataset.node, el]));
  const paths = [];
  for (const edge of edgeList()) {
    const source = nodes.get(edge.src);
    const target = nodes.get(edge.dst);
    if (!source || !target) continue;
    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute("d", curve(outAnchor(source, edge.src_port), inAnchor(target, edge.dst_port)));
    paths.push(path);
  }
  p.svg.replaceChildren(...paths);
}

function clientToWorld(event) {
  const p = parts();
  if (!p) return { x: 0, y: 0 };
  const rect = p.viewport.getBoundingClientRect();
  return {
    x: (event.clientX - rect.left - view.x) / view.z,
    y: (event.clientY - rect.top - view.y) / view.z,
  };
}

// ---- canvas: panning --------------------------------------------------------

let pan = null;

document.addEventListener("pointerdown", (event) => {
  const p = parts();
  if (!p || event.button !== 0) return;
  if (!p.viewport.contains(event.target)) return;
  if (event.target.closest(".gnode")) return;
  event.preventDefault();
  pan = { x: event.clientX, y: event.clientY, vx: view.x, vy: view.y };
  p.viewport.classList.add("panning");
});

// ---- canvas: dragging a node ------------------------------------------------

let dragging = null;

document.addEventListener("pointerdown", (event) => {
  const head = event.target.closest?.(".gnode-head");
  if (!head || event.button !== 0 || event.target.closest(".node-remove")) return;
  const node = head.closest(".gnode");
  if (!node) return;
  event.preventDefault();
  event.stopPropagation();
  dragging = { node, x: event.clientX, y: event.clientY, left: node.offsetLeft, top: node.offsetTop };
  head.setPointerCapture?.(event.pointerId);
});

// ---- canvas: dragging a wire ------------------------------------------------

let wiring = null;

document.addEventListener("pointerdown", (event) => {
  const chip = event.target.closest?.(".port-chip");
  if (!chip || event.button !== 0) return;
  const p = parts();
  const node = chip.closest(".gnode");
  if (!p || !node) return;
  event.preventDefault();
  event.stopPropagation();
  const temp = document.createElementNS(SVG_NS, "path");
  temp.setAttribute("class", "wire-temp");
  p.svg.append(temp);
  wiring = {
    temp,
    src: `${node.dataset.node}:${chip.dataset.port || "0"}`,
    from: outAnchor(node, chip.dataset.port),
  };
});

function hotDrop(event) {
  return document.elementFromPoint(event.clientX, event.clientY)?.closest?.(".port-drop") ?? null;
}

document.addEventListener("pointermove", (event) => {
  const p = parts();
  if (!p) return;
  if (pan) {
    view.x = pan.vx + (event.clientX - pan.x);
    view.y = pan.vy + (event.clientY - pan.y);
    applyView();
    return;
  }
  if (dragging) {
    dragging.node.style.left = `${dragging.left + (event.clientX - dragging.x) / view.z}px`;
    dragging.node.style.top = `${dragging.top + (event.clientY - dragging.y) / view.z}px`;
    drawWires();
    return;
  }
  if (wiring) {
    wiring.temp.setAttribute("d", curve(wiring.from, clientToWorld(event)));
    for (const drop of document.querySelectorAll(".port-drop.hot")) drop.classList.remove("hot");
    hotDrop(event)?.classList.add("hot");
    scrollNearEdge(p, event);
  }
});

// Dragging a wire towards a node that is out of view pans the canvas, so the drop stays reachable.
function scrollNearEdge(p, event) {
  const rect = p.viewport.getBoundingClientRect();
  const margin = 48;
  const step = 14;
  let dx = 0;
  let dy = 0;
  if (event.clientX < rect.left + margin) dx = step;
  else if (event.clientX > rect.right - margin) dx = -step;
  if (event.clientY < rect.top + margin) dy = step;
  else if (event.clientY > rect.bottom - margin) dy = -step;
  if (!dx && !dy) return;
  view.x += dx;
  view.y += dy;
  applyView();
}

function broadcast(event, cancelled) {
  const p = parts();
  if (!p) return;
  if (pan) {
    pan = null;
    p.viewport.classList.remove("panning");
    saveView();
  }
  if (dragging) {
    const { node } = dragging;
    dragging = null;
    htmx.ajax("POST", `/app/ws/${p.workspace}/pipeline/position`, {
      values: { node: node.dataset.node, x: node.offsetLeft, y: node.offsetTop },
      target: "body",
      swap: "none",
    });
  }
  if (wiring) {
    const { temp, src } = wiring;
    wiring = null;
    temp.remove();
    for (const drop of document.querySelectorAll(".port-drop.hot")) drop.classList.remove("hot");
    if (cancelled) return;
    const drop = hotDrop(event);
    if (!drop) return;
    htmx.ajax("POST", `/app/ws/${p.workspace}/pipeline/connect`, {
      values: { src: src, dst: drop.dataset.dst, dst_port: drop.dataset.port },
      target: "#pipeline",
      swap: "outerHTML",
    });
  }
}

document.addEventListener("pointerup", (event) => broadcast(event, false));
document.addEventListener("pointercancel", (event) => broadcast(event, true));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") broadcast(event, true);
});

// ---- canvas: wheel zoom and the toolbar -------------------------------------

document.addEventListener(
  "wheel",
  (event) => {
    const p = parts();
    if (!p || !p.viewport.contains(event.target)) return;
    event.preventDefault();
    zoomAt(event.clientX, event.clientY, event.deltaY < 0 ? 1.1 : 1 / 1.1);
  },
  { passive: false },
);

document.addEventListener("click", (event) => {
  if (event.target.closest("#graph-zoom-in")) zoomCentre(1.2);
  else if (event.target.closest("#graph-zoom-out")) zoomCentre(1 / 1.2);
  else if (event.target.closest("#graph-fit")) fit();
});

// ---- palette: drag an op onto the canvas ------------------------------------

document.addEventListener("dragstart", (event) => {
  const chip = event.target.closest?.(".chip");
  if (!chip || !event.dataTransfer) return;
  event.dataTransfer.setData("text/plain", `kind:${chip.dataset.kind}`);
  event.dataTransfer.effectAllowed = "copy";
});

document.addEventListener("dragover", (event) => {
  const viewport = event.target.closest?.("#graph-viewport");
  if (!viewport || event.dataTransfer?.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = "copy";
});

document.addEventListener("drop", (event) => {
  const viewport = event.target.closest?.("#graph-viewport");
  if (!viewport || event.dataTransfer?.types.includes("Files")) return;
  const data = event.dataTransfer?.getData("text/plain") || "";
  if (!data.startsWith("kind:")) return;
  event.preventDefault();
  const p = parts();
  if (!p) return;
  const point = clientToWorld(event);
  htmx.ajax("POST", `/app/ws/${p.workspace}/pipeline/add`, {
    values: { kind: data.slice(5), x: point.x.toFixed(1), y: point.y.toFixed(1) },
    target: "#pipeline",
    swap: "outerHTML",
  });
});

// ---- lifecycle --------------------------------------------------------------

function refreshCanvas() {
  const p = parts();
  if (!p) return;
  const key = `nmanga:view:${p.workspace}`;
  if (viewKey !== key) {
    viewKey = key;
    fitted = false;
    try {
      const stored = JSON.parse(localStorage.getItem(key) || "null");
      if (stored && typeof stored.x === "number") {
        Object.assign(view, stored);
        fitted = true;
      }
    } catch {
      fitted = false;
    }
  }
  if (!fitted) {
    fit();
    fitted = true;
  } else {
    applyView();
  }
  drawWires();
}

document.addEventListener("htmx:afterSwap", () => requestAnimationFrame(refreshCanvas));
document.addEventListener("htmx:load", () => requestAnimationFrame(refreshCanvas));
window.addEventListener("resize", () => requestAnimationFrame(() => {
  drawWires();
}));
requestAnimationFrame(refreshCanvas);

// ---- folder picker: fill the field with the chosen directory ----------------

document.addEventListener("click", (event) => {
  const use = event.target.closest?.(".folder-use");
  if (!use) return;
  const form = use.closest(".input-form");
  const input = form?.querySelector(`input[name="${use.dataset.field}"]`);
  if (input) input.value = use.dataset.path;
  const picker = document.getElementById("folder-picker");
  if (picker) picker.replaceChildren();
});

// ---- input panel: pick a folder on this computer ----------------------------
//
// A browser dialog only yields the files, so this copies them into the workspace and switches
// the workspace back to its uploads; a server-side path cannot be read this way.

document.addEventListener("change", async (event) => {
  const input = event.target.closest?.("#local-folder");
  if (!input || !input.files?.length) return;
  const workspace = input.dataset.ws;
  if (!workspace) return;
  const files = [...input.files];
  await uploadFiles(`/app/ws/${workspace}/upload`, files);
  const body = new URLSearchParams({ mode: "upload" });
  try {
    await fetch(`/app/ws/${workspace}/input`, {
      method: "POST",
      credentials: "same-origin",
      headers: { "X-Nmanga": "1", "content-type": "application/x-www-form-urlencoded" },
      body,
    });
  } catch (error) {
    notify(error.message);
    return;
  }
  location.reload();
});
