// The canvas coordinate space: pan/zoom state, node anchors and the wire paths.

const SVG_NS = "http://www.w3.org/2000/svg";
const MIN_ZOOM = 0.2;
const MAX_ZOOM = 2.5;

export const view = { x: 0, y: 0, z: 1 };

let viewKey = null;
let fitted = false;

export function parts() {
  const viewport = document.getElementById("graph-viewport");
  const world = document.getElementById("graph-world");
  const svg = document.getElementById("graph-wires");
  const data = document.getElementById("graph-edges");
  if (!viewport || !world || !svg) return null;
  return { viewport, world, svg, data, workspace: viewport.dataset.ws };
}

export function svgElement(name) {
  return document.createElementNS(SVG_NS, name);
}

export function applyView() {
  const p = parts();
  if (!p) return;
  p.world.style.transform = `translate(${view.x}px, ${view.y}px) scale(${view.z})`;
  p.viewport.style.backgroundPosition = `${view.x}px ${view.y}px`;
  p.viewport.style.backgroundSize = `${20 * view.z}px ${20 * view.z}px`;
  const label = document.getElementById("graph-zoom-label");
  if (label) label.textContent = `${Math.round(view.z * 100)}%`;
  saveView();
}

export function saveView() {
  if (viewKey) localStorage.setItem(viewKey, JSON.stringify(view));
}

export function clampZoom(value) {
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, value));
}

export function clientToWorld(event) {
  const p = parts();
  if (!p) return { x: 0, y: 0 };
  const rect = p.viewport.getBoundingClientRect();
  return {
    x: (event.clientX - rect.left - view.x) / view.z,
    y: (event.clientY - rect.top - view.y) / view.z,
  };
}

export function zoomAt(clientX, clientY, factor) {
  const p = parts();
  if (!p) return;
  const rect = p.viewport.getBoundingClientRect();
  const worldX = (clientX - rect.left - view.x) / view.z;
  const worldY = (clientY - rect.top - view.y) / view.z;
  view.z = clampZoom(view.z * factor);
  view.x = clientX - rect.left - worldX * view.z;
  view.y = clientY - rect.top - worldY * view.z;
  applyView();
}

export function zoomCentre(factor) {
  const p = parts();
  if (!p) return;
  const rect = p.viewport.getBoundingClientRect();
  zoomAt(rect.left + rect.width / 2, rect.top + rect.height / 2, factor);
}

export function fit() {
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
}

function edgeList() {
  const p = parts();
  if (!p?.data) return [];
  try {
    return JSON.parse(p.data.textContent || "[]");
  } catch {
    return [];
  }
}

export function outAnchor(node, port) {
  return {
    x: node.offsetLeft + node.offsetWidth,
    y: node.offsetTop + 28 + Number(port || 0) * 18,
  };
}

export function inAnchor(node, port) {
  return {
    x: node.offsetLeft,
    y: node.offsetTop + 28 + Number(port || 0) * 18,
  };
}

export function curve(from, to) {
  const bend = Math.max(30, Math.abs(to.x - from.x) / 2);
  return `M${from.x},${from.y} C${from.x + bend},${from.y} ${to.x - bend},${to.y} ${to.x},${to.y}`;
}

export function drawWires() {
  const p = parts();
  if (!p) return;
  const nodes = new Map([...p.world.querySelectorAll("[data-node]")].map((el) => [el.dataset.node, el]));
  const paths = [];
  for (const edge of edgeList()) {
    const source = nodes.get(edge.src);
    const target = nodes.get(edge.dst);
    if (!source || !target) continue;
    const path = svgElement("path");
    path.setAttribute("d", curve(outAnchor(source, edge.src_port), inAnchor(target, edge.dst_port)));
    paths.push(path);
  }
  p.svg.replaceChildren(...paths);
}

// After an HTMX swap: restore the remembered view for this workspace, or fit the graph once.
export function refreshCanvas() {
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
