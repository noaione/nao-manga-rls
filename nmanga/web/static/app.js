// Shell behaviour that has no server equivalent: drop-to-upload and drag reordering.

const toast = document.getElementById("toast");
let dragging = null;
let toastTimer;

function notify(message) {
  toast.textContent = message;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toast.hidden = true;
  }, 4000);
}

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

function reorder(workspace, from, to) {
  if (from === to) return;
  htmx.ajax("POST", `/app/ws/${workspace}/pipeline/reorder`, {
    values: { from: from, to: to },
    target: "#pipeline",
    swap: "outerHTML",
  });
}

function stepIndex(event) {
  const step = event.target.closest?.(".step");
  return step ? Number(step.dataset.index) : null;
}

document.addEventListener("dragstart", (event) => {
  const index = stepIndex(event);
  if (index === null || !event.dataTransfer) return;
  dragging = index;
  event.dataTransfer.effectAllowed = "move";
  event.dataTransfer.setData("text/plain", String(index));
  event.target.closest(".step")?.classList.add("dragging");
});

document.addEventListener("dragend", () => {
  dragging = null;
  for (const step of document.querySelectorAll(".step.dragging")) step.classList.remove("dragging");
});

document.addEventListener("dragover", (event) => {
  const acceptsFiles = event.dataTransfer?.types?.includes("Files");
  const overList = event.target.closest?.("#pipeline .pipeline-list");
  if (acceptsFiles && event.target.closest?.("#pages-panel")) event.preventDefault();
  if (!acceptsFiles && overList && dragging !== null) event.preventDefault();
});

document.addEventListener("drop", (event) => {
  const files = event.dataTransfer?.files ?? [];
  const pagesPanel = event.target.closest?.("#pages-panel");
  if (files.length && pagesPanel) {
    event.preventDefault();
    const url = pagesPanel.dataset.upload;
    if (url) uploadFiles(url, [...files]);
    return;
  }
  const pipeline = event.target.closest?.("#pipeline");
  if (pipeline && dragging !== null) {
    event.preventDefault();
    const step = event.target.closest?.(".step");
    const to = step ? Number(step.dataset.index) : document.querySelectorAll(".step").length - 1;
    reorder(pipeline.dataset.ws, dragging, to);
    dragging = null;
  }
});

// ---- graph canvas: wires and node dragging ---------------------------------

function graphParts() {
  const canvas = document.getElementById("graph-canvas");
  const svg = document.getElementById("graph-wires");
  const data = document.getElementById("graph-edges");
  const pipeline = document.getElementById("pipeline");
  if (!canvas || !svg || !data || !pipeline) return null;
  return { canvas, svg, data, workspace: pipeline.dataset.ws };
}

function drawWires() {
  const parts = graphParts();
  if (!parts) return;
  const { canvas, svg, data } = parts;
  let edges = [];
  try {
    edges = JSON.parse(data.textContent || "[]");
  } catch {
    edges = [];
  }
  const nodes = new Map([...canvas.querySelectorAll("[data-node]")].map((el) => [el.dataset.node, el]));

  let bottom = 0;
  let width = 0;
  for (const node of nodes.values()) {
    bottom = Math.max(bottom, node.offsetTop + node.offsetHeight);
    width = Math.max(width, node.offsetLeft + node.offsetWidth);
  }
  const height = Math.max(bottom + 40, 22 * 16);
  canvas.style.minHeight = `${height}px`;
  svg.setAttribute("viewBox", `0 0 ${Math.max(width + 40, 400)} ${height}`);
  svg.setAttribute("width", `${Math.max(width + 40, 400)}`);
  svg.setAttribute("height", `${height}`);

  const paths = [];
  for (const edge of edges) {
    const source = nodes.get(edge.src);
    const target = nodes.get(edge.dst);
    if (!source || !target) continue;
    const x1 = source.offsetLeft + source.offsetWidth;
    const y1 = source.offsetTop + 28 + Number(edge.src_port || 0) * 18;
    const x2 = target.offsetLeft;
    const y2 = target.offsetTop + 28 + Number(edge.dst_port || 0) * 18;
    const bend = Math.max(40, Math.abs(x2 - x1) / 2);
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", `M${x1},${y1} C${x1 + bend},${y1} ${x2 - bend},${y2} ${x2},${y2}`);
    paths.push(path);
  }
  svg.replaceChildren(...paths);
}

function endDrag(event, node, parts) {
  if (!node) return;
  node.releasePointerCapture?.(event.pointerId);
  const x = Number.parseFloat(node.style.left || "0");
  const y = Number.parseFloat(node.style.top || "0");
  htmx.ajax("POST", `/app/ws/${parts.workspace}/pipeline/position`, {
    values: { node: node.dataset.node, x: x, y: y },
    target: "body",
    swap: "none",
  });
}

let graphDrag = null;

document.addEventListener("pointerdown", (event) => {
  const head = event.target.closest?.(".gnode-head");
  if (!head || event.button !== 0) return;
  if (event.target.closest(".node-remove")) return;
  const node = head.closest(".gnode");
  const parts = graphParts();
  if (!node || !parts) return;
  event.preventDefault();
  graphDrag = {
    node,
    parts,
    x: event.clientX,
    y: event.clientY,
    left: node.offsetLeft,
    top: node.offsetTop,
  };
  head.setPointerCapture(event.pointerId);
});

document.addEventListener("pointermove", (event) => {
  if (!graphDrag) return;
  const { node, x, y, left, top } = graphDrag;
  node.style.left = `${Math.max(0, left + event.clientX - x)}px`;
  node.style.top = `${Math.max(0, top + event.clientY - y)}px`;
  drawWires();
});

document.addEventListener("pointerup", (event) => {
  if (!graphDrag) return;
  const { node, parts } = graphDrag;
  graphDrag = null;
  endDrag(event, node, parts);
});

document.addEventListener("pointercancel", () => {
  graphDrag = null;
});

document.addEventListener("htmx:afterSwap", () => requestAnimationFrame(drawWires));
document.addEventListener("htmx:load", () => requestAnimationFrame(drawWires));
window.addEventListener("resize", () => requestAnimationFrame(drawWires));
requestAnimationFrame(drawWires);

// ---- wiring: drag from an output port onto an input drop ---------------------

const SVG_NS = "http://www.w3.org/2000/svg";

function canvasPoint(parts, event) {
  const box = parts.canvas.getBoundingClientRect();
  return {
    x: event.clientX - box.left + parts.canvas.scrollLeft,
    y: event.clientY - box.top + parts.canvas.scrollTop,
  };
}

function outputAnchor(node, port) {
  return {
    x: node.offsetLeft + node.offsetWidth,
    y: node.offsetTop + 28 + Number(port || 0) * 18,
  };
}

function hotDrop(event) {
  return document.elementFromPoint(event.clientX, event.clientY)?.closest?.(".port-drop") ?? null;
}

let wiring = null;

document.addEventListener("pointerdown", (event) => {
  const chip = event.target.closest?.(".port-chip");
  if (!chip || event.button !== 0) return;
  const parts = graphParts();
  const node = chip.closest(".gnode");
  if (!parts || !node) return;
  event.preventDefault();
  event.stopPropagation();
  const temp = document.createElementNS(SVG_NS, "path");
  temp.setAttribute("class", "wire-temp");
  parts.svg.append(temp);
  const port = chip.dataset.port || "0";
  wiring = {
    parts,
    temp,
    src: `${node.dataset.node}:${port}`,
    from: outputAnchor(node, port),
  };
});

document.addEventListener("pointermove", (event) => {
  if (!wiring) return;
  const { parts, temp, from } = wiring;
  const to = canvasPoint(parts, event);
  const bend = Math.max(30, Math.abs(to.x - from.x) / 2);
  temp.setAttribute("d", `M${from.x},${from.y} C${from.x + bend},${from.y} ${to.x - bend},${to.y} ${to.x},${to.y}`);
  for (const drop of document.querySelectorAll(".port-drop.hot")) drop.classList.remove("hot");
  hotDrop(event)?.classList.add("hot");
});

function finishWiring(event, cancelled) {
  if (!wiring) return;
  const { parts, temp, src } = wiring;
  wiring = null;
  temp.remove();
  for (const drop of document.querySelectorAll(".port-drop.hot")) drop.classList.remove("hot");
  if (cancelled) return;
  const drop = hotDrop(event);
  if (!drop) return;
  htmx.ajax("POST", `/app/ws/${parts.workspace}/pipeline/connect`, {
    values: { src: src, dst: drop.dataset.dst, dst_port: drop.dataset.port },
    target: "#pipeline",
    swap: "outerHTML",
  });
}

document.addEventListener("pointerup", (event) => finishWiring(event, false));
document.addEventListener("pointercancel", (event) => finishWiring(event, true));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") finishWiring(event, true);
});
