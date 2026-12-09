// Dragging on the canvas: panning, moving nodes, pulling wires, and the zoom controls.

import { view, applyView, clientToWorld, curve, drawWires, fit, outAnchor, parts, saveView, svgElement, zoomAt, zoomCentre } from "./view.js";

export function initDrag() {
  let pan = null;
  let dragging = null;
  let wiring = null;

  function hotDrop(event) {
    return document.elementFromPoint(event.clientX, event.clientY)?.closest?.(".port-drop") ?? null;
  }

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

  function finish(event, cancelled) {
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
        values: { src, dst: drop.dataset.dst, dst_port: drop.dataset.port },
        target: "#pipeline",
        swap: "outerHTML",
      });
    }
  }

  document.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    const p = parts();
    if (!p) return;
    const head = event.target.closest?.(".gnode-head");
    if (head && !event.target.closest(".node-remove")) {
      const node = head.closest(".gnode");
      if (!node) return;
      event.preventDefault();
      event.stopPropagation();
      dragging = { node, x: event.clientX, y: event.clientY, left: node.offsetLeft, top: node.offsetTop };
      head.setPointerCapture?.(event.pointerId);
      return;
    }
    const chip = event.target.closest?.(".port-chip");
    if (chip) {
      const node = chip.closest(".gnode");
      if (!node) return;
      event.preventDefault();
      event.stopPropagation();
      const temp = svgElement("path");
      temp.setAttribute("class", "wire-temp");
      p.svg.append(temp);
      wiring = { temp, src: `${node.dataset.node}:${chip.dataset.port || "0"}`, from: outAnchor(node, chip.dataset.port) };
      return;
    }
    // A node's own controls keep their clicks; only the empty canvas starts a pan.
    if (event.target.closest(".gnode")) return;
    if (!p.viewport.contains(event.target)) return;
    event.preventDefault();
    pan = { x: event.clientX, y: event.clientY, vx: view.x, vy: view.y };
    p.viewport.classList.add("panning");
  });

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

  document.addEventListener("pointerup", (event) => finish(event, false));
  document.addEventListener("pointercancel", (event) => finish(event, true));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") finish(event, true);
  });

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

  document.addEventListener("keydown", (event) => {
    if (!(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== "z") return;
    const p = parts();
    if (!p) return;
    event.preventDefault();
    htmx.ajax("POST", `/app/ws/${p.workspace}/pipeline/${event.shiftKey ? "redo" : "undo"}`, {
      target: "#pipeline",
      swap: "outerHTML",
    });
  });

  document.addEventListener("click", (event) => {
    if (event.target.closest("#graph-zoom-in")) zoomCentre(1.2);
    else if (event.target.closest("#graph-zoom-out")) zoomCentre(1 / 1.2);
    else if (event.target.closest("#graph-fit")) fit();
  });
}
