// Dropping an op from the palette onto the canvas adds it where it was dropped.

import { clientToWorld, parts } from "./view.js";

export function initPalette() {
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
}
