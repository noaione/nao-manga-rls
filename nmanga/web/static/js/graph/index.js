// Keeps the canvas in sync with HTMX swaps and window resizes.

import { initDrag } from "./drag.js";
import { initPalette } from "./palette.js";
import { drawWires, refreshCanvas } from "./view.js";

export function initGraph() {
  initDrag();
  initPalette();
  document.addEventListener("htmx:afterSwap", () => requestAnimationFrame(refreshCanvas));
  document.addEventListener("htmx:load", () => requestAnimationFrame(refreshCanvas));
  window.addEventListener("resize", () => requestAnimationFrame(() => drawWires()));
  requestAnimationFrame(refreshCanvas);
}
