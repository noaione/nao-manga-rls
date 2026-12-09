// Pages panel: dropping files onto it uploads them, then the grid refreshes itself.

import { notify, post } from "./core.js";

function refreshPages() {
  const pages = document.getElementById("pages");
  const url = pages?.getAttribute("hx-get");
  if (url) htmx.ajax("GET", url, { target: "#pages", swap: "outerHTML" });
}

export async function uploadFiles(url, files) {
  const form = new FormData();
  for (const file of files) form.append("file", file, file.name);
  try {
    const response = await post(url, form);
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

export function initPages() {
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
}
