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
