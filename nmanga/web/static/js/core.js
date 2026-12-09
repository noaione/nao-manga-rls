// Shared shell helpers: the toast, and posting forms the way the server's CSRF check expects.

const toast = document.getElementById("toast");
let toastTimer;

export function notify(message) {
  if (!toast) return;
  toast.textContent = message;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toast.hidden = true;
  }, 4000);
}

export function post(url, body) {
  const form = body instanceof FormData;
  const headers = { "X-Nmanga": "1" };
  if (!form) headers["content-type"] = "application/x-www-form-urlencoded";
  return fetch(url, {
    method: "POST",
    credentials: "same-origin",
    headers,
    body: form ? body : new URLSearchParams(body).toString(),
  });
}

export function initCopy() {
  document.addEventListener("click", async (event) => {
    const button = event.target.closest?.("[data-copy]");
    if (!button) return;
    try {
      await navigator.clipboard.writeText(button.dataset.copy);
      notify("Key copied.");
    } catch {
      notify("Could not copy the key.");
    }
  });
}
