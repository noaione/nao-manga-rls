// Input panel: the folder browser fills a field, and the native picker imports a local folder.
//
// A browser dialog only yields the files, so the picker copies them into the workspace and
// switches the workspace back to its uploads; a server-side path cannot be read this way.

import { notify, post } from "./core.js";
import { uploadFiles } from "./pages.js";

export function initInput() {
  document.addEventListener("click", (event) => {
    const use = event.target.closest?.(".folder-use");
    if (!use) return;
    const form = use.closest(".input-form");
    const input = form?.querySelector(`input[name="${use.dataset.field}"]`);
    if (input) input.value = use.dataset.path;
    const picker = document.getElementById("folder-picker");
    if (picker) picker.replaceChildren();
  });

  document.addEventListener("change", async (event) => {
    const input = event.target.closest?.("#local-folder");
    if (!input || !input.files?.length) return;
    const workspace = input.dataset.ws;
    if (!workspace) return;
    await uploadFiles(`/app/ws/${workspace}/upload`, [...input.files]);
    try {
      await post(`/app/ws/${workspace}/input`, { mode: "upload" });
    } catch (error) {
      notify(error.message);
      return;
    }
    location.reload();
  });
}
