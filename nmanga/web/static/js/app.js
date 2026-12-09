// Entry point: the shell behaviour, split into modules that each own one part of the page.

import { initCopy } from "./core.js";
import { initGraph } from "./graph/index.js";
import { initInput } from "./input.js";
import { initPages } from "./pages.js";
import { initPreview } from "./preview.js";
import { initRun } from "./run.js";

initCopy();
initPages();
initInput();
initGraph();
initPreview();
initRun();
