// The drag-orderable action chain; forms come straight from each action's JSON schema.

function resolveRef(schema, prop) {
  if (prop && prop.$ref) {
    const name = prop.$ref.split("/").pop();
    return schema.$defs?.[name] ?? prop;
  }
  return prop;
}

function typeOf(prop) {
  const type = prop?.type;
  return Array.isArray(type) ? type.find((entry) => entry !== "null") : type;
}

function variantsOf(prop) {
  return prop?.anyOf || prop?.oneOf || [];
}

function isNullable(prop) {
  return prop?.type === "null" || variantsOf(prop).some((variant) => variant.type === "null");
}

/** Collapse `anyOf: [{type: "string"}, {type: "null"}]` back to one concrete shape. */
function concrete(prop) {
  if (prop?.type) return prop;
  const typed = variantsOf(prop).filter((variant) => variant.type && variant.type !== "null");
  if (typed.length === 1) return { ...prop, ...typed[0] };
  return prop;
}

function defaultsFor(schema) {
  const values = {};
  for (const [key, prop] of Object.entries(schema.properties || {})) {
    if (key === "kind" || key === "conditions") continue;
    if (Object.prototype.hasOwnProperty.call(prop, "default")) values[key] = prop.default;
  }
  return values;
}

function coerce(prop, raw) {
  if (Array.isArray(prop.enum)) {
    const match = prop.enum.find((value) => String(value) === raw);
    return match === undefined ? raw : match;
  }
  return raw;
}

function controlFor(schema, key, original, value, onChange) {
  const prop = resolveRef(schema, original);
  const shape = concrete(prop);
  const type = typeOf(shape);
  const nullable = isNullable(prop);
  const choices = shape.enum || prop.enum;
  const required = Array.isArray(schema.required) && schema.required.includes(key);

  const row = document.createElement("label");
  row.className = "field";

  const name = document.createElement("span");
  name.className = "field-name";
  name.textContent = `${original.title || shape.title || key}${required ? " *" : ""}`;
  row.append(name);

  let input;
  if (type === "boolean") {
    input = document.createElement("input");
    input.type = "checkbox";
    input.checked = Boolean(value ?? shape.default);
    input.addEventListener("change", () => onChange(input.checked));
  } else if (Array.isArray(choices)) {
    input = document.createElement("select");
    for (const choice of choices) {
      const option = document.createElement("option");
      option.value = String(choice);
      option.textContent = String(choice);
      input.append(option);
    }
    const current = value ?? shape.default;
    if (current !== undefined) input.value = String(current);
    input.addEventListener("change", () => onChange(coerce(shape, input.value)));
  } else if (type === "integer" || type === "number") {
    input = document.createElement("input");
    input.type = "number";
    if (type === "number") input.step = "any";
    const current = value ?? shape.default;
    if (current !== undefined && current !== null) input.value = String(current);
    input.addEventListener("change", () => onChange(input.value === "" ? null : Number(input.value)));
  } else if (type === "array" || type === "object" || prop.$ref || shape.$ref || (!type && variantsOf(prop).length)) {
    input = document.createElement("textarea");
    input.rows = 3;
    const current = value ?? shape.default ?? null;
    input.value = JSON.stringify(current, null, 2);
    input.addEventListener("change", () => {
      try {
        onChange(JSON.parse(input.value));
        input.classList.remove("invalid");
      } catch {
        input.classList.add("invalid");
      }
    });
  } else {
    input = document.createElement("input");
    input.type = "text";
    const current = value ?? shape.default;
    if (current !== undefined && current !== null) input.value = String(current);
    input.addEventListener("change", () => onChange(input.value === "" && nullable ? null : input.value));
  }

  row.append(input);
  if (original.description || shape.description) {
    const help = document.createElement("small");
    help.className = "muted";
    help.textContent = original.description || shape.description;
    row.append(help);
  }
  return row;
}

export class PipelineEditor {
  constructor({ palette, list, onChange }) {
    this.palette = palette;
    this.list = list;
    this.onChange = onChange;
    this.ops = [];
    this.byKind = new Map();
    this.pipeline = [];

    this.list.addEventListener("dragover", (event) => event.preventDefault());
    this.list.addEventListener("drop", (event) => this.onDrop(event));
  }

  setOps(ops) {
    this.ops = ops;
    this.byKind = new Map(ops.map((op) => [op.kind, op]));
    this.renderPalette();
  }

  setPipeline(pipeline) {
    this.pipeline = Array.isArray(pipeline) ? pipeline : [];
    this.renderList();
  }

  add(kind) {
    const op = this.byKind.get(kind);
    if (!op) return;
    this.pipeline.push({ kind, values: defaultsFor(op.schema) });
    this.changed();
  }

  toActions() {
    return this.pipeline.map(({ kind, values }) => ({ kind, ...values }));
  }

  changed() {
    this.renderList();
    this.onChange?.(this.pipeline);
  }

  renderPalette() {
    const chips = this.ops.map((op) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip";
      chip.draggable = true;
      chip.textContent = op.title;
      chip.title = op.description || op.kind;
      chip.addEventListener("click", () => this.add(op.kind));
      chip.addEventListener("dragstart", (event) => {
        event.dataTransfer.setData("text/plain", `kind:${op.kind}`);
        event.dataTransfer.effectAllowed = "copy";
      });
      return chip;
    });
    this.palette.replaceChildren(...chips);
  }

  renderList() {
    const cards = this.pipeline.map((entry, index) => {
      const op = this.byKind.get(entry.kind);
      const card = document.createElement("li");
      card.className = "step";
      card.dataset.index = String(index);
      card.draggable = true;

      const head = document.createElement("div");
      head.className = "step-head";
      const grip = document.createElement("span");
      grip.className = "grip";
      grip.textContent = "⠿";
      grip.title = "Drag to reorder";
      const title = document.createElement("strong");
      title.textContent = op?.title || entry.kind;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "drop";
      remove.textContent = "×";
      remove.title = "Remove step";
      remove.addEventListener("click", () => {
        this.pipeline.splice(index, 1);
        this.changed();
      });
      head.append(grip, title, remove);

      const fields = document.createElement("div");
      fields.className = "fields";
      if (op?.schema) {
        for (const [key, prop] of Object.entries(op.schema.properties || {})) {
          if (key === "kind" || key === "conditions") continue;
          fields.append(
            controlFor(op.schema, key, prop, entry.values[key], (value) => {
              entry.values[key] = value;
              this.onChange?.(this.pipeline);
            }),
          );
        }
      }

      card.addEventListener("dragstart", (event) => {
        event.dataTransfer.setData("text/plain", `index:${index}`);
        event.dataTransfer.effectAllowed = "move";
        card.classList.add("dragging");
      });
      card.addEventListener("dragend", () => card.classList.remove("dragging"));
      card.append(head, fields);
      return card;
    });
    this.list.replaceChildren(...cards);
  }

  onDrop(event) {
    event.preventDefault();
    const data = event.dataTransfer.getData("text/plain");
    if (data.startsWith("kind:")) {
      this.add(data.slice(5));
      return;
    }
    if (!data.startsWith("index:")) return;
    const from = Number(data.slice(6));
    const target = event.target.closest(".step");
    const to = target ? Number(target.dataset.index) : this.pipeline.length - 1;
    if (Number.isNaN(from) || from < 0 || from === to) return;
    const [item] = this.pipeline.splice(from, 1);
    this.pipeline.splice(Math.min(to, this.pipeline.length), 0, item);
    this.changed();
  }
}
