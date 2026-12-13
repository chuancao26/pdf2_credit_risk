"use strict";

const byId = (id) => document.getElementById(id);
const filter = byId("filtro");
const errorType = byId("error");
const notes = byId("notas");
const form = byId("veredicto");
const previous = byId("anterior");
const next = byId("siguiente");
const number = new Intl.NumberFormat("es-PE", { maximumFractionDigits: 8 });
const drafts = new Map();

const descriptions = {
  SwapTopFeature: "Error en el factor principal",
  SwapMinorFeature: "Error en un factor de posición inferior",
  NegateRelation: "Relación invertida",
  OmitFeature: "Falta un factor o dato obligatorio",
  MissingCoT: "Razonamiento ausente",
  InsertHallucination: "Afirmación sin respaldo",
};

let cases = {};
let allIds = [];
let selected = null;
let saving = false;

function element(tag, value) {
  const node = document.createElement(tag);
  node.textContent = value;
  return node;
}

function table(headers, rows) {
  const node = document.createElement("table");
  const header = node.createTHead().insertRow();
  for (const title of headers) {
    const cell = element("th", title);
    cell.scope = "col";
    header.append(cell);
  }
  const body = node.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const value of values) row.append(element("td", value));
  }
  return node;
}

function displayValue(value) {
  return typeof value === "number" ? number.format(value) : value;
}

function renderEvidence(evidence) {
  const { prediction, profile, global, feature_dictionary: glossary } = evidence;
  const predictionValues = [
    ["Puntuación", prediction.score],
    ["Umbral", prediction.threshold],
    ["Clase predicha", prediction.predicted_class],
  ];
  for (const [label, value] of predictionValues) {
    const group = document.createElement("div");
    const description = element("dd", displayValue(value));
    description.title = String(value);
    group.append(element("dt", label), description);
    byId("prediccion").append(group);
  }
  byId("muestra").textContent = `Media absoluta · ${number.format(global.sample.n)} casos de prueba`;
  const headers = ["Posición", "Variable", "Valor", "SHAP"];
  const quantity = (key) => [displayValue(profile.values[key]), glossary[key]?.unit]
    .filter((item) => item != null).join(" ");
  const ranking = global.ranking.map((row) => [
    row.rank, row.feature, quantity(row.feature), displayValue(row.mean_abs_shap),
  ]);
  byId("shap-principal").append(table(headers, ranking.slice(0, 5)));
  byId("shap-resto").append(table(headers, ranking.slice(5)));
  const profileRows = Object.keys(profile.values).map((key) => {
    const entry = glossary[key] || {};
    const definition = [entry.description, entry.codes].filter(Boolean).join(". ");
    return [key, quantity(key), definition];
  });
  byId("perfil").append(table(["Variable", "Valor", "Definición"], profileRows));
}

function status(message, isError = false) {
  byId("estado").textContent = message;
  byId("estado").classList.toggle("fallo", isError);
}

function matches(id, mode) {
  if (mode === "all") return true;
  if (mode === "doubt") return cases[id].needs_discussion;
  return cases[id].error_type === null && !cases[id].needs_discussion;
}

function visibleIds() {
  return allIds.filter((id) => matches(id, filter.value));
}

function updateNavigation() {
  const ids = visibleIds();
  const index = ids.indexOf(selected);
  previous.disabled = saving || index <= 0;
  next.disabled = saving || index < 0 || index === ids.length - 1;
  filter.disabled = saving;
}

function renderProgress() {
  const complete = allIds.filter((id) => cases[id].error_type !== null && !cases[id].needs_discussion).length;
  const doubts = allIds.filter((id) => cases[id].needs_discussion).length;
  byId("progreso").textContent = `${complete} de ${allIds.length} etiquetados · ${doubts} con dudas`;
  const bar = byId("barra");
  bar.max = allIds.length;
  bar.value = complete;
  bar.hidden = false;
}

function renderCase(focus = false) {
  const entry = cases[selected];
  byId("lectura").hidden = !entry;
  byId("bandeja-vacia").hidden = !!entry;
  updateNavigation();
  if (!entry) {
    byId("caso-actual").textContent = "";
    byId("bandeja-vacia").textContent = filter.value === "doubt"
      ? "No hay casos marcados con dudas."
      : "No quedan casos pendientes en esta vista. Puedes abrir Dudas o Todos los casos.";
    return;
  }
  byId("caso-actual").textContent = `Caso ${allIds.indexOf(selected) + 1} de ${allIds.length}`;
  byId("titulo-caso").textContent = `Explicación ${selected}`;
  byId("cot").textContent = entry.cot.trim() ? entry.cot : "El CoT está vacío.";
  byId("narrativa").textContent = entry.narrative;
  byId("cot").scrollTop = 0;
  byId("narrativa").scrollTop = 0;
  const draft = drafts.get(selected);
  errorType.value = draft?.error ?? (entry.error_type === "None" ? "" : entry.error_type || "");
  notes.value = draft?.notes ?? entry.notes;
  let label = entry.error_type ?? "Pendiente";
  if (entry.error_type === "None") label = "Sin error";
  if (entry.needs_discussion) label = "Duda pendiente";
  byId("estado-caso").textContent = label;
  if (focus) byId("titulo-caso").focus({ preventScroll: true });
}

async function api(options) {
  const response = await fetch("/api/revision", options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "La solicitud falló.");
  return result;
}

function setSaving(value) {
  saving = value;
  for (const item of form.querySelectorAll("button, select, textarea")) item.disabled = value;
  updateNavigation();
}

async function submit(action) {
  if (saving || !selected) return;
  if (action === "error" && !errorType.value) {
    status("Selecciona un tipo de error.", true);
    errorType.focus();
    return;
  }
  if (action !== "clean" && !notes.value.trim()) {
    status("Escribe una nota breve.", true);
    notes.focus();
    return;
  }
  const id = selected;
  const body = { id, action, error_type: errorType.value, notes: notes.value };
  setSaving(true);
  status("Guardando…");
  try {
    const result = await api({
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    cases[id] = result.case;
    drafts.delete(id);
    filter.value = "pending";
    const pending = visibleIds();
    selected = pending.find((item) => item > id) ?? pending[0] ?? null;
    renderProgress();
    renderCase(true);
    status(action === "doubt" ? "Duda guardada." : "Veredicto guardado.");
  } catch (error) {
    status(`No se guardó el caso. ${error.message}`, true);
  } finally {
    setSaving(false);
  }
}

function navigate(offset) {
  const ids = visibleIds();
  const candidate = ids[ids.indexOf(selected) + offset];
  if (!candidate || saving) return;
  selected = candidate;
  status("");
  renderCase(true);
}

filter.addEventListener("change", () => {
  const ids = visibleIds();
  if (!ids.includes(selected)) selected = ids[0] ?? null;
  status("");
  renderCase();
});
previous.addEventListener("click", () => navigate(-1));
next.addEventListener("click", () => navigate(1));
form.addEventListener("input", () => {
  if (selected) drafts.set(selected, { error: errorType.value, notes: notes.value });
});
form.addEventListener("submit", (event) => {
  event.preventDefault();
  submit("error");
});
byId("sin-error").addEventListener("click", () => submit("clean"));
byId("marcar-duda").addEventListener("click", () => submit("doubt"));

async function start() {
  try {
    const { packet, error_types: errors, output_file: output } = await api();
    cases = packet.cases;
    allIds = Object.keys(cases).sort();
    for (const key of errors) {
      const description = descriptions[key];
      const option = element("option", description ? `${key} · ${description}` : key);
      option.value = key;
      errorType.append(option);
    }
    renderEvidence(packet.evidence);
    byId("destino").textContent = `Copia de trabajo · ${output}`;
    selected = visibleIds()[0] ?? null;
    byId("trabajo").hidden = false;
    renderProgress();
    renderCase();
  } catch (error) {
    byId("progreso").textContent = "Ficha no disponible";
    status(error.message, true);
  }
}

start();
