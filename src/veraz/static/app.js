const $ = (id) => document.getElementById(id);
const form = $("options");

const state = { id: null, name: "", width: 0, height: 0, view: "before", split: 0.5, zoom: 1, x: 0, y: 0, version: 0, hasResult: false, measured: 0, compressed: false, strokes: [], painting: false };

async function call(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("No hay conexión con Veraz. Revisa que su ventana siga abierta.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "La petición no es válida.");
  }
  return response.status === 202 ? null : response.json();
}

function say(message) {
  $("message").textContent = message;
  $("message").hidden = !message;
}

/* Photo */

function describeFinding({ degradation, noise, jpeg_step: step }) {
  const number = (value) => value.toLocaleString("es");
  if (degradation === "noise") return `Tiene ruido: unos ${number(noise)} niveles de 255.`;
  if (degradation === "jpeg") return `Tiene compresión JPEG fuerte: redondea los tonos de ${number(step)} en ${number(step)} niveles.`;
  return "No se mide ruido claro. Muchas cámaras ya lo suavizan antes de guardar.";
}

async function open(file) {
  if (!file) return;
  say("");
  $("choose").disabled = true;
  const body = new FormData();
  body.append("file", file);
  try {
    const photo = await call("/api/photos", { method: "POST", body });
    if (state.id) call(`/api/photos/${state.id}/cancel`, { method: "POST" }).catch(() => {});
    Object.assign(state, { id: photo.id, name: file.name.replace(/\.[^.]+$/, ""), width: photo.width, height: photo.height, hasResult: false });
    state.compressed = photo.analysis.degradation === "jpeg";
    state.measured = photo.analysis.degradation === "noise" ? Math.round(photo.analysis.noise * 2) / 2 : 0;
    state.strokes = [];
    paint(false);
    $("jpeg-field").hidden = !state.compressed;
    form.preset.value = "measured";
    applyPreset("measured");
    $("file-name").textContent = file.name;
    $("file-size").textContent = `${photo.width} × ${photo.height} píxeles`;
    $("finding").textContent = describeFinding(photo.analysis);
    $("empty").hidden = $("about").hidden = true;
    for (const id of ["viewer", "toolbar", "file", "options"]) $(id).hidden = false;
    $("report").hidden = true;
    working(false);
    show("before");
    fit();
  } catch (error) {
    say(error.message);
  } finally {
    $("choose").disabled = false;
    $("picker").value = "";
  }
}

$("choose").onclick = $("replace").onclick = () => $("picker").click();
$("picker").onchange = (event) => open(event.target.files[0]);
document.addEventListener("dragover", (event) => { event.preventDefault(); $("stage").classList.add("dropping"); });
document.addEventListener("dragleave", (event) => { if (!event.relatedTarget) $("stage").classList.remove("dropping"); });
document.addEventListener("drop", (event) => { event.preventDefault(); $("stage").classList.remove("dropping"); open(event.dataTransfer.files[0]); });
document.addEventListener("paste", (event) => { if (event.clipboardData.files.length) open(event.clipboardData.files[0]); });

/* Viewer */

const source = (name) => `/api/photos/${state.id}/${name}.png?v=${state.version}`;
const NAMES = { before: "Original", after: "Resultado", difference: "Lo quitado" };

function show(view) {
  state.view = view;
  const comparing = view === "compare";
  const under = comparing ? "after" : view;
  $("under").src = source(under);
  $("under").alt = `${NAMES[under]}: ${state.name}`;
  $("over").hidden = $("divider").hidden = !comparing;
  if (comparing) $("over").src = source("before");
  $("tag-left").textContent = comparing ? "Original" : NAMES[view];
  $("tag-right").textContent = comparing ? "Resultado" : "";
  for (const button of $("views").children) {
    button.setAttribute("aria-checked", button.dataset.view === view);
    button.tabIndex = button.dataset.view === view ? 0 : -1;
    button.disabled = button.dataset.view !== "before" && !state.hasResult;
  }
  draw();
}

function draw() {
  const { width, height, zoom, x, y } = state;
  const sheet = $("sheet");
  sheet.style.width = `${width}px`;
  sheet.style.height = `${height}px`;
  sheet.style.transform = `translate(${x}px, ${y}px) scale(${zoom})`;
  sheet.classList.toggle("pixels", zoom * devicePixelRatio >= 3);
  $("marks").hidden = !state.strokes.length || state.view !== "before";
  const position = state.split * $("viewer").clientWidth;
  $("divider").style.left = `${position}px`;
  $("divider").setAttribute("aria-valuenow", Math.round(state.split * 100));
  const cut = Math.min(Math.max((position - x) / zoom, 0), width);
  $("over").style.clipPath = `inset(0 ${width - cut}px 0 0)`;
  $("zoom-value").textContent = `${Math.round(zoom * devicePixelRatio * 100)} %`;
}

function fit() {
  const { clientWidth, clientHeight } = $("viewer");
  const zoom = Math.min((clientWidth - 32) / state.width, (clientHeight - 140) / state.height, 4);
  Object.assign(state, { zoom, x: (clientWidth - state.width * zoom) / 2, y: (clientHeight - state.height * zoom) / 2, split: 0.5 });
  draw();
}

function zoomTo(zoom, cx = $("viewer").clientWidth / 2, cy = $("viewer").clientHeight / 2) {
  zoom = Math.min(Math.max(zoom, 0.02), 32);
  state.x = cx - ((cx - state.x) * zoom) / state.zoom;
  state.y = cy - ((cy - state.y) * zoom) / state.zoom;
  state.zoom = zoom;
  draw();
}

function drag(element, onMove) {
  element.addEventListener("pointerdown", (event) => {
    if (event.button || (state.painting && element === $("viewer"))) return;
    event.stopPropagation();
    element.setPointerCapture(event.pointerId);
    $("viewer").classList.toggle("panning", element === $("viewer"));
    let last = event;
    const move = (next) => { onMove(next.clientX - last.clientX, next.clientY - last.clientY, next); last = next; };
    const end = () => { element.removeEventListener("pointermove", move); $("viewer").classList.remove("panning"); };
    element.addEventListener("pointermove", move);
    element.addEventListener("pointerup", end, { once: true });
    element.addEventListener("pointercancel", end, { once: true });
  });
}

drag($("viewer"), (dx, dy) => { state.x += dx; state.y += dy; draw(); });
const setSplit = (value) => { state.split = Math.min(Math.max(value, 0), 1); draw(); };
drag($("divider"), (_dx, _dy, event) => {
  const box = $("viewer").getBoundingClientRect();
  setSplit((event.clientX - box.left) / box.width);
});
$("divider").onkeydown = (event) => {
  const step = { ArrowLeft: -0.02, ArrowRight: 0.02 }[event.key];
  if (step) { event.preventDefault(); setSplit(state.split + step); }
};
$("viewer").addEventListener("wheel", (event) => {
  event.preventDefault();
  const box = $("viewer").getBoundingClientRect();
  zoomTo(state.zoom * Math.exp(-event.deltaY * 0.0015), event.clientX - box.left, event.clientY - box.top);
}, { passive: false });
$("fit").onclick = fit;
$("actual").onclick = () => zoomTo(1 / devicePixelRatio);
$("views").onclick = (event) => { if (event.target.dataset.view) show(event.target.dataset.view); };
$("views").onkeydown = (event) => {
  const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
  if (!step || !state.hasResult) return;
  const buttons = [...$("views").children];
  const next = buttons[(buttons.indexOf(document.activeElement) + step + buttons.length) % buttons.length];
  show(next.dataset.view);
  next.focus();
};
new ResizeObserver(() => { if (state.id) draw(); }).observe($("viewer"));

/* Damage: strokes in photo pixels, over the original */

function trace(canvas, colour) {
  canvas.width = state.width;
  canvas.height = state.height;
  const pen = canvas.getContext("2d");
  pen.lineCap = pen.lineJoin = "round";
  pen.strokeStyle = colour;
  for (const { size, points } of state.strokes) {
    pen.lineWidth = size;
    pen.beginPath();
    pen.moveTo(...points[0]);
    for (const point of points) pen.lineTo(...point);
    pen.stroke();
  }
  return canvas;
}

function refreshMarks() {
  trace($("marks"), getComputedStyle(document.documentElement).getPropertyValue("--signal"));
  $("undo").hidden = $("clear").hidden = !state.strokes.length;
  $("brush-field").hidden = !state.painting;
  $("damage-help").textContent = state.painting
    ? "Pinta un poco más ancho que el daño. Acércate con la rueda del ratón."
    : "Píntalos encima y se rellenan con lo que hay alrededor.";
  draw();
}

function paint(on) {
  state.painting = on;
  $("paint").setAttribute("aria-pressed", on);
  $("paint").textContent = on ? "Terminar" : "Marcar daños";
  $("viewer").classList.toggle("painting", on);
  if (on) show("before");
  refreshMarks();
}

$("paint").onclick = () => paint(!state.painting);
$("undo").onclick = () => { state.strokes.pop(); refreshMarks(); };
$("clear").onclick = () => { state.strokes = []; refreshMarks(); };

$("viewer").addEventListener("pointerdown", (event) => {
  if (!state.painting || event.button) return;
  $("viewer").setPointerCapture(event.pointerId);
  const box = $("viewer").getBoundingClientRect();
  const at = ({ clientX, clientY }) => [(clientX - box.left - state.x) / state.zoom, (clientY - box.top - state.y) / state.zoom];
  state.strokes.push({ size: form.brush.value / state.zoom, points: [at(event)] });
  refreshMarks();
  const move = (next) => {
    state.strokes.at(-1).points.push(...(next.getCoalescedEvents?.() ?? [next]).map(at));
    trace($("marks"), getComputedStyle(document.documentElement).getPropertyValue("--signal"));
  };
  const end = () => $("viewer").removeEventListener("pointermove", move);
  $("viewer").addEventListener("pointermove", move);
  $("viewer").addEventListener("pointerup", end, { once: true });
  $("viewer").addEventListener("pointercancel", end, { once: true });
});

async function sendMarks(id) {
  const canvas = trace(document.createElement("canvas"), "#fff");
  const body = new FormData();
  body.append("file", await new Promise((resolve) => canvas.toBlob(resolve)), "marks.png");
  await call(`/api/photos/${id}/mask`, { method: "POST", body });
}

/* Restoration */

/* Presets only move the sliders; the measured noise is the floor. */
const PRESETS = { measured: [0, 0], soft: [4, 0.3], medium: [8, 0.4], strong: [14, 0.5] };

function applyPreset(name) {
  const [noise, blur] = PRESETS[name];
  form.noise.value = Math.max(noise, state.measured);
  form.blur.value = blur;
  refreshOptions();
}

const MODE_HELP = {
  rebuild: "Quita el ruido y dibuja el detalle que falta. Nítida, pero en parte inventada.",
  faithful: "Solo limpia. Más suave, sin nada que no esté en el archivo.",
};
const REBUILD_HELP = {
  1: "Para fotos enfocadas con ruido o compresión.",
  1.5: "Para la mayoría de las fotos.",
  2: "Para fotos algo borrosas.",
  3: "Para fotos muy borrosas. Puede cambiar los rasgos de una cara.",
};

/* The last mode is remembered in this browser; without storage, nothing breaks. */
const memory = {
  get: () => { try { return localStorage.getItem("mode"); } catch { return null; } },
  set: (mode) => { try { localStorage.setItem("mode", mode); } catch { /* not remembered */ } },
};

function refreshOptions() {
  const rebuilding = form.mode.value === "rebuild";
  for (const part of document.querySelectorAll(".only-rebuild")) part.hidden = !rebuilding;
  for (const part of document.querySelectorAll(".only-faithful")) part.hidden = rebuilding;
  if (!rebuilding && state.painting) paint(false);
  $("mode-help").textContent = MODE_HELP[form.mode.value];
  $("rebuild-help").textContent = REBUILD_HELP[form.rebuild.value];
  $("invented-value").textContent = `${form.invented.value} %`;
  $("brush-value").textContent = `${form.brush.value} px`;
  const show = (input, unit) => (Number(input.value) ? `${Number(input.value).toLocaleString("es")} ${unit}` : "No");
  $("noise-value").textContent = show(form.noise, "niveles");
  $("blur-value").textContent = show(form.blur, "px");
}
form.oninput = refreshOptions;
for (const option of form.mode) option.onchange = () => memory.set(form.mode.value);
$("presets").oninput = (event) => { event.stopPropagation(); applyPreset(event.target.value); };
form.blur.oninput = () => { if (form.blur.value > 0 && form.blur.value < 0.3) form.blur.value = 0.3; };

function working(on) {
  $("run").hidden = on;
  $("progress").hidden = !on;
}

form.onsubmit = async (event) => {
  event.preventDefault();
  say("");
  const rebuilding = form.mode.value === "rebuild";
  const idle = !Number(form.noise.value) && !Number(form.blur.value) && form.scale.value === "1" && !(state.compressed && form.jpeg.checked);
  if (!rebuilding && idle) {
    say("Con estos ajustes no cambiaría nada. Elige «Suave» o «Medio», o sube «Quitar ruido».");
    return;
  }
  const id = state.id;
  const options = rebuilding
    ? { rebuild: Number(form.rebuild.value), invented: form.invented.value / 100, faces: form.faces.checked, repair: state.strokes.length > 0 }
    : { noise: Number(form.noise.value), blur: Number(form.blur.value), jpeg: form.jpeg.checked, engine: form.engine.value };
  options.scale = Number(form.scale.value);
  if (state.painting) paint(false);
  try {
    if (options.repair) await sendMarks(id);
    await call(`/api/photos/${id}/restore`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(options) });
    working(true);
    $("report").hidden = true;
    await follow(id);
  } catch (error) {
    if (state.id !== id) return;
    working(false);
    say(error.message);
  }
};
$("cancel").onclick = () => call(`/api/photos/${state.id}/cancel`, { method: "POST" }).catch((error) => say(error.message));

function remaining(started, progress) {
  const seconds = ((performance.now() - started) / 1000) * (1 / progress - 1);
  if (progress < 0.05 || seconds < 5) return "";
  return seconds < 90 ? `, quedan ${Math.ceil(seconds / 5) * 5} s` : `, quedan ${Math.round(seconds / 60)} min`;
}

async function follow(id) {
  const started = performance.now();
  while (state.id === id) {
    const job = await call(`/api/photos/${id}`);
    $("bar").value = job.progress;
    $("percent").textContent = `${Math.round(job.progress * 100)} %${remaining(started, job.progress)}`;
    if (job.state !== "working") {
      if (state.id !== id) return;
      working(false);
      if (job.state === "failed") throw new Error(job.error);
      if (job.state === "done") finish(job.report);
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
}

const ENGINES = { drunet: "DRUNet", ffdnet: "FFDNet", tv: "variación total" };

function finish(report) {
  state.version += 1;
  state.hasResult = report.changed;
  $("summary").textContent = report.changed ? report.steps.map((step, index) => (index ? step[0].toLowerCase() + step.slice(1) : step)).join(", ") : "No había nada que corregir";
  $("summary-detail").textContent = report.changed
    ? `${report.width} × ${report.height} píxeles${report.generated ? "" : `, con ${ENGINES[report.engine]}`}`
    : "La foto se queda como estaba.";
  $("caution").hidden = !report.generated;
  const difference = report.generated ? "Lo inventado" : "Lo quitado";
  document.querySelector("[data-view=difference]").textContent = difference;
  NAMES.difference = `${difference}, aumentado ${report.difference_gain} veces`;
  $("checks").replaceChildren(...report.checks.map(({ name, passed, value, detail }) => {
    const item = document.createElement("li");
    item.classList.toggle("failed", !passed);
    for (const [tag, text] of [["strong", name], ["span", value], ["p", detail]]) {
      item.append(Object.assign(document.createElement(tag), { textContent: text }));
    }
    return item;
  }));
  $("download").hidden = !report.changed;
  $("download").href = source("after");
  $("download").download = `${state.name}_${report.generated ? "reconstruida" : "veraz"}.png`;
  $("report").hidden = false;
  show(report.changed ? "compare" : "before");
  $("report").scrollIntoView({ block: "nearest" });
}

call("/api/system").then(({ gpu, engines, rebuild, faces }) => {
  $("device").textContent = gpu ?? "Procesador (sin GPU)";
  for (const option of form.engine.options) option.disabled = option.value !== "auto" && !engines.includes(option.value);
  const remembered = memory.get();
  form.mode.value = !rebuild || remembered === "faithful" ? "faithful" : "rebuild";
  form.mode[0].disabled = !rebuild;
  form.faces.disabled = !faces;
  if (!faces) form.faces.checked = false;
  if (!rebuild || !faces) say("Faltan modelos para reconstruir. Conéctate a internet, cierra Veraz y vuelve a abrirlo con iniciar.bat.");
  refreshOptions();
}).catch((error) => say(error.message));
