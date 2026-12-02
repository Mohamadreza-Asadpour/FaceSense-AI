/* ==========================================================================
   FaceSense AI — console runtime
   Engine A (default): in-browser TensorFlow.js via face-api.js (WebGL)
   Engine B (toggle):  FastAPI backend at API_BASE
   ========================================================================== */
"use strict";

/* ------------------------------ config ------------------------------ */
const FACEAPI_VERSION = "1.7.13";
const MODEL_SOURCES = [
  `https://cdn.jsdelivr.net/npm/@vladmandic/face-api@${FACEAPI_VERSION}/model`,
  "https://raw.githubusercontent.com/vladmandic/face-api/master/model",
];
const API_BASE =
  new URLSearchParams(location.search).get("api") || "http://localhost:8000";
const MAX_BYTES = 10 * 1024 * 1024;
const COSINE_THRESHOLD = 0.55; // face-api FaceNet-128D convention
const AGE_UNCERTAINTY = 4;
const EMOTIONS = [
  { key: "happy", label: "HAPPY", glyph: "😀" },
  { key: "sad", label: "SAD", glyph: "😢" },
  { key: "angry", label: "ANGRY", glyph: "😡" },
  { key: "neutral", label: "NEUTRAL", glyph: "😐" },
  { key: "surprised", label: "SURPRISE", glyph: "😮" },
  { key: "fearful", label: "FEAR", glyph: "😨" },
  { key: "disgusted", label: "DISGUST", glyph: "🤢" },
];
const PIPELINE_STEPS = [
  "DECODE INPUT",
  "FACE DETECTION · SSD",
  "EXPRESSION NET · FER-2013",
  "AGE · GENDER NET",
  "FACE EMBEDDING · 128-D",
  "COMPILE REPORT",
];

/* ------------------------------ icons ------------------------------ */
const ICONS = {
  upload:
    '<path d="M12 15V4m0 0L8 8m4-4 4 4"/><path d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>',
  scan: '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><path d="M3 12h18"/>',
  face: '<path d="M4 8V6a2 2 0 0 1 2-2h2"/><path d="M16 4h2a2 2 0 0 1 2 2v2"/><path d="M20 16v2a2 2 0 0 1-2 2h-2"/><path d="M8 20H6a2 2 0 0 1-2-2v-2"/><circle cx="9" cy="10" r="1"/><circle cx="15" cy="10" r="1"/><path d="M9.5 14c.6.9 1.5 1.4 2.5 1.4s1.9-.5 2.5-1.4"/>',
  calendar:
    '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M8 3v4M16 3v4M3 10h18"/>',
  user: '<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4 3.6-6.5 8-6.5s8 2.5 8 6.5"/>',
  compare:
    '<path d="M8 3 4 7l4 4"/><path d="M4 7h16"/><path d="m16 21 4-4-4-4"/><path d="M20 17H4"/>',
  activity: '<path d="M3 12h4l2-7 4 14 2-7h6"/>',
  check: '<path d="m5 13 4 4L19 7"/>',
  alert:
    '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
  x: '<path d="M6 6l12 12M18 6 6 18"/>',
  image:
    '<rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="8.5" cy="10" r="1.5"/><path d="m21 15-5-5-9 9"/>',
  cpu: '<rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
  lock: '<rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><path d="M12 8h.01"/>',
};
function icon(name, size = 16) {
  return `<svg class="ic" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] || ""}</svg>`;
}

/* ------------------------------ helpers ------------------------------ */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const pad = (n) => String(n).padStart(2, "0");
const easeOutCubic = (k) => 1 - Math.pow(1 - k, 3);
const delay = (ms) => new Promise((r) => setTimeout(r, ms));

function countTo(el, target, { dec = 1, dur = 800, suffix = "" } = {}) {
  const from = parseFloat(el.dataset.v || "0") || 0;
  const t0 = performance.now();
  (function frame(now) {
    const k = Math.min(1, (now - t0) / dur);
    const v = from + (target - from) * easeOutCubic(k);
    el.textContent = v.toFixed(dec) + suffix;
    if (k >= 1) el.dataset.v = target;
    else requestAnimationFrame(frame);
  })(t0);
}

function toast(msg, type = "info") {
  const map = { info: "cpu", error: "alert", success: "check", warn: "alert" };
  const el = document.createElement("div");
  el.className = `toast toast--${type}`;
  el.innerHTML = `${icon(map[type] || "cpu", 15)}<span>${msg}</span>`;
  $("#toasts").appendChild(el);
  setTimeout(() => {
    el.classList.add("out");
    setTimeout(() => el.remove(), 350);
  }, 4200);
}

/* ------------------------------ state ------------------------------ */
const S = {
  file: null,
  img: null,
  faces: [],
  active: 0,
  boxRaf: 0,
  mode: "browser",
  apiOk: false,
  modelsReady: false,
  modelsPromise: null,
  running: false,
  runningCompare: false,
  gaugeV: 0,
  match: { a: null, b: null }, // each: { file, img, box, score, descriptor }
};
let DET_OPTS = null;
const emoRows = {};

/* ------------------------------ boot ------------------------------ */
document.addEventListener("DOMContentLoaded", boot);

async function boot() {
  injectIcons();
  buildPipeline();
  buildEmotionBars();
  buildAgeScale();
  buildGauge();
  buildIdleSchematic();
  wireEvents();

  if (!window.faceapi) {
    setChips("failed");
    setStatus("error", "RUNTIME OFFLINE");
    toast(
      "Could not load the neural runtime — check your connection to the CDN.",
      "error",
    );
    return;
  }
  try {
    await faceapi.tf.setBackend("webgl");
  } catch (_) {
    /* cpu fallback */
  }
  await faceapi.tf.ready();
  const runtime = (faceapi.tf.getBackend() || "wasm").toUpperCase();

  S.modelsPromise = loadModels();
  setStatus("loading", `LOADING MODELS · 0/4`);
  const ok = await S.modelsPromise;

  if (ok) {
    S.modelsReady = true;
    // 0.5 (up from the library default 0.5→0.4 many demos use) trims spurious
    // low-confidence boxes on cluttered backgrounds without missing real faces.
    DET_OPTS = new faceapi.SsdMobilenetv1Options({ minConfidence: 0.55 });
    setStatus("online", `ENGINE ONLINE · ${runtime}`);
    if (S.file) $("#analyzeBtn").disabled = false;
    toast("Neural engine online — drop a portrait to begin.", "success");
  } else {
    setChips("failed");
    setStatus("error", "MODELS UNAVAILABLE");
    toast(
      "Model weights could not be fetched — analysis is disabled.",
      "error",
    );
  }
}

async function loadModels() {
  const groups = [
    { nets: ["ssdMobilenetv1", "faceLandmark68Net"], chip: "chip-detector" },
    { nets: ["faceExpressionNet"], chip: "chip-expression" },
    { nets: ["ageGenderNet"], chip: "chip-attributes" },
    { nets: ["faceRecognitionNet"], chip: "chip-embedding" },
  ];
  for (const src of MODEL_SOURCES) {
    try {
      let done = 0;
      for (const g of groups) {
        setChip(g.chip, "loading");
        for (const n of g.nets) await faceapi.nets[n].loadFromUri(src);
        setChip(g.chip, "ready");
        done += 1;
        setStatus("loading", `LOADING MODELS · ${done}/4`);
      }
      return true;
    } catch (e) {
      console.warn("Model source failed:", src, e);
      groups.forEach((g) => setChip(g.chip, "loading"));
    }
  }
  return false;
}
function setChip(id, state) {
  const c = $("#" + id);
  if (!c) return;
  c.className = `model-chip ${state}`;
  c.querySelector(".mc-state").textContent =
    state === "ready" ? "READY" : state === "failed" ? "FAILED" : "LOADING";
}
function setChips(state) {
  [
    "chip-detector",
    "chip-expression",
    "chip-attributes",
    "chip-embedding",
  ].forEach((i) => setChip(i, state));
}
function setStatus(kind, text) {
  $("#engineStatus").className = `engine-status ${kind}`;
  $("#statusText").textContent = text;
}

function injectIcons() {
  $$("[data-icon]").forEach((el) => {
    el.innerHTML = icon(el.dataset.icon, parseInt(el.dataset.size || "16", 10));
  });
}

/* ------------------------------ idle schematic (68-landmark-style point cloud) -------- */
function buildIdleSchematic() {
  const pts = [],
    lines = [];
  const P = (x, y) => pts.push([x, y]);
  for (let i = 0; i < 17; i++) {
    // face contour
    const a = -Math.PI / 2 + (i / 17) * 2 * Math.PI;
    lines.push([100 + 56 * Math.cos(a), 128 + 86 * Math.sin(a)]);
  }
  const brow = (x0) => {
    const arr = [];
    for (let i = 0; i <= 4; i++) {
      const t = i / 4;
      arr.push([x0 + 24 * t, 99 - 6 * Math.sin(Math.PI * t)]);
    }
    return arr;
  };
  const eye = (cx) => {
    const arr = [];
    for (let i = 0; i < 6; i++) {
      const a = (i / 6) * 2 * Math.PI;
      arr.push([cx + 11 * Math.cos(a), 114 + 4.5 * Math.sin(a)]);
    }
    return arr;
  };
  const mouth = [];
  for (let i = 0; i <= 6; i++) {
    const t = i / 6;
    mouth.push([82 + 36 * t, 160 + 10 * 4 * t * (1 - t)]);
  }
  const nose = [
    [100, 120],
    [100, 132],
    [94, 142],
    [100, 145],
  ];
  const poly = (arr) => {
    arr.forEach((p) => P(p[0], p[1]));
    return arr.map((p) => p.join(",")).join(" ");
  };

  let svg = `<polyline points="${poly(lines)}"/>`;
  svg += `<polyline points="${poly(brow(66))}"/><polyline points="${poly(brow(110))}"/>`;
  svg += `<polyline points="${poly(eye(78))}"/><polyline points="${poly(eye(122))}"/>`;
  svg += `<polyline points="${poly(mouth)}"/>`;
  nose.forEach((p) => P(p[0], p[1]));
  svg += pts
    .map(
      (p, i) =>
        `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="1.7" style="animation-delay:${(i * 0.11).toFixed(2)}s"/>`,
    )
    .join("");
  $("#idleSchematic").innerHTML = svg;
}

/* ------------------------------ pipeline UI ------------------------------ */
function buildPipeline() {
  $("#pipeline").innerHTML = PIPELINE_STEPS.map(
    (label, i) =>
      `<li class="step" data-step="${i}"><span class="st-dot"></span><span class="st-name">${label}</span><span class="st-time">—</span></li>`,
  ).join("");
}
function setStep(i, state, ms) {
  const el = $(`[data-step="${i}"]`);
  if (!el) return;
  el.className = `step ${state}`;
  el.querySelector(".st-time").textContent =
    state === "done" && ms != null
      ? `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} MS`
      : state === "skip"
        ? "SKIPPED"
        : "—";
}
function resetSteps() {
  $$(".step").forEach((el) => {
    el.className = "step";
    el.querySelector(".st-time").textContent = "—";
  });
  $("#pipelineTotal").textContent = "— MS";
}
const fmtMs = (ms) => `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} MS`;

/* ------------------------------ image loading ------------------------------ */
async function loadMainImage(file) {
  if (!file || !file.type.startsWith("image/"))
    return toast("That file is not an image.", "error");
  if (file.size > MAX_BYTES)
    return toast("Image exceeds the 10 MB limit.", "error");
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.src = url;
  try {
    await img.decode();
  } catch (_) {
    return toast("Could not decode this image.", "error");
  }

  S.file = file;
  S.img = img;
  S.faces = [];
  S.active = 0;
  $("#idleSchematic").style.opacity = "0";
  $("#idleCaption").style.opacity = "0";
  const photo = $("#stagePhoto");
  photo.src = url;
  photo.style.display = "block";
  $("#hudSrc").textContent =
    `${file.name.toUpperCase().slice(0, 24)} · ${img.naturalWidth}×${img.naturalHeight}`;
  $("#hudState").textContent = "READY";

  $("#dropzone").classList.add("hidden");
  $("#filePreview").classList.remove("hidden");
  $("#fpThumb").src = url;
  $("#fpName").textContent = file.name;
  $("#fpMeta").textContent =
    `${(file.size / 1024).toFixed(0)} KB · ${img.naturalWidth}×${img.naturalHeight}`;

  resetPanels();
  resetSteps();
  clearOverlay();
  $("#faceChips").style.display = "none";
  if (S.modelsReady) $("#analyzeBtn").disabled = false;
  else
    toast("Models are still loading — analysis unlocks in a moment.", "info");
}

function clearMain() {
  S.file = null;
  S.img = null;
  S.faces = [];
  $("#stagePhoto").removeAttribute("src");
  $("#stagePhoto").style.display = "none";
  $("#idleSchematic").style.opacity = "1";
  $("#idleCaption").style.opacity = "1";
  $("#hudSrc").textContent = "NO INPUT";
  $("#hudState").textContent = "STANDBY";
  $("#dropzone").classList.remove("hidden");
  $("#filePreview").classList.add("hidden");
  $("#analyzeBtn").disabled = true;
  resetPanels();
  resetSteps();
  clearOverlay();
  $("#faceChips").style.display = "none";
}

/* ------------------------------ geometry / drawing ------------------------------ */
function sizeOverlay(canvas, host) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = host.clientWidth,
    h = host.clientHeight;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}
function containRect(natW, natH, w, h) {
  const s = Math.min(w / natW, h / natH);
  return { x: (w - natW * s) / 2, y: (h - natH * s) / 2, s };
}
function clearOverlay() {
  const c = $("#stageOverlay");
  c.getContext("2d").clearRect(0, 0, c.width, c.height);
}
function brackets(ctx, x, y, w, h, color, lw) {
  const L = Math.max(10, Math.min(w, h) * 0.28);
  ctx.strokeStyle = color;
  ctx.lineWidth = lw;
  ctx.beginPath();
  ctx.moveTo(x, y + L);
  ctx.lineTo(x, y);
  ctx.lineTo(x + L, y);
  ctx.moveTo(x + w - L, y);
  ctx.lineTo(x + w, y);
  ctx.lineTo(x + w, y + L);
  ctx.moveTo(x + w, y + h - L);
  ctx.lineTo(x + w, y + h);
  ctx.lineTo(x + w - L, y + h);
  ctx.moveTo(x + L, y + h);
  ctx.lineTo(x, y + h);
  ctx.lineTo(x, y + h - L);
  ctx.stroke();
}
function drawLabel(ctx, x, y, text, active) {
  ctx.font = '600 11px "JetBrains Mono", monospace';
  const tw = ctx.measureText(text).width;
  let ly = y - 22;
  if (ly < 2) ly = y + 4;
  ctx.fillStyle = "rgba(4, 8, 20, .85)";
  ctx.fillRect(x, ly, tw + 14, 17);
  ctx.fillStyle = active ? "#7C6CFF" : "#9AA3BC";
  ctx.fillText(text, x + 7, ly + 12);
}

function drawBoxes(animate) {
  if (S.boxRaf) cancelAnimationFrame(S.boxRaf);
  const host = $("#stage"),
    canvas = $("#stageOverlay");
  const { ctx, w, h } = sizeOverlay(canvas, host);
  ctx.clearRect(0, 0, w, h);
  if (!S.img) return;
  const r = containRect(S.img.naturalWidth, S.img.naturalHeight, w, h);
  const t0 = performance.now();
  const frame = (now) => {
    const k = animate ? Math.min(1, (now - t0) / 420) : 1;
    const e = easeOutCubic(k);
    ctx.clearRect(0, 0, w, h);
    S.faces.forEach((f, i) => {
      const active = i === S.active;
      const cx = r.x + (f.box.x + f.box.w / 2) * r.s;
      const cy = r.y + (f.box.y + f.box.h / 2) * r.s;
      const bw = f.box.w * r.s * (0.7 + 0.3 * e);
      const bh = f.box.h * r.s * (0.7 + 0.3 * e);
      const x = cx - bw / 2,
        y = cy - bh / 2;
      ctx.globalAlpha = 0.25 + 0.75 * e;
      ctx.strokeStyle = active
        ? "rgba(124,108,255,0.28)"
        : "rgba(126,136,163,0.22)";
      ctx.lineWidth = 1;
      ctx.strokeRect(x, y, bw, bh);
      brackets(
        ctx,
        x,
        y,
        bw,
        bh,
        active ? "#7C6CFF" : "rgba(154,163,188,0.9)",
        active ? 2 : 1.5,
      );
      drawLabel(
        ctx,
        x,
        y,
        `FACE ${pad(i + 1)} · ${(f.score * 100).toFixed(1)}%`,
        active,
      );
      ctx.globalAlpha = 1;
    });
    if (k < 1) S.boxRaf = requestAnimationFrame(frame);
  };
  frame(t0);
}

/* ------------------------------ browser engine ------------------------------ */
function boxOf(it) {
  // Plain faceapi.detectAllFaces() results expose box/score directly; results
  // chained with .withFaceExpressions()/.withAgeAndGender()/.withFaceDescriptor()
  // wrap them under a nested `.detection` object instead.
  const b = it.detection ? it.detection.box : it.box;
  return { x: b.x, y: b.y, w: b.width, h: b.height };
}
function scoreOf(it) {
  return it.detection ? it.detection.score : it.score;
}
function iouR(a, b) {
  const x1 = Math.max(a.x, b.x),
    y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w),
    y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const uni = a.w * a.h + b.w * b.h - inter;
  return uni ? inter / uni : 0;
}
function attach(base, items, assign) {
  if (!items || !items.length) return;
  if (items.length === base.length) {
    base.forEach((f, i) => assign(f, items[i]));
    return;
  }
  items.forEach((it) => {
    const b = boxOf(it);
    let best = -1,
      v = 0.3;
    base.forEach((f, i) => {
      const io = iouR(f.box, b);
      if (io > v) {
        v = io;
        best = i;
      }
    });
    if (best >= 0) assign(base[best], it);
  });
}

async function browserAnalyze() {
  const out = { faces: [], engine: "browser" };

  setStep(0, "running");
  let t = performance.now();
  await S.img.decode();
  setStep(0, "done", performance.now() - t);

  setStep(1, "running");
  t = performance.now();
  const dets = await faceapi.detectAllFaces(S.img, DET_OPTS);
  setStep(1, "done", performance.now() - t);
  out.faces = dets.map((d) => ({
    box: boxOf(d),
    score: scoreOf(d),
    expressions: null,
    age: null,
    gender: null,
    genderProbability: null,
    descriptor: null,
  }));
  drawBoxes(true); // faces appear as soon as they're found
  $("#hudState").textContent = `FACES: ${pad(out.faces.length)}`;
  if (!out.faces.length) {
    for (let i = 2; i < 6; i++) setStep(i, "skip");
    return out;
  }

  setStep(2, "running");
  t = performance.now();
  const exprs = await faceapi
    .detectAllFaces(S.img, DET_OPTS)
    .withFaceExpressions();
  setStep(2, "done", performance.now() - t);

  setStep(3, "running");
  t = performance.now();
  const ags = await faceapi.detectAllFaces(S.img, DET_OPTS).withAgeAndGender();
  setStep(3, "done", performance.now() - t);

  setStep(4, "running");
  t = performance.now();
  const dscs = await faceapi
    .detectAllFaces(S.img, DET_OPTS)
    .withFaceLandmarks()
    .withFaceDescriptors();
  setStep(4, "done", performance.now() - t);

  setStep(5, "running");
  t = performance.now();
  attach(out.faces, exprs, (f, it) => {
    f.expressions = it.expressions;
  });
  attach(out.faces, ags, (f, it) => {
    f.age = it.age;
    f.gender = it.gender;
    f.genderProbability = it.genderProbability;
  });
  attach(out.faces, dscs, (f, it) => {
    f.descriptor = it.descriptor;
  });
  setStep(5, "done", performance.now() - t);
  return out;
}

/* ------------------------------ API engine ------------------------------ */
async function postForm(path, fields) {
  const fd = new FormData();
  fields.forEach(([k, v]) => fd.append(k, v));
  const res = await fetch(API_BASE + path, { method: "POST", body: fd });
  if (!res.ok) {
    let msg = `API error ${res.status}`;
    try {
      const j = await res.json();
      if (j.detail) msg = j.detail;
    } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}
async function pingApi() {
  const c = new AbortController();
  setTimeout(() => c.abort(), 3000);
  try {
    const r = await fetch(API_BASE + "/health", { signal: c.signal });
    return r.ok;
  } catch (_) {
    return false;
  }
}

async function apiAnalyze() {
  const data = await postForm("/analyze", [["image", S.file]]);
  const steps = data.steps || [];
  // map server steps -> console steps (attributes cover both expression + age/gender)
  const mapping = [
    [0, 0],
    [1, 1],
    [2, 2],
    [2, 3],
    [3, 4],
  ];
  for (const [srv, step] of mapping) {
    setStep(step, "running");
    await delay(110);
    setStep(step, steps[srv] != null ? "done" : "skip", steps[srv]?.ms);
  }
  const used = mapping.reduce((s, [srv]) => s + (steps[srv]?.ms || 0), 0);
  setStep(5, "running");
  await delay(90);
  setStep(5, "done", Math.max(0, (data.processing_ms || 0) - used));
  return {
    engine: "api",
    totalMs: data.processing_ms,
    faces: (data.faces || []).map((f) => ({
      box: f.box,
      score: f.confidence ?? 0.9,
      expressions: f.emotion_scores || null,
      age: f.age ?? null,
      gender: (f.gender || "").toLowerCase(),
      genderProbability: f.gender_confidence ?? null,
      descriptor: f.embedding ? Float32Array.from(f.embedding) : null,
    })),
  };
}

/* ------------------------------ analysis orchestration ------------------------------ */
async function runAnalysis() {
  if (!S.file || S.running) return;
  if (!S.modelsReady) {
    toast("Models are still loading.", "warn");
    return;
  }
  S.running = true;

  const btn = $("#analyzeBtn"),
    stage = $("#stage");
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span><span>ANALYZING</span>';
  stage.classList.add("scanning");
  $("#hudState").textContent = "ANALYZING";
  resetPanels();
  resetSteps();
  clearOverlay();
  $("#faceChips").style.display = "none";

  const t0 = performance.now();
  try {
    const result =
      S.mode === "api" && S.apiOk ? await apiAnalyze() : await browserAnalyze();

    S.faces = result.faces;
    S.active = 0;
    const total = result.totalMs ?? performance.now() - t0;

    if (!S.faces.length) {
      $("#hudState").textContent = "NO FACES DETECTED";
      toast(
        "No faces detected — try a clearer, front-facing portrait.",
        "error",
      );
    } else {
      renderChips();
      renderPanels();
      drawBoxes(true);
      $("#hudState").textContent =
        `COMPLETE · ${S.faces.length} FACE${S.faces.length > 1 ? "S" : ""} · ${fmtMs(total)}`;
      if (S.faces.length > 1)
        toast(
          `${S.faces.length} faces detected — pick a chip below the stage to switch.`,
          "info",
        );
    }
    $("#pipelineTotal").textContent = fmtMs(total);
  } catch (e) {
    console.error(e);
    toast(e.message || "Analysis failed unexpectedly.", "error");
    $("#hudState").textContent = "ERROR";
  } finally {
    stage.classList.remove("scanning");
    S.running = false;
    btn.innerHTML = `${icon("scan", 15)}<span>RUN ANALYSIS</span>`;
    btn.disabled = !S.file;
  }
}

/* ------------------------------ result panels ------------------------------ */
function buildEmotionBars() {
  const host = $("#emoBars");
  EMOTIONS.forEach((e) => {
    const row = document.createElement("div");
    row.className = "ebar";
    row.innerHTML = `<span class="eb-label"><i>${e.glyph}</i>${e.label}</span>
      <span class="eb-track"><span class="eb-fill"></span></span><span class="eb-val">—</span>`;
    host.appendChild(row);
    emoRows[e.key] = {
      row,
      fill: row.querySelector(".eb-fill"),
      val: row.querySelector(".eb-val"),
    };
  });
}

function buildAgeScale() {
  const W = 320,
    H = 46,
    padX = 8,
    axisY = 26;
  let s = `<line x1="${padX}" y1="${axisY}" x2="${W - padX}" y2="${axisY}" stroke="rgba(126,136,163,.35)"/>`;
  for (let a = 0; a <= 80; a += 10) {
    const x = padX + (a / 80) * (W - 2 * padX),
      major = a % 20 === 0;
    s += `<line x1="${x}" y1="${axisY - (major ? 7 : 4)}" x2="${x}" y2="${axisY}" stroke="rgba(126,136,163,.4)"/>`;
    if (major)
      s += `<text x="${x}" y="${axisY + 15}" fill="rgba(126,136,163,.75)" font-size="8" font-family="JetBrains Mono" text-anchor="middle">${a}</text>`;
  }
  s += `<g id="ageMark" opacity="0"><rect id="ageBand" y="${axisY - 12}" height="9" fill="rgba(124,108,255,.18)"/>
        <line id="ageLine" y1="${axisY - 15}" y2="${axisY + 5}" stroke="#7C6CFF" stroke-width="2"/></g>`;
  $("#ageScale").innerHTML = s;
}
function updateAgeScale(age) {
  const padX = 8,
    W = 320;
  const x = (a) => padX + (Math.max(0, Math.min(80, a)) / 80) * (W - 2 * padX);
  const band = $("#ageBand"),
    line = $("#ageLine");
  band.setAttribute("x", x(age - AGE_UNCERTAINTY));
  band.setAttribute(
    "width",
    x(age + AGE_UNCERTAINTY) - x(age - AGE_UNCERTAINTY),
  );
  const lx = x(age);
  line.setAttribute("x1", lx);
  line.setAttribute("x2", lx);
  $("#ageMark").setAttribute("opacity", "1");
}

function renderPanels() {
  const f = S.faces[S.active];
  if (!f) return resetPanels();

  if (f.expressions) {
    let dk = "neutral",
      dv = 0;
    EMOTIONS.forEach((e) => {
      const v = f.expressions[e.key] || 0;
      if (v > dv) {
        dv = v;
        dk = e.key;
      }
    });
    const meta = EMOTIONS.find((e) => e.key === dk);
    $("#emoGlyph").textContent = meta.glyph;
    $("#emoName").textContent = meta.label;
    countTo($("#emoVal"), dv * 100, { dec: 1 });
    EMOTIONS.forEach((e) => {
      const r = emoRows[e.key],
        v = (f.expressions[e.key] || 0) * 100;
      r.fill.style.width = v + "%";
      r.val.textContent = v.toFixed(1) + "%";
      r.row.classList.toggle("dominant", e.key === dk);
    });
    $("#emotionMeta").textContent = `FER-2013 CNN · FACE ${pad(S.active + 1)}`;
    $("#emotionPanel").classList.add("live");
  }
  if (f.age != null) {
    const a = Math.round(f.age);
    countTo($("#ageVal"), a, { dec: 0, dur: 900 });
    $("#ageRange").textContent =
      `EST RANGE ${Math.max(0, a - AGE_UNCERTAINTY)}–${a + AGE_UNCERTAINTY} YEARS`;
    updateAgeScale(a);
    $("#agePanel").classList.add("live");
  }
  if (f.gender) {
    const p = f.genderProbability != null ? f.genderProbability : 0.9;
    const male = f.gender === "male" ? p : 1 - p;
    $("#gMale").textContent = `♂ MALE ${(male * 100).toFixed(1)}%`;
    $("#gFemale").textContent = `♀ FEMALE ${((1 - male) * 100).toFixed(1)}%`;
    $("#gMale").classList.toggle("win", f.gender === "male");
    $("#gFemale").classList.toggle("win", f.gender === "female");
    $("#gMaleFill").style.width = male * 100 + "%";
    $("#gFemaleFill").style.width = (1 - male) * 100 + "%";
    $("#gMarker").style.left = male * 100 + "%";
    $("#genderNote").textContent =
      `PREDICTED ${f.gender.toUpperCase()} · CONFIDENCE ${(p * 100).toFixed(1)}%`;
    $("#genderPanel").classList.add("live");
  }
}

function resetPanels() {
  ["#emotionPanel", "#agePanel", "#genderPanel"].forEach((s) =>
    $(s).classList.remove("live"),
  );
  $("#emoGlyph").textContent = "—";
  $("#emoName").textContent = "STANDBY";
  $("#emoVal").dataset.v = 0;
  $("#emoVal").textContent = "0.0";
  $("#emotionMeta").textContent = "FER-2013 CNN";
  EMOTIONS.forEach((e) => {
    const r = emoRows[e.key];
    r.fill.style.width = "0%";
    r.val.textContent = "—";
    r.row.classList.remove("dominant");
  });
  $("#ageVal").dataset.v = 0;
  $("#ageVal").textContent = "—";
  $("#ageRange").textContent = "NO DATA";
  const mark = $("#ageMark");
  if (mark) mark.setAttribute("opacity", "0");
  $("#gMale").textContent = "♂ MALE —";
  $("#gFemale").textContent = "♀ FEMALE —";
  $("#gMale").classList.remove("win");
  $("#gFemale").classList.remove("win");
  $("#gMaleFill").style.width = "50%";
  $("#gFemaleFill").style.width = "50%";
  $("#gMarker").style.left = "50%";
  $("#genderNote").textContent = "NO DATA";
}

function renderChips() {
  const host = $("#faceChips");
  host.innerHTML = S.faces
    .map(
      (f, i) =>
        `<button type="button" class="chip${i === S.active ? " active" : ""}" data-i="${i}">
      FACE ${pad(i + 1)} · ${(f.score * 100).toFixed(1)}%</button>`,
    )
    .join("");
  host.style.display = S.faces.length ? "flex" : "none";
}

/* ------------------------------ gauge ------------------------------ */
const GAUGE_C = 2 * Math.PI * 62;
function buildGauge() {
  const track = document.createElementNS(
    "http://www.w3.org/2000/svg",
    "circle",
  );
  ["#gaugeArc"].forEach(() => {});
  const arc = $("#gaugeArc");
  $("#gaugeSvg").insertBefore(track, arc);
  track.setAttribute("cx", "80");
  track.setAttribute("cy", "80");
  track.setAttribute("r", "62");
  track.setAttribute("class", "g-track");
  [track, arc].forEach((c) => {
    c.setAttribute("stroke-dasharray", `${GAUGE_C * 0.75} ${GAUGE_C}`);
    c.setAttribute("transform", "rotate(135 80 80)");
  });
  arc.setAttribute("stroke-dasharray", `0 ${GAUGE_C}`);
  setGaugeThreshold(COSINE_THRESHOLD);
}
function setGauge(frac) {
  $("#gaugeArc").setAttribute(
    "stroke-dasharray",
    `${GAUGE_C * 0.75 * frac} ${GAUGE_C}`,
  );
}
function setGaugeThreshold(t) {
  $("#gaugeTick").setAttribute("transform", `rotate(${135 + 270 * t} 80 80)`);
}
function animateGauge(target, onDone) {
  const from = S.gaugeV,
    t0 = performance.now(),
    num = $("#gaugeNum");
  (function frame(now) {
    const k = easeOutCubic(Math.min(1, (now - t0) / 900));
    const v = from + (target - from) * k;
    S.gaugeV = v;
    setGauge(v);
    num.textContent = (v * 100).toFixed(1) + "%";
    if (k < 1) requestAnimationFrame(frame);
    else onDone && onDone();
  })(t0);
}

/* ------------------------------ embedding strips ------------------------------ */
function drawStrip(canvas, descriptor) {
  canvas.closest(".strip-wrap").classList.add("shown");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const mid = canvas.height / 2,
    bw = canvas.width / 128;
  let max = 1e-6;
  for (let i = 0; i < 128; i++) max = Math.max(max, Math.abs(descriptor[i]));
  const scale = (mid - 3) / max;
  for (let i = 0; i < 128; i++) {
    const v = descriptor[i],
      h = Math.max(0.6, Math.abs(v) * scale);
    ctx.fillStyle = v >= 0 ? "rgba(124,108,255,.85)" : "rgba(244,63,94,.75)";
    ctx.fillRect(
      i * bw + 0.4,
      v >= 0 ? mid - h : mid,
      Math.max(1, bw - 0.8),
      h,
    );
  }
}
function resetStrip(slot) {
  const wrap = $(`#stripWrap${slot.toUpperCase()}`);
  wrap.classList.remove("shown");
  const c = wrap.querySelector("canvas");
  c.getContext("2d").clearRect(0, 0, c.width, c.height);
}

/* ------------------------------ match module ------------------------------ */
async function loadTile(slot, file) {
  if (!file || !file.type.startsWith("image/"))
    return toast("That file is not an image.", "error");
  if (file.size > MAX_BYTES)
    return toast("Image exceeds the 10 MB limit.", "error");
  const SLOT = slot.toUpperCase();
  const drop = $(`#tileDrop${SLOT}`),
    img = $(`#tileImg${SLOT}`),
    status = $(`#tileStatus${SLOT}`);

  const url = URL.createObjectURL(file);
  const image = new Image();
  image.src = url;
  try {
    await image.decode();
  } catch (_) {
    return toast("Could not decode this image.", "error");
  }

  img.src = url;
  img.style.display = "block";
  drop.querySelector(".tile-hint").style.display = "none";
  drop.classList.remove("err");
  status.textContent = "SCANNING…";
  status.className = "tile-status";
  match_reset(slot);
  resetStrip(slot);

  if (!S.modelsReady) {
    try {
      await S.modelsPromise;
    } catch (_) {
      status.textContent = "MODELS UNAVAILABLE";
      status.className = "tile-status err";
      return toast("Neural models are not available.", "error");
    }
  }
  const r = await faceapi
    .detectSingleFace(image, DET_OPTS)
    .withFaceLandmarks()
    .withFaceDescriptor();
  if (!r) {
    status.textContent = "NO FACE DETECTED";
    status.className = "tile-status err";
    drop.classList.add("err");
    return toast(`No face found in image ${SLOT}.`, "error");
  }
  S.match[slot] = {
    file,
    img: image,
    box: boxOf(r),
    score: r.detection.score,
    descriptor: r.descriptor,
  };
  status.textContent = `FACE LOCKED · ${(r.detection.score * 100).toFixed(1)}%`;
  status.className = "tile-status ok";
  drawTileBox(slot);
  drawStrip($(`#strip${SLOT}`), r.descriptor);
  $("#compareBtn").disabled = !(S.match.a && S.match.b);
}

function drawTileBox(slot) {
  const SLOT = slot.toUpperCase();
  const host = $(`#tileDrop${SLOT}`),
    canvas = $(`#tileCanvas${SLOT}`),
    img = $(`#tileImg${SLOT}`);
  const { ctx, w, h } = sizeOverlay(canvas, host);
  ctx.clearRect(0, 0, w, h);
  const m = S.match[slot];
  if (!m || !img.naturalWidth) return;
  const r = containRect(img.naturalWidth, img.naturalHeight, w, h);
  const x = r.x + m.box.x * r.s,
    y = r.y + m.box.y * r.s;
  const bw = m.box.w * r.s,
    bh = m.box.h * r.s;
  ctx.strokeStyle = "rgba(124,108,255,0.28)";
  ctx.lineWidth = 1;
  ctx.strokeRect(x, y, bw, bh);
  brackets(ctx, x, y, bw, bh, "#7C6CFF", 2);
  drawLabel(ctx, x, y, `FACE · ${(m.score * 100).toFixed(1)}%`, true);
}

function match_reset(slot) {
  S.match[slot] = null;
  $("#compareBtn").disabled = true;
}

function localCompare() {
  const a = S.match.a.descriptor,
    b = S.match.b.descriptor;
  let dot = 0,
    na = 0,
    nb = 0;
  for (let i = 0; i < 128; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const sim = dot / Math.sqrt(na * nb);
  let d2 = 0;
  for (let i = 0; i < 128; i++) d2 += (a[i] - b[i]) ** 2;
  return [sim, Math.sqrt(d2)];
}

async function runCompare() {
  if (!(S.match.a && S.match.b) || S.runningCompare) return;
  S.runningCompare = true;
  const btn = $("#compareBtn");
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span><span>COMPUTING</span>';
  try {
    let sim,
      dist,
      thr = COSINE_THRESHOLD,
      model = "FACENET · 128-D · BROWSER";
    if (S.mode === "api" && S.apiOk) {
      try {
        const d = await postForm("/compare-faces", [
          ["image1", S.match.a.file],
          ["image2", S.match.b.file],
        ]);
        sim = d.similarity;
        dist = d.distance;
        thr = d.threshold;
        model = "FACENET · SERVER API";
      } catch (e) {
        toast(
          `Server comparison failed (${e.message}) — falling back to the browser engine.`,
          "warn",
        );
      }
    }
    if (sim == null) [sim, dist] = localCompare();
    renderMatch(sim, dist, thr, model);
  } catch (e) {
    toast(e.message || "Comparison failed.", "error");
  } finally {
    S.runningCompare = false;
    btn.innerHTML = `${icon("compare", 15)}<span>COMPARE EMBEDDINGS</span>`;
    btn.disabled = !(S.match.a && S.match.b);
  }
}

function renderMatch(sim, dist, thr, model) {
  setGaugeThreshold(thr);
  $("#thrNote").textContent = thr.toFixed(3);
  $("#mDist").textContent = dist.toFixed(3);
  $("#mThr").textContent = thr.toFixed(3);
  $("#mModel").textContent = model;

  const verdict = $("#verdict");
  let cls, text, color;
  if (sim >= thr) {
    cls = "good";
    text = "SAME PERSON";
    color = "#34E39C";
  } else if (sim >= thr - 0.1) {
    cls = "warn";
    text = "BORDERLINE";
    color = "#FFB454";
  } else {
    cls = "bad";
    text = "DIFFERENT PERSON";
    color = "#FF5470";
  }

  animateGauge(sim, () => {
    $("#gaugeArc").style.stroke = color;
    verdict.textContent = text;
    verdict.className = `verdict ${cls}`;
    void verdict.offsetWidth; // restart the stamp animation
    verdict.classList.add("stamped");
  });
}

function resetMatchResult() {
  S.gaugeV = 0;
  setGauge(0);
  $("#gaugeNum").textContent = "—";
  $("#gaugeArc").style.stroke = "";
  ["mDist", "mThr", "mModel"].forEach(
    (id) => ($("#" + id).textContent = id === "mThr" ? "0.550" : "—"),
  );
  const v = $("#verdict");
  v.textContent = "—";
  v.className = "verdict";
}

/* ------------------------------ mode switching ------------------------------ */
async function setMode(mode) {
  if (S.mode === mode || (mode === "api" && S.apiPending)) return;
  if (mode === "api") {
    S.apiPending = true;
    setStatus("loading", "CHECKING API…");
    const ok = await pingApi();
    S.apiPending = false;
    if (ok) {
      S.mode = "api";
      S.apiOk = true;
      setStatus(
        "online",
        `API CONNECTED · ${API_BASE.replace(/^https?:\/\//, "")}`,
      );
      toast("Connected to the FaceSense API server.", "success");
    } else {
      toast(
        `Could not reach the API at ${API_BASE} — staying on the browser engine.`,
        "error",
      );
      setStatus("online", "ENGINE ONLINE · BROWSER");
    }
  } else {
    S.mode = "browser";
    setStatus(
      S.modelsReady ? "online" : "loading",
      S.modelsReady ? "ENGINE ONLINE · BROWSER" : "LOADING MODELS",
    );
  }
  $$(".mode-switch button").forEach((b) => {
    const on = b.dataset.mode === S.mode;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", on);
  });
  $("#matchEngine").textContent = S.mode === "api" ? "SERVER" : "BROWSER";
}

/* ------------------------------ events ------------------------------ */
function wireEvents() {
  // global drag safety
  ["dragover", "drop"].forEach((ev) =>
    window.addEventListener(ev, (e) => e.preventDefault()),
  );

  // main input
  const dz = $("#dropzone"),
    input = $("#fileInput");
  dz.addEventListener("click", () => input.click());
  dz.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") input.click();
  });
  input.addEventListener("change", () => {
    if (input.files[0]) loadMainImage(input.files[0]);
    input.value = "";
  });
  ["dragenter", "dragover"].forEach((ev) =>
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.add("drag");
    }),
  );
  ["dragleave", "drop"].forEach((ev) =>
    dz.addEventListener(ev, () => dz.classList.remove("drag")),
  );
  dz.addEventListener("drop", (e) => {
    const f = e.dataTransfer.files[0];
    if (f) loadMainImage(f);
  });

  $("#fpRemove").addEventListener("click", clearMain);
  $("#analyzeBtn").addEventListener("click", runAnalysis);

  $("#faceChips").addEventListener("click", (e) => {
    const chip = e.target.closest(".chip");
    if (!chip) return;
    S.active = parseInt(chip.dataset.i, 10);
    renderChips();
    drawBoxes(false);
    renderPanels();
  });

  // match tiles
  $$(".match-tile").forEach((tile) => {
    const slot = tile.dataset.slot,
      SLOT = slot.toUpperCase();
    const drop = $(`#tileDrop${SLOT}`),
      input = $(`#tileInput${SLOT}`);
    drop.addEventListener("click", () => input.click());
    drop.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") input.click();
    });
    input.addEventListener("change", () => {
      if (input.files[0]) loadTile(slot, input.files[0]);
      input.value = "";
    });
    ["dragenter", "dragover"].forEach((ev) =>
      drop.addEventListener(ev, (e) => {
        e.preventDefault();
        drop.classList.add("drag");
      }),
    );
    ["dragleave", "drop"].forEach((ev) =>
      drop.addEventListener(ev, () => drop.classList.remove("drag")),
    );
    drop.addEventListener("drop", (e) => {
      const f = e.dataTransfer.files[0];
      if (f) loadTile(slot, f);
    });
  });
  $("#compareBtn").addEventListener("click", runCompare);

  // engine mode
  $$(".mode-switch button").forEach((b) =>
    b.addEventListener("click", () => setMode(b.dataset.mode)),
  );

  // clipboard paste -> main input
  window.addEventListener("paste", (e) => {
    const it = [...(e.clipboardData?.items || [])].find((i) =>
      i.type.startsWith("image/"),
    );
    if (it) {
      const f = it.getAsFile();
      if (f) loadMainImage(f);
    }
  });

  // responsive redraw
  let rt;
  window.addEventListener("resize", () => {
    clearTimeout(rt);
    rt = setTimeout(() => {
      if (S.faces.length) drawBoxes(false);
      ["a", "b"].forEach((s) => {
        if (S.match[s]) drawTileBox(s);
      });
    }, 150);
  });
}
