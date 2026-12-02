// COM7002 Pathway A: 100% Client-Side Edge-Native Inference + On-Device Prototype Personalisation
// Executes exported `edge_har_web.onnx` locally inside the browser via ONNX Runtime Web (WASM).
// Zero sensor windows, embeddings, or gradients are transmitted over the network.

let session = null;
let dataset = null;
let subjectSamples = [];
let cursor = 0;
let streamTimer = null;
let localPrototypes = null; // Map<classId, Float32Array> stored strictly in client RAM

const el = (id) => document.getElementById(id);

function log(msg) {
  const box = el("logBox");
  const ts = new Date().toLocaleTimeString();
  box.textContent += `\n[${ts}] ${msg}`;
  box.scrollTop = box.scrollHeight;
}

function softmax(arr) {
  const m = Math.max(...arr);
  const exps = arr.map((v) => Math.exp(v - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

function l2norm(vec) {
  let s = 0;
  for (let i = 0; i < vec.length; i++) s += vec[i] * vec[i];
  const n = Math.sqrt(s) + 1e-8;
  return vec.map((v) => v / n);
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function drawWaveform(window9x128) {
  const canvas = el("waveCanvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const colors = ["#38bdf8", "#14b8a6", "#f59e0b"]; // body_acc X, Y, Z
  const midY = canvas.height / 2;
  const scaleY = 26;
  ctx.strokeStyle = "#1e293b";
  ctx.beginPath();
  ctx.moveTo(0, midY);
  ctx.lineTo(canvas.width, midY);
  ctx.stroke();

  for (let ch = 0; ch < 3; ch++) {
    const series = window9x128[ch];
    ctx.strokeStyle = colors[ch];
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let t = 0; t < series.length; t++) {
      const x = (t / (series.length - 1)) * canvas.width;
      const y = midY - series[t] * scaleY;
      if (t === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
}

function renderProbBars(probs) {
  const container = el("probBars");
  container.innerHTML = "";
  dataset.activities.forEach((name, i) => {
    const pct = (probs[i] * 100).toFixed(1);
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `<span style="width:145px">${name}</span>
      <div class="bar-bg"><div class="bar-fill" style="width:${pct}%"></div></div>
      <span style="width:46px;text-align:right">${pct}%</span>`;
    container.appendChild(row);
  });
}

async function inferWindow(window9x128) {
  const flat = new Float32Array(9 * 128);
  for (let c = 0; c < 9; c++) {
    for (let t = 0; t < 128; t++) flat[c * 128 + t] = window9x128[c][t];
  }
  const tensor = new ort.Tensor("float32", flat, [1, 9, 128]);
  const t0 = performance.now();
  const out = await session.run({ sensor_window: tensor });
  const latencyMs = performance.now() - t0;

  const logits = Array.from(out.logits.data);
  const emb = Array.from(out.embedding.data);
  let probs = softmax(logits);

  if (localPrototypes) {
    const qNorm = l2norm(emb);
    const simLogits = dataset.activities.map((_, c) => {
      const p = localPrototypes.get(c);
      return p ? dot(qNorm, p) * 8.0 : -1e6;
    });
    const pProbs = softmax(simLogits);
    probs = probs.map((g, i) => 0.55 * g + 0.45 * pProbs[i]);
  }
  const predId = probs.indexOf(Math.max(...probs));
  return { predId, probs, emb, latencyMs };
}

async function runSingleStep() {
  if (!subjectSamples.length) return;
  const item = subjectSamples[cursor % subjectSamples.length];
  cursor++;
  drawWaveform(item.window);
  const { predId, probs, latencyMs } = await inferWindow(item.window);
  el("valPred").textContent = dataset.activities[predId].replace("WALKING_", "W_");
  el("valTrue").textContent = item.label.replace("WALKING_", "W_");
  el("valLat").textContent = `${latencyMs.toFixed(2)} ms`;
  renderProbBars(probs);
  log(
    `[EDGE] Subject S${item.subject_id} | Pred=${dataset.activities[predId]} | True=${item.label} | Latency=${latencyMs.toFixed(2)}ms | Mode=${localPrototypes ? "Personalised" : "Global"} | Uploaded=0 B`
  );
}

async function evaluateSubjectSet() {
  let correct = 0;
  for (const item of subjectSamples) {
    const { predId } = await inferWindow(item.window);
    if (predId === item.label_id) correct++;
  }
  return (100.0 * correct) / Math.max(1, subjectSamples.length);
}

async function runOnDevicePersonalisation() {
  const t0 = performance.now();
  // Use first 2 windows per activity as local support set strictly in client RAM
  const buckets = new Map();
  for (const item of subjectSamples) {
    const list = buckets.get(item.label_id) || [];
    if (list.length < 2) {
      const { emb } = await inferWindow(item.window);
      list.push(l2norm(emb));
      buckets.set(item.label_id, list);
    }
  }
  const protos = new Map();
  for (const [cls, vecs] of buckets.entries()) {
    const mean = new Array(vecs[0].length).fill(0);
    for (const v of vecs) for (let i = 0; i < v.length; i++) mean[i] += v[i] / vecs.length;
    protos.set(cls, l2norm(mean));
  }
  localPrototypes = protos;
  const adaptMs = performance.now() - t0;
  const persAcc = await evaluateSubjectSet();
  el("valPersAcc").textContent = `${persAcc.toFixed(1)}%`;
  el("valAdaptMs").textContent = `${adaptMs.toFixed(1)} ms`;
  log(`[PERSONALISE] Updated ${protos.size} local class prototypes in browser RAM in ${adaptMs.toFixed(1)}ms | Accuracy=${persAcc.toFixed(1)}% | Uploaded=0 B`);
}

async function selectSubject(sid) {
  localPrototypes = null;
  cursor = 0;
  subjectSamples = dataset.samples.filter((s) => s.subject_id === Number(sid));
  el("valPersAcc").textContent = "—%";
  el("valAdaptMs").textContent = "— ms";
  const acc = await evaluateSubjectSet();
  el("valGlobalAcc").textContent = `${acc.toFixed(1)}%`;
  log(`Loaded Subject S${sid} (${subjectSamples.length} real unseen UCI HAR windows) | Zero-shot Global Acc=${acc.toFixed(1)}%`);
  await runSingleStep();
}

async function init() {
  try {
    const resp = await fetch("./sample_windows.json");
    if (!resp.ok) throw new Error("sample_windows.json not found — run train_and_optimize.py first!");
    dataset = await resp.json();

    ort.env.wasm.numThreads = 1;
    session = await ort.InferenceSession.create("./edge_har_web.onnx", { executionProviders: ["wasm"] });
    log("Loaded local edge_har_web.onnx into ONNX Runtime Web (WASM). Ready for 100% offline inference.");

    const sel = el("subjectSelect");
    dataset.subjects.forEach((sid) => {
      const opt = document.createElement("option");
      opt.value = sid;
      opt.textContent = `Unseen Subject S${sid}`;
      sel.appendChild(opt);
    });
    sel.addEventListener("change", (e) => selectSubject(e.target.value));
    await selectSubject(dataset.subjects[0]);
    if (new URLSearchParams(window.location.search).get("autopers") === "1") {
      await runOnDevicePersonalisation();
      await runSingleStep();
    }

    el("btnNext").disabled = false;
    el("btnStream").disabled = false;
    el("btnPersonalise").disabled = false;
    el("btnResetPers").disabled = false;

    el("btnNext").addEventListener("click", runSingleStep);
    el("btnStream").addEventListener("click", () => {
      if (streamTimer) {
        clearInterval(streamTimer);
        streamTimer = null;
        el("btnStream").textContent = "Start Real-Time Stream";
      } else {
        streamTimer = setInterval(runSingleStep, 400);
        el("btnStream").textContent = "Stop Stream";
      }
    });
    el("btnPersonalise").addEventListener("click", runOnDevicePersonalisation);
    el("btnResetPers").addEventListener("click", () => selectSubject(sel.value));
  } catch (err) {
    log(`SETUP REQUIRED: ${err.message}`);
  }
}

init();
