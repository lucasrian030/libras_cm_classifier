import {
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const MEDIAPIPE_WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const HAND_LANDMARKER_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

const PREDICT_INTERVAL_MS = 150;

const state = {
  classMap: {},
  handLandmarker: null,
  stream: null,
  isRunning: false,
  inFlight: false,
  lastVideoTime: -1,
  lastDetectTs: 0,
  lastTimestampMs: 0,
  lastPredictTs: 0,
};

const el = {
  apiStatusPill: document.getElementById("api-status-pill"),
  webcam: document.getElementById("webcam"),
  overlay: document.getElementById("overlay"),
  handIndicator: document.getElementById("hand-indicator"),
  latencyBadge: document.getElementById("latency-badge"),
  btnToggle: document.getElementById("btn-toggle"),
  statusMsg: document.getElementById("status-msg"),
  predConfidence: document.getElementById("pred-confidence"),
  predTitle: document.getElementById("pred-title"),
  predDesc: document.getElementById("pred-desc"),
  predImage: document.getElementById("pred-image"),
  predImagePlaceholder: document.getElementById("pred-image-placeholder"),
  topkList: document.getElementById("topk-list"),
  catalogGrid: document.getElementById("catalog-grid"),
  catalogModal: document.getElementById("catalog-modal"),
  btnOpenCatalog: document.getElementById("btn-open-catalog"),
  btnCloseCatalog: document.getElementById("btn-close-catalog"),
};

function renderCatalog(classes) {
  if (!el.catalogGrid || !classes?.length) return;
  el.catalogGrid.innerHTML = classes
    .map((c) => {
      const imgFile = c.image ? c.image.split("/").pop() : `${c.id.toLowerCase()}.jpg`;
      return `
        <article class="catalog-item" data-cm-id="${c.id}" title="${c.description}">
          <div class="catalog-thumb">
            <img src="/assets/images/${imgFile}" alt="${c.name}" loading="lazy" />
          </div>
          <div class="catalog-name">${c.name}</div>
          <div class="catalog-desc">${c.tip || c.description}</div>
        </article>
      `;
    })
    .join("");
}

async function loadClassesMetadata() {
  if (Object.keys(state.classMap).length > 0) return true;
  try {
    const resp = await fetch("/assets/classes.json", { cache: "no-store" });
    if (!resp.ok) return false;
    const classes = await resp.json();
    for (const c of classes) {
      state.classMap[c.id] = c;
    }
    renderCatalog(classes);
    return Object.keys(state.classMap).length > 0;
  } catch (err) {
    console.warn("Falha ao carregar classes.json:", err);
    return false;
  }
}

async function checkApiAndMetadata(attempt = 1) {
  const classesOk = await loadClassesMetadata();
  let apiReady = false;

  try {
    const healthResp = await fetch("/health", { cache: "no-store" });
    if (healthResp.ok) {
      const health = await healthResp.json();
      if (health.model_loaded) {
        el.apiStatusPill.textContent = "API Online · Modelo carregado ✓";
        el.apiStatusPill.className = "pill pill-ok";
        apiReady = true;
      } else {
        el.apiStatusPill.textContent = "API Online · Sem modelo";
        el.apiStatusPill.className = "pill pill-warn";
      }
    } else {
      throw new Error(`HTTP ${healthResp.status}`);
    }
  } catch (err) {
    el.apiStatusPill.textContent =
      attempt <= 5 ? "Acordando servidor..." : "API Offline";
    el.apiStatusPill.className = attempt <= 5 ? "pill pill-warn" : "pill pill-err";
    console.warn("Erro ao consultar /health:", err);
  }

  if (!apiReady || !classesOk) {
    setTimeout(() => checkApiAndMetadata(attempt + 1), 3000);
  }
}

async function initMediaPipe() {
  const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);
  const commonOptions = {
    runningMode: "VIDEO",
    numHands: 1,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  };
  try {
    state.handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: HAND_LANDMARKER_MODEL_URL, delegate: "GPU" },
      ...commonOptions,
    });
  } catch {
    state.handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: HAND_LANDMARKER_MODEL_URL, delegate: "CPU" },
      ...commonOptions,
    });
  }
}

function drawLandmarks(landmarks) {
  const ctx = el.overlay.getContext("2d");
  const w = el.overlay.width;
  const h = el.overlay.height;
  ctx.clearRect(0, 0, w, h);
  if (!landmarks) return;

  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 3;
  for (const [a, b] of HAND_CONNECTIONS) {
    ctx.beginPath();
    ctx.moveTo(landmarks[a].x * w, landmarks[a].y * h);
    ctx.lineTo(landmarks[b].x * w, landmarks[b].y * h);
    ctx.stroke();
  }

  for (let i = 0; i < landmarks.length; i++) {
    ctx.fillStyle = i === 0 ? "#f59e0b" : "#10b981";
    ctx.beginPath();
    ctx.arc(landmarks[i].x * w, landmarks[i].y * h, i === 0 ? 6 : 4, 0, Math.PI * 2);
    ctx.fill();
  }
}

function renderPrediction(data, latencyMs) {
  const clsId = data.predicted_class;
  const meta = state.classMap[clsId];

  if (!meta) {
    loadClassesMetadata();
  }

  el.apiStatusPill.textContent = "API Online · Modelo carregado ✓";
  el.apiStatusPill.className = "pill pill-ok";

  el.latencyBadge.textContent = `Tempo de resposta: ${latencyMs.toFixed(0)} ms`;
  el.predConfidence.textContent = `${(data.confidence * 100).toFixed(1)}%`;
  el.predTitle.textContent = meta ? meta.name : clsId;
  el.predDesc.textContent = meta
    ? meta.description
    : `Classe predita pelo modelo MLP: ${clsId}`;

  const imgFile = meta?.image
    ? meta.image.split("/").pop()
    : `${clsId.toLowerCase()}.jpg`;
  el.predImage.src = `/assets/images/${imgFile}`;
  el.predImage.classList.remove("hidden");
  el.predImagePlaceholder.classList.add("hidden");

  if (el.catalogGrid) {
    for (const card of el.catalogGrid.querySelectorAll(".catalog-item")) {
      card.classList.toggle("is-active", card.dataset.cmId === clsId);
    }
  }

  const top3 = Object.entries(data.probabilities)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3);

  el.topkList.innerHTML = top3
    .map(([id, prob]) => {
      const pct = (prob * 100).toFixed(1);
      const label = state.classMap[id]?.name || id;
      return `
        <div class="topk-row">
          <div class="topk-row-head">
            <span>${label}</span>
            <strong>${pct}%</strong>
          </div>
          <div class="topk-bar-bg">
            <div class="topk-bar-fill" style="width: ${pct}%"></div>
          </div>
        </div>
      `;
    })
    .join("");
}

async function queryPredictApi(landmarks, handSide, aspectRatio) {
  if (state.inFlight) return;
  state.inFlight = true;
  const t0 = performance.now();

  try {
    const flat = [];
    for (const pt of landmarks) {
      flat.push(pt.x, pt.y, pt.z);
    }
    const resp = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        landmarks: flat,
        hand_side: handSide,
        aspect_ratio: Number(aspectRatio.toFixed(4)),
      }),
    });
    if (resp.ok) {
      const data = await resp.json();
      renderPrediction(data, performance.now() - t0);
    }
  } catch (err) {
    console.error("Erro na requisicao /predict:", err);
  } finally {
    state.inFlight = false;
  }
}

function detectionLoop() {
  if (!state.isRunning) return;

  const nowMs = performance.now();
  const hasNewFrame =
    el.webcam.readyState >= 2 &&
    el.webcam.videoWidth > 0 &&
    el.webcam.currentTime !== state.lastVideoTime &&
    nowMs - state.lastDetectTs >= 45;

  if (hasNewFrame) {
    state.lastVideoTime = el.webcam.currentTime;
    state.lastDetectTs = nowMs;
    const timestampMs = Math.max(Math.floor(nowMs), state.lastTimestampMs + 1);
    state.lastTimestampMs = timestampMs;

    try {
      const result = state.handLandmarker.detectForVideo(el.webcam, timestampMs);
      if (result.landmarks && result.landmarks.length === 1) {
        const lms = result.landmarks[0];
        const handSide = result.handednesses?.[0]?.[0]?.categoryName || "Right";
        const ar = el.webcam.videoWidth / el.webcam.videoHeight;

        drawLandmarks(lms);
        el.handIndicator.textContent = "Mão detectada ✓";
        el.handIndicator.className = "pill pill-ok";

        if (nowMs - state.lastPredictTs >= PREDICT_INTERVAL_MS) {
          state.lastPredictTs = nowMs;
          queryPredictApi(lms, handSide, ar);
        }
      } else {
        drawLandmarks(null);
        el.handIndicator.textContent = "Aguardando 1 mão no quadro...";
        el.handIndicator.className = "pill pill-warn";
      }
    } catch (err) {
      console.error("Erro MediaPipe:", err);
    }
  }

  requestAnimationFrame(detectionLoop);
}

async function startDemo() {
  el.btnToggle.disabled = true;
  el.statusMsg.textContent = "Carregando MediaPipe e câmera...";
  try {
    if (!state.handLandmarker) {
      await initMediaPipe();
    }
    state.lastVideoTime = -1;
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    el.webcam.srcObject = state.stream;
    await new Promise((r) => (el.webcam.onloadedmetadata = r));
    await el.webcam.play();
    el.overlay.width = el.webcam.videoWidth;
    el.overlay.height = el.webcam.videoHeight;

    state.isRunning = true;
    el.btnToggle.textContent = "Parar câmera";
    el.btnToggle.className = "btn btn-danger";
    el.btnToggle.disabled = false;
    el.statusMsg.textContent = "";
    requestAnimationFrame(detectionLoop);
  } catch (err) {
    el.statusMsg.textContent = `Erro: ${err.message}`;
    el.btnToggle.disabled = false;
  }
}

function stopDemo() {
  state.isRunning = false;
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
  drawLandmarks(null);
  el.btnToggle.textContent = "Iniciar câmera";
  el.btnToggle.className = "btn btn-primary";
  el.handIndicator.textContent = "Câmera parada";
  el.handIndicator.className = "pill pill-warn";
}

function openCatalogModal() {
  if (!el.catalogModal) return;
  el.catalogModal.classList.remove("hidden");
  if (Object.keys(state.classMap).length === 0) {
    loadClassesMetadata();
  }
}

function closeCatalogModal() {
  if (!el.catalogModal) return;
  el.catalogModal.classList.add("hidden");
}

el.btnOpenCatalog?.addEventListener("click", openCatalogModal);
el.btnCloseCatalog?.addEventListener("click", closeCatalogModal);
el.catalogModal?.addEventListener("click", (evt) => {
  if (evt.target === el.catalogModal) {
    closeCatalogModal();
  }
});
document.addEventListener("keydown", (evt) => {
  if (evt.key === "Escape") {
    closeCatalogModal();
  }
});

el.btnToggle.addEventListener("click", () => {
  if (state.isRunning) {
    stopDemo();
  } else {
    startDemo();
  }
});

checkApiAndMetadata();
