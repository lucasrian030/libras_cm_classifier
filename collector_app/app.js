import {
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import { APP_CONFIG } from "./config.js";

// Conexoes anatomicas oficiais dos 21 landmarks da mao (MediaPipe)
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const TOTAL_SAMPLES_PER_CLASS = APP_CONFIG.ROUNDS.length * APP_CONFIG.SAMPLES_PER_ROUND;

// Estado da aplicacao
const state = {
  classes: [],
  currentClassIndex: 0,
  currentRoundIndex: 0,
  roundSamplesCount: 0,
  personId: "",
  sessionId: "",
  handLandmarker: null,
  stream: null,
  isRunning: false,
  isCountingDown: false,
  isCapturing: false,
  lastCaptureTs: 0,
  lastVideoTime: -1,
  lastDetectTs: 0,
  lastTimestampMs: 0,
  latestDetection: null,
  classSamples: [],
  allSamples: [],
};

// Elementos da UI
const el = {
  screenWelcome: document.getElementById("screen-welcome"),
  screenCollect: document.getElementById("screen-collect"),
  screenDone: document.getElementById("screen-done"),
  personIdInput: document.getElementById("person-id-input"),
  btnNewId: document.getElementById("btn-new-id"),
  consentCheckbox: document.getElementById("consent-checkbox"),
  btnStart: document.getElementById("btn-start"),
  welcomeStatus: document.getElementById("welcome-status"),
  overallProgressLabel: document.getElementById("overall-progress-label"),
  totalSamplesLabel: document.getElementById("total-samples-label"),
  overallProgressFill: document.getElementById("overall-progress-fill"),
  roundTitle: document.getElementById("round-title"),
  roundInstruction: document.getElementById("round-instruction"),
  webcam: document.getElementById("webcam"),
  overlay: document.getElementById("overlay"),
  countdownOverlay: document.getElementById("countdown-overlay"),
  countdownLabel: document.getElementById("countdown-label"),
  countdownNumber: document.getElementById("countdown-number"),
  handIndicator: document.getElementById("hand-indicator"),
  classCounter: document.getElementById("class-counter"),
  classProgressFill: document.getElementById("class-progress-fill"),
  btnCapture: document.getElementById("btn-capture"),
  btnRetry: document.getElementById("btn-retry"),
  btnNext: document.getElementById("btn-next"),
  captureHint: document.getElementById("capture-hint"),
  classIdBadge: document.getElementById("class-id-badge"),
  className: document.getElementById("class-name"),
  classDescription: document.getElementById("class-description"),
  classImage: document.getElementById("class-image"),
  classImageFallback: document.getElementById("class-image-fallback"),
  classTip: document.getElementById("class-tip"),
  doneSummary: document.getElementById("done-summary"),
  uploadStatusText: document.getElementById("upload-status-text"),
  btnUploadRetry: document.getElementById("btn-upload-retry"),
  btnDownloadJson: document.getElementById("btn-download-json"),
  btnRestart: document.getElementById("btn-restart"),
};

function generateShortId(prefix) {
  const bytes = new Uint8Array(4);
  crypto.getRandomValues(bytes);
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  return `${prefix}_${hex}`;
}

function getOrCreatePersonId() {
  const saved = localStorage.getItem("libras_person_id");
  if (saved) return saved;
  const fresh = generateShortId("P");
  localStorage.setItem("libras_person_id", fresh);
  return fresh;
}

function getDeviceType() {
  return /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent) ? "mobile" : "desktop";
}

function showScreen(name) {
  el.screenWelcome.classList.toggle("active", name === "welcome");
  el.screenCollect.classList.toggle("active", name === "collect");
  el.screenDone.classList.toggle("active", name === "done");
}

async function loadClasses() {
  const resp = await fetch("./classes.json");
  if (!resp.ok) throw new Error("Nao foi possivel carregar classes.json");
  state.classes = await resp.json();
}

async function initMediaPipe() {
  const vision = await FilesetResolver.forVisionTasks(APP_CONFIG.MEDIAPIPE_WASM_URL);
  const baseOptions = {
    modelAssetPath: APP_CONFIG.HAND_LANDMARKER_MODEL_URL,
  };
  const commonOptions = {
    runningMode: "VIDEO",
    numHands: APP_CONFIG.NUM_HANDS,
    minHandDetectionConfidence: APP_CONFIG.MIN_DETECTION_CONFIDENCE,
    minHandPresenceConfidence: APP_CONFIG.MIN_DETECTION_CONFIDENCE,
    minTrackingConfidence: APP_CONFIG.MIN_DETECTION_CONFIDENCE,
  };

  try {
    state.handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { ...baseOptions, delegate: "GPU" },
      ...commonOptions,
    });
  } catch (gpuErr) {
    console.warn("GPU delegate indisponivel, usando CPU:", gpuErr);
    state.handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { ...baseOptions, delegate: "CPU" },
      ...commonOptions,
    });
  }
}

async function startCamera() {
  state.lastVideoTime = -1;
  state.stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
    audio: false,
  });
  el.webcam.srcObject = state.stream;
  await new Promise((resolve) => {
    el.webcam.onloadedmetadata = () => resolve();
  });
  await el.webcam.play();
  el.overlay.width = el.webcam.videoWidth;
  el.overlay.height = el.webcam.videoHeight;
}

function stopCamera() {
  state.isRunning = false;
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
}

/**
 * Avalia os 4 criterios de qualidade geometrica em tempo real:
 * 1. Todos os 21 landmarks dentro da moldura central (evita distorcao de lente).
 * 2. Tamanho minimo da palma na imagem (evita mao muito distante).
 * 3. Limite de inclinacao em profundidade |z9 - z0| / scale3d (evita ruido no eixo z e auto-oclusao).
 */
function evaluateHandQuality(landmarks) {
  const { SAFE_MARGIN_X, SAFE_MARGIN_Y, MIN_PALM_SCALE_2D, MAX_Z_DEPTH_RATIO } =
    APP_CONFIG.QUALITY;

  const minX = SAFE_MARGIN_X;
  const maxX = 1 - SAFE_MARGIN_X;
  const minY = SAFE_MARGIN_Y;
  const maxY = 1 - SAFE_MARGIN_Y;

  for (const pt of landmarks) {
    if (pt.x < minX || pt.x > maxX || pt.y < minY || pt.y > maxY) {
      return { ok: false, reason: "Centralize a mão dentro da moldura" };
    }
  }

  const aspectRatio =
    el.webcam.videoHeight > 0 ? el.webcam.videoWidth / el.webcam.videoHeight : 4 / 3;

  const wrist = landmarks[0];
  const middleMcp = landmarks[9];
  // No MediaPipe, x e z tem escala proporcional a largura da imagem; y a altura.
  const dx = (middleMcp.x - wrist.x) * aspectRatio;
  const dy = middleMcp.y - wrist.y;
  const dz = (middleMcp.z - wrist.z) * aspectRatio;

  const scale2d = Math.hypot(dx, dy);
  const scale3d = Math.hypot(dx, dy, dz);

  if (scale2d < MIN_PALM_SCALE_2D || scale3d < 1e-6) {
    return { ok: false, reason: "Aproxime um pouco a mão da câmera" };
  }

  const zDepthRatio = Math.abs(dz) / scale3d;
  if (zDepthRatio > MAX_Z_DEPTH_RATIO) {
    return {
      ok: false,
      reason: "Giro muito forte — vire a mão um pouco mais para a câmera",
    };
  }

  return { ok: true, reason: "Mão centralizada e pronta ✓" };
}

function drawSafeFrame(ctx, w, h, status) {
  const { SAFE_MARGIN_X, SAFE_MARGIN_Y } = APP_CONFIG.QUALITY;
  const x = SAFE_MARGIN_X * w;
  const y = SAFE_MARGIN_Y * h;
  const rw = (1 - 2 * SAFE_MARGIN_X) * w;
  const rh = (1 - 2 * SAFE_MARGIN_Y) * h;

  ctx.save();
  ctx.setLineDash([10, 8]);
  ctx.lineWidth = 2.5;
  if (status === "ok") {
    ctx.strokeStyle = "rgba(16, 185, 129, 0.85)";
  } else if (status === "warn") {
    ctx.strokeStyle = "rgba(245, 158, 11, 0.9)";
  } else {
    ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
  }
  ctx.strokeRect(x, y, rw, rh);
  ctx.restore();
}

function drawOverlay(landmarks, frameStatus) {
  const ctx = el.overlay.getContext("2d");
  const w = el.overlay.width;
  const h = el.overlay.height;
  ctx.clearRect(0, 0, w, h);

  drawSafeFrame(ctx, w, h, frameStatus);
  if (!landmarks) return;

  ctx.strokeStyle = frameStatus === "ok" ? "#38bdf8" : "#f59e0b";
  ctx.lineWidth = 3;
  for (const [a, b] of HAND_CONNECTIONS) {
    ctx.beginPath();
    ctx.moveTo(landmarks[a].x * w, landmarks[a].y * h);
    ctx.lineTo(landmarks[b].x * w, landmarks[b].y * h);
    ctx.stroke();
  }

  for (let i = 0; i < landmarks.length; i++) {
    ctx.fillStyle = i === 0 ? "#f59e0b" : frameStatus === "ok" ? "#10b981" : "#fbbf24";
    ctx.beginPath();
    ctx.arc(landmarks[i].x * w, landmarks[i].y * h, i === 0 ? 6 : 4, 0, Math.PI * 2);
    ctx.fill();
  }
}

function renderRoundBanner() {
  const round = APP_CONFIG.ROUNDS[state.currentRoundIndex] || APP_CONFIG.ROUNDS[0];
  el.roundTitle.textContent = round.title;
  el.roundInstruction.textContent = round.instruction;
}

function renderCurrentClass() {
  const cls = state.classes[state.currentClassIndex];
  const total = state.classes.length;
  state.classSamples = [];
  state.currentRoundIndex = 0;
  state.roundSamplesCount = 0;
  state.isCapturing = false;

  el.overallProgressLabel.textContent = `Configuração ${state.currentClassIndex + 1} de ${total}`;
  el.overallProgressFill.style.width = `${(state.currentClassIndex / total) * 100}%`;
  el.totalSamplesLabel.textContent = `${state.allSamples.length} amostras coletadas`;

  el.classIdBadge.textContent = cls.id;
  el.className.textContent = cls.name;
  el.classDescription.textContent = cls.description;
  el.classTip.textContent = cls.tip || "Mantenha a mão bem iluminada e centralizada.";

  el.classImage.classList.remove("hidden");
  el.classImageFallback.classList.add("hidden");
  el.classImage.src = cls.image || "";
  el.classImage.onerror = () => {
    el.classImage.classList.add("hidden");
    el.classImageFallback.classList.remove("hidden");
  };

  renderRoundBanner();
  updateClassProgress();
  el.btnCapture.disabled = false;
  el.btnCapture.textContent = `Iniciar rodada 1/${APP_CONFIG.ROUNDS.length}`;
  el.btnRetry.disabled = true;
  el.btnNext.disabled = true;
  el.btnNext.textContent =
    state.currentClassIndex === total - 1 ? "Finalizar e enviar ✓" : "Próxima configuração →";
  el.captureHint.textContent =
    `Serão ${APP_CONFIG.ROUNDS.length} rodadas curtas de ${APP_CONFIG.SAMPLES_PER_ROUND} amostras (${TOTAL_SAMPLES_PER_CLASS} no total). Você controla quando iniciar cada rodada.`;
}

function updateClassProgress() {
  const count = state.classSamples.length;
  el.classCounter.textContent = `${count} / ${TOTAL_SAMPLES_PER_CLASS}`;
  el.classProgressFill.style.width = `${(count / TOTAL_SAMPLES_PER_CLASS) * 100}%`;
}

async function runCountdown(seconds, labelText) {
  if (state.isCountingDown) return;
  state.isCountingDown = true;

  try {
    el.countdownLabel.textContent = labelText;
    el.countdownOverlay.classList.remove("hidden");
    for (let sec = seconds; sec >= 1; sec--) {
      el.countdownNumber.textContent = String(sec);
      await new Promise((r) => setTimeout(r, 1000));
    }
  } finally {
    el.countdownOverlay.classList.add("hidden");
    state.isCountingDown = false;
  }
}

async function startOrContinueRound() {
  if (state.isCountingDown || state.isCapturing) return;
  el.btnCapture.disabled = true;
  el.btnRetry.disabled = true;
  el.btnNext.disabled = true;

  const isFirstRound = state.currentRoundIndex === 0 && state.classSamples.length === 0;
  const round = APP_CONFIG.ROUNDS[state.currentRoundIndex];
  const countdownSec = isFirstRound
    ? APP_CONFIG.COUNTDOWN_SECONDS
    : APP_CONFIG.ROUND_RESUME_COUNTDOWN_SECONDS;

  renderRoundBanner();
  await runCountdown(countdownSec, round.instruction);

  el.captureHint.textContent = `Capturando ${round.title.toLowerCase()}... mantenha a mão dentro da moldura.`;
  state.lastCaptureTs = 0;
  state.isCapturing = true;
}

function resetAndRestartClass() {
  if (state.isCountingDown) return;
  state.isCapturing = false;
  state.classSamples = [];
  state.currentRoundIndex = 0;
  state.roundSamplesCount = 0;
  renderRoundBanner();
  updateClassProgress();
  startOrContinueRound();
}

function pauseForNextRound() {
  state.isCapturing = false;
  state.currentRoundIndex += 1;
  state.roundSamplesCount = 0;
  renderRoundBanner();

  const roundNum = state.currentRoundIndex + 1;
  const totalRounds = APP_CONFIG.ROUNDS.length;
  el.btnCapture.textContent = `Continuar — Rodada ${roundNum}/${totalRounds} →`;
  el.btnCapture.disabled = false;
  el.btnRetry.disabled = false;
  el.captureHint.textContent =
    `Rodada ${roundNum - 1} concluída! Leia a instrução acima no quadro azul e clique em "Continuar" quando estiver pronto.`;
}

function recordSample(detection) {
  const cls = state.classes[state.currentClassIndex];
  const handedness = detection.handednesses?.[0]?.[0];

  const aspectRatio =
    el.webcam.videoHeight > 0
      ? Number((el.webcam.videoWidth / el.webcam.videoHeight).toFixed(4))
      : null;

  state.classSamples.push({
    person_id: state.personId,
    session_id: state.sessionId,
    label: cls.id,
    hand_side: handedness?.categoryName || null,
    detection_confidence: handedness?.score ? Number(handedness.score.toFixed(4)) : null,
    aspect_ratio: aspectRatio,
    landmarks: detection.landmarks[0].map((pt) => ({
      x: Number(pt.x.toFixed(6)),
      y: Number(pt.y.toFixed(6)),
      z: Number(pt.z.toFixed(6)),
    })),
    device_type: getDeviceType(),
    consent_accepted: true,
  });

  state.roundSamplesCount += 1;
  updateClassProgress();

  if (state.classSamples.length >= TOTAL_SAMPLES_PER_CLASS) {
    state.isCapturing = false;
    el.btnCapture.disabled = true;
    el.btnRetry.disabled = false;
    el.btnNext.disabled = false;
    el.captureHint.textContent =
      "Configuração concluída com sucesso! Clique em avançar ou refaça se preferir.";
    return;
  }

  if (state.roundSamplesCount >= APP_CONFIG.SAMPLES_PER_ROUND) {
    pauseForNextRound();
  }
}

function detectionLoop() {
  if (!state.isRunning) return;

  const nowMs = performance.now();
  const hasNewFrame =
    el.webcam.readyState >= 2 &&
    el.webcam.videoWidth > 0 &&
    el.webcam.currentTime !== state.lastVideoTime &&
    nowMs - state.lastDetectTs >= 50;

  if (hasNewFrame) {
    state.lastVideoTime = el.webcam.currentTime;
    state.lastDetectTs = nowMs;
    const timestampMs = Math.max(Math.floor(nowMs), state.lastTimestampMs + 1);
    state.lastTimestampMs = timestampMs;

    try {
      const result = state.handLandmarker.detectForVideo(el.webcam, timestampMs);
      const hasHand = result.landmarks && result.landmarks.length === 1;

      if (hasHand) {
        const landmarks = result.landmarks[0];
        const quality = evaluateHandQuality(landmarks);
        state.latestDetection = result;

        drawOverlay(landmarks, quality.ok ? "ok" : "warn");
        el.handIndicator.textContent = quality.ok
          ? quality.reason
          : state.isCapturing
            ? `Pausado: ${quality.reason}`
            : quality.reason;
        el.handIndicator.className = quality.ok ? "pill pill-ok" : "pill pill-warn";

        if (
          state.isCapturing &&
          quality.ok &&
          nowMs - state.lastCaptureTs >= APP_CONFIG.CAPTURE_INTERVAL_MS
        ) {
          state.lastCaptureTs = nowMs;
          recordSample(result);
        }
      } else {
        state.latestDetection = null;
        drawOverlay(null, "idle");
        el.handIndicator.textContent = state.isCapturing
          ? "Captura pausada: mostre 1 mão na moldura"
          : "Aguardando 1 mão na moldura...";
        el.handIndicator.className = "pill pill-warn";
      }
    } catch (err) {
      console.error("Erro na deteccao MediaPipe:", err);
      el.captureHint.textContent = `Aviso na detecção: ${err.message}`;
    }
  }

  requestAnimationFrame(detectionLoop);
}

async function uploadToSupabase(samples) {
  if (!APP_CONFIG.SUPABASE_URL || !APP_CONFIG.SUPABASE_ANON_KEY) {
    el.uploadStatusText.textContent =
      "Supabase ainda não configurado em config.js. Use o botão abaixo para baixar o arquivo .json de backup.";
    el.btnUploadRetry.classList.add("hidden");
    return false;
  }

  el.uploadStatusText.textContent = `Enviando ${samples.length} amostras para o servidor...`;
  el.btnUploadRetry.classList.add("hidden");

  const baseUrl = APP_CONFIG.SUPABASE_URL.replace(/\/+$/, "").replace(/\/rest\/v1$/i, "");
  const endpoint = `${baseUrl}/rest/v1/${APP_CONFIG.SUPABASE_TABLE}`;
  const headers = {
    "Content-Type": "application/json",
    apikey: APP_CONFIG.SUPABASE_ANON_KEY,
    Prefer: "return=minimal",
  };
  if (APP_CONFIG.SUPABASE_ANON_KEY.startsWith("eyJ")) {
    headers.Authorization = `Bearer ${APP_CONFIG.SUPABASE_ANON_KEY}`;
  }
  const batchSize = 50;

  try {
    for (let i = 0; i < samples.length; i += batchSize) {
      const batch = samples.slice(i, i + batchSize);
      const resp = await fetch(endpoint, {
        method: "POST",
        headers,
        body: JSON.stringify(batch),
      });

      if (!resp.ok) {
        const detail = await resp.text();
        throw new Error(`HTTP ${resp.status}: ${detail}`);
      }
    }

    el.uploadStatusText.textContent =
      `Envio concluído com sucesso! (${samples.length} amostras registradas para o voluntário ${state.personId}).`;
    return true;
  } catch (err) {
    console.error("Erro ao enviar para o Supabase:", err);
    el.uploadStatusText.textContent =
      `Não foi possível enviar automaticamente (${err.message}). Você pode tentar novamente ou baixar o backup .json.`;
    el.btnUploadRetry.classList.remove("hidden");
    return false;
  }
}

function downloadBackupJson() {
  const payload = {
    person_id: state.personId,
    session_id: state.sessionId,
    exported_at: new Date().toISOString(),
    samples: state.allSamples,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `libras_landmarks_${state.personId}_${state.sessionId}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

// Eventos
el.consentCheckbox.addEventListener("change", () => {
  el.btnStart.disabled = !el.consentCheckbox.checked;
});

el.btnNewId.addEventListener("click", () => {
  const fresh = generateShortId("P");
  localStorage.setItem("libras_person_id", fresh);
  state.personId = fresh;
  el.personIdInput.value = fresh;
});

el.btnStart.addEventListener("click", async () => {
  el.btnStart.disabled = true;
  el.welcomeStatus.textContent = "Carregando modelo MediaPipe e iniciando câmera...";
  try {
    state.sessionId = generateShortId("S");
    state.allSamples = [];
    state.currentClassIndex = 0;
    await loadClasses();
    if (!state.handLandmarker) {
      await initMediaPipe();
    }
    await startCamera();
    showScreen("collect");
    renderCurrentClass();
    state.isRunning = true;
    requestAnimationFrame(detectionLoop);
  } catch (err) {
    console.error(err);
    el.welcomeStatus.textContent = `Erro ao iniciar: ${err.message}`;
    el.btnStart.disabled = false;
  }
});

el.btnCapture.addEventListener("click", () => {
  startOrContinueRound();
});

el.btnRetry.addEventListener("click", () => {
  resetAndRestartClass();
});

el.btnNext.addEventListener("click", async () => {
  state.allSamples.push(...state.classSamples);

  if (state.currentClassIndex < state.classes.length - 1) {
    state.currentClassIndex += 1;
    renderCurrentClass();
  } else {
    stopCamera();
    el.overallProgressFill.style.width = "100%";
    el.doneSummary.textContent =
      `Foram coletadas ${state.allSamples.length} amostras em ${state.classes.length} configurações de mãos.`;
    showScreen("done");
    await uploadToSupabase(state.allSamples);
  }
});

el.btnUploadRetry.addEventListener("click", () => uploadToSupabase(state.allSamples));
el.btnDownloadJson.addEventListener("click", downloadBackupJson);
el.btnRestart.addEventListener("click", () => {
  el.welcomeStatus.textContent = "";
  el.btnStart.disabled = !el.consentCheckbox.checked;
  showScreen("welcome");
});

// Inicializacao
state.personId = getOrCreatePersonId();
el.personIdInput.value = state.personId;
