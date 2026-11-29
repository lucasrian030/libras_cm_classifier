// Configuracoes do Web App de coleta de landmarks em Libras.
// Preencha SUPABASE_URL e SUPABASE_ANON_KEY com os dados do seu projeto no Supabase
// (Project Settings -> API). A chave "anon" e segura no frontend porque o RLS
// permite apenas INSERT na tabela landmark_samples.

export const APP_CONFIG = {
  SUPABASE_URL: "https://zwagbxygsmdzafpgfvdy.supabase.co", // Ex.: "https://seu-projeto.supabase.co"
  SUPABASE_ANON_KEY: "sb_publishable_ju8V_Tc_NfFxYRMaX8yGbg_HoJ28Aur", // Ex.: "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
  SUPABASE_TABLE: "landmark_samples",

  // Protocolo metodologico: 5 rodadas x 5 amostras = 25 amostras por classe
  // (quebra overfitting de poses congeladas via ciclos de "montar e desmontar")
  SAMPLES_PER_ROUND: 5,
  CAPTURE_INTERVAL_MS: 500,
  COUNTDOWN_SECONDS: 3,
  ROUND_RESUME_COUNTDOWN_SECONDS: 2,
  MIN_DETECTION_CONFIDENCE: 0.5,
  NUM_HANDS: 1,

  ROUNDS: [
    {
      title: "Rodada 1/5 — Posição neutra",
      instruction: "Faça a CM de frente para a câmera, com a mão centralizada.",
    },
    {
      title: "Rodada 2/5 — Giro suave à esquerda",
      instruction: "Relaxe a mão, refaça a CM e gire levemente o punho para a esquerda (~15°).",
    },
    {
      title: "Rodada 3/5 — Giro suave à direita",
      instruction: "Relaxe a mão, refaça a CM e gire levemente o punho para a direita (~15°).",
    },
    {
      title: "Rodada 4/5 — Leve inclinação",
      instruction: "Relaxe a mão, refaça a CM e incline levemente o punho para frente ou para trás (~15°).",
    },
    {
      title: "Rodada 5/5 — Postura natural",
      instruction: "Relaxe a mão e refaça a CM de forma natural, mantendo os dedos bem visíveis.",
    },
  ],

  // Travas de qualidade em tempo real (alinhadas a normalizacao geometrica)
  QUALITY: {
    // Margens da moldura central segura (evita distorcao de lente nas bordas)
    SAFE_MARGIN_X: 0.1,
    SAFE_MARGIN_Y: 0.08,
    // Distancia 2D minima entre pulso (0) e base do dedo medio (9)
    MIN_PALM_SCALE_2D: 0.08,
    // Limite maximo de |z9 - z0| / scale3d para evitar giro extremo e ruido no eixo z
    MAX_Z_DEPTH_RATIO: 0.65,
  },

  // Modelo oficial do MediaPipe Hand Landmarker
  MEDIAPIPE_WASM_URL:
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm",
  HAND_LANDMARKER_MODEL_URL:
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
};
