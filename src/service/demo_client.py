"""Cliente de demonstracao ao vivo (webcam -> MediaPipe -> API FastAPI).

Uso:
    1. Em um terminal, suba a API:
       poetry run uvicorn src.service.app:app --reload
    2. Em outro terminal, rode a demonstracao:
       poetry run python -m src.service.demo_client
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import requests
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from src.utils.config import PROJECT_ROOT

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_TASK_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"


def ensure_landmarker_model(model_path: Path) -> Path:
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Baixando modelo MediaPipe HandLandmarker para {model_path}...")
        urllib.request.urlretrieve(MODEL_URL, model_path)
    return model_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo ao vivo consumindo a API de Libras.")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000/predict")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    model_path = ensure_landmarker_model(DEFAULT_TASK_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Nao foi possivel abrir a webcam (indice {args.camera}).")

    print(f"Demo ativa! Enviando landmarks para {args.api_url}. Pressione 'q' para sair.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_img)

            label_text = "Mostre 1 mao para a camera"
            color = (0, 200, 255)

            if result.hand_landmarks:
                lms = result.hand_landmarks[0]
                hand_side = (
                    result.handedness[0][0].category_name
                    if result.handedness and result.handedness[0]
                    else "Right"
                )
                flat_coords = [coord for pt in lms for coord in (pt.x, pt.y, pt.z)]

                for pt in lms:
                    cv2.circle(frame, (int(pt.x * w), int(pt.y * h)), 4, (0, 255, 128), -1)

                try:
                    resp = requests.post(
                        args.api_url,
                        json={
                            "landmarks": flat_coords,
                            "hand_side": hand_side,
                            "aspect_ratio": round(w / h, 4),
                        },
                        timeout=1.5,
                    )
                    if resp.ok:
                        data = resp.json()
                        label_text = f"{data['predicted_class']} ({data['confidence'] * 100:.1f}%)"
                        color = (0, 230, 120)
                    else:
                        label_text = f"API erro {resp.status_code}"
                        color = (0, 80, 255)
                except requests.RequestException:
                    label_text = "API offline (subir uvicorn src.service.app:app)"
                    color = (0, 80, 255)

            cv2.rectangle(frame, (10, 10), (min(w - 10, 520), 58), (15, 23, 42), -1)
            cv2.putText(frame, label_text, (22, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.imshow("Libras CM Classifier — Demo API", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
