import asyncio
import os
import time
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential

# 1. Load Paths & Environment Variables
BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "frontend" / "static"
VIDEO_DIR = BASE_DIR / "frontend" / "Sign_Library"
MODEL_PATH = Path(__file__).resolve().parent / "models" / "action_v4.h5"

try:
    from dotenv import load_dotenv
    # Search both the root directory and backend folder for .env
    load_dotenv(BASE_DIR / ".env")
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

# 2. Gemini Client Setup (Supports both google-genai and legacy google-generativeai)
try:
    from google import genai
except ImportError:
    genai = None

try:
    import google.generativeai as legacy_genai
except ImportError:
    legacy_genai = None

GEMINI_MODEL = "gemini-2.5-flash"
api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

gemini_client = None
legacy_model = None

if api_key:
    if genai is not None:
        try:
            gemini_client = genai.Client(api_key=api_key)
            print("[Gemini] Connected using google-genai SDK.")
        except Exception as e:
            print(f"[Gemini] google-genai init error: {e}")
    elif legacy_genai is not None:
        try:
            legacy_genai.configure(api_key=api_key)
            legacy_model = legacy_genai.GenerativeModel(GEMINI_MODEL)
            print("[Gemini] Connected using google-generativeai legacy SDK.")
        except Exception as e:
            print(f"[Gemini] google-generativeai init error: {e}")
    else:
        print("[Gemini] No Google GenAI SDK installed. Run: pip install google-genai")
else:
    print("[Gemini] API Key missing. Sentences will use local fallback.")

# 3. Application Constants
PAUSE_SECONDS = 2.0  # Time with hands dropped to trigger full sentence synthesis
DEBUG_TELEMETRY = True
MISS_TOLERANCE = 4
PROCESS_WIDTH = 480

DISPLAY_MAP = {
    "Namaste": "Namaste",
    "Help": "Help",
    "Doctor": "Doctor",
    "Medicine": "Medicine",
    "Water": "Water",
    "Hello": "Hello",
    "MyNameIs": "My Name Is",
    "Krishna": "Krishna",
    "Sorry": "Sorry",
    "Want": "Want",
    "Where": "Where",
}

app = FastAPI(title="ISL Translator Web App")

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

ASSETS_DIR = STATIC_DIR / "assets"
if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")

if VIDEO_DIR.exists():
    app.mount("/videos", StaticFiles(directory=str(VIDEO_DIR)), name="videos")

MODEL_STATIC_DIR = STATIC_DIR / "model"
if MODEL_STATIC_DIR.exists():
    app.mount("/model", StaticFiles(directory=str(MODEL_STATIC_DIR)), name="model")

# 12 action classes matching your retrained action_v4.h5 model
actions = np.array([
    "Namaste", "Help", "Doctor", "Medicine", "Water",
    "Hello", "MyNameIs", "Krishna", "Sorry", "Neutral",
    "Want", "Where"
])
threshold = 0.60

model = Sequential()
model.add(LSTM(64, return_sequences=True, activation="tanh", input_shape=(30, 144)))
model.add(Dropout(0.2))
model.add(LSTM(128, return_sequences=False, activation="tanh"))
model.add(Dropout(0.2))
model.add(Dense(64, activation="relu"))
model.add(Dense(32, activation="relu"))
model.add(Dense(len(actions), activation="softmax"))

model.load_weights(str(MODEL_PATH))
model.predict_on_batch(np.zeros((1, 30, 144), dtype=np.float32))

mp_holistic = mp.solutions.holistic


def _extract_keypoints(results) -> np.ndarray:
    if results.left_hand_landmarks:
        raw = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark])
        shifted = raw - raw[0]
        max_val = np.max(np.abs(shifted))
        lh = (shifted / max_val).flatten() if max_val > 0 else shifted.flatten()
    else:
        lh = np.zeros(21 * 3)

    if results.right_hand_landmarks:
        raw = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark])
        shifted = raw - raw[0]
        max_val = np.max(np.abs(shifted))
        rh = (shifted / max_val).flatten() if max_val > 0 else shifted.flatten()
    else:
        rh = np.zeros(21 * 3)

    pose_features = np.zeros(18)
    if results.pose_landmarks:
        pose = results.pose_landmarks.landmark
        nose = np.array([pose[0].x, pose[0].y, pose[0].z])
        l_sh = np.array([pose[11].x, pose[11].y, pose[11].z])
        r_sh = np.array([pose[12].x, pose[12].y, pose[12].z])
        l_wr = np.array([pose[15].x, pose[15].y, pose[15].z])
        r_wr = np.array([pose[16].x, pose[16].y, pose[16].z])

        raw_pose = np.concatenate([l_wr - nose, l_wr - l_sh, l_wr - r_sh, r_wr - nose, r_wr - l_sh, r_wr - r_sh])
        shoulder_width = np.linalg.norm(l_sh - r_sh)
        pose_features = (raw_pose / shoulder_width) if shoulder_width > 0 else raw_pose

    return np.concatenate([lh, rh, pose_features])


def _decode_frame_bytes(payload: bytes) -> np.ndarray | None:
    try:
        frame_np = np.frombuffer(payload, dtype=np.uint8)
        return cv2.imdecode(frame_np, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _downscale(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= PROCESS_WIDTH:
        return frame
    scale = PROCESS_WIDTH / w
    return cv2.resize(frame, (PROCESS_WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA)


def _process_frame_sync(holistic_instance, frame: np.ndarray):
    frame = _downscale(frame)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return holistic_instance.process(image_rgb)


def _predict_sync(sequence: list) -> np.ndarray:
    return model.predict_on_batch(np.expand_dims(sequence, axis=0))[0]


class SentenceRequest(BaseModel):
    words: list[str]


async def synthesize_sentence(signed_words: list[str]) -> str:
    print(f"\n[Gemini] Translating buffer: {signed_words}")
    prompt = (
        "You are an Indian Sign Language (ISL) translator. Convert the following sequence of recognized "
        "ISL keywords into one fluent, natural, grammatically complete English sentence. "
        "Infer missing pronouns, articles, and prepositions naturally.\n"
        "Examples:\n"
        "- ['Want', 'Water'] -> 'I want some water, please.'\n"
        "- ['Where', 'Doctor'] -> 'Where is the doctor?'\n"
        "- ['Help'] -> 'Can someone help me?'\n"
        "- ['Doctor', 'Medicine'] -> 'The doctor gave medicine.'\n"
        f"Keywords: {', '.join(signed_words)}\n"
        "Output ONLY the final English sentence, without quotation marks or explanations."
    )
    fluent_sentence = ""

    if gemini_client is not None:
        try:
            gemini_response = await asyncio.to_thread(
                gemini_client.models.generate_content,
                model=GEMINI_MODEL,
                contents=prompt,
            )
            fluent_sentence = (gemini_response.text or "").strip().strip('"')
            print(f"[Gemini] Output: {fluent_sentence}")
        except Exception as error:
            print(f"[Gemini] API error: {error}")
    elif legacy_model is not None:
        try:
            gemini_response = await asyncio.to_thread(legacy_model.generate_content, prompt)
            fluent_sentence = (gemini_response.text or "").strip().strip('"')
            print(f"[Gemini Legacy] Output: {fluent_sentence}")
        except Exception as error:
            print(f"[Gemini] API error: {error}")

    if not fluent_sentence:
        fluent_sentence = " ".join(signed_words).capitalize()
        if not fluent_sentence.endswith((".", "!", "?")):
            fluent_sentence += "."
        print(f"[Gemini] Used fallback: {fluent_sentence}")

    return fluent_sentence


async def fetch_gemini_sentence(ws: WebSocket, signed_words: list):
    fluent_sentence = await synthesize_sentence(signed_words)
    try:
        await ws.send_json({"type": "sentence", "text": fluent_sentence})
    except Exception:
        pass


@app.post("/api/sentence")
async def create_sentence(payload: SentenceRequest) -> dict[str, str]:
    words = [w.strip() for w in payload.words if isinstance(w, str) and w.strip()][:50]
    if not words:
        raise HTTPException(status_code=400, detail="Missing non-empty 'words' list")
    sentence = await synthesize_sentence(words)
    return {"sentence": sentence}


@app.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/")
async def read_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/{filename}.html")
async def read_html(filename: str) -> FileResponse:
    target = (STATIC_DIR / f"{filename}.html").resolve()
    if target.parent != STATIC_DIR.resolve() or not target.is_file():
        raise HTTPException(status_code=404, detail="Page not found")
    return FileResponse(target)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()

    # Isolate stateful MediaPipe tracking per WebSocket connection.
    holistic = await asyncio.to_thread(
        mp_holistic.Holistic,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    conn_state = {"payload": None, "disconnected": False}
    new_frame = asyncio.Event()

    async def reader():
        try:
            while True:
                message = await websocket.receive()
                if "bytes" in message and message["bytes"] is not None:
                    conn_state["payload"] = message["bytes"]
                    new_frame.set()
                elif "text" in message and message["text"] is not None:
                    import base64
                    text = message["text"]
                    encoded = text.split(",", 1)[1] if "," in text else text
                    try:
                        conn_state["payload"] = base64.b64decode(encoded)
                        new_frame.set()
                    except Exception:
                        pass
        except WebSocketDisconnect:
            conn_state["disconnected"] = True
            new_frame.set()

    reader_task = asyncio.create_task(reader())

    sequence = []
    cooldown = 0
    word_buffer = []
    last_detection_time = time.monotonic()

    last_raw_word = ""
    global_last_word = ""

    consecutive_predictions = []
    REQUIRED_CONSECUTIVE_FRAMES = 2
    miss_streak = 0

    try:
        while True:
            await new_frame.wait()
            new_frame.clear()

            if conn_state["disconnected"]:
                break

            payload = conn_state["payload"]
            frame = _decode_frame_bytes(payload) if payload else None
            response_payload = {"type": "empty"}

            if frame is not None:
                results = await asyncio.to_thread(_process_frame_sync, holistic, frame)
                hands_detected = results.left_hand_landmarks or results.right_hand_landmarks

                if hands_detected:
                    miss_streak = 0
                    # Keeps the sentence timer alive while hands are actively moving
                    last_detection_time = time.monotonic()

                    keypoints = _extract_keypoints(results)
                    sequence.append(keypoints)
                    sequence = sequence[-30:]

                    if len(sequence) == 30:
                        res = await asyncio.to_thread(_predict_sync, sequence)
                        best_idx = int(np.argmax(res))
                        confidence = float(res[best_idx])
                        current_action = actions[best_idx]
                        raw_word = str(current_action)
                        formatted_word = DISPLAY_MAP.get(raw_word, raw_word)

                        if DEBUG_TELEMETRY:
                            await websocket.send_json({
                                "type": "telemetry",
                                "predicted_word": formatted_word,
                                "confidence": round(confidence * 100, 1)
                            })

                        if cooldown > 0:
                            cooldown -= 1
                        else:
                            if confidence >= threshold:
                                if current_action == "Neutral":
                                    last_raw_word = ""
                                    global_last_word = ""
                                    consecutive_predictions.clear()
                                else:
                                    consecutive_predictions.append(raw_word)
                                    if len(consecutive_predictions) >= REQUIRED_CONSECUTIVE_FRAMES:
                                        if len(set(consecutive_predictions)) == 1:
                                            cooldown = 8
                                            sequence = []

                                            if raw_word != last_raw_word and raw_word != global_last_word:
                                                word_buffer.append(formatted_word)
                                                last_raw_word = raw_word
                                                global_last_word = raw_word
                                                response_payload = {"type": "word", "text": formatted_word}
                                                print(f"[Buffer] Appended '{formatted_word}' -> current: {word_buffer}")

                                            consecutive_predictions.clear()
                                        else:
                                            consecutive_predictions.pop(0)
                            else:
                                consecutive_predictions.clear()
                else:
                    miss_streak += 1
                    if miss_streak >= MISS_TOLERANCE:
                        sequence = []
                        consecutive_predictions.clear()
                        last_raw_word = ""

            # Check if the signer completed their sentence and lowered hands
            pause_duration = time.monotonic() - last_detection_time
            if word_buffer and pause_duration >= PAUSE_SECONDS:
                signed_words = word_buffer.copy()
                word_buffer.clear()
                last_raw_word = ""
                global_last_word = ""
                asyncio.create_task(fetch_gemini_sentence(websocket, signed_words))

            try:
                await websocket.send_json(response_payload)
            except Exception:
                break

    except WebSocketDisconnect:
        pass
    finally:
        reader_task.cancel()
        try:
            await reader_task
        except (asyncio.CancelledError, WebSocketDisconnect):
            pass
        await asyncio.to_thread(holistic.close)