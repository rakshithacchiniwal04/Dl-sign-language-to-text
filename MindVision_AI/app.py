import cv2
import json
import time
import numpy as np
import mediapipe as mp
from pathlib import Path

try:
    import joblib
except ImportError:
    joblib = None

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "gesture_model.joblib"
LABELS_PATH = ROOT / "models" / "labels.json"

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def extract_features(hand_landmarks):
    """Return 63 normalized x/y/z landmark features."""
    pts = np.array([[p.x, p.y, p.z] for p in hand_landmarks.landmark], dtype=np.float32)
    pts -= pts[0]  # wrist-relative coordinates
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    if scale > 1e-6:
        pts /= scale
    return pts.flatten()

def speak(text):
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except Exception as exc:
        print(f"[Voice unavailable] {exc}")

def main():
    if joblib is None:
        print("Install dependencies first: pip install -r requirements.txt")
        return
    if not MODEL_PATH.exists():
        print("No trained model found.")
        print("1) Run collect_data.py to record examples for each sign.")
        print("2) Run train_model.py, then start this app again.")
        return

    model = joblib.load(MODEL_PATH)
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Check camera permissions or close other camera apps.")
        return

    sentence = []
    last_label = ""
    stable_count = 0
    last_added = 0.0
    last_spoken = ""
    print("Press SPACE to add the current recognized sign; BACKSPACE to undo; C to clear; V to speak; Q to quit.")

    with mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                        min_detection_confidence=0.65,
                        min_tracking_confidence=0.6) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)
            prediction = "Show one hand"
            confidence = 0.0

            if result.multi_hand_landmarks:
                hand = result.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                features = extract_features(hand)
                probs = model.predict_proba([features])[0]
                idx = int(np.argmax(probs))
                prediction = str(model.classes_[idx])
                confidence = float(probs[idx])
                if prediction == last_label:
                    stable_count += 1
                else:
                    last_label, stable_count = prediction, 1

            cv2.rectangle(frame, (10, 10), (frame.shape[1]-10, 115), (25, 25, 25), -1)
            cv2.putText(frame, f"Sign: {prediction}", (25, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 240, 120), 2)
            cv2.putText(frame, f"Confidence: {confidence:.0%}", (25, 82),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2)
            cv2.putText(frame, "SPACE add | V speak | C clear | Q quit",
                        (25, frame.shape[0]-22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1)
            sentence_text = " ".join(sentence[-8:])
            cv2.putText(frame, f"Text: {sentence_text[:65]}", (25, 145),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 80), 2)
            cv2.imshow("MindVision AI - Sign to Speech", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                sentence.clear()
            elif key in (8, 127):
                if sentence:
                    sentence.pop()
            elif key == ord(' ') and result.multi_hand_landmarks and confidence >= 0.60:
                now = time.time()
                if now - last_added > 0.8:
                    sentence.append(prediction)
                    last_added = now
            elif key == ord('v'):
                text = " ".join(sentence)
                if text:
                    speak(text)
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
