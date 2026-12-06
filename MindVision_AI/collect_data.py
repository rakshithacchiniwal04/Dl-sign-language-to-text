import argparse
import csv
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CSV_PATH = DATA_DIR / "gestures.csv"
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def features(hand):
    pts = np.array([[p.x, p.y, p.z] for p in hand.landmark], dtype=np.float32)
    pts -= pts[0]
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    if scale > 1e-6:
        pts /= scale
    return pts.flatten().tolist()

def main():
    parser = argparse.ArgumentParser(description="Collect training samples for one sign label.")
    parser.add_argument("--label", required=True, help='Label, e.g. HELLO (use one word)')
    parser.add_argument("--samples", type=int, default=150, help="Number of samples to collect")
    args = parser.parse_args()
    label = args.label.strip().upper().replace(" ", "_")
    if not label:
        raise SystemExit("Label cannot be empty.")
    DATA_DIR.mkdir(exist_ok=True)
    new_file = not CSV_PATH.exists()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam.")
    count = 0
    print(f"Collecting {args.samples} samples for {label}. Hold the sign steady; press Q to stop.")
    with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["label"] + [f"f{i}" for i in range(63)])
        with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.65,
                            min_tracking_confidence=0.6) as hands:
            while count < args.samples:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if result.multi_hand_landmarks:
                    hand = result.multi_hand_landmarks[0]
                    mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                    cv2.putText(frame, f"{label}: {count}/{args.samples}",
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
                    writer.writerow([label] + features(hand))
                    count += 1
                else:
                    cv2.putText(frame, "Show one hand inside camera view",
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
                cv2.imshow("MindVision - Data Collection", frame)
                if (cv2.waitKey(1) & 0xFF) == ord('q'):
                    break
    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {count} samples to {CSV_PATH}")

if __name__ == "__main__":
    main()
