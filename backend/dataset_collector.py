import cv2
import numpy as np
import os
from datetime import datetime
import mediapipe as mp

# === ASK USER FOR LETTER ===
LABEL = input("🔤 Enter the letter you're collecting (A-Z): ").strip().upper()
if not LABEL.isalpha() or len(LABEL) != 1:
    print("❌ Please enter a single valid alphabet letter (A-Z).")
    exit()

SAVE_DIR = f"data/{LABEL}"
os.makedirs(SAVE_DIR, exist_ok=True)
print(f"📂 Saving to folder: {SAVE_DIR}")

# === MediaPipe Hands Setup ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# === Webcam ===
cap = cv2.VideoCapture(0)
canvas = np.zeros((480, 640), dtype=np.uint8)
drawing = False
erasing = False
prev_x, prev_y = None, None

print("✍️ Press 'D' to toggle drawing")
print("🧽 Press 'E' to toggle erasing")
print("💾 Press 'S' to save the drawing")
print("🧼 Press 'C' to clear the canvas")
print("❌ Press 'ESC' to exit")

def crop_and_resize(img):
    """Auto-crop non-zero part and resize to 28x28"""
    if np.count_nonzero(img) < 500:
        return None
    y_nonzero, x_nonzero = np.nonzero(img)
    top, bottom = np.min(y_nonzero), np.max(y_nonzero)
    left, right = np.min(x_nonzero), np.max(x_nonzero)
    cropped = img[top:bottom+1, left:right+1]
    resized = cv2.resize(cropped, (28, 28), interpolation=cv2.INTER_AREA)
    return resized

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    frame = cv2.convertScaleAbs(frame, alpha=1.2, beta=50)  # brighten

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            h, w, _ = frame.shape
            index = hand_landmarks.landmark[8]  # Index finger tip
            x, y = int(index.x * w), int(index.y * h)

            if drawing:
                if prev_x is not None and prev_y is not None:
                    cv2.line(canvas, (prev_x, prev_y), (x, y), 255, 8)
                prev_x, prev_y = x, y
                cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
            elif erasing:
                cv2.circle(canvas, (x, y), 20, 0, -1)
                prev_x, prev_y = None, None
                cv2.circle(frame, (x, y), 5, (255, 0, 0), -1)
            else:
                prev_x, prev_y = None, None

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Overlay canvas on video
    canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    combo = cv2.addWeighted(frame, 0.3, canvas_bgr, 0.7, 30)
    cv2.imshow("✍️ AirBoard Data Collector", combo)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    elif key == ord('s'):
        final_img = crop_and_resize(canvas)
        if final_img is not None:
            filename = datetime.now().strftime("%Y%m%d_%H%M%S%f") + ".png"
            cv2.imwrite(os.path.join(SAVE_DIR, filename), final_img)
            print(f"✅ Saved: {filename}")
        else:
            print("⚠️ Nothing to save. Draw something first.")
    elif key == ord('c'):
        canvas[:] = 0
        print("🧼 Canvas cleared")
    elif key == ord('d'):
        drawing = not drawing
        erasing = False
        print("✍️ Drawing mode:", drawing)
    elif key == ord('e'):
        erasing = not erasing
        drawing = False
        print("🧽 Erasing mode:", erasing)

cap.release()
cv2.destroyAllWindows()
