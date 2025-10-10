import os
import cv2
import numpy as np
import mediapipe as mp

# === Dataset Directories ===
DATA_DIR_LOWER = "data/data_lower"
DATA_DIR_UPPER = "data/data_upper"

os.makedirs(DATA_DIR_LOWER, exist_ok=True)
os.makedirs(DATA_DIR_UPPER, exist_ok=True)

# Uppercase folders
for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    os.makedirs(os.path.join(DATA_DIR_UPPER, c), exist_ok=True)

# Lowercase folders
for c in "abcdefghijklmnopqrstuvwxyz":
    os.makedirs(os.path.join(DATA_DIR_LOWER, c), exist_ok=True)

# Digits + symbols → in lowercase folder
for c in "0123456789@!#%^&":
    os.makedirs(os.path.join(DATA_DIR_LOWER, c), exist_ok=True)

# Unknown
os.makedirs(os.path.join(DATA_DIR_LOWER, "unknown"), exist_ok=True)

# === MediaPipe Hand Setup ===
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)

# === Canvas ===
canvas = np.zeros((480, 640), dtype=np.uint8)
prev_x, prev_y = None, None
drawing = True  # start drawing by default

# === Preprocess Function ===
def preprocess(img):
    if np.count_nonzero(img) == 0:
        return np.zeros((28, 28), dtype=np.uint8)
    y_nonzero, x_nonzero = np.nonzero(img)
    top, bottom = np.min(y_nonzero), np.max(y_nonzero)
    left, right = np.min(x_nonzero), np.max(x_nonzero)
    cropped = img[top:bottom+1, left:right+1]
    h, w = cropped.shape
    scale = 20.0 / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
    padded = np.zeros((28, 28), dtype=np.uint8)
    y_offset = (28 - new_h) // 2
    x_offset = (28 - new_w) // 2
    padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    return padded

# === Save Function ===
def save_char(folder, canvas):
    img = preprocess(canvas)
    if np.count_nonzero(img) > 10:
        count = len(os.listdir(folder)) + 1
        path = os.path.join(folder, f"{count}.png")
        cv2.imwrite(path, img)
        print(f"✅ Saved to {folder}")
        return True
    return False

# === Webcam ===
cap = cv2.VideoCapture(0)

print("✏️ Draw using your index finger")
print("✅ Press a–z to save lowercase letters")
print("✅ Press A–Z to save uppercase letters")
print("✅ Press 0–9 to save digits")
print("✅ Press @ ! # % ^ & to save symbols")
print("✅ Press '.' to save unknown")
print("🧽 SPACE: clear canvas | TAB: toggle drawing | ESC: quit")

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    # Draw finger
    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            h, w, _ = frame.shape
            index_finger = handLms.landmark[8]
            x, y = int(index_finger.x * w), int(index_finger.y * h)

            if drawing and prev_x is not None and prev_y is not None:
                cv2.line(canvas, (prev_x, prev_y), (x, y), 255, 8)

            prev_x, prev_y = x, y
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
    else:
        prev_x, prev_y = None, None

    # Overlay canvas
    canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    combo = cv2.addWeighted(frame, 0.5, canvas_bgr, 0.5, 0)
    status_text = f"Drawing: {'ON' if drawing else 'OFF'}"
    cv2.putText(combo, status_text, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (0, 255, 0) if drawing else (0, 0, 255), 2)

    cv2.imshow("✍️ Character Data Collector", combo)
    key = cv2.waitKey(1) & 0xFF

    # --- Toggle drawing ---
    if key == 9:  # TAB
        drawing = not drawing
        prev_x, prev_y = None, None
        print("✏️ Drawing mode:", "ENABLED" if drawing else "DISABLED")

    # --- Save single characters ---
    folder = None
    if ord('a') <= key <= ord('z'):
        folder = os.path.join(DATA_DIR_LOWER, chr(key))
    elif ord('A') <= key <= ord('Z'):
        folder = os.path.join(DATA_DIR_UPPER, chr(key))
    elif ord('0') <= key <= ord('9'):
        folder = os.path.join(DATA_DIR_LOWER, chr(key))
    elif key in map(ord, "@!#%^&"):
        folder = os.path.join(DATA_DIR_LOWER, chr(key))
    elif key == ord('.'):
        folder = os.path.join(DATA_DIR_LOWER, "unknown")

    if folder is not None:
        if save_char(folder, canvas):
            canvas[:] = 0
            prev_x, prev_y = None, None

    # --- Clear canvas ---
    if key == 32:  # SPACE
        canvas[:] = 0
        prev_x, prev_y = None, None
        print("🧽 Canvas cleared")

    # --- Quit ---
    if key == 27:  # ESC
        print("👋 Exiting...")
        break

cap.release()
cv2.destroyAllWindows()
