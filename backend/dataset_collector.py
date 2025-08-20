import cv2
import numpy as np
import os
import mediapipe as mp
import sys
import platform

# Try to import Windows key-state API (for Shift detection)
IS_WINDOWS = platform.system().lower().startswith("win")
if IS_WINDOWS:
    import ctypes

# === Dataset Directory Setup ===
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)
for label in list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["unknown"]:
    os.makedirs(os.path.join(DATA_DIR, label), exist_ok=True)

# === MediaPipe Hand Setup ===
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1)

# === Drawing Canvas ===
canvas = np.zeros((480, 640), dtype=np.uint8)
prev_x, prev_y = None, None
drawing = True   # start with drawing enabled

# Track previous Shift state for edge-detect toggle
shift_prev = False

# === Preprocessing Function ===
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

def shift_pressed_now():
    """Return True if any Shift key is currently pressed.
       Works on Windows using GetAsyncKeyState. On other OS, returns False.
    """
    if not IS_WINDOWS:
        return False
    # VK_SHIFT (0x10), VK_LSHIFT (0xA0), VK_RSHIFT (0xA1)
    state_any   = ctypes.windll.user32.GetAsyncKeyState(0x10) & 0x8000
    state_left  = ctypes.windll.user32.GetAsyncKeyState(0xA0) & 0x8000
    state_right = ctypes.windll.user32.GetAsyncKeyState(0xA1) & 0x8000
    return bool(state_any or state_left or state_right)

# === Start Webcam ===
cap = cv2.VideoCapture(0)
print("👉 Use your index finger to draw.")
print("✅ Press a–z to save letters")
print("✅ Press '.' to save as unknown")
print("🧽 Press space to clear | 🚪 Press ESC to quit")
print("✏️ Press SHIFT to toggle Drawing ON/OFF (Windows).")

if not IS_WINDOWS:
    print("ℹ️ Note: Direct Shift detection is Windows-only. If Shift doesn’t toggle on your OS, tell me a key you prefer (e.g., 't').")

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    # --- Handle Shift toggle (edge detection) ---
    if IS_WINDOWS:
        shift_now = shift_pressed_now()
        if shift_now and not shift_prev:
            drawing = not drawing
            prev_x, prev_y = None, None
            print("✏️ Drawing mode:", "ENABLED" if drawing else "DISABLED")
        shift_prev = shift_now

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            h, w, _ = frame.shape
            index_finger = handLms.landmark[8]
            x, y = int(index_finger.x * w), int(index_finger.y * h)

            if drawing:  # ✅ only draw if drawing is enabled
                if prev_x is not None and prev_y is not None:
                    cv2.line(canvas, (prev_x, prev_y), (x, y), 255, 8)
            prev_x, prev_y = x, y

            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
    else:
        prev_x, prev_y = None, None

    # Overlay canvas on frame
    canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    combo = cv2.addWeighted(frame, 0.5, canvas_bgr, 0.5, 0)

    # Show drawing mode status on screen
    cv2.putText(combo, f"Drawing: {'ON' if drawing else 'OFF'}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (0, 255, 0) if drawing else (0, 0, 255), 2)

    cv2.imshow("✍️ AirBoard Data Collector", combo)

    key = cv2.waitKey(1) & 0xFF

    # Save A–Z
    if ord('a') <= key <= ord('z'):
        letter = chr(key).upper()
        img = preprocess(canvas)
        if np.count_nonzero(img) > 50:
            folder = os.path.join(DATA_DIR, letter)
            count = len(os.listdir(folder)) + 1
            path = os.path.join(folder, f"{count}.png")
            cv2.imwrite(path, img)
            print(f"✅ Saved {letter}")
            canvas[:] = 0

    # Save Unknown
    elif key == ord('.'):
        img = preprocess(canvas)
        if np.count_nonzero(img) > 50:
            folder = os.path.join(DATA_DIR, "unknown")
            count = len(os.listdir(folder)) + 1
            path = os.path.join(folder, f"{count}.png")
            cv2.imwrite(path, img)
            print("❓ Saved Unknown")
            canvas[:] = 0

    # Clear Canvas
    elif key == 32:  # Space bar
        canvas[:] = 0
        print("🧽 Canvas cleared")

    # Quit
    elif key == 27:  # ESC key
        print("👋 Exiting...")
        break

cap.release()
cv2.destroyAllWindows()
