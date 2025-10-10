import os
import cv2
import numpy as np
import mediapipe as mp
import time

# === Dataset Directory for Words ===
DATA_DIR_WORDS = "data/words"
os.makedirs(DATA_DIR_WORDS, exist_ok=True)

# === MediaPipe Hand Setup ===
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)

# === Canvas ===
CANVAS_H, CANVAS_W = 480, 640
canvas = np.zeros((CANVAS_H, CANVAS_W), dtype=np.uint8)
prev_x, prev_y = None, None
drawing = True  # start drawing by default

# === Preprocess and save function ===
def save_word(word, canvas):
    folder = os.path.join(DATA_DIR_WORDS, word.lower())
    os.makedirs(folder, exist_ok=True)
    # Resize canvas to bigger size for words
    img = cv2.resize(canvas, (128, 64))  # width x height
    if np.count_nonzero(img) > 10:
        filename = f"{int(time.time() * 1000)}.png"
        path = os.path.join(folder, filename)
        cv2.imwrite(path, img)
        print(f"✅ Saved word '{word}' to {folder}")
        return True
    return False

# === Webcam ===
cap = cv2.VideoCapture(0)

print("✏️ Draw your word using your index finger")
print("📝 Press 'w' to type word | ENTER to save | BACKSPACE to edit")
print("🧽 SPACE: clear canvas | TAB: toggle drawing | ESC: quit")

word_mode = False
typed_word = ""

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

            if drawing:
                if prev_x is not None and prev_y is not None:
                    cv2.line(canvas, (prev_x, prev_y), (x, y), 255, 8)
            prev_x, prev_y = x, y

            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
    else:
        prev_x, prev_y = None, None

    # Overlay canvas
    canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    combo = cv2.addWeighted(frame, 0.5, canvas_bgr, 0.5, 0)

    # Status
    status = f"Drawing: {'ON' if drawing else 'OFF'}"
    if word_mode:
        status += f" | Word: {typed_word}"
    cv2.putText(combo, status, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (0, 255, 0) if drawing else (0, 0, 255), 2)

    cv2.imshow("✍️ Word Data Collector", combo)
    key = cv2.waitKey(1) & 0xFF

    # --- Toggle drawing ---
    if key == 9:  # TAB
        drawing = not drawing
        prev_x, prev_y = None, None
        print("✏️ Drawing mode:", "ENABLED" if drawing else "DISABLED")

    # --- Enter word mode ---
    elif key == ord('w') and not word_mode:
        word_mode = True
        typed_word = ""
        print("⌨️ Type your word, then press ENTER to save...")

    elif word_mode:
        if key == 13:  # ENTER
            if typed_word:
                save_word(typed_word, canvas)
                canvas[:] = 0
                prev_x, prev_y = None, None
            word_mode = False
            typed_word = ""
        elif key == 8:  # BACKSPACE
            typed_word = typed_word[:-1]
        elif 32 <= key <= 126:  # printable
            typed_word += chr(key)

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
