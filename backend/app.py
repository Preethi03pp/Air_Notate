from flask import Flask, Response, request, jsonify
from flask_cors import CORS
import cv2
import threading
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model
import json
from collections import deque

app = Flask(__name__)
CORS(app)

# === Load letter models ===
model_lower = load_model("airboard_lower.h5")
model_upper = load_model("airboard_upper.h5")

with open("label_map_lower.json", "r") as f:
    index_to_label_lower = {int(k): v for k, v in json.load(f).items()}
with open("label_map_upper.json", "r") as f:
    index_to_label_upper = {int(k): v for k, v in json.load(f).items()}

# === Load word model ===
try:
    model_words = load_model("airboard_words.h5")
    with open("label_map_words.json", "r") as f:
        index_to_label_words = {int(k): v for k, v in json.load(f).items()}
    WORD_MODEL_LOADED = True
    print("✅ Word model loaded")
except Exception as e:
    print("⚠️ Word model not found:", e)
    model_words, index_to_label_words, WORD_MODEL_LOADED = None, {}, False

# === Globals ===
cap = None
output_frame = None
canvas = np.zeros((480, 640), dtype=np.uint8)
drawing = True
erase_mode = False
prev_x, prev_y = None, None
is_camera_running = False
caps_on = False
predicted_letters = ""  # for letter-by-letter prediction
lock = threading.Lock()
points_queue = deque(maxlen=5)

# === Preprocess canvas ===
def preprocess_canvas(img, size=28):
    if np.count_nonzero(img) < 100:
        return None
    y_nonzero, x_nonzero = np.nonzero(img)
    top, bottom = np.min(y_nonzero), np.max(y_nonzero)
    left, right = np.min(x_nonzero), np.max(x_nonzero)
    cropped = img[top:bottom+1, left:right+1]
    h, w = cropped.shape
    scale = (size - 4) / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
    padded = np.zeros((size, size), dtype=np.uint8)
    y_offset = (size - new_h) // 2
    x_offset = (size - new_w) // 2
    padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    final_img = padded.astype("float32") / 255.0
    final_img = final_img.reshape(1, size, size, 1)
    return final_img

# === Predict single letter ===
def predict_letter(img):
    final_img = preprocess_canvas(img, size=28)
    if final_img is None:
        return "unknown", 0.0
    if caps_on:
        model_to_use = model_upper
        labels_to_use = index_to_label_upper
    else:
        model_to_use = model_lower
        labels_to_use = index_to_label_lower
    prediction = model_to_use.predict(final_img)[0]
    confidence = float(np.max(prediction))
    letter = labels_to_use[int(np.argmax(prediction))]
    if confidence < 0.7:
        return "unknown", confidence
    return letter, confidence

# === Predict whole word ===
def predict_whole_word(img):
    if not WORD_MODEL_LOADED:
        return "model_not_loaded", 0.0
    final_img = preprocess_canvas(img, size=64)
    if final_img is None:
        return "unknown", 0.0
    prediction = model_words.predict(final_img)[0]
    confidence = float(np.max(prediction))
    word = index_to_label_words[int(np.argmax(prediction))]
    if confidence < 0.7:
        return "unknown", confidence
    return word, confidence

# === MediaPipe hand setup ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# === Smooth line drawing ===
def draw_smooth_line(img, x1, y1, x2, y2, color, thickness):
    dist = int(np.hypot(x2 - x1, y2 - y1))
    if dist == 0:
        cv2.circle(img, (x1, y1), thickness // 2, color, -1)
        return
    for i in range(dist):
        t = i / dist
        xi = int(x1 * (1 - t) + x2 * t)
        yi = int(y1 * (1 - t) + y2 * t)
        cv2.circle(img, (xi, yi), thickness // 2, color, -1)

# === Capture frames and draw ===
def capture_frames():
    global cap, output_frame, canvas, prev_x, prev_y
    while is_camera_running:
        success, frame = cap.read()
        if not success:
            continue
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                h, w, _ = frame.shape
                index = hand_landmarks.landmark[8]
                x, y = int(index.x * w), int(index.y * h)
                if drawing:
                    points_queue.append((x, y))
                    smooth_x = int(np.mean([p[0] for p in points_queue]))
                    smooth_y = int(np.mean([p[1] for p in points_queue]))
                    if prev_x is not None and prev_y is not None:
                        color = 0 if erase_mode else 255
                        thickness = 30 if erase_mode else 8
                        draw_smooth_line(canvas, prev_x, prev_y, smooth_x, smooth_y, color, thickness)
                    prev_x, prev_y = smooth_x, smooth_y
                else:
                    prev_x, prev_y = None, None
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        combo = cv2.addWeighted(frame, 0.5, canvas_bgr, 0.5, 0)
        with lock:
            output_frame = combo.copy()

# === API Routes ===
@app.route('/start-camera', methods=['POST'])
def start_camera():
    global cap, is_camera_running
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not is_camera_running:
        is_camera_running = True
        threading.Thread(target=capture_frames, daemon=True).start()
    return "Camera started", 200

@app.route('/stop-camera', methods=['POST'])
def stop_camera():
    global cap, is_camera_running
    is_camera_running = False
    if cap:
        cap.release()
        cap = None
    cv2.destroyAllWindows()
    return "Camera stopped", 200

@app.route('/set-drawing', methods=['POST'])
def set_drawing():
    global drawing, erase_mode, prev_x, prev_y, points_queue, caps_on
    data = request.get_json()
    drawing = bool(data.get("enabled", False))
    erase_mode = bool(data.get("erase", False))
    caps_on = bool(data.get("caps", False))
    if drawing:
        prev_x, prev_y = None, None
        points_queue.clear()
    return jsonify({"drawing": drawing, "erase": erase_mode, "caps": caps_on})

# === Predict single letter ===
# === Predict single letter with confidence % only ===
@app.route('/predict', methods=['POST'])
def predict():
    global canvas
    final_img = preprocess_canvas(canvas, size=28)
    if final_img is None:
        return jsonify({"confidence": 0.0, "label": ""})
    
    model_to_use = model_upper if caps_on else model_lower
    labels_to_use = index_to_label_upper if caps_on else index_to_label_lower
    
    pred = model_to_use.predict(final_img)[0]
    confidence = float(np.max(pred)) * 100  # percentage
    label = labels_to_use[int(np.argmax(pred))]
    
    return jsonify({"label": label, "confidence": confidence})

# === Predict whole word ===
# === Predict whole word with confidence % only ===
@app.route('/predict-word', methods=['POST'])
def predict_word():
    global canvas
    if not WORD_MODEL_LOADED:
        return jsonify({"word": "", "confidence": 0.0})
    
    final_img = preprocess_canvas(canvas, size=64)
    if final_img is None:
        return jsonify({"word": "", "confidence": 0.0})
    
    pred = model_words.predict(final_img)[0]
    confidence = float(np.max(pred)) * 100  # percentage
    word = index_to_label_words[int(np.argmax(pred))]
    
    return jsonify({"word": word, "confidence": confidence})

@app.route('/clear', methods=['POST'])
def clear():
    global canvas, predicted_letters
    canvas[:] = 0
    predicted_letters = ""
    return "Canvas cleared", 200

@app.route('/video')
def video_feed():
    def generate():
        global output_frame
        while True:
            with lock:
                if output_frame is None:
                    continue
                frame = output_frame.copy()
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    # Warm-up models
    dummy_input = np.zeros((1, 28, 28, 1), dtype="float32")
    model_lower.predict(dummy_input)
    model_upper.predict(dummy_input)
    if WORD_MODEL_LOADED:
        dummy_word = np.zeros((1, 64, 64, 1), dtype="float32")
        model_words.predict(dummy_word)
    app.run(debug=True, port=5000, threaded=True)
