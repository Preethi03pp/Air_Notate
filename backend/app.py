from flask import Flask, Response, request, jsonify
from flask_cors import CORS
import cv2
import threading
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model
import json
from collections import deque
import time

app = Flask(__name__)
CORS(app)

# === Load model and label map ===
model = load_model("airboard_model_v2.h5")
with open("label_map.json", "r") as f:
    label_map = json.load(f)

# Reverse label map
index_to_label = {int(k): v for k, v in label_map.items()}

# === Preprocess (same as training) ===
def preprocess_and_predict(img):
    non_zero_count = np.count_nonzero(img)
    print("🖍 Non-zero pixels in canvas:", non_zero_count)

    if non_zero_count < 100:
        print("⚠️ Not enough drawing detected.")
        return "unknown", 0.0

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

    final_img = padded.astype("float32") / 255.0
    final_img = final_img.reshape(1, 28, 28, 1)

    prediction = model.predict(final_img)[0]
    confidence = np.max(prediction)
    predicted_idx = np.argmax(prediction)
    letter = index_to_label[predicted_idx]

    print(f"🔍 Predicted: {letter} ({confidence:.2f})")

    if confidence < 0.7 or letter == "unknown":
        return "unknown", confidence

    return letter, confidence

# === MediaPipe Setup ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# === Globals ===
cap = None
output_frame = None
canvas = np.zeros((480, 640), dtype=np.uint8)
drawing = True
prev_x, prev_y = None, None
is_camera_running = False
predicted_text = ""
lock = threading.Lock()

# Store recent fingertip positions for smoothing
points_queue = deque(maxlen=5)

# === Smooth Drawing Function ===
def draw_smooth_line(img, x1, y1, x2, y2, color, thickness):
    """Draws a smooth line by interpolating between points."""
    dist = int(np.hypot(x2 - x1, y2 - y1))
    if dist == 0:
        cv2.circle(img, (x1, y1), thickness // 2, color, -1)
        return
    for i in range(dist):
        t = i / dist
        xi = int(x1 * (1 - t) + x2 * t)
        yi = int(y1 * (1 - t) + y2 * t)
        cv2.circle(img, (xi, yi), thickness // 2, color, -1)

# === Drawing and Prediction Thread ===
def capture_frames():
    global cap, output_frame, drawing, prev_x, prev_y, canvas, predicted_text, is_camera_running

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
                index = hand_landmarks.landmark[8]  # Index fingertip
                x, y = int(index.x * w), int(index.y * h)

                if drawing:
                    # Add to smoothing queue
                    points_queue.append((x, y))
                    smooth_x = int(np.mean([p[0] for p in points_queue]))
                    smooth_y = int(np.mean([p[1] for p in points_queue]))

                    if prev_x is not None and prev_y is not None:
                        draw_smooth_line(canvas, prev_x, prev_y, smooth_x, smooth_y, 255, 8)

                    prev_x, prev_y = smooth_x, smooth_y

                    # Draw fingertip marker
                    cv2.circle(frame, (smooth_x, smooth_y), 5, (0, 0, 255), -1)
                else:
                    prev_x, prev_y = None, None

                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Combine feed + drawing
        canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        combo = cv2.addWeighted(frame, 0.5, canvas_bgr, 0.5, 0)

        if predicted_text:
            cv2.putText(combo, f"Predicted: {predicted_text}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        with lock:
            output_frame = combo.copy()

# === API Endpoints ===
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

@app.route('/predict', methods=['POST'])
def predict():
    global canvas, predicted_text
    letter, conf = preprocess_and_predict(canvas)
    predicted_text = letter if letter != "unknown" else ""
    if letter == "unknown":
        return jsonify({"label": "", "confidence": float(conf)})
    else:
        canvas[:] = 0
        return jsonify({"label": letter, "confidence": float(conf)})

@app.route('/clear', methods=['POST'])
def clear():
    global canvas, predicted_text
    canvas[:] = 0
    predicted_text = ""
    return "Canvas cleared", 200

@app.route('/set-drawing', methods=['POST'])
def set_drawing():
    global drawing, prev_x, prev_y, points_queue
    data = request.get_json()
    new_state = bool(data.get("enabled", False))

    # If we are enabling drawing, reset previous point & clear smoothing queue
    if new_state and not drawing:
        prev_x, prev_y = None, None
        points_queue.clear()

    drawing = new_state
    print(f"✏️ Drawing mode set to: {drawing}")
    return jsonify({"drawing": drawing})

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
    # Warm up model to avoid initial lag
    dummy_input = np.zeros((1, 28, 28, 1), dtype="float32")
    model.predict(dummy_input)

    app.run(debug=True, port=5000, threaded=True)
