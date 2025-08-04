from flask import Flask, Response, request
from flask_cors import CORS
import cv2
import threading
import mediapipe as mp

app = Flask(__name__)
CORS(app)

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = None
output_frame = None
lock = threading.Lock()
is_camera_running = False

def capture_frames():
    global cap, output_frame, is_camera_running
    while is_camera_running:
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        with lock:
            output_frame = frame.copy()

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
    return "Camera stopped", 200

def generate_frames():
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

@app.route('/video')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True, port=5000, threaded=True)
