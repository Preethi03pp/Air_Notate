from flask import Flask, render_template_string
import subprocess
import os
import signal

app = Flask(__name__)
process = None

html_code = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>AirBoard – Toggle Camera</title>
  <style>
    body {
      font-family: Arial, sans-serif;
      background: #f8f9fa;
      text-align: center;
      padding: 40px;
    }
    button {
      background: linear-gradient(45deg, #6a0dad, #8a2be2);
      color: white;
      padding: 15px 30px;
      font-size: 18px;
      border: none;
      border-radius: 10px;
      cursor: pointer;
    }
    button:hover {
      background: linear-gradient(45deg, #8a2be2, #6a0dad);
    }
    #status {
      margin-top: 25px;
      font-size: 16px;
      color: #333;
    }
  </style>
</head>
<body>
  <h1>🎤 AirBoard – Hand Detection</h1>
  <button onclick="toggleCamera()">Toggle Camera</button>
  <div id="status">Status: Ready</div>

  <script>
    let cameraOn = false;

    function toggleCamera() {
      fetch(cameraOn ? '/stop-camera' : '/start-camera')
        .then(res => res.text())
        .then(msg => {
          cameraOn = !cameraOn;
          document.getElementById('status').innerText = "Status: " + msg;
        })
        .catch(err => {
          document.getElementById('status').innerText = "❌ Error: " + err;
        });
    }
  </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(html_code)

@app.route('/start-camera')
def start_camera():
    global process
    if process is None:
        process = subprocess.Popen(['python', 'hand_detection.py'])
        return "✅ Camera started!"
    return "⚠️ Camera already running."

@app.route('/stop-camera')
def stop_camera():
    global process
    if process:
        os.kill(process.pid, signal.SIGTERM)
        process = None
        return "❌ Camera stopped."
    return "⚠️ Camera was not running."

if __name__ == '__main__':
    app.run(debug=True)
