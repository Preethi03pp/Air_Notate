// src/pages/AirBoardPage.jsx
import React, { useState } from 'react';
import './AirBoardPage.css';

function AirBoardPage() {
  const [cameraOn, setCameraOn] = useState(false);
  const [statusMessage, setStatusMessage] = useState("");
  const [predicted, setPredicted] = useState("");

  const startCamera = async () => {
    try {
      await fetch('http://localhost:5000/start-camera', { method: 'POST' });
      setCameraOn(true);
      setStatusMessage("🎥 Camera started!");
    } catch (err) {
      console.error("Camera start error:", err);
      setStatusMessage("❌ Failed to start camera");
    }
  };

  const stopCamera = async () => {
    try {
      await fetch('http://localhost:5000/stop-camera', { method: 'POST' });
      setCameraOn(false);
      setStatusMessage("📴 Camera stopped.");
    } catch (err) {
      console.error("Camera stop error:", err);
      setStatusMessage("❌ Failed to stop camera");
    }
  };

  const predictLetter = async () => {
    try {
      const res = await fetch("http://localhost:5000/predict", { method: "POST" });
      const data = await res.json();
      if (data.label) {
        setPredicted(`${data.label} (${(data.confidence * 100).toFixed(1)}%)`);
        setStatusMessage(`✅ Predicted: ${data.label}`);
      } else {
        setPredicted("");
        setStatusMessage("⚠️ No drawing to predict.");
      }
    } catch (err) {
      console.error("Prediction failed", err);
      setStatusMessage("❌ Prediction failed.");
    }
  };

  const clearDrawing = async () => {
    await fetch("http://localhost:5000/clear", { method: "POST" });
    setPredicted("");
    setStatusMessage("🧼 Drawing cleared.");
  };

  return (
    <div className="container">
      <div className="main-panel">
        <h1>✍️ AirBoard – Drawing & Prediction</h1>

        <div id="canvasArea">
          {cameraOn ? (
            <img
              src="http://localhost:5000/video"
              alt="Camera Feed"
              style={{
                width: '100%',
                height: '100%',
                objectFit: 'cover',
                borderRadius: '10px',
              }}
            />
          ) : (
            <p>🖼️ Your webcam feed will appear here...</p>
          )}
        </div>

        <div className="button-row">
          {!cameraOn ? (
            <button onClick={startCamera} className="camera-button">Start Camera</button>
          ) : (
            <button onClick={stopCamera} className="camera-button">Stop Camera</button>
          )}
          <button onClick={predictLetter} className="predict-button">Predict Letter</button>
          <button onClick={clearDrawing} className="clear-button">Clear Drawing</button>
        </div>

        {predicted && (
          <div className="prediction-box">
            🧠 <strong>Predicted:</strong> {predicted}
          </div>
        )}

        <div className="status-message info">{statusMessage}</div>
      </div>

      <div className="voice-commands">
        <h3>Available Voice Commands</h3>
        <ul>
          <li>"Start Drawing"</li>
          <li>"Clear Canvas"</li>
          <li>"Set Red / Blue"</li>
          <li>"Predict Letter"</li>
          <li>"Go Home"</li>
        </ul>
        <button className="home-button" onClick={() => window.location.href = "/"}>🏠 Home</button>
      </div>
    </div>
  );
}

export default AirBoardPage;
