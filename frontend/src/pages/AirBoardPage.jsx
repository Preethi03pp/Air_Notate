// src/pages/AirBoardPage.jsx
import React, { useState, useEffect, useCallback } from 'react';
import './AirBoardPage.css';

function AirBoardPage() {
  const [cameraOn, setCameraOn] = useState(false);
  const [statusMessage, setStatusMessage] = useState("");
  const [predicted, setPredicted] = useState("");
  const [isDrawing, setIsDrawing] = useState(false); // drawing mode OFF initially

  // === API helpers ===
  const updateDrawingMode = async (enabled) => {
    try {
      await fetch("http://localhost:5000/set-drawing", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled })
      });
    } catch (err) {
      console.error("Failed to update drawing state", err);
    }
  };

  // === Camera controls ===
  const startCamera = async () => {
    try {
      await fetch('http://localhost:5000/start-camera', { method: 'POST' });
      setCameraOn(true);
      setStatusMessage("🎥 Camera started!");
      setIsDrawing(false);
      await updateDrawingMode(false);
    } catch (err) {
      console.error("Camera start error:", err);
      setStatusMessage("❌ Failed to start the camera");
    }
  };

  const stopCamera = async () => {
    try {
      await fetch('http://localhost:5000/stop-camera', { method: 'POST' });
      setCameraOn(false);
      setStatusMessage("📴 Camera stopped.");
      setIsDrawing(false);
      await updateDrawingMode(false);
    } catch (err) {
      console.error("Camera stop error:", err);
      setStatusMessage("❌ Failed to stop the camera");
    }
  };

  // === Prediction (memoized) ===
  const predictLetter = useCallback(async () => {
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
  }, []);

  // === Clear drawing (memoized) ===
  const clearDrawing = useCallback(async () => {
    await fetch("http://localhost:5000/clear", { method: "POST" });
    setPredicted("");
    setStatusMessage("🧼 Drawing cleared.");
  }, []);

  // === Toggle drawing (memoized) ===
  const toggleDrawing = useCallback(async () => {
    if (!cameraOn) {
      setStatusMessage("⚠️ Start camera first to enable drawing.");
      return;
    }
    const newState = !isDrawing;
    setIsDrawing(newState);
    setStatusMessage(newState ? "✏️ Drawing enabled." : "✋ Drawing disabled.");
    await updateDrawingMode(newState);
  }, [cameraOn, isDrawing]);

  // === Keyboard shortcuts ===
  useEffect(() => {
    const handleKeyDown = (event) => {
      if (event.repeat) return;
      const key = event.key.toLowerCase();

      if (key === 'd') toggleDrawing();
      else if (key === 'c') clearDrawing();
      else if (key === 'p') predictLetter();
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [toggleDrawing, clearDrawing, predictLetter]);

  return (
    <div className="container">
      <div className="main-panel">
        <h1>✍️ AirBoard – Drawing & Prediction</h1>

        <div id="canvasArea" className={isDrawing ? "drawing-enabled" : "drawing-disabled"}>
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
          <button onClick={toggleDrawing} className="drawing-toggle-button">
             {isDrawing ? "Disable Drawing" : "Enable Drawing"}
          </button>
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
          <li>"Start Drawing" (or press 'd' to toggle)</li>
          <li>"Clear Canvas" (or press 'c')</li>
          <li>"Predict Letter" (or press 'p')</li>
          <li>"Set Red / Blue"</li>
          <li>"Go Home"</li>
        </ul>
        <button className="home-button" onClick={() => window.location.href = "/"}>🏠 Home</button>
      </div>
    </div>
  );
}

export default AirBoardPage;
