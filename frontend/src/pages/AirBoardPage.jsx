// src/pages/AirBoardPage.jsx
import React, { useState, useEffect, useCallback } from 'react';
import './AirBoardPage.css';

function AirBoardPage() {
  const [cameraOn, setCameraOn] = useState(false);
  const [statusMessage, setStatusMessage] = useState("");

  // Letter model states
  const [predictedLetter, setPredictedLetter] = useState("");
  const [letterConfidence, setLetterConfidence] = useState(0); // confidence %
  const [currentWord, setCurrentWord] = useState("");

  // Word model states
  const [predictedWord, setPredictedWord] = useState("");
  const [wordConfidence, setWordConfidence] = useState(0); // confidence %

  const [isDrawing, setIsDrawing] = useState(false);
  const [capsOn, setCapsOn] = useState(false);

  // === API helpers ===
  const updateDrawingMode = async (enabled, erase = false) => {
    await fetch("http://localhost:5000/set-drawing", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled, erase, caps: capsOn })
    });
  };

  // === Camera controls ===
  const startCamera = async () => {
    await fetch("http://localhost:5000/start-camera", { method: "POST" });
    setCameraOn(true);
    setStatusMessage("🎥 Camera started!");
    setIsDrawing(false);
    await updateDrawingMode(false);
  };

  const stopCamera = async () => {
    await fetch("http://localhost:5000/stop-camera", { method: "POST" });
    setCameraOn(false);
    setStatusMessage("📴 Camera stopped.");
    setIsDrawing(false);
    await updateDrawingMode(false);
  };

  // === Letter prediction ===
  const predictLetter = useCallback(async () => {
    try {
      const res = await fetch("http://localhost:5000/predict", { method: "POST" });
      const data = await res.json();
      setPredictedLetter(data.label || "");
      setLetterConfidence(data.confidence || 0);  // save confidence %
      setCurrentWord(data.word || "");
      setStatusMessage(
        data.label 
          ? `🧠 Letter predicted: ${data.label} (${data.confidence.toFixed(1)}%)` 
          : "⚠️ No drawing detected."
      );
    } catch (err) {
      console.error(err);
      setStatusMessage("❌ Letter prediction failed.");
    }
  }, []);

  // === Word prediction ===
  const predictWord = useCallback(async () => {
    try {
      const res = await fetch("http://localhost:5000/predict-word", { method: "POST" });
      const data = await res.json();
      setPredictedWord(data.word || "");
      setWordConfidence(data.confidence || 0);  // save confidence %
      setStatusMessage(
        data.word 
          ? `🧠 Predicted Word: ${data.word} (${data.confidence.toFixed(1)}%)` 
          : "⚠️ No drawing detected."
      );
    } catch (err) {
      console.error(err);
      setStatusMessage("❌ Word prediction failed.");
    }
  }, []);

  // === Clear drawing ===
  const clearDrawing = useCallback(async () => {
    await fetch("http://localhost:5000/clear", { method: "POST" });
    setPredictedLetter("");
    setLetterConfidence(0);
    setCurrentWord("");
    setPredictedWord("");
    setWordConfidence(0);
    setStatusMessage("🧹 Canvas cleared.");
  }, []);

  // === Set drawing explicitly ===
  const setDrawing = useCallback(async (enabled) => {
    setIsDrawing(enabled);
    await updateDrawingMode(enabled);
    setStatusMessage(enabled ? "✍️ Drawing enabled." : "🛑 Drawing disabled.");
  }, [capsOn]);

  // === Toggle Caps On/Off ===
  const toggleCaps = () => {
    setCapsOn(prev => {
      const newCaps = !prev;
      setStatusMessage(newCaps ? "🔠 Caps On" : "🔡 Caps Off");
      updateDrawingMode(isDrawing);
      return newCaps;
    });
  };

  // === Keyboard shortcuts ===
  useEffect(() => {
    const handleKeyDown = (event) => {
      if (event.repeat) return;
      const key = event.key.toLowerCase();
      if (key === 'd') setDrawing(!isDrawing);
      else if (key === 'c') clearDrawing();
      else if (key === 'p') predictLetter();
      else if (key === 'w') predictWord();
      else if (key === 'shift') toggleCaps();
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [setDrawing, isDrawing, clearDrawing, predictLetter, predictWord]);

  // === Voice commands ===
  const startVoiceCommands = () => {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setStatusMessage("❌ Your browser does not support voice commands.");
      return;
    }

    const recognition = new SpeechRecognition();
    recognition.continuous = true;
    recognition.lang = 'en-US';
    recognition.interimResults = false;

    recognition.onresult = (event) => {
      const last = event.results.length - 1;
      const command = event.results[last][0].transcript.toLowerCase().trim();
      setStatusMessage(`🎤 Voice command: ${command}`);

      if (command.includes("draw")) setDrawing(true);
      else if (command.includes("stop") || command.includes("pause drawing") || command.includes("end drawing")) setDrawing(false);
      else if (command.includes("clear")) clearDrawing();
      else if (command.includes("predict letter")) predictLetter();
      else if (command.includes("predict word")) predictWord();
      else if (command.includes("caps on")) {
        setCapsOn(true);
        updateDrawingMode(isDrawing);
      } else if (command.includes("caps off")) {
        setCapsOn(false);
        updateDrawingMode(isDrawing);
      } else if (command.includes("wipe")) updateDrawingMode(true, true);
      else if (command.includes("erase off")) updateDrawingMode(true, false);
    };

    recognition.onerror = (event) => {
      console.error("Voice recognition error:", event.error);
      setStatusMessage(`Voice recognition error: ${event.error}`);
    };

    recognition.start();
    setStatusMessage("🎤 Voice commands enabled.");
  };

  return (
    <div className="container">
      <div className="main-panel">
        <h1>✍️ AirBoard – Letter & Word Prediction</h1>

        <div id="canvasArea" className={isDrawing ? "drawing-enabled" : "drawing-disabled"}>
          {cameraOn ? (
            <img
              src="http://localhost:5000/video"
              alt="Camera Feed"
              style={{ width: '100%', height: '100%', objectFit: 'cover', borderRadius: '10px' }}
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
          <button onClick={predictWord} className="predict-button">Predict Word</button>
          <button onClick={clearDrawing} className="clear-button">Clear</button>
          <button onClick={toggleCaps} className="caps-button">{capsOn ? "Caps On" : "Caps Off"}</button>
          <button onClick={startVoiceCommands} className="voice-button">Start Voice Commands</button>
        </div>

        {predictedLetter && (
          <div className="prediction-box">
            🧠 Letter: {predictedLetter} ({letterConfidence.toFixed(1)}%)
          </div>
        )}
        {currentWord && (
          <div className="prediction-box">
            ✏️ Current Word: {currentWord}
          </div>
        )}
        {predictedWord && (
          <div className="prediction-box">
            🧠 Predicted Word: {predictedWord} ({wordConfidence.toFixed(1)}%)
          </div>
        )}

        <div className="status-message info">{statusMessage}</div>
      </div>

      <div className="voice-commands">
        <h3>Available Voice / Key Commands</h3>
        <ul>
          <li>"Draw" – enable drawing</li>
          <li>"Stop Drawing" – disable drawing</li>
          <li>"Clear Canvas"</li>
          <li>"Predict Letter"</li>
          <li>"Predict Word"</li>
          <li>"Caps On / Off"</li>
          <li>Press <strong>D</strong> to toggle drawing</li>
          <li>Press <strong>C</strong> to clear</li>
          <li>Press <strong>P</strong> to predict letter</li>
          <li>Press <strong>W</strong> to predict word</li>
          <li>Press <strong>Shift</strong> to toggle caps</li>
        </ul>
      </div>
    </div>
  );
}

export default AirBoardPage;
