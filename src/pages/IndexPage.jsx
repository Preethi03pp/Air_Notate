import React from "react";
import { Link } from "react-router-dom";
import "./IndexPage.css";

const IndexPage = () => {
  return (
    <div className="landing-container">
      <div className="text-content-panel">
        <h1 className="main-title">AirBoard</h1>
        <h2 className="tagline">Voice Controlled Drawing for Everyone</h2>
        <p>
          Experience the future of creation: draw in the air with hand gestures
          and control everything using simple voice commands.
        </p>
        <Link to="/airboard" className="start-button">
          Launch AirBoard
        </Link>
      </div>

      <img
        src="index.jpg"
        alt="Person learning and interacting with technology"
        className="hero-image"
      />
    </div>
  );
};

export default IndexPage;
