import React from "react";
import { BrowserRouter as Router, Routes, Route } from "react-router-dom";
import IndexPage from "./pages/IndexPage";
import AirBoardPage from "./pages/AirBoardPage"; // coming next

function App() {
  return (
    <Router>
      <Routes>
        <Route path="/" element={<IndexPage />} />
        <Route path="/airboard" element={<AirBoardPage />} />
      </Routes>
    </Router>
  );
}

export default App;
