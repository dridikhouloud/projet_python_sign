import React, { useRef, useState } from "react";
import Webcam from "react-webcam";
import axios from "axios";

const labelColors = {
  "01_palm": "#28a745",
  "02_l": "#17a2b8",
  "03_fist": "#ffc107",
  "04_fist_moved": "#fd7e14",
  "05_thumb": "#6f42c1",
  "06_index": "#e83e8c",
  "07_ok": "#20c997",
  "08_palm_moved": "#6610f2",
  "09_c": "#dc3545",
  "10_down": "#343a40"
};

const HandGesture = () => {
  const webcamRef = useRef(null);
  const [gesture, setGesture] = useState("");
  const [color, setColor] = useState("#007bff");

  const captureAndPredict = async () => {
    if (!webcamRef.current) return;

    const imageSrc = webcamRef.current.getScreenshot();
    const blob = await (await fetch(imageSrc)).blob();
    const file = new File([blob], "gesture.jpg", { type: "image/jpeg" });

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await axios.post("http://127.0.0.1:8000/predict/", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });

      const detectedGesture = response.data.gesture;
      setGesture(detectedGesture);
      setColor(labelColors[detectedGesture] || "#007bff");
    } catch (err) {
      console.error(err);
      setGesture("Erreur");
      setColor("#dc3545");
    }
  };

  return (
    <div className="gesture-container">
      <h2>Reconnaissance des Gestes de la Main</h2>
      <div className="webcam-wrapper">
        <Webcam
          audio={false}
          ref={webcamRef}
          screenshotFormat="image/jpeg"
          className="webcam-video"
          videoConstraints={{ width: 480, height: 360, facingMode: "user" }}
        />
      </div>
      <button className="capture-btn" onClick={captureAndPredict}>
        Capturer & Prédire
      </button>
      {gesture && <div className="gesture-display" style={{ color }}>{gesture}</div>}
    </div>
  );
};

export default HandGesture;
