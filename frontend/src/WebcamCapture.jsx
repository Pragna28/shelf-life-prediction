import { useEffect, useRef, useState } from "react";

export default function WebcamCapture({ onCapture, onClose }) {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const captureBusy = useRef(false);

  const [ready, setReady] = useState(false);
  const [error, setError] = useState("");
  const [capturing, setCapturing] = useState(false);

  function stopCamera() {
    streamRef.current?.getTracks().forEach(track => track.stop());
    streamRef.current = null;

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }

  useEffect(() => {
    let cancelled = false;

    async function startCamera() {
      try {
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error("Camera unavailable. Use HTTPS or image upload.");
        }

        const stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            width: { ideal: 640, max: 1280 },
            height: { ideal: 480, max: 720 },
            frameRate: { ideal: 15, max: 24 },
            facingMode: { ideal: "environment" }
          }
        });

        if (cancelled) {
          stream.getTracks().forEach(track => track.stop());
          return;
        }

        streamRef.current = stream;

        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();

          if (!cancelled) setReady(true);
        }
      } catch (err) {
        if (!cancelled) {
          stopCamera();
          setError(err.message || "Unable to access camera.");
        }
      }
    }

    startCamera();

    return () => {
      cancelled = true;
      stopCamera();
    };
  }, []);

  async function capturePhoto() {
    const video = videoRef.current;

    if (
      !ready ||
      captureBusy.current ||
      !video?.videoWidth ||
      !video?.videoHeight
    ) return;

    captureBusy.current = true;
    setCapturing(true);

    const canvas = document.createElement("canvas");

    try {
      const scale = Math.min(
        1,
        800 / Math.max(video.videoWidth, video.videoHeight)
      );

      canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
      canvas.height = Math.max(1, Math.round(video.videoHeight * scale));

      const ctx = canvas.getContext("2d");

      if (!ctx) throw new Error("Capture unavailable.");

      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      const blob = await new Promise((resolve, reject) => {
        canvas.toBlob(
          value => value ? resolve(value) : reject(new Error("Capture failed.")),
          "image/jpeg",
          0.9
        );
      });

      stopCamera();

      const file = new File([blob], "webcam.jpg", {
        type: "image/jpeg"
      });

      await onCapture(file);
      onClose();

    } catch (err) {
      setError(err.message || "Unable to capture image.");
    } finally {
      canvas.width = 0;
      canvas.height = 0;
      captureBusy.current = false;
      setCapturing(false);
    }
  }

  return (
    <div className="webcam-container">
      <div className="webcam-view">
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          className="webcam-video"
        />

        <div className="webcam-frame" aria-hidden="true" />
      </div>

      <p className="webcam-hint" role="status">
        {error
          ? error
          : ready
            ? "Position your fruit inside the frame."
            : "Starting camera..."}
      </p>

      <div className="webcam-actions">
        <button
          type="button"
          className="secondary-button"
          onClick={capturePhoto}
          disabled={!ready || capturing || !!error}
        >
          {capturing ? "Capturing..." : "Capture photo"}
        </button>

        <button
          type="button"
          className="secondary-button"
          disabled={capturing}
          onClick={() => {
            stopCamera();
            onClose();
          }}
        >
          Close camera
        </button>
      </div>
    </div>
  );
}
