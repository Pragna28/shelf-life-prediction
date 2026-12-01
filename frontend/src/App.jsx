import { compressImage } from "./imageUtils";
import { wakeBackend, requestPrediction } from "./api";

import { useEffect, useRef, useState } from "react";
import "./App.css";
import WebcamCapture from "./WebcamCapture";

const API_URL = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

const produceOptions = [
  { value: "apple", name: "Apple", emoji: "🍎" },
  { value: "banana", name: "Banana", emoji: "🍌" },
  { value: "orange", name: "Orange", emoji: "🍊" },
];

function App() {
  const [webcamOpen, setWebcamOpen] = useState(false);
  const [preparing, setPreparing] = useState(false);
  const uploadInputRef = useRef(null);
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState("");
  const [produceType, setProduceType] = useState("apple");
  const [temperature, setTemperature] = useState("20");
  const [humidity, setHumidity] = useState("60");
  const [storageDays, setStorageDays] = useState("2");
  const [storageEnvironment, setStorageEnvironment] = useState("");
  const [weather, setWeather] = useState(null);
  const [weatherLoading, setWeatherLoading] = useState(false);
  const [weatherMessage, setWeatherMessage] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [serverStatus, setServerStatus] = useState("starting");
  const [predictionPhase, setPredictionPhase] = useState("");
  const [error, setError] = useState("");

  const fileInputRef = useRef(null);
  const previewUrlRef = useRef(null);
  const predictionBusyRef = useRef(false);
  const compressionBusyRef = useRef(false);

  useEffect(() => {
    let active = true;

    wakeBackend()
      .then(() => {
        if (active) setServerStatus("ready");
      })
      .catch(() => {
        if (active) setServerStatus("unavailable");
      });

    return () => {
      active = false;
    };
  }, []);


  useEffect(() => {
    return () => {
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
      }
    };
  }, []);

  async function handleImageChange(event) {
    const file = event.target.files?.[0];

    event.target.value = "";

    if (!file) return;
    await processImage(file);
  }

  async function processImage(file) {
    if (!file) return;

    if (
      compressionBusyRef.current ||
      predictionBusyRef.current
    ) return;

    compressionBusyRef.current = true;
    setPreparing(true);

    setError("");
    setResult(null);
    setImage(null);
    setPreview("");

    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }

    try {
      const compressed = await compressImage(file);

      const url = URL.createObjectURL(compressed);
      previewUrlRef.current = url;

      setImage(compressed);
      setPreview(url);

    } catch (err) {
      setError(
        err.message || "Unable to process image."
      );
    } finally {
      compressionBusyRef.current = false;
      setPreparing(false);
    }
  }

  async function fetchWeather() {
    if (!navigator.geolocation) {
      setWeatherMessage("Geolocation is unavailable on this device.");
      return;
    }

    setWeatherLoading(true);
    setWeatherMessage("");

    navigator.geolocation.getCurrentPosition(
      async ({ coords }) => {
        try {
          const params = new URLSearchParams({
            latitude: String(coords.latitude),
            longitude: String(coords.longitude),
            current: "temperature_2m,relative_humidity_2m",
          });

          const response = await fetch(
            `https://api.open-meteo.com/v1/forecast?${params}`
          );

          if (!response.ok) {
            throw new Error("Weather service unavailable.");
          }

          const data = await response.json();
          const current = data.current;

          if (
            !Number.isFinite(current?.temperature_2m) ||
            !Number.isFinite(current?.relative_humidity_2m)
          ) {
            throw new Error("Weather readings unavailable.");
          }

          setWeather({
            temperature: current.temperature_2m,
            humidity: current.relative_humidity_2m,
            time: current.time,
          });

          setTemperature(String(current.temperature_2m));
          setHumidity(String(current.relative_humidity_2m));

          setWeatherMessage(
            "Outdoor weather loaded. Edit the values if your fruit is stored indoors."
          );
        } catch (err) {
          setWeatherMessage(err.message);
        } finally {
          setWeatherLoading(false);
        }
      },
      () => {
        setWeatherMessage(
          "Location unavailable or permission denied. Enter storage conditions manually."
        );
        setWeatherLoading(false);
      },
      { timeout: 12000, maximumAge: 300000 }
    );
  }

  async function handlePredict(event) {
    event.preventDefault();

    if (webcamOpen) return;

    if (predictionBusyRef.current) return;

    if (compressionBusyRef.current) {
      setError("Image is being prepared. Please wait.");
      return;
    }


    if (!image) {
      setError("Please scan or upload a fruit image.");
      return;
    }

    if (!API_URL) {
      setError("Backend API URL is not configured.");
      return;
    }

    const temp = Number(temperature);
    const humid = Number(humidity);
    const days = Number(storageDays);

    if (
      temperature.trim() === "" ||
      humidity.trim() === "" ||
      storageDays.trim() === "" ||
      !Number.isFinite(temp) ||
      !Number.isFinite(humid) ||
      !Number.isFinite(days) ||
      temp < -20 ||
      temp > 60 ||
      humid < 0 ||
      humid > 100 ||
      days < 0
    ) {
      setError("Please enter valid environmental conditions.");
      return;
    }

    predictionBusyRef.current = true;
    setLoading(true);
    setError("");
    setResult(null);

    const formData = new FormData();
    formData.append("image", image);
    formData.append("temperature", String(temp));
    formData.append("humidity", String(humid));
    formData.append("storage_days", String(days));
    formData.append("produce_type", produceType);
    if (storageEnvironment) {
      formData.append("storage_environment", storageEnvironment);
    }

    try {
      setPredictionPhase("starting");
      setServerStatus("starting");

      await wakeBackend();

      setServerStatus("ready");
      setPredictionPhase("analyzing");

      const prediction = await requestPrediction(formData);
      setResult(prediction);
      setServerStatus("ready");
    } catch (err) {
      setServerStatus("unavailable");
      setError(err.message || "Could not connect to the prediction API.");
    } finally {
      setPredictionPhase("");
      predictionBusyRef.current = false;
      setLoading(false);
    }
  }

  const selectedProduce = produceOptions.find(
    (item) => item.value === produceType
  );

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#home">
          <span className="brand-mark">✳</span>
          <span>FreshSense <strong>AI</strong></span>
        </a>
        <span className="topbar-tag">AI-powered produce insights</span>
      </header>

      <main id="home" className="dashboard">
        <section className="hero">
          <div>
            <span className="eyebrow">SMART AGRICULTURE • FRESHER FUTURES</span>
            <h1>Know your produce.<br /><em>Keep it fresher.</em></h1>
            <p>
              Scan your fruit, check its visual freshness, and explore
              how storage conditions may affect its remaining life.
            </p>
            <a className="hero-link" href="#scanner">
              Start scanning <span aria-hidden="true">↗</span>
            </a>
          </div>
          <div className="hero-art" aria-hidden="true">
            <span>🍎</span><span>🍊</span><span>🍌</span>
          </div>
        </section>

        <div className="workspace">
          <section className="panel scanner-panel" id="scanner">
            <div className="section-heading">
              <div>
                <span className="eyebrow">01 / IMAGE ANALYSIS</span>
                <h2>Scan your produce</h2>
              </div>
              <span className="section-icon">◎</span>
            </div>

            <form onSubmit={handlePredict}>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                capture="environment"
                onChange={handleImageChange}
                className="visually-hidden"
                id="fruit-image"
              />

              <input
                ref={uploadInputRef}
                type="file"
                accept="image/*"
                onChange={handleImageChange}
                className="visually-hidden"
                aria-label="Upload fruit image"
              />

              <div className="upload-zone">
                {webcamOpen ? (
                  <WebcamCapture
                    onCapture={processImage}
                    onClose={() => setWebcamOpen(false)}
                  />
                ) : (
                  <>
                    {preview ? (
                      <img
                        src={preview}
                        alt="Selected fruit"
                        className="fruit-preview"
                      />
                    ) : (
                      <div className="upload-placeholder">
                        <span className="upload-icon">📷</span>
                        <strong>Your fresh scan starts here</strong>
                        <p>Choose a capture method below.</p>
                      </div>
                    )}

                    <div className="capture-options">
                      <button
                        type="button"
                        className="secondary-button"
                        disabled={loading || preparing}
                        onClick={() => setWebcamOpen(true)}
                      >
                        Live Webcam
                      </button>

                      <button
                        type="button"
                        className="secondary-button"
                        disabled={loading || preparing}
                        onClick={() => fileInputRef.current?.click()}
                      >
                        Take Photo
                      </button>

                      <button
                        type="button"
                        className="secondary-button"
                        disabled={loading || preparing}
                        onClick={() => uploadInputRef.current?.click()}
                      >
                        Upload Image
                      </button>
                    </div>
                  </>
                )}

                {preparing && (
                  <p role="status">Preparing your image...</p>
                )}
              </div>

              <div className="field-group">
                <label htmlFor="produce">What are you scanning?</label>
                <div className="produce-options" id="produce">
                  {produceOptions.map((item) => (
                    <button
                      key={item.value}
                      type="button"
                      className={`produce-option ${
                        produceType === item.value ? "selected" : ""
                      }`}
                      onClick={() => {
                        setProduceType(item.value);
                        setResult(null);
                      }}
                      aria-pressed={produceType === item.value}
                    >
                      <span>{item.emoji}</span>
                      {item.name}
                    </button>
                  ))}
                </div>
              </div>

              <div className="environment-heading">
                <div>
                  <span className="eyebrow">02 / STORAGE CONDITIONS</span>
                  <h2>Environment</h2>
                </div>
                <button
                  type="button"
                  className="weather-button"
                  onClick={fetchWeather}
                  disabled={weatherLoading}
                >
                  {weatherLoading ? "Loading..." : "☀ Use local weather"}
                </button>
              </div>

              {weatherMessage && (
                <p className="weather-note" role="status">{weatherMessage}</p>
              )}

              {weather && (
                <p className="weather-detail">
                  Latest outdoor reading: {weather.temperature}°C,
                  {" "}{weather.humidity}% humidity.
                  Storage conditions may differ.
                </p>
              )}

              <div className="input-grid">
                <div className="field-group">
                  <label htmlFor="temperature">Temperature (°C)</label>
                  <input
                    id="temperature"
                    type="number"
                    min="-20"
                    max="60"
                    step="0.1"
                    value={temperature}
                    onChange={(e) => setTemperature(e.target.value)}
                    required
                  />
                </div>

                <div className="field-group">
                  <label htmlFor="humidity">Humidity (%)</label>
                  <input
                    id="humidity"
                    type="number"
                    min="0"
                    max="100"
                    step="0.1"
                    value={humidity}
                    onChange={(e) => setHumidity(e.target.value)}
                    required
                  />
                </div>
              </div>

              <div className="field-group">
                <label htmlFor="storage-environment">
                  Storage environment
                </label>
                <select
                  id="storage-environment"
                  value={storageEnvironment}
                  onChange={(e) => {
                    setStorageEnvironment(e.target.value);
                    setResult(null);
                  }}
                >
                  <option value="">Not specified</option>
                  <option value="room">Room / indoors</option>
                  <option value="shade">Outdoor shade</option>
                  <option value="sun">Direct sunlight</option>
                </select>
              </div>

              <div className="field-group">
                <label htmlFor="storage-days">Days already in storage</label>
                <input
                  id="storage-days"
                  type="number"
                  min="0"
                  step="0.5"
                  value={storageDays}
                  onChange={(e) => setStorageDays(e.target.value)}
                  required
                />
              </div>

              <p className="input-hint">
                Use the actual storage temperature and humidity when known.
                Local weather is only an outdoor reference.
              </p>

              <button className="analyze-button" type="submit" disabled={loading || preparing || webcamOpen}>
                {loading
                  ? predictionPhase === "starting"
                    ? "Starting AI server..."
                    : "Analyzing your fruit..."
                  : "Analyze freshness & shelf life"}
                {!loading && <span aria-hidden="true">→</span>}
              </button>
            </form>

            <div
              className={`ai-server-status ${serverStatus}`}
              role="status"
              aria-live="polite"
            >
              <span className="server-status-dot" />
              <span>
                {loading && predictionPhase === "analyzing"
                  ? "AI analysis in progress. Please wait."
                  : serverStatus === "starting"
                    ? "Connecting to the AI server. You can prepare your image while it starts."
                    : serverStatus === "ready"
                      ? "AI server connected"
                      : "Server or prediction unavailable. Analyze again to retry."}
              </span>
            </div>

            {error && <p className="error-message" role="alert">{error}</p>}
          </section>

          <aside className="results-column">
            <section className="panel results-panel" aria-live="polite">
              <div className="section-heading">
                <div>
                  <span className="eyebrow">03 / AI INSIGHTS</span>
                  <h2>Your analysis</h2>
                </div>
                <span className="section-icon">✧</span>
              </div>

              {result ? (
                <div className="results-content">
                  <div className="result-produce">
                    <span className="result-emoji">{selectedProduce?.emoji}</span>
                    <div>
                      <span className="muted">Analyzed produce</span>
                      <h3>{result.produce_type}</h3>
                    </div>
                  </div>

                  <div className="status-card">
                    <span className="muted">Visual freshness</span>
                    <strong className="status-value">
                      {result.freshness_status === "fresh"
                        ? "Visually fresh"
                        : "Spoilage suspected"}
                    </strong>
                    <span className="muted">
                      Fresh-class score:{" "}
                      {(result.freshness_score * 100).toFixed(1)}%
                    </span>
                  </div>

                  <div className="shelf-life-card">
                    <span className="muted">
                      Estimated remaining shelf life
                    </span>

                    <div className="days-value">
                      {result.predicted_remaining_days != null
                        ? result.predicted_remaining_days
                        : "—"}
                      {result.predicted_remaining_days != null && (
                        <span>days</span>
                      )}
                    </div>

                    <span className="muted">
                      {result.predicted_remaining_days != null
                        ? "Experimental ML estimate"
                        : "Estimate unavailable"}
                    </span>

                    {result.predicted_remaining_days != null &&
                      result.validation_mae_days != null && (
                      <div className="shelf-range">
                        <span className="muted">
                          Approximate shelf-life range
                        </span>

                        <strong className="shelf-range-value">
                          {Math.max(
                            0,
                            result.predicted_remaining_days -
                            result.validation_mae_days
                          ).toFixed(1)}
                          {" – "}
                          {(
                            result.predicted_remaining_days +
                            result.validation_mae_days
                          ).toFixed(1)} days
                        </strong>

                        <div className="shelf-range-track">
                          <div className="shelf-range-band" />
                          <div className="shelf-range-marker" />
                        </div>

                        <p className="validation-note">
                          Illustrative range based on historical
                          model error, not guaranteed bounds.
                        </p>
                      </div>
                    )}

                    {result.decision_status ===
                      "outside_training_range" && (
                      <p className="validation-note">
                        Limited model evidence for the selected
                        temperature. Interpret with caution.
                      </p>
                    )}

                    {result.predicted_remaining_days == null && (
                      <div className={
                        "decision-notice " +
                        (result.decision_status === "visual_spoilage"
                          ? "decision-danger"
                          : "decision-neutral")
                      }>
                        <strong>Estimate unavailable</strong>
                        <p>{result.decision_message}</p>
                      </div>
                    )}
                  </div>

                  {result.recommendations?.length > 0 && (
                    <div className="recommendations">
                      <h3>Storage recommendations</h3>
                      <ul>
                        {result.recommendations.map((item, index) => (
                          <li key={index}>{item}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  <p className="disclaimer">
                    {result.disclaimer ||
                      "Experimental research model. Not a food-safety assessment."}
                  </p>
                </div>
              ) : (
                <div className="empty-results">
                  <div className="empty-icon">🌱</div>
                  <h3>Ready when you are</h3>
                  <p>
                    Upload a photo, enter storage conditions, and
                    run an analysis to see your results here.
                  </p>
                </div>
              )}
            </section>

            <section className="insight-panel">
              <span className="eyebrow">WHY FRESHSENSE?</span>
              <h3>Better storage starts with better information.</h3>
              <p>
                Combining visual AI with environmental inputs
                helps you explore freshness and storage conditions.
              </p>
            </section>
          </aside>
        </div>

        <footer className="footer">
          FreshSense AI · Academic research prototype ·
          Not intended for food safety decisions.
        </footer>
      </main>
    </div>
  );
}

export default App;
