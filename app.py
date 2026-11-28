from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import pickle
import numpy as np

app = FastAPI(title="AI Crop Recommendation API")

with open("crop_model.pkl", "rb") as f:
    model = pickle.load(f)


class CropInput(BaseModel):
    N: float
    P: float
    K: float
    temperature: float
    humidity: float
    ph: float
    rainfall: float


HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI Crop Recommendation System</title>
  <style>
    :root {
      --bg: #f4f7f5;
      --card: #ffffff;
      --primary: #1b6b3a;
      --primary-hover: #14532d;
      --accent: #e8f5ee;
      --text: #1f2937;
      --muted: #6b7280;
      --border: #d1d5db;
      --error: #dc2626;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }
    body {
      background: linear-gradient(135deg, #edf7f0 0%, #f8faf9 100%);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 28px 16px;
    }
    .container {
      width: 100%;
      max-width: 780px;
      background: var(--card);
      border-radius: 18px;
      box-shadow: 0 12px 32px rgba(27, 107, 58, 0.08);
      border: 1px solid #e5ebe7;
      overflow: hidden;
    }
    .header {
      background: linear-gradient(135deg, #1b6b3a, #2d8a50);
      color: #ffffff;
      padding: 28px 32px;
    }
    .header h1 { font-size: 1.65rem; font-weight: 700; letter-spacing: -0.02em; }
    .header p { margin-top: 6px; font-size: 0.95rem; opacity: 0.9; }
    .body { padding: 28px 32px; }
    .presets {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      margin-bottom: 22px;
    }
    .presets span { font-size: 0.85rem; color: var(--muted); font-weight: 600; margin-right: 4px; }
    .preset-btn {
      background: var(--accent);
      color: var(--primary);
      border: 1px solid #c3e6d1;
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s ease;
    }
    .preset-btn:hover { background: #d4eedf; }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 16px;
    }
    .field label {
      display: block;
      font-size: 0.85rem;
      font-weight: 600;
      margin-bottom: 6px;
      color: #374151;
    }
    .field label small { color: var(--muted); font-weight: 400; }
    .field input {
      width: 100%;
      padding: 10px 12px;
      border: 1px solid var(--border);
      border-radius: 10px;
      font-size: 0.95rem;
      transition: border-color 0.15s, box-shadow 0.15s;
    }
    .field input:focus {
      outline: none;
      border-color: var(--primary);
      box-shadow: 0 0 0 3px rgba(27, 107, 58, 0.14);
    }
    .actions {
      margin-top: 24px;
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
    }
    .submit-btn {
      flex: 1;
      min-width: 200px;
      background: var(--primary);
      color: #ffffff;
      border: none;
      padding: 13px 20px;
      border-radius: 10px;
      font-size: 1rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s ease;
    }
    .submit-btn:hover { background: var(--primary-hover); }
    .submit-btn:disabled { opacity: 0.65; cursor: not-allowed; }
    .reset-btn {
      background: #f3f4f6;
      color: #374151;
      border: 1px solid var(--border);
      padding: 13px 20px;
      border-radius: 10px;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
    }
    .reset-btn:hover { background: #e5e7eb; }
    .result-box {
      margin-top: 24px;
      padding: 20px 24px;
      border-radius: 14px;
      background: var(--accent);
      border: 1px solid #b7e2c8;
      display: none;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }
    .result-box.show { display: flex; }
    .result-label { font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--primary); font-weight: 700; }
    .result-crop { font-size: 2rem; font-weight: 800; color: #0f3d21; text-transform: capitalize; margin-top: 2px; }
    .result-badge {
      background: #ffffff;
      color: var(--primary);
      padding: 8px 14px;
      border-radius: 999px;
      font-size: 0.82rem;
      font-weight: 700;
      border: 1px solid #c3e6d1;
      white-space: nowrap;
    }
    .error-msg {
      margin-top: 16px;
      color: var(--error);
      font-size: 0.9rem;
      font-weight: 500;
      display: none;
    }
    .footer {
      margin-top: 18px;
      text-align: center;
      font-size: 0.82rem;
      color: var(--muted);
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1>AI Crop Recommendation System</h1>
      <p>Enter soil nutrient levels and local weather conditions to get a Random Forest ML crop prediction.</p>
    </div>

    <div class="body">
      <div class="presets">
        <span>Quick Samples:</span>
        <button type="button" class="preset-btn" onclick="fillSample(90, 42, 43, 20.9, 82, 6.5, 202)">High Rainfall</button>
        <button type="button" class="preset-btn" onclick="fillSample(118, 46, 20, 24.0, 80, 6.9, 80)">High Nitrogen</button>
        <button type="button" class="preset-btn" onclick="fillSample(22, 133, 200, 23.0, 90, 6.0, 110)">High P &amp; K</button>
      </div>

      <form id="cropForm">
        <div class="grid">
          <div class="field">
            <label for="N">Nitrogen (N) <small>kg/ha</small></label>
            <input type="number" step="any" id="N" placeholder="e.g. 90" required />
          </div>
          <div class="field">
            <label for="P">Phosphorus (P) <small>kg/ha</small></label>
            <input type="number" step="any" id="P" placeholder="e.g. 42" required />
          </div>
          <div class="field">
            <label for="K">Potassium (K) <small>kg/ha</small></label>
            <input type="number" step="any" id="K" placeholder="e.g. 43" required />
          </div>
          <div class="field">
            <label for="temperature">Temperature <small>(&deg;C)</small></label>
            <input type="number" step="any" id="temperature" placeholder="e.g. 24.0" required />
          </div>
          <div class="field">
            <label for="humidity">Humidity <small>(%)</small></label>
            <input type="number" step="any" id="humidity" placeholder="e.g. 80" required />
          </div>
          <div class="field">
            <label for="ph">Soil pH <small>(0 - 14)</small></label>
            <input type="number" step="any" min="0" max="14" id="ph" placeholder="e.g. 6.5" required />
          </div>
          <div class="field">
            <label for="rainfall">Rainfall <small>(mm)</small></label>
            <input type="number" step="any" id="rainfall" placeholder="e.g. 150" required />
          </div>
        </div>

        <div class="actions">
          <button type="submit" class="submit-btn" id="submitBtn">Predict Best Crop</button>
          <button type="button" class="reset-btn" onclick="resetForm()">Clear</button>
        </div>

        <div id="errorMsg" class="error-msg"></div>

        <div id="resultBox" class="result-box">
          <div>
            <div class="result-label">Recommended Crop</div>
            <div id="resultCrop" class="result-crop">—</div>
          </div>
          <div class="result-badge">Random Forest ML</div>
        </div>
      </form>
    </div>
  </div>

  <div class="footer">
    SY B.Tech AIML Mini-Project &bull; Zeal College of Engineering &amp; Research, Pune
  </div>

  <script>
    function fillSample(n, p, k, temp, hum, ph, rain) {
      document.getElementById('N').value = n;
      document.getElementById('P').value = p;
      document.getElementById('K').value = k;
      document.getElementById('temperature').value = temp;
      document.getElementById('humidity').value = hum;
      document.getElementById('ph').value = ph;
      document.getElementById('rainfall').value = rain;
      document.getElementById('resultBox').classList.remove('show');
      document.getElementById('errorMsg').style.display = 'none';
    }

    function resetForm() {
      document.getElementById('cropForm').reset();
      document.getElementById('resultBox').classList.remove('show');
      document.getElementById('errorMsg').style.display = 'none';
    }

    document.getElementById('cropForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const btn = document.getElementById('submitBtn');
      const errBox = document.getElementById('errorMsg');
      const resBox = document.getElementById('resultBox');

      errBox.style.display = 'none';
      btn.disabled = true;
      btn.textContent = 'Analyzing Soil & Weather...';

      const payload = {
        N: parseFloat(document.getElementById('N').value),
        P: parseFloat(document.getElementById('P').value),
        K: parseFloat(document.getElementById('K').value),
        temperature: parseFloat(document.getElementById('temperature').value),
        humidity: parseFloat(document.getElementById('humidity').value),
        ph: parseFloat(document.getElementById('ph').value),
        rainfall: parseFloat(document.getElementById('rainfall').value)
      };

      try {
        const response = await fetch('/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        if (!response.ok) throw new Error('Prediction failed. Please check your inputs.');
        const data = await response.json();
        document.getElementById('resultCrop').textContent = data.recommended_crop;
        resBox.classList.add('show');
      } catch (err) {
        errBox.textContent = err.message;
        errBox.style.display = 'block';
        resBox.classList.remove('show');
      } finally {
        btn.disabled = false;
        btn.textContent = 'Predict Best Crop';
      }
    });
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return HTML_UI


@app.get("/health")
def health_check():
    return {"status": "online", "message": "Crop Recommendation API is running"}


@app.post("/predict")
def predict_crop(data: CropInput):
    features = np.array([[
        data.N,
        data.P,
        data.K,
        data.temperature,
        data.humidity,
        data.ph,
        data.rainfall
    ]])
    prediction = model.predict(features)[0]
    return {"recommended_crop": str(prediction)}
