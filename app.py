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


CROP_META = {
    "rice": {"season": "Kharif (Monsoon)", "water": "High", "tip": "Thrives in standing water with clay-loam soil and warm, humid conditions."},
    "maize": {"season": "Kharif / Rabi", "water": "Moderate", "tip": "Requires well-drained fertile soil with balanced nitrogen and steady warmth."},
    "chickpea": {"season": "Rabi (Winter)", "water": "Low", "tip": "Drought-tolerant legume suited to cool, dry weather and slightly alkaline soil."},
    "kidneybeans": {"season": "Kharif / Spring", "water": "Moderate", "tip": "Prefers well-drained loamy soil with moderate temperatures and good aeration."},
    "pigeonpeas": {"season": "Kharif", "water": "Low to Moderate", "tip": "Deep-rooted pulse crop resilient in semi-arid climates and red/black soils."},
    "mothbeans": {"season": "Kharif", "water": "Very Low", "tip": "Highly drought-resistant crop ideal for arid regions and sandy loam soils."},
    "mungbean": {"season": "Kharif / Summer", "water": "Low to Moderate", "tip": "Short-duration pulse that enriches soil nitrogen in warm, humid regions."},
    "blackgram": {"season": "Kharif / Rabi", "water": "Low to Moderate", "tip": "Grows well in moisture-retentive black cotton soil with warm temperatures."},
    "lentil": {"season": "Rabi (Winter)", "water": "Low", "tip": "Cool-season legume suited to light loam soils with neutral pH."},
    "pomegranate": {"season": "Perennial", "water": "Low to Moderate", "tip": "Flourishes in semi-arid climates with hot summers and well-drained soil."},
    "banana": {"season": "Year-round", "water": "High", "tip": "Needs rich, organic, high-potassium soil with consistent moisture and warmth."},
    "mango": {"season": "Perennial (Summer)", "water": "Moderate", "tip": "Performs best in tropical warmth with a distinct dry spell during flowering."},
    "grapes": {"season": "Perennial (Winter/Spring)", "water": "Moderate", "tip": "Requires well-drained soil, high phosphorus & potassium, and dry ripening weather."},
    "watermelon": {"season": "Zaid (Summer)", "water": "Moderate", "tip": "Prefers sandy loam soil, warm sunshine, and high nitrogen during early growth."},
    "muskmelon": {"season": "Zaid (Summer)", "water": "Moderate", "tip": "Thrives in hot, dry summers with well-drained sandy soil and high humidity."},
    "apple": {"season": "Temperate Perennial", "water": "Moderate", "tip": "Needs cool chilling hours, fertile loam soil, and rich phosphorus & potassium."},
    "orange": {"season": "Perennial", "water": "Moderate", "tip": "Suited to subtropical climates with well-drained, neutral to slightly alkaline soil."},
    "papaya": {"season": "Year-round", "water": "Moderate to High", "tip": "Fast-growing tropical fruit requiring frost-free warmth and zero waterlogging."},
    "coconut": {"season": "Perennial (Coastal)", "water": "High", "tip": "Ideal for warm, humid coastal belts with high rainfall and sandy loam soils."},
    "cotton": {"season": "Kharif", "water": "Moderate", "tip": "Excels in deep black soil with high nitrogen, warm days, and dry harvest weather."},
    "jute": {"season": "Kharif (Monsoon)", "water": "High", "tip": "Requires hot, humid climate, heavy monsoon rainfall, and alluvial soil."},
    "coffee": {"season": "Perennial (Hill)", "water": "High", "tip": "Grows best in shaded, high-rainfall regions with rich, slightly acidic soil."},
}


HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AgriSense AI — Crop Recommendation System</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #f6f8f7;
      --surface: #ffffff;
      --surface-subtle: #f9fbfa;
      --border: #e2e8e4;
      --border-strong: #cbd5cf;
      --text: #0f1f17;
      --text-secondary: #4b5e54;
      --text-muted: #76887e;
      --brand: #0d6e43;
      --brand-dark: #084d2e;
      --brand-soft: #eaf6f0;
      --brand-border: #bfe5d1;
      --amber-soft: #fef7e6;
      --amber-text: #9a5b00;
      --danger: #dc2626;
      --radius-lg: 18px;
      --radius-md: 12px;
      --radius-sm: 8px;
      --shadow-sm: 0 1px 2px rgba(15, 31, 23, 0.04);
      --shadow-md: 0 10px 30px -10px rgba(15, 31, 23, 0.08);
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      background-color: var(--bg);
      background-image:
        radial-gradient(at 0% 0%, rgba(13, 110, 67, 0.07) 0px, transparent 50%),
        radial-gradient(at 100% 10%, rgba(16, 185, 129, 0.05) 0px, transparent 45%);
      color: var(--text);
      min-height: 100vh;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }

    /* Top Navigation */
    .navbar {
      position: sticky;
      top: 0;
      z-index: 50;
      background: rgba(255, 255, 255, 0.85);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border);
    }

    .nav-inner {
      max-width: 1220px;
      margin: 0 auto;
      padding: 14px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 11px;
      text-decoration: none;
      color: var(--text);
    }

    .brand-icon {
      width: 36px;
      height: 36px;
      border-radius: 10px;
      background: linear-gradient(135deg, #0d6e43, #16a34a);
      display: grid;
      place-items: center;
      color: #fff;
      box-shadow: 0 4px 12px rgba(13, 110, 67, 0.25);
    }

    .brand-text {
      display: flex;
      flex-direction: column;
    }

    .brand-title {
      font-weight: 800;
      font-size: 1.02rem;
      letter-spacing: -0.02em;
      line-height: 1.15;
    }

    .brand-sub {
      font-size: 0.72rem;
      color: var(--text-muted);
      font-weight: 600;
    }

    .nav-right {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 6px 12px;
      border-radius: 999px;
      background: var(--brand-soft);
      border: 1px solid var(--brand-border);
      color: var(--brand-dark);
      font-size: 0.78rem;
      font-weight: 700;
    }

    .status-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #16a34a;
      box-shadow: 0 0 0 3px rgba(22, 163, 74, 0.2);
      animation: pulse 2.2s infinite;
    }

    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.65; transform: scale(0.92); }
    }

    .docs-link {
      font-size: 0.82rem;
      font-weight: 600;
      color: var(--text-secondary);
      text-decoration: none;
      padding: 7px 13px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--surface);
      transition: all 0.15s ease;
    }

    .docs-link:hover {
      border-color: var(--border-strong);
      color: var(--text);
      background: var(--surface-subtle);
    }

    /* Main Layout */
    .wrapper {
      max-width: 1220px;
      margin: 0 auto;
      padding: 28px 24px 48px;
    }

    .hero {
      display: flex;
      flex-wrap: wrap;
      align-items: flex-end;
      justify-content: space-between;
      gap: 20px;
      margin-bottom: 26px;
    }

    .hero-copy h1 {
      font-size: clamp(1.65rem, 2.8vw, 2.25rem);
      font-weight: 800;
      letter-spacing: -0.03em;
      color: var(--text);
      line-height: 1.15;
    }

    .hero-copy p {
      margin-top: 8px;
      color: var(--text-secondary);
      font-size: 0.96rem;
      max-width: 600px;
    }

    .metrics-strip {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
    }

    .metric-chip {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 9px 14px;
      box-shadow: var(--shadow-sm);
    }

    .metric-chip .m-val {
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.95rem;
      font-weight: 600;
      color: var(--brand-dark);
    }

    .metric-chip .m-lbl {
      font-size: 0.72rem;
      color: var(--text-muted);
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }

    /* Two-Column Workspace */
    .workspace {
      display: grid;
      grid-template-columns: 1.2fr 0.95fr;
      gap: 24px;
      align-items: start;
    }

    @media (max-width: 960px) {
      .workspace {
        grid-template-columns: 1fr;
      }
    }

    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-md);
      overflow: hidden;
    }

    .card-header {
      padding: 20px 24px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      background: var(--surface-subtle);
    }

    .card-title {
      font-size: 0.98rem;
      font-weight: 700;
      color: var(--text);
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .card-body {
      padding: 24px;
    }

    /* Preset Chips */
    .presets-bar {
      margin-bottom: 22px;
    }

    .section-eyebrow {
      font-size: 0.73rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-muted);
      margin-bottom: 10px;
      display: block;
    }

    .preset-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
      gap: 8px;
    }

    .preset-btn {
      text-align: left;
      padding: 10px 12px;
      border-radius: var(--radius-md);
      border: 1px solid var(--border);
      background: var(--surface-subtle);
      cursor: pointer;
      transition: all 0.16s ease;
    }

    .preset-btn:hover {
      border-color: var(--brand);
      background: var(--brand-soft);
      transform: translateY(-1px);
    }

    .preset-btn .p-name {
      display: block;
      font-size: 0.82rem;
      font-weight: 700;
      color: var(--text);
    }

    .preset-btn .p-desc {
      display: block;
      font-size: 0.72rem;
      color: var(--text-muted);
      margin-top: 2px;
    }

    /* Form Groups */
    .group-divider {
      height: 1px;
      background: var(--border);
      margin: 22px 0;
    }

    .input-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 16px;
    }

    @media (max-width: 560px) {
      .input-grid {
        grid-template-columns: 1fr;
      }
    }

    .field-card {
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 12px 14px;
      transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }

    .field-card:focus-within {
      border-color: var(--brand);
      background: #fff;
      box-shadow: 0 0 0 3px rgba(13, 110, 67, 0.1);
    }

    .field-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 8px;
    }

    .field-top label {
      font-size: 0.82rem;
      font-weight: 700;
      color: var(--text);
    }

    .field-unit {
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.72rem;
      color: var(--text-muted);
      background: #eef2ef;
      padding: 2px 7px;
      border-radius: 6px;
    }

    .field-controls {
      display: flex;
      align-items: center;
      gap: 10px;
    }

    .field-controls input[type="number"] {
      width: 82px;
      padding: 6px 8px;
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.88rem;
      font-weight: 600;
      color: var(--text);
      background: #fff;
      text-align: right;
    }

    .field-controls input[type="number"]:focus {
      outline: none;
      border-color: var(--brand);
    }

    .field-controls input[type="range"] {
      flex: 1;
      accent-color: var(--brand);
      cursor: pointer;
      height: 5px;
    }

    .ph-tag {
      display: inline-block;
      margin-top: 6px;
      font-size: 0.72rem;
      font-weight: 700;
      padding: 2px 8px;
      border-radius: 999px;
      background: var(--brand-soft);
      color: var(--brand-dark);
    }

    /* Action Buttons */
    .actions {
      margin-top: 24px;
      display: flex;
      gap: 12px;
    }

    .btn-primary {
      flex: 1;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 9px;
      background: linear-gradient(135deg, #0d6e43, #0b5d38);
      color: #fff;
      border: none;
      padding: 14px 20px;
      border-radius: var(--radius-md);
      font-family: inherit;
      font-size: 0.95rem;
      font-weight: 700;
      cursor: pointer;
      box-shadow: 0 6px 18px rgba(13, 110, 67, 0.24);
      transition: all 0.16s ease;
    }

    .btn-primary:hover {
      background: linear-gradient(135deg, #0b5d38, #074428);
      transform: translateY(-1px);
    }

    .btn-primary:disabled {
      opacity: 0.7;
      cursor: not-allowed;
      transform: none;
    }

    .btn-secondary {
      background: var(--surface);
      color: var(--text-secondary);
      border: 1px solid var(--border-strong);
      padding: 14px 18px;
      border-radius: var(--radius-md);
      font-family: inherit;
      font-size: 0.9rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s ease;
    }

    .btn-secondary:hover {
      background: var(--surface-subtle);
      color: var(--text);
    }

    /* Right Column — Results Panel */
    .empty-state {
      text-align: center;
      padding: 46px 20px;
    }

    .empty-icon {
      width: 58px;
      height: 58px;
      margin: 0 auto 14px;
      border-radius: 16px;
      background: var(--brand-soft);
      color: var(--brand);
      display: grid;
      place-items: center;
    }

    .empty-state h3 {
      font-size: 1.02rem;
      font-weight: 700;
      color: var(--text);
    }

    .empty-state p {
      font-size: 0.86rem;
      color: var(--text-muted);
      margin-top: 6px;
      max-width: 300px;
      margin-inline: auto;
    }

    .result-panel {
      display: none;
      animation: fadeUp 0.3s ease;
    }

    .result-panel.show {
      display: block;
    }

    @keyframes fadeUp {
      from { opacity: 0; transform: translateY(8px); }
      to { opacity: 1; transform: translateY(0); }
    }

    .winner-card {
      background: linear-gradient(135deg, #0a5433 0%, #0f7a4b 100%);
      color: #fff;
      border-radius: var(--radius-md);
      padding: 22px;
      position: relative;
      overflow: hidden;
    }

    .winner-card::after {
      content: "";
      position: absolute;
      width: 180px;
      height: 180px;
      border-radius: 50%;
      background: rgba(255, 255, 255, 0.07);
      top: -60px;
      right: -40px;
    }

    .winner-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }

    .winner-eyebrow {
      font-size: 0.72rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      font-weight: 700;
      opacity: 0.85;
    }

    .conf-badge {
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.78rem;
      font-weight: 600;
      background: rgba(255, 255, 255, 0.18);
      padding: 4px 10px;
      border-radius: 999px;
      backdrop-filter: blur(4px);
    }

    .winner-name {
      font-size: 2.15rem;
      font-weight: 800;
      text-transform: capitalize;
      letter-spacing: -0.02em;
      margin-top: 6px;
    }

    .winner-tip {
      margin-top: 10px;
      font-size: 0.86rem;
      line-height: 1.5;
      opacity: 0.92;
    }

    .meta-row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-top: 16px;
    }

    .meta-box {
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 11px 13px;
    }

    .meta-box .k {
      font-size: 0.7rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
      font-weight: 700;
    }

    .meta-box .v {
      font-size: 0.88rem;
      font-weight: 700;
      color: var(--text);
      margin-top: 2px;
    }

    /* Top Matches Bar Chart */
    .matches-section {
      margin-top: 20px;
    }

    .match-item {
      margin-top: 10px;
    }

    .match-head {
      display: flex;
      justify-content: space-between;
      font-size: 0.83rem;
      font-weight: 600;
      margin-bottom: 5px;
      text-transform: capitalize;
    }

    .match-pct {
      font-family: 'JetBrains Mono', monospace;
      color: var(--text-secondary);
      font-size: 0.8rem;
    }

    .bar-track {
      height: 8px;
      background: #edf2ee;
      border-radius: 999px;
      overflow: hidden;
    }

    .bar-fill {
      height: 100%;
      background: linear-gradient(90deg, #0d6e43, #22c55e);
      border-radius: 999px;
      transition: width 0.5s cubic-bezier(0.22, 1, 0.36, 1);
    }

    /* Soil Diagnostics */
    .diag-list {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 10px;
    }

    .diag-pill {
      font-size: 0.76rem;
      font-weight: 600;
      padding: 5px 10px;
      border-radius: 999px;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      color: var(--text-secondary);
    }

    .diag-pill.warn {
      background: var(--amber-soft);
      border-color: #fde0a3;
      color: var(--amber-text);
    }

    /* History Card */
    .history-card {
      margin-top: 20px;
    }

    .history-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .history-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 10px 12px;
      border-radius: var(--radius-sm);
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      font-size: 0.82rem;
    }

    .history-crop {
      font-weight: 700;
      text-transform: capitalize;
      color: var(--brand-dark);
    }

    .history-vals {
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.74rem;
      color: var(--text-muted);
    }

    .error-banner {
      display: none;
      margin-top: 14px;
      padding: 12px 14px;
      border-radius: var(--radius-sm);
      background: #fef2f2;
      border: 1px solid #fecaca;
      color: var(--danger);
      font-size: 0.85rem;
      font-weight: 600;
    }

    .spinner {
      width: 16px;
      height: 16px;
      border: 2.5px solid rgba(255, 255, 255, 0.35);
      border-top-color: #fff;
      border-radius: 50%;
      animation: spin 0.7s linear infinite;
      display: none;
    }

    @keyframes spin {
      to { transform: rotate(360deg); }
    }

    /* Footer */
    .footer {
      max-width: 1220px;
      margin: 0 auto;
      padding: 20px 24px 36px;
      border-top: 1px solid var(--border);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 10px;
      font-size: 0.8rem;
      color: var(--text-muted);
    }

    .footer strong {
      color: var(--text-secondary);
      font-weight: 600;
    }
  </style>
</head>
<body>
  <nav class="navbar">
    <div class="nav-inner">
      <a class="brand" href="/">
        <div class="brand-icon">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/>
            <path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>
          </svg>
        </div>
        <div class="brand-text">
          <span class="brand-title">AgriSense AI</span>
          <span class="brand-sub">Crop Recommendation Engine</span>
        </div>
      </a>
      <div class="nav-right">
        <span class="status-pill"><span class="status-dot"></span>Random Forest Active</span>
        <a class="docs-link" href="/docs" target="_blank">API Docs ↗</a>
      </div>
    </div>
  </nav>

  <main class="wrapper">
    <section class="hero">
      <div class="hero-copy">
        <h1>Precision Crop Recommendation</h1>
        <p>Analyze soil macronutrients and local climate telemetry to predict the highest-yield crop using a trained Random Forest classifier.</p>
      </div>
      <div class="metrics-strip">
        <div class="metric-chip">
          <div class="m-val">97.5%</div>
          <div class="m-lbl">Model Accuracy</div>
        </div>
        <div class="metric-chip">
          <div class="m-val">22 Crops</div>
          <div class="m-lbl">Supported Classes</div>
        </div>
        <div class="metric-chip">
          <div class="m-val">7 Features</div>
          <div class="m-lbl">NPK + Climate</div>
        </div>
      </div>
    </section>

    <section class="workspace">
      <!-- Left Column: Input Studio -->
      <div class="card">
        <div class="card-header">
          <div class="card-title">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#0d6e43" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
              <line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/>
              <line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/>
              <line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/>
              <line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>
            </svg>
            Soil &amp; Climate Parameters
          </div>
          <span style="font-size: 0.76rem; color: var(--text-muted); font-weight: 600;">Adjust sliders or type values</span>
        </div>

        <div class="card-body">
          <div class="presets-bar">
            <span class="section-eyebrow">Quick Field Presets</span>
            <div class="preset-grid">
              <button type="button" class="preset-btn" onclick="applyPreset(90, 42, 43, 21.0, 82, 6.5, 225)">
                <span class="p-name">Monsoon Belt</span>
                <span class="p-desc">High rain &amp; humidity</span>
              </button>
              <button type="button" class="preset-btn" onclick="applyPreset(118, 46, 20, 24.0, 80, 6.9, 80)">
                <span class="p-name">Black Soil</span>
                <span class="p-desc">High N, moderate rain</span>
              </button>
              <button type="button" class="preset-btn" onclick="applyPreset(22, 133, 200, 23.0, 88, 6.0, 95)">
                <span class="p-name">Orchard Rich</span>
                <span class="p-desc">High P &amp; K levels</span>
              </button>
              <button type="button" class="preset-btn" onclick="applyPreset(40, 68, 80, 19.0, 18, 7.3, 78)">
                <span class="p-name">Dryland Rabi</span>
                <span class="p-desc">Cool &amp; low humidity</span>
              </button>
            </div>
          </div>

          <form id="cropForm">
            <span class="section-eyebrow">1. Soil Macronutrients (N-P-K)</span>
            <div class="input-grid">
              <div class="field-card">
                <div class="field-top">
                  <label for="N">Nitrogen (N)</label>
                  <span class="field-unit">kg/ha</span>
                </div>
                <div class="field-controls">
                  <input type="range" id="N_range" min="0" max="150" step="1" value="90" oninput="syncVal('N', this.value)" />
                  <input type="number" id="N" step="any" min="0" max="200" value="90" required oninput="syncRange('N', this.value)" />
                </div>
              </div>

              <div class="field-card">
                <div class="field-top">
                  <label for="P">Phosphorus (P)</label>
                  <span class="field-unit">kg/ha</span>
                </div>
                <div class="field-controls">
                  <input type="range" id="P_range" min="0" max="150" step="1" value="42" oninput="syncVal('P', this.value)" />
                  <input type="number" id="P" step="any" min="0" max="200" value="42" required oninput="syncRange('P', this.value)" />
                </div>
              </div>

              <div class="field-card">
                <div class="field-top">
                  <label for="K">Potassium (K)</label>
                  <span class="field-unit">kg/ha</span>
                </div>
                <div class="field-controls">
                  <input type="range" id="K_range" min="0" max="220" step="1" value="43" oninput="syncVal('K', this.value)" />
                  <input type="number" id="K" step="any" min="0" max="250" value="43" required oninput="syncRange('K', this.value)" />
                </div>
              </div>

              <div class="field-card">
                <div class="field-top">
                  <label for="ph">Soil pH</label>
                  <span class="field-unit">0 – 14</span>
                </div>
                <div class="field-controls">
                  <input type="range" id="ph_range" min="3.5" max="9.5" step="0.1" value="6.5" oninput="syncVal('ph', this.value)" />
                  <input type="number" id="ph" step="any" min="0" max="14" value="6.5" required oninput="syncRange('ph', this.value)" />
                </div>
                <span id="phBadge" class="ph-tag">Optimal Neutral (6.5)</span>
              </div>
            </div>

            <div class="group-divider"></div>

            <span class="section-eyebrow">2. Environmental &amp; Weather Conditions</span>
            <div class="input-grid">
              <div class="field-card">
                <div class="field-top">
                  <label for="temperature">Temperature</label>
                  <span class="field-unit">&deg;C</span>
                </div>
                <div class="field-controls">
                  <input type="range" id="temperature_range" min="5" max="45" step="0.5" value="21.0" oninput="syncVal('temperature', this.value)" />
                  <input type="number" id="temperature" step="any" value="21.0" required oninput="syncRange('temperature', this.value)" />
                </div>
              </div>

              <div class="field-card">
                <div class="field-top">
                  <label for="humidity">Relative Humidity</label>
                  <span class="field-unit">%</span>
                </div>
                <div class="field-controls">
                  <input type="range" id="humidity_range" min="10" max="100" step="1" value="82" oninput="syncVal('humidity', this.value)" />
                  <input type="number" id="humidity" step="any" min="0" max="100" value="82" required oninput="syncRange('humidity', this.value)" />
                </div>
              </div>

              <div class="field-card" style="grid-column: 1 / -1;">
                <div class="field-top">
                  <label for="rainfall">Annual / Seasonal Rainfall</label>
                  <span class="field-unit">mm</span>
                </div>
                <div class="field-controls">
                  <input type="range" id="rainfall_range" min="10" max="300" step="1" value="202" oninput="syncVal('rainfall', this.value)" />
                  <input type="number" id="rainfall" step="any" min="0" value="202" required oninput="syncRange('rainfall', this.value)" />
                </div>
              </div>
            </div>

            <div id="errorBanner" class="error-banner"></div>

            <div class="actions">
              <button type="submit" class="btn-primary" id="submitBtn">
                <span class="spinner" id="btnSpinner"></span>
                <span id="btnText">Run AI Recommendation</span>
              </button>
              <button type="button" class="btn-secondary" onclick="resetForm()">Reset</button>
            </div>
          </form>
        </div>
      </div>

      <!-- Right Column: Live Inference Output -->
      <div>
        <div class="card">
          <div class="card-header">
            <div class="card-title">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#0d6e43" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M12 2v4"/><path d="m16.2 7.8 2.9-2.9"/><path d="M18 12h4"/><path d="m16.2 16.2 2.9 2.9"/>
                <path d="M12 18v4"/><path d="m4.9 19.1 2.9-2.9"/><path d="M2 12h4"/><path d="m4.9 4.9 2.9 2.9"/>
              </svg>
              Prediction &amp; Agronomic Insights
            </div>
            <span id="latencyBadge" style="font-family: 'JetBrains Mono', monospace; font-size: 0.74rem; color: var(--text-muted);">Ready</span>
          </div>

          <div class="card-body">
            <div id="emptyState" class="empty-state">
              <div class="empty-icon">
                <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/>
                  <path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>
                </svg>
              </div>
              <h3>Awaiting Field Telemetry</h3>
              <p>Select a preset or tune the soil and weather sliders on the left, then click <strong>Run AI Recommendation</strong>.</p>
            </div>

            <div id="resultPanel" class="result-panel">
              <div class="winner-card">
                <div class="winner-top">
                  <span class="winner-eyebrow">Top Recommended Crop</span>
                  <span id="confidenceBadge" class="conf-badge">—% match</span>
                </div>
                <div id="winnerName" class="winner-name">—</div>
                <p id="winnerTip" class="winner-tip">—</p>
              </div>

              <div class="meta-row">
                <div class="meta-box">
                  <div class="k">Cropping Season</div>
                  <div id="metaSeason" class="v">—</div>
                </div>
                <div class="meta-box">
                  <div class="k">Water Requirement</div>
                  <div id="metaWater" class="v">—</div>
                </div>
              </div>

              <div class="matches-section">
                <span class="section-eyebrow">Top 3 Model Probabilities</span>
                <div id="topMatches"></div>
              </div>

              <div class="matches-section">
                <span class="section-eyebrow">Input Soil Diagnostics</span>
                <div id="diagList" class="diag-list"></div>
              </div>
            </div>
          </div>
        </div>

        <div id="historyCard" class="card history-card" style="display: none;">
          <div class="card-header">
            <div class="card-title">Recent Predictions</div>
            <button type="button" onclick="clearHistory()" style="background:none;border:none;color:var(--text-muted);font-size:0.76rem;font-weight:600;cursor:pointer;">Clear</button>
          </div>
          <div class="card-body" style="padding: 16px 20px;">
            <div id="historyList" class="history-list"></div>
          </div>
        </div>
      </div>
    </section>
  </main>

  <footer class="footer">
    <div><strong>SY B.Tech AIML Mini-Project</strong> &bull; Zeal College of Engineering &amp; Research, Narhe, Pune</div>
    <div>Built by <strong>Vipul Magar</strong> &amp; <strong>Aditya Nikam</strong> &bull; Guided by <strong>Prof. Vyankatesh Shinde</strong></div>
  </footer>

  <script>
    const fields = ['N', 'P', 'K', 'ph', 'temperature', 'humidity', 'rainfall'];

    function updatePhBadge(val) {
      const ph = parseFloat(val);
      const badge = document.getElementById('phBadge');
      if (isNaN(ph)) return;
      if (ph < 5.5) {
        badge.textContent = `Acidic Soil (${ph.toFixed(1)})`;
        badge.style.background = '#fef2f2';
        badge.style.color = '#b91c1c';
      } else if (ph <= 7.5) {
        badge.textContent = `Optimal Neutral (${ph.toFixed(1)})`;
        badge.style.background = '#eaf6f0';
        badge.style.color = '#084d2e';
      } else {
        badge.textContent = `Alkaline Soil (${ph.toFixed(1)})`;
        badge.style.background = '#fef7e6';
        badge.style.color = '#9a5b00';
      }
    }

    function syncVal(id, val) {
      document.getElementById(id).value = val;
      if (id === 'ph') updatePhBadge(val);
    }

    function syncRange(id, val) {
      const range = document.getElementById(id + '_range');
      if (range && val !== '') range.value = val;
      if (id === 'ph') updatePhBadge(val);
    }

    function applyPreset(n, p, k, temp, hum, ph, rain) {
      const vals = { N: n, P: p, K: k, temperature: temp, humidity: hum, ph: ph, rainfall: rain };
      for (const [key, val] of Object.entries(vals)) {
        document.getElementById(key).value = val;
        document.getElementById(key + '_range').value = val;
      }
      updatePhBadge(ph);
      document.getElementById('errorBanner').style.display = 'none';
    }

    function resetForm() {
      applyPreset(90, 42, 43, 21.0, 82, 6.5, 202);
      document.getElementById('resultPanel').classList.remove('show');
      document.getElementById('emptyState').style.display = 'block';
      document.getElementById('latencyBadge').textContent = 'Ready';
    }

    function renderDiagnostics(p) {
      const pills = [];
      if (p.ph < 5.5) pills.push({ text: 'Low pH (Acidic)', warn: true });
      else if (p.ph > 7.5) pills.push({ text: 'High pH (Alkaline)', warn: true });
      else pills.push({ text: 'Balanced Soil pH', warn: false });

      if (p.rainfall > 160) pills.push({ text: 'High Rainfall Zone', warn: false });
      else if (p.rainfall < 60) pills.push({ text: 'Low Rainfall / Dry', warn: true });
      else pills.push({ text: 'Moderate Rainfall', warn: false });

      if (p.N >= 80) pills.push({ text: 'Nitrogen-Rich', warn: false });
      else if (p.N < 30) pills.push({ text: 'Low Nitrogen', warn: true });

      const container = document.getElementById('diagList');
      container.innerHTML = pills.map(item =>
        `<span class="diag-pill ${item.warn ? 'warn' : ''}">${item.text}</span>`
      ).join('');
    }

    function saveHistory(crop, payload) {
      const history = JSON.parse(localStorage.getItem('cropHistory') || '[]');
      history.unshift({
        crop,
        summary: `N:${payload.N} P:${payload.P} K:${payload.K} | ${payload.rainfall}mm`
      });
      localStorage.setItem('cropHistory', JSON.stringify(history.slice(0, 4)));
      renderHistory();
    }

    function renderHistory() {
      const history = JSON.parse(localStorage.getItem('cropHistory') || '[]');
      const card = document.getElementById('historyCard');
      const list = document.getElementById('historyList');
      if (!history.length) {
        card.style.display = 'none';
        return;
      }
      card.style.display = 'block';
      list.innerHTML = history.map(h => `
        <div class="history-row">
          <span class="history-crop">${h.crop}</span>
          <span class="history-vals">${h.summary}</span>
        </div>
      `).join('');
    }

    function clearHistory() {
      localStorage.removeItem('cropHistory');
      renderHistory();
    }

    document.getElementById('cropForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const btn = document.getElementById('submitBtn');
      const spinner = document.getElementById('btnSpinner');
      const btnText = document.getElementById('btnText');
      const errBanner = document.getElementById('errorBanner');

      errBanner.style.display = 'none';
      btn.disabled = true;
      spinner.style.display = 'inline-block';
      btnText.textContent = 'Running ML Inference...';

      const payload = {};
      fields.forEach(f => payload[f] = parseFloat(document.getElementById(f).value));

      const t0 = performance.now();
      try {
        const res = await fetch('/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        if (!res.ok) throw new Error('Prediction failed. Please check that all 7 values are valid numbers.');
        const data = await res.json();
        const elapsed = Math.round(performance.now() - t0);

        document.getElementById('emptyState').style.display = 'none';
        document.getElementById('resultPanel').classList.add('show');
        document.getElementById('latencyBadge').textContent = `${elapsed} ms`;
        document.getElementById('winnerName').textContent = data.recommended_crop;
        document.getElementById('confidenceBadge').textContent = `${data.confidence}% confidence`;
        document.getElementById('winnerTip').textContent = data.details.tip;
        document.getElementById('metaSeason').textContent = data.details.season;
        document.getElementById('metaWater').textContent = data.details.water;

        const matchesHtml = (data.top_crops || []).map(item => `
          <div class="match-item">
            <div class="match-head">
              <span>${item.crop}</span>
              <span class="match-pct">${item.probability}%</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill" style="width: ${item.probability}%"></div>
            </div>
          </div>
        `).join('');
        document.getElementById('topMatches').innerHTML = matchesHtml;

        renderDiagnostics(payload);
        saveHistory(data.recommended_crop, payload);
      } catch (err) {
        errBanner.textContent = err.message;
        errBanner.style.display = 'block';
      } finally {
        btn.disabled = false;
        spinner.style.display = 'none';
        btnText.textContent = 'Run AI Recommendation';
      }
    });

    updatePhBadge(6.5);
    renderHistory();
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
    prediction = str(model.predict(features)[0])

    # Compute top-3 probabilities from Random Forest
    top_crops = []
    confidence = 100.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]
        classes = model.classes_
        top_idx = np.argsort(probs)[::-1][:3]
        confidence = round(float(probs[top_idx[0]]) * 100, 1)
        for idx in top_idx:
            pct = round(float(probs[idx]) * 100, 1)
            if pct > 0:
                top_crops.append({"crop": str(classes[idx]), "probability": pct})

    meta = CROP_META.get(
        prediction.lower(),
        {"season": "Regional", "water": "Moderate", "tip": "Suitable for the provided soil and climate parameters."}
    )

    return {
        "recommended_crop": prediction,
        "confidence": confidence,
        "top_crops": top_crops,
        "details": meta
    }
