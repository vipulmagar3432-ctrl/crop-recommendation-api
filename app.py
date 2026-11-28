from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import pickle
import numpy as np

app = FastAPI(title="AgriSense AI — Crop Recommendation API")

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


CROP_DB = {
    "rice": {
        "name": "Rice", "category": "Cereal", "season": "Kharif (Monsoon)", "water": "High",
        "duration": "120–150 days", "soil": "Clayey / Alluvial loam",
        "ideal": {"N": 80, "P": 48, "K": 40, "temperature": 24, "humidity": 82, "ph": 6.4, "rainfall": 236},
        "tip": "Thrives in standing water with clay-loam soil and warm, humid monsoon conditions."
    },
    "maize": {
        "name": "Maize", "category": "Cereal", "season": "Kharif / Rabi", "water": "Moderate",
        "duration": "90–110 days", "soil": "Well-drained fertile loam",
        "ideal": {"N": 78, "P": 48, "K": 20, "temperature": 22, "humidity": 65, "ph": 6.2, "rainfall": 85},
        "tip": "Requires well-drained fertile soil with balanced nitrogen and steady warmth."
    },
    "chickpea": {
        "name": "Chickpea", "category": "Pulse", "season": "Rabi (Winter)", "water": "Low",
        "duration": "95–120 days", "soil": "Sandy loam / Black soil",
        "ideal": {"N": 40, "P": 68, "K": 80, "temperature": 19, "humidity": 17, "ph": 7.3, "rainfall": 80},
        "tip": "Drought-tolerant legume suited to cool, dry winter weather and slightly alkaline soil."
    },
    "kidneybeans": {
        "name": "Kidney Beans", "category": "Pulse", "season": "Kharif / Spring", "water": "Moderate",
        "duration": "90–115 days", "soil": "Well-drained loamy soil",
        "ideal": {"N": 21, "P": 68, "K": 20, "temperature": 20, "humidity": 22, "ph": 5.7, "rainfall": 106},
        "tip": "Prefers well-drained loamy soil with moderate temperatures and good root aeration."
    },
    "pigeonpeas": {
        "name": "Pigeon Peas (Tur)", "category": "Pulse", "season": "Kharif", "water": "Low to Moderate",
        "duration": "150–180 days", "soil": "Red / Black cotton soil",
        "ideal": {"N": 21, "P": 68, "K": 20, "temperature": 28, "humidity": 48, "ph": 5.8, "rainfall": 150},
        "tip": "Deep-rooted pulse crop resilient in semi-arid climates and red or black soils."
    },
    "mothbeans": {
        "name": "Moth Beans", "category": "Pulse", "season": "Kharif", "water": "Very Low",
        "duration": "75–90 days", "soil": "Sandy / Arid loam",
        "ideal": {"N": 21, "P": 48, "K": 20, "temperature": 28, "humidity": 53, "ph": 6.8, "rainfall": 51},
        "tip": "Highly drought-resistant crop ideal for arid regions and light sandy loam soils."
    },
    "mungbean": {
        "name": "Mung Bean (Moong)", "category": "Pulse", "season": "Kharif / Summer", "water": "Low to Moderate",
        "duration": "60–75 days", "soil": "Well-drained loamy soil",
        "ideal": {"N": 21, "P": 47, "K": 20, "temperature": 28, "humidity": 85, "ph": 6.7, "rainfall": 48},
        "tip": "Short-duration pulse that naturally fixes soil nitrogen in warm, humid regions."
    },
    "blackgram": {
        "name": "Black Gram (Urad)", "category": "Pulse", "season": "Kharif / Rabi", "water": "Low to Moderate",
        "duration": "70–85 days", "soil": "Black cotton / Loam",
        "ideal": {"N": 40, "P": 67, "K": 19, "temperature": 30, "humidity": 65, "ph": 7.1, "rainfall": 68},
        "tip": "Grows well in moisture-retentive black cotton soil with warm temperatures."
    },
    "lentil": {
        "name": "Lentil (Masoor)", "category": "Pulse", "season": "Rabi (Winter)", "water": "Low",
        "duration": "100–120 days", "soil": "Light loam / Alluvial",
        "ideal": {"N": 19, "P": 68, "K": 19, "temperature": 24, "humidity": 65, "ph": 6.9, "rainfall": 46},
        "tip": "Cool-season legume suited to light loam soils with neutral pH and minimal irrigation."
    },
    "pomegranate": {
        "name": "Pomegranate", "category": "Fruit", "season": "Perennial", "water": "Low to Moderate",
        "duration": "Perennial (150–180d fruit)", "soil": "Well-drained sandy loam",
        "ideal": {"N": 19, "P": 19, "K": 40, "temperature": 22, "humidity": 90, "ph": 6.4, "rainfall": 108},
        "tip": "Flourishes in semi-arid climates with hot summers and drip-irrigated well-drained soil."
    },
    "banana": {
        "name": "Banana", "category": "Fruit", "season": "Year-round", "water": "High",
        "duration": "11–14 months", "soil": "Rich organic loam",
        "ideal": {"N": 100, "P": 82, "K": 50, "temperature": 27, "humidity": 80, "ph": 6.0, "rainfall": 105},
        "tip": "Needs rich, organic, high-potassium soil with consistent moisture and warmth."
    },
    "mango": {
        "name": "Mango", "category": "Fruit", "season": "Perennial (Summer)", "water": "Moderate",
        "duration": "Perennial", "soil": "Deep alluvial / Laterite",
        "ideal": {"N": 20, "P": 27, "K": 30, "temperature": 31, "humidity": 50, "ph": 5.8, "rainfall": 95},
        "tip": "Performs best in tropical warmth with a distinct dry spell during flowering."
    },
    "grapes": {
        "name": "Grapes", "category": "Fruit", "season": "Perennial (Winter/Spring)", "water": "Moderate",
        "duration": "Perennial (120–140d)", "soil": "Well-drained sandy/black loam",
        "ideal": {"N": 23, "P": 133, "K": 200, "temperature": 24, "humidity": 82, "ph": 6.0, "rainfall": 70},
        "tip": "Requires well-drained soil, high phosphorus & potassium, and dry ripening weather."
    },
    "watermelon": {
        "name": "Watermelon", "category": "Fruit", "season": "Zaid (Summer)", "water": "Moderate",
        "duration": "80–95 days", "soil": "Sandy loam",
        "ideal": {"N": 99, "P": 17, "K": 50, "temperature": 26, "humidity": 85, "ph": 6.5, "rainfall": 51},
        "tip": "Prefers sandy loam soil, abundant sunshine, and high nitrogen during early vine growth."
    },
    "muskmelon": {
        "name": "Muskmelon", "category": "Fruit", "season": "Zaid (Summer)", "water": "Moderate",
        "duration": "75–90 days", "soil": "Sandy / Silt loam",
        "ideal": {"N": 100, "P": 18, "K": 50, "temperature": 29, "humidity": 92, "ph": 6.4, "rainfall": 25},
        "tip": "Thrives in hot, dry summers with well-drained sandy soil and controlled irrigation."
    },
    "apple": {
        "name": "Apple", "category": "Fruit", "season": "Temperate Perennial", "water": "Moderate",
        "duration": "Perennial", "soil": "Deep fertile loam",
        "ideal": {"N": 21, "P": 134, "K": 200, "temperature": 23, "humidity": 92, "ph": 5.9, "rainfall": 113},
        "tip": "Needs cool chilling hours, fertile loam soil, and rich phosphorus & potassium."
    },
    "orange": {
        "name": "Orange", "category": "Fruit", "season": "Perennial", "water": "Moderate",
        "duration": "Perennial", "soil": "Well-drained loamy soil",
        "ideal": {"N": 20, "P": 17, "K": 10, "temperature": 23, "humidity": 92, "ph": 7.0, "rainfall": 110},
        "tip": "Suited to subtropical climates with well-drained, neutral to slightly alkaline soil."
    },
    "papaya": {
        "name": "Papaya", "category": "Fruit", "season": "Year-round", "water": "Moderate to High",
        "duration": "9–11 months", "soil": "Fertile well-drained loam",
        "ideal": {"N": 50, "P": 59, "K": 50, "temperature": 34, "humidity": 92, "ph": 6.7, "rainfall": 143},
        "tip": "Fast-growing tropical fruit requiring frost-free warmth and zero waterlogging."
    },
    "coconut": {
        "name": "Coconut", "category": "Plantation", "season": "Perennial (Coastal)", "water": "High",
        "duration": "Perennial", "soil": "Coastal sandy / Alluvial",
        "ideal": {"N": 22, "P": 17, "K": 31, "temperature": 27, "humidity": 95, "ph": 6.0, "rainfall": 176},
        "tip": "Ideal for warm, humid coastal belts with high rainfall and porous sandy loam soils."
    },
    "cotton": {
        "name": "Cotton", "category": "Cash Crop", "season": "Kharif", "water": "Moderate",
        "duration": "150–180 days", "soil": "Deep black cotton soil",
        "ideal": {"N": 118, "P": 46, "K": 20, "temperature": 24, "humidity": 80, "ph": 6.9, "rainfall": 80},
        "tip": "Excels in deep black soil with high nitrogen, warm days, and dry harvest weather."
    },
    "jute": {
        "name": "Jute", "category": "Fiber Crop", "season": "Kharif (Monsoon)", "water": "High",
        "duration": "120–150 days", "soil": "Alluvial loam",
        "ideal": {"N": 78, "P": 47, "K": 40, "temperature": 25, "humidity": 80, "ph": 6.7, "rainfall": 175},
        "tip": "Requires hot, humid climate, heavy monsoon rainfall, and fertile alluvial soil."
    },
    "coffee": {
        "name": "Coffee", "category": "Plantation", "season": "Perennial (Hill)", "water": "High",
        "duration": "Perennial", "soil": "Rich forest / Laterite loam",
        "ideal": {"N": 101, "P": 29, "K": 30, "temperature": 26, "humidity": 59, "ph": 6.8, "rainfall": 158},
        "tip": "Grows best in shaded, high-rainfall hill regions with rich, slightly acidic soil."
    },
}


def build_fertilizer_advice(data: CropInput, ideal: dict) -> list:
    advice = []
    if data.N < ideal["N"] - 15:
        advice.append({"type": "Nitrogen Low", "action": "Apply Urea or organic compost to boost vegetative growth."})
    elif data.N > ideal["N"] + 25:
        advice.append({"type": "Nitrogen High", "action": "Reduce nitrogenous fertilizers to prevent excessive foliage."})

    if data.P < ideal["P"] - 15:
        advice.append({"type": "Phosphorus Low", "action": "Apply DAP or Single Super Phosphate (SSP) for stronger roots."})
    elif data.P > ideal["P"] + 25:
        advice.append({"type": "Phosphorus High", "action": "Skip phosphate fertilizers this cycle; soil reserves are sufficient."})

    if data.K < ideal["K"] - 15:
        advice.append({"type": "Potassium Low", "action": "Add Muriate of Potash (MOP) to improve disease resistance and yield."})

    if data.ph < 5.5:
        advice.append({"type": "Acidic Soil", "action": "Apply agricultural lime (CaCO3) to raise soil pH toward neutral."})
    elif data.ph > 7.6:
        advice.append({"type": "Alkaline Soil", "action": "Add gypsum or organic mulch to gradually lower soil pH."})

    if not advice:
        advice.append({"type": "Balanced Soil", "action": "Your NPK and pH levels closely match this crop's ideal profile."})
    return advice


HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AgriSense AI — Smart Crop Recommendation & Encyclopedia</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #f5f8f6;
      --surface: #ffffff;
      --surface-subtle: #f8fbf9;
      --border: #e1e8e3;
      --border-strong: #c8d4cc;
      --text: #0f1f17;
      --text-secondary: #475b50;
      --text-muted: #71847a;
      --brand: #0d6e43;
      --brand-dark: #084d2e;
      --brand-soft: #e9f6ef;
      --brand-border: #bce4cf;
      --amber-soft: #fef7e6;
      --amber-text: #9a5b00;
      --danger: #dc2626;
      --radius-lg: 18px;
      --radius-md: 12px;
      --radius-sm: 8px;
      --shadow-md: 0 10px 30px -10px rgba(15, 31, 23, 0.08);
    }

    body.dark {
      --bg: #0c1410;
      --surface: #131f19;
      --surface-subtle: #192821;
      --border: #24382e;
      --border-strong: #324d40;
      --text: #eef5f0;
      --text-secondary: #b7c9be;
      --text-muted: #849a8e;
      --brand: #1ea668;
      --brand-dark: #34d399;
      --brand-soft: rgba(30, 166, 104, 0.14);
      --brand-border: rgba(52, 211, 153, 0.28);
      --amber-soft: rgba(245, 158, 11, 0.14);
      --amber-text: #fbbf24;
      --shadow-md: 0 12px 32px -10px rgba(0, 0, 0, 0.45);
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      background-color: var(--bg);
      color: var(--text);
      min-height: 100vh;
      line-height: 1.5;
      transition: background-color 0.2s ease, color 0.2s ease;
    }

    /* Navbar */
    .navbar {
      position: sticky; top: 0; z-index: 50;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
    }
    .nav-inner {
      max-width: 1240px; margin: 0 auto; padding: 12px 24px;
      display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
    }
    .brand { display: flex; align-items: center; gap: 11px; text-decoration: none; color: var(--text); }
    .brand-icon {
      width: 36px; height: 36px; border-radius: 10px;
      background: linear-gradient(135deg, #0d6e43, #16a34a);
      display: grid; place-items: center; color: #fff;
    }
    .brand-title { font-weight: 800; font-size: 1.02rem; letter-spacing: -0.02em; display: block; }
    .brand-sub { font-size: 0.72rem; color: var(--text-muted); font-weight: 600; display: block; }

    .nav-tabs {
      display: flex; gap: 6px; background: var(--surface-subtle);
      padding: 4px; border-radius: 10px; border: 1px solid var(--border);
    }
    .tab-btn {
      border: none; background: transparent; color: var(--text-secondary);
      padding: 7px 14px; border-radius: 7px; font-family: inherit;
      font-size: 0.83rem; font-weight: 700; cursor: pointer; transition: all 0.15s;
    }
    .tab-btn.active {
      background: var(--brand); color: #fff;
    }

    .nav-right { display: flex; align-items: center; gap: 10px; }
    .icon-btn {
      border: 1px solid var(--border); background: var(--surface-subtle); color: var(--text);
      padding: 7px 12px; border-radius: var(--radius-sm); font-family: inherit;
      font-size: 0.8rem; font-weight: 600; cursor: pointer; text-decoration: none;
    }
    .icon-btn:hover { border-color: var(--brand); }

    /* Container */
    .wrapper { max-width: 1240px; margin: 0 auto; padding: 26px 24px 48px; }
    .view-section { display: none; }
    .view-section.active { display: block; animation: fadeIn 0.25s ease; }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }

    .hero {
      display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between;
      gap: 18px; margin-bottom: 24px;
    }
    .hero h1 { font-size: clamp(1.6rem, 2.6vw, 2.15rem); font-weight: 800; letter-spacing: -0.03em; }
    .hero p { margin-top: 6px; color: var(--text-secondary); font-size: 0.94rem; max-width: 600px; }

    .metrics-strip { display: flex; gap: 10px; flex-wrap: wrap; }
    .metric-chip {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: var(--radius-md); padding: 9px 14px;
    }
    .metric-chip .m-val { font-family: 'JetBrains Mono', monospace; font-size: 0.95rem; font-weight: 600; color: var(--brand-dark); }
    .metric-chip .m-lbl { font-size: 0.7rem; color: var(--text-muted); font-weight: 700; text-transform: uppercase; }

    /* Predictor Workspace */
    .workspace { display: grid; grid-template-columns: 1.18fr 0.96fr; gap: 24px; align-items: start; }
    @media (max-width: 960px) { .workspace { grid-template-columns: 1fr; } }

    .card {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: var(--radius-lg); box-shadow: var(--shadow-md); overflow: hidden;
    }
    .card-header {
      padding: 18px 22px; border-bottom: 1px solid var(--border);
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
      background: var(--surface-subtle);
    }
    .card-title { font-size: 0.96rem; font-weight: 700; display: flex; align-items: center; gap: 8px; }
    .card-body { padding: 22px; }

    .section-eyebrow {
      font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
      letter-spacing: 0.06em; color: var(--text-muted); margin-bottom: 10px; display: block;
    }

    .preset-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 8px; margin-bottom: 20px; }
    .preset-btn {
      text-align: left; padding: 10px 12px; border-radius: var(--radius-md);
      border: 1px solid var(--border); background: var(--surface-subtle); cursor: pointer; transition: 0.15s;
    }
    .preset-btn:hover { border-color: var(--brand); background: var(--brand-soft); }
    .preset-btn .p-name { display: block; font-size: 0.82rem; font-weight: 700; color: var(--text); }
    .preset-btn .p-desc { display: block; font-size: 0.71rem; color: var(--text-muted); margin-top: 2px; }

    .input-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; }
    @media (max-width: 560px) { .input-grid { grid-template-columns: 1fr; } }

    .field-card {
      background: var(--surface-subtle); border: 1px solid var(--border);
      border-radius: var(--radius-md); padding: 11px 14px;
    }
    .field-card:focus-within { border-color: var(--brand); }
    .field-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 7px; }
    .field-top label { font-size: 0.82rem; font-weight: 700; }
    .field-unit { font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: var(--text-muted); }
    .field-controls { display: flex; align-items: center; gap: 10px; }
    .field-controls input[type="number"] {
      width: 78px; padding: 6px 8px; border: 1px solid var(--border-strong); border-radius: var(--radius-sm);
      font-family: 'JetBrains Mono', monospace; font-size: 0.86rem; font-weight: 600;
      background: var(--surface); color: var(--text); text-align: right;
    }
    .field-controls input[type="range"] { flex: 1; accent-color: var(--brand); cursor: pointer; }
    .ph-tag {
      display: inline-block; margin-top: 6px; font-size: 0.7rem; font-weight: 700;
      padding: 2px 8px; border-radius: 999px; background: var(--brand-soft); color: var(--brand-dark);
    }

    .group-divider { height: 1px; background: var(--border); margin: 20px 0; }

    .actions { margin-top: 22px; display: flex; gap: 10px; flex-wrap: wrap; }
    .btn-primary {
      flex: 1; display: inline-flex; align-items: center; justify-content: center; gap: 8px;
      background: linear-gradient(135deg, #0d6e43, #0b5d38); color: #fff; border: none;
      padding: 13px 18px; border-radius: var(--radius-md); font-family: inherit;
      font-size: 0.94rem; font-weight: 700; cursor: pointer;
    }
    .btn-primary:hover { opacity: 0.94; }
    .btn-secondary {
      background: var(--surface-subtle); color: var(--text-secondary);
      border: 1px solid var(--border-strong); padding: 13px 16px;
      border-radius: var(--radius-md); font-family: inherit; font-size: 0.88rem; font-weight: 600; cursor: pointer;
    }

    /* Results */
    .empty-state { text-align: center; padding: 44px 16px; }
    .empty-state h3 { font-size: 1rem; margin-top: 10px; }
    .empty-state p { font-size: 0.85rem; color: var(--text-muted); margin-top: 6px; }

    .result-panel { display: none; }
    .result-panel.show { display: block; animation: fadeIn 0.25s ease; }

    .winner-card {
      background: linear-gradient(135deg, #0a5433 0%, #0f7a4b 100%);
      color: #fff; border-radius: var(--radius-md); padding: 20px;
    }
    .winner-top { display: flex; justify-content: space-between; align-items: center; }
    .winner-eyebrow { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700; opacity: 0.85; }
    .conf-badge {
      font-family: 'JetBrains Mono', monospace; font-size: 0.76rem; font-weight: 600;
      background: rgba(255,255,255,0.2); padding: 4px 10px; border-radius: 999px;
    }
    .winner-name { font-size: 2rem; font-weight: 800; text-transform: capitalize; margin-top: 4px; }
    .winner-tip { margin-top: 8px; font-size: 0.85rem; opacity: 0.92; }

    .meta-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 14px; }
    .meta-box { background: var(--surface-subtle); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 10px 12px; }
    .meta-box .k { font-size: 0.68rem; text-transform: uppercase; color: var(--text-muted); font-weight: 700; }
    .meta-box .v { font-size: 0.82rem; font-weight: 700; margin-top: 2px; }

    .sub-block { margin-top: 18px; }
    .match-item { margin-top: 8px; }
    .match-head { display: flex; justify-content: space-between; font-size: 0.82rem; font-weight: 600; margin-bottom: 4px; text-transform: capitalize; }
    .bar-track { height: 7px; background: var(--border); border-radius: 999px; overflow: hidden; }
    .bar-fill { height: 100%; background: linear-gradient(90deg, #0d6e43, #22c55e); border-radius: 999px; }

    .advice-list { display: flex; flex-direction: column; gap: 8px; }
    .advice-item {
      padding: 10px 12px; border-radius: var(--radius-sm);
      background: var(--surface-subtle); border-left: 3px solid var(--brand); font-size: 0.82rem;
    }
    .advice-item strong { color: var(--brand-dark); display: block; font-size: 0.78rem; text-transform: uppercase; }

    /* Crop Encyclopedia */
    .filter-bar {
      display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 20px; align-items: center;
    }
    .search-input {
      flex: 1; min-width: 220px; padding: 11px 14px; border-radius: var(--radius-md);
      border: 1px solid var(--border-strong); background: var(--surface); color: var(--text);
      font-family: inherit; font-size: 0.9rem;
    }
    .filter-select {
      padding: 11px 14px; border-radius: var(--radius-md);
      border: 1px solid var(--border-strong); background: var(--surface); color: var(--text);
      font-family: inherit; font-size: 0.88rem; font-weight: 600;
    }
    .crop-grid {
      display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 16px;
    }
    .crop-card {
      background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-md);
      padding: 18px; display: flex; flex-direction: column; justify-content: space-between; gap: 12px;
      transition: transform 0.15s ease, border-color 0.15s ease;
    }
    .crop-card:hover { transform: translateY(-2px); border-color: var(--brand); }
    .crop-card-top { display: flex; justify-content: space-between; align-items: start; gap: 8px; }
    .crop-card h3 { font-size: 1.08rem; font-weight: 800; }
    .cat-pill {
      font-size: 0.7rem; font-weight: 700; padding: 3px 9px; border-radius: 999px;
      background: var(--brand-soft); color: var(--brand-dark); border: 1px solid var(--brand-border);
    }
    .crop-specs {
      display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px;
      font-size: 0.77rem; color: var(--text-secondary);
      background: var(--surface-subtle); padding: 10px; border-radius: var(--radius-sm);
    }
    .crop-specs span strong { color: var(--text); }
    .crop-npk {
      font-family: 'JetBrains Mono', monospace; font-size: 0.74rem; color: var(--text-muted);
    }
    .load-btn {
      width: 100%; padding: 9px 12px; border-radius: var(--radius-sm);
      border: 1px solid var(--brand-border); background: var(--brand-soft); color: var(--brand-dark);
      font-family: inherit; font-size: 0.82rem; font-weight: 700; cursor: pointer;
    }
    .load-btn:hover { background: var(--brand); color: #fff; }

    /* Footer */
    .footer {
      max-width: 1240px; margin: 0 auto; padding: 20px 24px 36px;
      border-top: 1px solid var(--border); display: flex; flex-wrap: wrap;
      justify-content: space-between; gap: 10px; font-size: 0.8rem; color: var(--text-muted);
    }
    .footer strong { color: var(--text-secondary); }

    @media print {
      .navbar, .presets-bar, .actions, .nav-tabs, #encyclopediaView, .footer { display: none !important; }
      .workspace { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <nav class="navbar">
    <div class="nav-inner">
      <a class="brand" href="/">
        <div class="brand-icon">🌱</div>
        <div>
          <span class="brand-title">AgriSense AI</span>
          <span class="brand-sub">Smart Crop Recommendation &amp; Soil Advisor</span>
        </div>
      </a>

      <div class="nav-tabs">
        <button class="tab-btn active" id="tabPredictor" onclick="switchTab('predictor')">AI Predictor</button>
        <button class="tab-btn" id="tabEncyclopedia" onclick="switchTab('encyclopedia')">All 22 Crops Guide</button>
      </div>

      <div class="nav-right">
        <button class="icon-btn" onclick="toggleTheme()" id="themeBtn">🌙 Dark</button>
        <a class="icon-btn" href="/docs" target="_blank">API Docs ↗</a>
      </div>
    </div>
  </nav>

  <main class="wrapper">
    <!-- TAB 1: AI PREDICTOR -->
    <div id="predictorView" class="view-section active">
      <section class="hero">
        <div>
          <h1>Precision Crop Recommendation</h1>
          <p>Enter soil N-P-K and climate data to predict the optimal crop, view confidence scores, and get tailored fertilizer advice.</p>
        </div>
        <div class="metrics-strip">
          <div class="metric-chip"><div class="m-val">97.5%</div><div class="m-lbl">RF Accuracy</div></div>
          <div class="metric-chip"><div class="m-val">22 Crops</div><div class="m-lbl">Full Database</div></div>
          <div class="metric-chip"><div class="m-val">7 Inputs</div><div class="m-lbl">NPK + Weather</div></div>
        </div>
      </section>

      <section class="workspace">
        <div class="card">
          <div class="card-header">
            <div class="card-title">Soil &amp; Climate Parameters</div>
            <span style="font-size: 0.75rem; color: var(--text-muted); font-weight: 600;">Sliders or exact values</span>
          </div>
          <div class="card-body">
            <span class="section-eyebrow">Quick Field Presets</span>
            <div class="preset-grid">
              <button type="button" class="preset-btn" onclick="applyPreset(90, 42, 43, 21, 82, 6.5, 225)">
                <span class="p-name">Monsoon Belt</span><span class="p-desc">High rain &amp; humidity</span>
              </button>
              <button type="button" class="preset-btn" onclick="applyPreset(118, 46, 20, 24, 80, 6.9, 80)">
                <span class="p-name">Black Soil</span><span class="p-desc">High N, moderate rain</span>
              </button>
              <button type="button" class="preset-btn" onclick="applyPreset(22, 133, 200, 23, 88, 6.0, 95)">
                <span class="p-name">Orchard Rich</span><span class="p-desc">High P &amp; K levels</span>
              </button>
              <button type="button" class="preset-btn" onclick="applyPreset(40, 68, 80, 19, 18, 7.3, 78)">
                <span class="p-name">Dryland Rabi</span><span class="p-desc">Cool &amp; low humidity</span>
              </button>
            </div>

            <form id="cropForm">
              <span class="section-eyebrow">1. Soil Macronutrients (N-P-K &amp; pH)</span>
              <div class="input-grid">
                <div class="field-card">
                  <div class="field-top"><label for="N">Nitrogen (N)</label><span class="field-unit">kg/ha</span></div>
                  <div class="field-controls">
                    <input type="range" id="N_range" min="0" max="150" value="90" oninput="syncVal('N', this.value)" />
                    <input type="number" id="N" step="any" value="90" required oninput="syncRange('N', this.value)" />
                  </div>
                </div>
                <div class="field-card">
                  <div class="field-top"><label for="P">Phosphorus (P)</label><span class="field-unit">kg/ha</span></div>
                  <div class="field-controls">
                    <input type="range" id="P_range" min="0" max="150" value="42" oninput="syncVal('P', this.value)" />
                    <input type="number" id="P" step="any" value="42" required oninput="syncRange('P', this.value)" />
                  </div>
                </div>
                <div class="field-card">
                  <div class="field-top"><label for="K">Potassium (K)</label><span class="field-unit">kg/ha</span></div>
                  <div class="field-controls">
                    <input type="range" id="K_range" min="0" max="220" value="43" oninput="syncVal('K', this.value)" />
                    <input type="number" id="K" step="any" value="43" required oninput="syncRange('K', this.value)" />
                  </div>
                </div>
                <div class="field-card">
                  <div class="field-top"><label for="ph">Soil pH</label><span class="field-unit">0 – 14</span></div>
                  <div class="field-controls">
                    <input type="range" id="ph_range" min="3.5" max="9.5" step="0.1" value="6.5" oninput="syncVal('ph', this.value)" />
                    <input type="number" id="ph" step="any" min="0" max="14" value="6.5" required oninput="syncRange('ph', this.value)" />
                  </div>
                  <span id="phBadge" class="ph-tag">Optimal Neutral (6.5)</span>
                </div>
              </div>

              <div class="group-divider"></div>

              <span class="section-eyebrow">2. Weather Conditions</span>
              <div class="input-grid">
                <div class="field-card">
                  <div class="field-top"><label for="temperature">Temperature</label><span class="field-unit">&deg;C</span></div>
                  <div class="field-controls">
                    <input type="range" id="temperature_range" min="5" max="45" step="0.5" value="21" oninput="syncVal('temperature', this.value)" />
                    <input type="number" id="temperature" step="any" value="21" required oninput="syncRange('temperature', this.value)" />
                  </div>
                </div>
                <div class="field-card">
                  <div class="field-top"><label for="humidity">Humidity</label><span class="field-unit">%</span></div>
                  <div class="field-controls">
                    <input type="range" id="humidity_range" min="10" max="100" value="82" oninput="syncVal('humidity', this.value)" />
                    <input type="number" id="humidity" step="any" min="0" max="100" value="82" required oninput="syncRange('humidity', this.value)" />
                  </div>
                </div>
                <div class="field-card" style="grid-column: 1 / -1;">
                  <div class="field-top"><label for="rainfall">Rainfall</label><span class="field-unit">mm</span></div>
                  <div class="field-controls">
                    <input type="range" id="rainfall_range" min="10" max="300" value="202" oninput="syncVal('rainfall', this.value)" />
                    <input type="number" id="rainfall" step="any" value="202" required oninput="syncRange('rainfall', this.value)" />
                  </div>
                </div>
              </div>

              <div class="actions">
                <button type="submit" class="btn-primary" id="submitBtn">Run AI Recommendation</button>
                <button type="button" class="btn-secondary" onclick="window.print()">Print Report</button>
              </div>
            </form>
          </div>
        </div>

        <!-- Output Card -->
        <div class="card">
          <div class="card-header">
            <div class="card-title">AI Prediction &amp; Fertilizer Advisor</div>
            <span id="latencyBadge" style="font-family:'JetBrains Mono',monospace;font-size:0.74rem;color:var(--text-muted);">Ready</span>
          </div>
          <div class="card-body">
            <div id="emptyState" class="empty-state">
              <div style="font-size:2.2rem;">🌾</div>
              <h3>Ready to Analyze Soil</h3>
              <p>Click <strong>Run AI Recommendation</strong> or browse <strong>All 22 Crops Guide</strong> to test any crop's ideal conditions.</p>
            </div>

            <div id="resultPanel" class="result-panel">
              <div class="winner-card">
                <div class="winner-top">
                  <span class="winner-eyebrow">Recommended Crop</span>
                  <span id="confidenceBadge" class="conf-badge">—% match</span>
                </div>
                <div id="winnerName" class="winner-name">—</div>
                <p id="winnerTip" class="winner-tip">—</p>
              </div>

              <div class="meta-row">
                <div class="meta-box"><div class="k">Season</div><div id="metaSeason" class="v">—</div></div>
                <div class="meta-box"><div class="k">Water Need</div><div id="metaWater" class="v">—</div></div>
                <div class="meta-box"><div class="k">Duration</div><div id="metaDuration" class="v">—</div></div>
              </div>

              <div class="sub-block">
                <span class="section-eyebrow">Top 3 Model Probabilities</span>
                <div id="topMatches"></div>
              </div>

              <div class="sub-block">
                <span class="section-eyebrow">Smart Fertilizer &amp; Soil Correction Advisor</span>
                <div id="adviceList" class="advice-list"></div>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>

    <!-- TAB 2: ALL 22 CROPS ENCYCLOPEDIA -->
    <div id="encyclopediaView" class="view-section">
      <section class="hero">
        <div>
          <h1>All 22 Supported Crops Encyclopedia</h1>
          <p>Explore ideal soil nutrients, climate ranges, seasons, and water requirements for every crop trained in our ML model. Click <strong>Test in Predictor</strong> on any crop to load its parameters.</p>
        </div>
      </section>

      <div class="filter-bar">
        <input type="text" id="cropSearch" class="search-input" placeholder="Search crop (e.g., Rice, Cotton, Grapes, Mango)..." oninput="renderCrops()" />
        <select id="categoryFilter" class="filter-select" onchange="renderCrops()">
          <option value="ALL">All Categories</option>
          <option value="Cereal">Cereals</option>
          <option value="Pulse">Pulses</option>
          <option value="Fruit">Fruits</option>
          <option value="Cash Crop">Cash Crops</option>
          <option value="Fiber Crop">Fiber Crops</option>
          <option value="Plantation">Plantation</option>
        </select>
        <select id="waterFilter" class="filter-select" onchange="renderCrops()">
          <option value="ALL">All Water Needs</option>
          <option value="Low">Low / Very Low</option>
          <option value="Moderate">Moderate</option>
          <option value="High">High</option>
        </select>
      </div>

      <div id="cropGrid" class="crop-grid"></div>
    </div>
  </main>

  <footer class="footer">
    <div><strong>SY B.Tech AIML Mini-Project</strong> &bull; Zeal College of Engineering &amp; Research, Narhe, Pune</div>
    <div>Built by <strong>Vipul Magar</strong> &amp; <strong>Aditya Nikam</strong> &bull; Guided by <strong>Prof. Vyankatesh Shinde</strong></div>
  </footer>

  <script>
    const fields = ['N', 'P', 'K', 'ph', 'temperature', 'humidity', 'rainfall'];
    let allCropsData = [];

    function switchTab(tab) {
      document.getElementById('predictorView').classList.toggle('active', tab === 'predictor');
      document.getElementById('encyclopediaView').classList.toggle('active', tab === 'encyclopedia');
      document.getElementById('tabPredictor').classList.toggle('active', tab === 'predictor');
      document.getElementById('tabEncyclopedia').classList.toggle('active', tab === 'encyclopedia');
      if (tab === 'encyclopedia' && allCropsData.length === 0) loadCrops();
    }

    function toggleTheme() {
      const isDark = document.body.classList.toggle('dark');
      document.getElementById('themeBtn').textContent = isDark ? '☀️ Light' : '🌙 Dark';
    }

    function updatePhBadge(val) {
      const ph = parseFloat(val);
      const badge = document.getElementById('phBadge');
      if (isNaN(ph)) return;
      if (ph < 5.5) badge.textContent = `Acidic (${ph.toFixed(1)})`;
      else if (ph <= 7.5) badge.textContent = `Optimal Neutral (${ph.toFixed(1)})`;
      else badge.textContent = `Alkaline (${ph.toFixed(1)})`;
    }

    function syncVal(id, val) {
      document.getElementById(id).value = val;
      if (id === 'ph') updatePhBadge(val);
    }

    function syncRange(id, val) {
      const r = document.getElementById(id + '_range');
      if (r && val !== '') r.value = val;
      if (id === 'ph') updatePhBadge(val);
    }

    function applyPreset(n, p, k, temp, hum, ph, rain) {
      const vals = { N: n, P: p, K: k, temperature: temp, humidity: hum, ph: ph, rainfall: rain };
      for (const [key, val] of Object.entries(vals)) {
        document.getElementById(key).value = val;
        document.getElementById(key + '_range').value = val;
      }
      updatePhBadge(ph);
    }

    async function loadCrops() {
      const res = await fetch('/crops');
      const data = await res.json();
      allCropsData = data.crops || [];
      renderCrops();
    }

    function renderCrops() {
      const q = document.getElementById('cropSearch').value.toLowerCase();
      const cat = document.getElementById('categoryFilter').value;
      const water = document.getElementById('waterFilter').value;

      const filtered = allCropsData.filter(c => {
        const matchQ = c.name.toLowerCase().includes(q) || c.season.toLowerCase().includes(q) || c.soil.toLowerCase().includes(q);
        const matchCat = cat === 'ALL' || c.category === cat;
        const matchWater = water === 'ALL' || c.water.toLowerCase().includes(water.toLowerCase());
        return matchQ && matchCat && matchWater;
      });

      document.getElementById('cropGrid').innerHTML = filtered.map(c => `
        <div class="crop-card">
          <div>
            <div class="crop-card-top">
              <h3>${c.name}</h3>
              <span class="cat-pill">${c.category}</span>
            </div>
            <p style="font-size:0.82rem;color:var(--text-secondary);margin:8px 0 12px;">${c.tip}</p>
            <div class="crop-specs">
              <span><strong>Season:</strong> ${c.season}</span>
              <span><strong>Water:</strong> ${c.water}</span>
              <span><strong>Duration:</strong> ${c.duration}</span>
              <span><strong>Soil:</strong> ${c.soil}</span>
            </div>
            <div class="crop-npk" style="margin-top:10px;">
              Ideal: N:${c.ideal.N} P:${c.ideal.P} K:${c.ideal.K} | pH:${c.ideal.ph} | ${c.ideal.temperature}°C | ${c.ideal.rainfall}mm
            </div>
          </div>
          <button class="load-btn" onclick="loadIntoPredictor(${c.ideal.N},${c.ideal.P},${c.ideal.K},${c.ideal.temperature},${c.ideal.humidity},${c.ideal.ph},${c.ideal.rainfall})">
            Test Ideal Conditions in Predictor →
          </button>
        </div>
      `).join('');
    }

    function loadIntoPredictor(n, p, k, temp, hum, ph, rain) {
      applyPreset(n, p, k, temp, hum, ph, rain);
      switchTab('predictor');
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }

    document.getElementById('cropForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const btn = document.getElementById('submitBtn');
      btn.disabled = true;
      btn.textContent = 'Analyzing...';

      const payload = {};
      fields.forEach(f => payload[f] = parseFloat(document.getElementById(f).value));

      const t0 = performance.now();
      try {
        const res = await fetch('/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        const elapsed = Math.round(performance.now() - t0);

        document.getElementById('emptyState').style.display = 'none';
        document.getElementById('resultPanel').classList.add('show');
        document.getElementById('latencyBadge').textContent = `${elapsed} ms`;
        document.getElementById('winnerName').textContent = data.details.name || data.recommended_crop;
        document.getElementById('confidenceBadge').textContent = `${data.confidence}% match`;
        document.getElementById('winnerTip').textContent = data.details.tip;
        document.getElementById('metaSeason').textContent = data.details.season;
        document.getElementById('metaWater').textContent = data.details.water;
        document.getElementById('metaDuration').textContent = data.details.duration;

        document.getElementById('topMatches').innerHTML = (data.top_crops || []).map(item => `
          <div class="match-item">
            <div class="match-head"><span>${item.crop}</span><span>${item.probability}%</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:${item.probability}%"></div></div>
          </div>
        `).join('');

        document.getElementById('adviceList').innerHTML = (data.fertilizer_advice || []).map(a => `
          <div class="advice-item"><strong>${a.type}</strong>${a.action}</div>
        `).join('');
      } finally {
        btn.disabled = false;
        btn.textContent = 'Run AI Recommendation';
      }
    });

    updatePhBadge(6.5);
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


@app.get("/crops")
def list_all_crops():
    return {"total": len(CROP_DB), "crops": list(CROP_DB.values())}


@app.post("/predict")
def predict_crop(data: CropInput):
    features = np.array([[
        data.N, data.P, data.K,
        data.temperature, data.humidity, data.ph, data.rainfall
    ]])
    prediction = str(model.predict(features)[0])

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

    details = CROP_DB.get(
        prediction.lower(),
        {
            "name": prediction.title(), "category": "Crop", "season": "Regional",
            "water": "Moderate", "duration": "90–120 days", "soil": "Loamy",
            "ideal": {"N": 50, "P": 50, "K": 50, "temperature": 25, "humidity": 70, "ph": 6.5, "rainfall": 100},
            "tip": "Suitable for the provided soil and climate parameters."
        }
    )

    fertilizer_advice = build_fertilizer_advice(data, details["ideal"])

    return {
        "recommended_crop": prediction,
        "confidence": confidence,
        "top_crops": top_crops,
        "details": details,
        "fertilizer_advice": fertilizer_advice
    }
