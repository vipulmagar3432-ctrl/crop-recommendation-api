from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import pickle
import numpy as np

app = FastAPI(title="AgriSense AI — Smart Crop Recommendation & Encyclopedia")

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


# 22 ML-trained crops + 8 major Indian & Maharashtra regional crops (30 total)
CROP_DB = {
    "rice": {
        "name": "Rice", "icon": "🌾", "category": "Cereal", "ml_trained": True,
        "season": "Kharif (Monsoon)", "water": "High", "duration": "120–150 days", "soil": "Clayey / Alluvial loam",
        "ideal": {"N": 80, "P": 48, "K": 40, "temperature": 24, "humidity": 82, "ph": 6.4, "rainfall": 236},
        "tip": "Thrives in standing water with clay-loam soil and warm, humid monsoon conditions."
    },
    "maize": {
        "name": "Maize", "icon": "🌽", "category": "Cereal", "ml_trained": True,
        "season": "Kharif / Rabi", "water": "Moderate", "duration": "90–110 days", "soil": "Well-drained fertile loam",
        "ideal": {"N": 78, "P": 48, "K": 20, "temperature": 22, "humidity": 65, "ph": 6.2, "rainfall": 85},
        "tip": "Requires well-drained fertile soil with balanced nitrogen and steady warmth."
    },
    "chickpea": {
        "name": "Chickpea (Chana)", "icon": "🫘", "category": "Pulse", "ml_trained": True,
        "season": "Rabi (Winter)", "water": "Low", "duration": "95–120 days", "soil": "Sandy loam / Black soil",
        "ideal": {"N": 40, "P": 68, "K": 80, "temperature": 19, "humidity": 17, "ph": 7.3, "rainfall": 80},
        "tip": "Drought-tolerant legume suited to cool, dry winter weather and slightly alkaline soil."
    },
    "kidneybeans": {
        "name": "Kidney Beans (Rajma)", "icon": "🫘", "category": "Pulse", "ml_trained": True,
        "season": "Kharif / Spring", "water": "Moderate", "duration": "90–115 days", "soil": "Well-drained loamy soil",
        "ideal": {"N": 21, "P": 68, "K": 20, "temperature": 20, "humidity": 22, "ph": 5.7, "rainfall": 106},
        "tip": "Prefers well-drained loamy soil with moderate temperatures and good root aeration."
    },
    "pigeonpeas": {
        "name": "Pigeon Peas (Tur)", "icon": "🌿", "category": "Pulse", "ml_trained": True,
        "season": "Kharif", "water": "Low to Moderate", "duration": "150–180 days", "soil": "Red / Black cotton soil",
        "ideal": {"N": 21, "P": 68, "K": 20, "temperature": 28, "humidity": 48, "ph": 5.8, "rainfall": 150},
        "tip": "Deep-rooted pulse crop resilient in semi-arid climates and red or black soils."
    },
    "mothbeans": {
        "name": "Moth Beans (Matki)", "icon": "🌱", "category": "Pulse", "ml_trained": True,
        "season": "Kharif", "water": "Very Low", "duration": "75–90 days", "soil": "Sandy / Arid loam",
        "ideal": {"N": 21, "P": 48, "K": 20, "temperature": 28, "humidity": 53, "ph": 6.8, "rainfall": 51},
        "tip": "Highly drought-resistant crop ideal for arid regions and light sandy loam soils."
    },
    "mungbean": {
        "name": "Mung Bean (Moong)", "icon": "🌱", "category": "Pulse", "ml_trained": True,
        "season": "Kharif / Summer", "water": "Low to Moderate", "duration": "60–75 days", "soil": "Well-drained loamy soil",
        "ideal": {"N": 21, "P": 47, "K": 20, "temperature": 28, "humidity": 85, "ph": 6.7, "rainfall": 48},
        "tip": "Short-duration pulse that naturally fixes soil nitrogen in warm, humid regions."
    },
    "blackgram": {
        "name": "Black Gram (Urad)", "icon": "🫘", "category": "Pulse", "ml_trained": True,
        "season": "Kharif / Rabi", "water": "Low to Moderate", "duration": "70–85 days", "soil": "Black cotton / Loam",
        "ideal": {"N": 40, "P": 67, "K": 19, "temperature": 30, "humidity": 65, "ph": 7.1, "rainfall": 68},
        "tip": "Grows well in moisture-retentive black cotton soil with warm temperatures."
    },
    "lentil": {
        "name": "Lentil (Masoor)", "icon": "🫘", "category": "Pulse", "ml_trained": True,
        "season": "Rabi (Winter)", "water": "Low", "duration": "100–120 days", "soil": "Light loam / Alluvial",
        "ideal": {"N": 19, "P": 68, "K": 19, "temperature": 24, "humidity": 65, "ph": 6.9, "rainfall": 46},
        "tip": "Cool-season legume suited to light loam soils with neutral pH and minimal irrigation."
    },
    "pomegranate": {
        "name": "Pomegranate", "icon": "🍎", "category": "Fruit", "ml_trained": True,
        "season": "Perennial", "water": "Low to Moderate", "duration": "150–180 days (fruit)", "soil": "Well-drained sandy loam",
        "ideal": {"N": 19, "P": 19, "K": 40, "temperature": 22, "humidity": 90, "ph": 6.4, "rainfall": 108},
        "tip": "Flourishes in semi-arid climates with hot summers and drip-irrigated well-drained soil."
    },
    "banana": {
        "name": "Banana", "icon": "🍌", "category": "Fruit", "ml_trained": True,
        "season": "Year-round", "water": "High", "duration": "11–14 months", "soil": "Rich organic loam",
        "ideal": {"N": 100, "P": 82, "K": 50, "temperature": 27, "humidity": 80, "ph": 6.0, "rainfall": 105},
        "tip": "Needs rich, organic, high-potassium soil with consistent moisture and tropical warmth."
    },
    "mango": {
        "name": "Mango", "icon": "🥭", "category": "Fruit", "ml_trained": True,
        "season": "Perennial (Summer)", "water": "Moderate", "duration": "Perennial", "soil": "Deep alluvial / Laterite",
        "ideal": {"N": 20, "P": 27, "K": 30, "temperature": 31, "humidity": 50, "ph": 5.8, "rainfall": 95},
        "tip": "Performs best in tropical warmth with a distinct dry spell during flowering."
    },
    "grapes": {
        "name": "Grapes", "icon": "🍇", "category": "Fruit", "ml_trained": True,
        "season": "Perennial (Winter/Spring)", "water": "Moderate", "duration": "120–140 days", "soil": "Well-drained sandy/black loam",
        "ideal": {"N": 23, "P": 133, "K": 200, "temperature": 24, "humidity": 82, "ph": 6.0, "rainfall": 70},
        "tip": "Requires well-drained soil, high phosphorus & potassium, and dry ripening weather."
    },
    "watermelon": {
        "name": "Watermelon", "icon": "🍉", "category": "Fruit", "ml_trained": True,
        "season": "Zaid (Summer)", "water": "Moderate", "duration": "80–95 days", "soil": "Sandy loam",
        "ideal": {"N": 99, "P": 17, "K": 50, "temperature": 26, "humidity": 85, "ph": 6.5, "rainfall": 51},
        "tip": "Prefers sandy loam soil, abundant sunshine, and high nitrogen during early vine growth."
    },
    "muskmelon": {
        "name": "Muskmelon", "icon": "🍈", "category": "Fruit", "ml_trained": True,
        "season": "Zaid (Summer)", "water": "Moderate", "duration": "75–90 days", "soil": "Sandy / Silt loam",
        "ideal": {"N": 100, "P": 18, "K": 50, "temperature": 29, "humidity": 92, "ph": 6.4, "rainfall": 25},
        "tip": "Thrives in hot, dry summers with well-drained sandy soil and controlled irrigation."
    },
    "apple": {
        "name": "Apple", "icon": "🍏", "category": "Fruit", "ml_trained": True,
        "season": "Temperate Perennial", "water": "Moderate", "duration": "Perennial", "soil": "Deep fertile loam",
        "ideal": {"N": 21, "P": 134, "K": 200, "temperature": 23, "humidity": 92, "ph": 5.9, "rainfall": 113},
        "tip": "Needs cool chilling hours, fertile loam soil, and rich phosphorus & potassium."
    },
    "orange": {
        "name": "Orange", "icon": "🍊", "category": "Fruit", "ml_trained": True,
        "season": "Perennial", "water": "Moderate", "duration": "Perennial", "soil": "Well-drained loamy soil",
        "ideal": {"N": 20, "P": 17, "K": 10, "temperature": 23, "humidity": 92, "ph": 7.0, "rainfall": 110},
        "tip": "Suited to subtropical climates with well-drained, neutral to slightly alkaline soil."
    },
    "papaya": {
        "name": "Papaya", "icon": "🍈", "category": "Fruit", "ml_trained": True,
        "season": "Year-round", "water": "Moderate to High", "duration": "9–11 months", "soil": "Fertile well-drained loam",
        "ideal": {"N": 50, "P": 59, "K": 50, "temperature": 34, "humidity": 92, "ph": 6.7, "rainfall": 143},
        "tip": "Fast-growing tropical fruit requiring frost-free warmth and zero waterlogging."
    },
    "coconut": {
        "name": "Coconut", "icon": "🥥", "category": "Plantation", "ml_trained": True,
        "season": "Perennial (Coastal)", "water": "High", "duration": "Perennial", "soil": "Coastal sandy / Alluvial",
        "ideal": {"N": 22, "P": 17, "K": 31, "temperature": 27, "humidity": 95, "ph": 6.0, "rainfall": 176},
        "tip": "Ideal for warm, humid coastal belts with high rainfall and porous sandy loam soils."
    },
    "cotton": {
        "name": "Cotton", "icon": "☁️", "category": "Cash Crop", "ml_trained": True,
        "season": "Kharif", "water": "Moderate", "duration": "150–180 days", "soil": "Deep black cotton soil",
        "ideal": {"N": 118, "P": 46, "K": 20, "temperature": 24, "humidity": 80, "ph": 6.9, "rainfall": 80},
        "tip": "Excels in deep black soil with high nitrogen, warm days, and dry harvest weather."
    },
    "jute": {
        "name": "Jute", "icon": "🌿", "category": "Fiber Crop", "ml_trained": True,
        "season": "Kharif (Monsoon)", "water": "High", "duration": "120–150 days", "soil": "Alluvial loam",
        "ideal": {"N": 78, "P": 47, "K": 40, "temperature": 25, "humidity": 80, "ph": 6.7, "rainfall": 175},
        "tip": "Requires hot, humid climate, heavy monsoon rainfall, and fertile alluvial soil."
    },
    "coffee": {
        "name": "Coffee", "icon": "☕", "category": "Plantation", "ml_trained": True,
        "season": "Perennial (Hill)", "water": "High", "duration": "Perennial", "soil": "Rich forest / Laterite loam",
        "ideal": {"N": 101, "P": 29, "K": 30, "temperature": 26, "humidity": 59, "ph": 6.8, "rainfall": 158},
        "tip": "Grows best in shaded, high-rainfall hill regions with rich, slightly acidic soil."
    },
    # Regional Indian & Maharashtra Crops (Encyclopedia Guide)
    "sugarcane": {
        "name": "Sugarcane (ऊस)", "icon": "🎋", "category": "Cash Crop", "ml_trained": False,
        "season": "Annual (Adsali / Suru)", "water": "High", "duration": "12–18 months", "soil": "Deep rich loamy / Black soil",
        "ideal": {"N": 140, "P": 60, "K": 80, "temperature": 28, "humidity": 78, "ph": 6.8, "rainfall": 150},
        "tip": "Major Maharashtra cash crop; needs heavy nitrogen, drip irrigation, and bright sunshine."
    },
    "wheat": {
        "name": "Wheat (गहू)", "icon": "🌾", "category": "Cereal", "ml_trained": False,
        "season": "Rabi (Winter)", "water": "Moderate", "duration": "110–130 days", "soil": "Fertile clay loam",
        "ideal": {"N": 100, "P": 50, "K": 40, "temperature": 18, "humidity": 55, "ph": 6.8, "rainfall": 65},
        "tip": "Cool winter temperatures during tillering and warm, dry weather at harvest produce peak yields."
    },
    "soybean": {
        "name": "Soybean", "icon": "🫘", "category": "Oilseed", "ml_trained": False,
        "season": "Kharif", "water": "Moderate", "duration": "90–105 days", "soil": "Well-drained black soil",
        "ideal": {"N": 30, "P": 60, "K": 40, "temperature": 26, "humidity": 70, "ph": 6.5, "rainfall": 90},
        "tip": "Nitrogen-fixing oilseed widely grown across Maharashtra; avoid waterlogging during pod fill."
    },
    "onion": {
        "name": "Onion (कांदा)", "icon": "🧅", "category": "Vegetable", "ml_trained": False,
        "season": "Kharif / Late Kharif / Rabi", "water": "Moderate", "duration": "110–130 days", "soil": "Friable sandy/silt loam",
        "ideal": {"N": 100, "P": 50, "K": 50, "temperature": 22, "humidity": 65, "ph": 6.5, "rainfall": 65},
        "tip": "Thrives in Nashik & Pune belts; requires light, well-drained soil and dry curing weather."
    },
    "tomato": {
        "name": "Tomato", "icon": "🍅", "category": "Vegetable", "ml_trained": False,
        "season": "Year-round", "water": "Moderate", "duration": "90–110 days", "soil": "Rich well-drained loam",
        "ideal": {"N": 110, "P": 60, "K": 60, "temperature": 24, "humidity": 68, "ph": 6.4, "rainfall": 75},
        "tip": "Responds well to mulching, staking, and balanced potash for firm, high-brix fruit."
    },
    "groundnut": {
        "name": "Groundnut (भुईमूग)", "icon": "🥜", "category": "Oilseed", "ml_trained": False,
        "season": "Kharif / Summer", "water": "Low to Moderate", "duration": "105–120 days", "soil": "Light sandy loam",
        "ideal": {"N": 25, "P": 50, "K": 40, "temperature": 28, "humidity": 60, "ph": 6.3, "rainfall": 70},
        "tip": "Loose sandy soil allows easy peg penetration; gypsum application boosts pod filling."
    },
    "jowar": {
        "name": "Jowar (Sorghum)", "icon": "🌾", "category": "Millet", "ml_trained": False,
        "season": "Kharif / Rabi", "water": "Low", "duration": "100–115 days", "soil": "Medium to deep black soil",
        "ideal": {"N": 80, "P": 40, "K": 40, "temperature": 27, "humidity": 50, "ph": 7.0, "rainfall": 55},
        "tip": "Climate-resilient staple millet ideal for rainfed and drought-prone regions."
    },
    "turmeric": {
        "name": "Turmeric (हळद)", "icon": "🟡", "category": "Spice", "ml_trained": False,
        "season": "Kharif (Annual)", "water": "High", "duration": "8–9 months", "soil": "Well-drained loamy / Red soil",
        "ideal": {"N": 120, "P": 60, "K": 100, "temperature": 27, "humidity": 80, "ph": 6.2, "rainfall": 150},
        "tip": "Sangli/Satara specialty; requires raised beds, high organic matter, and zero waterlogging."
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
      --bg: #f3f7f4;
      --surface: #ffffff;
      --surface-subtle: #f7faf8;
      --border: #dfe7e2;
      --border-strong: #c4d2c9;
      --text: #0d1f16;
      --text-secondary: #43594d;
      --text-muted: #6e8277;
      --brand: #0c6b40;
      --brand-dark: #074a2c;
      --brand-soft: #e7f6ee;
      --brand-border: #b6e2cb;
      --accent: #10b981;
      --amber-soft: #fef6e4;
      --amber-text: #9a5b00;
      --radius-xl: 22px;
      --radius-lg: 16px;
      --radius-md: 12px;
      --radius-sm: 8px;
      --shadow-lg: 0 18px 40px -14px rgba(12, 50, 32, 0.12);
      --shadow-sm: 0 2px 8px rgba(12, 50, 32, 0.04);
    }

    body.dark {
      --bg: #09110d;
      --surface: #111c16;
      --surface-subtle: #16251d;
      --border: #22362c;
      --border-strong: #314d3f;
      --text: #eef6f1;
      --text-secondary: #b4c8bc;
      --text-muted: #7f978a;
      --brand: #1ea668;
      --brand-dark: #34d399;
      --brand-soft: rgba(30, 166, 104, 0.15);
      --brand-border: rgba(52, 211, 153, 0.3);
      --amber-soft: rgba(245, 158, 11, 0.16);
      --amber-text: #fbbf24;
      --shadow-lg: 0 20px 44px -14px rgba(0, 0, 0, 0.55);
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      background-color: var(--bg);
      color: var(--text);
      min-height: 100vh;
      line-height: 1.5;
      transition: background-color 0.25s ease, color 0.25s ease;
    }

    /* Sticky Glass Navbar */
    .navbar {
      position: sticky; top: 0; z-index: 60;
      background: color-mix(in srgb, var(--surface) 88%, transparent);
      backdrop-filter: blur(14px);
      border-bottom: 1px solid var(--border);
    }
    .nav-inner {
      max-width: 1260px; margin: 0 auto; padding: 12px 24px;
      display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
    }
    .brand { display: flex; align-items: center; gap: 11px; text-decoration: none; color: var(--text); }
    .brand-icon {
      width: 38px; height: 38px; border-radius: 11px;
      background: linear-gradient(135deg, #0c6b40, #16a34a);
      display: grid; place-items: center; font-size: 1.2rem;
      box-shadow: 0 6px 16px rgba(12, 107, 64, 0.28);
    }
    .brand-title { font-weight: 800; font-size: 1.05rem; letter-spacing: -0.02em; display: block; line-height: 1.1; }
    .brand-sub { font-size: 0.72rem; color: var(--text-muted); font-weight: 600; display: block; }

    .nav-tabs {
      display: flex; gap: 5px; background: var(--surface-subtle);
      padding: 4px; border-radius: 11px; border: 1px solid var(--border);
    }
    .tab-btn {
      border: none; background: transparent; color: var(--text-secondary);
      padding: 8px 16px; border-radius: 8px; font-family: inherit;
      font-size: 0.84rem; font-weight: 700; cursor: pointer; transition: all 0.18s;
    }
    .tab-btn.active {
      background: var(--brand); color: #fff;
      box-shadow: 0 4px 12px rgba(12, 107, 64, 0.25);
    }

    .nav-right { display: flex; align-items: center; gap: 10px; }
    .icon-btn {
      border: 1px solid var(--border); background: var(--surface); color: var(--text);
      padding: 7px 13px; border-radius: var(--radius-sm); font-family: inherit;
      font-size: 0.8rem; font-weight: 600; cursor: pointer; text-decoration: none;
      transition: all 0.15s;
    }
    .icon-btn:hover { border-color: var(--brand); background: var(--brand-soft); }

    /* Wrapper */
    .wrapper { max-width: 1260px; margin: 0 auto; padding: 24px 24px 52px; }
    .view-section { display: none; }
    .view-section.active { display: block; animation: fadeIn 0.28s ease; }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }

    /* Premium Hero Banner */
    .hero-banner {
      background: linear-gradient(125deg, #073f25 0%, #0d6e43 55%, #15803d 100%);
      color: #ffffff;
      border-radius: var(--radius-xl);
      padding: 28px 32px;
      margin-bottom: 24px;
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 20px;
      position: relative; overflow: hidden;
      box-shadow: 0 18px 38px -12px rgba(7, 63, 37, 0.35);
    }
    .hero-banner::before {
      content: ""; position: absolute; width: 320px; height: 320px; border-radius: 50%;
      background: radial-gradient(circle, rgba(255,255,255,0.14) 0%, transparent 70%);
      top: -120px; right: -60px; pointer-events: none;
    }
    .hero-copy { max-width: 620px; position: relative; z-index: 1; }
    .hero-pill {
      display: inline-flex; align-items: center; gap: 6px;
      background: rgba(255,255,255,0.15); border: 1px solid rgba(255,255,255,0.22);
      padding: 4px 11px; border-radius: 999px; font-size: 0.72rem; font-weight: 700;
      letter-spacing: 0.04em; text-transform: uppercase; margin-bottom: 10px;
    }
    .hero-copy h1 { font-size: clamp(1.55rem, 2.6vw, 2.15rem); font-weight: 800; letter-spacing: -0.03em; line-height: 1.15; }
    .hero-copy p { margin-top: 8px; font-size: 0.94rem; opacity: 0.9; }

    .hero-stats { display: flex; gap: 10px; flex-wrap: wrap; position: relative; z-index: 1; }
    .h-stat {
      background: rgba(255, 255, 255, 0.13);
      backdrop-filter: blur(8px);
      border: 1px solid rgba(255, 255, 255, 0.2);
      border-radius: var(--radius-md);
      padding: 12px 16px; min-width: 112px;
    }
    .h-stat .v { font-family: 'JetBrains Mono', monospace; font-size: 1.15rem; font-weight: 700; }
    .h-stat .l { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.05em; opacity: 0.85; font-weight: 600; }

    /* Workspace */
    .workspace { display: grid; grid-template-columns: 1.18fr 0.96fr; gap: 24px; align-items: start; }
    @media (max-width: 960px) { .workspace { grid-template-columns: 1fr; } }

    .card {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: var(--radius-lg); box-shadow: var(--shadow-lg); overflow: hidden;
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

    .preset-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr)); gap: 9px; margin-bottom: 20px; }
    .preset-btn {
      text-align: left; padding: 11px 12px; border-radius: var(--radius-md);
      border: 1px solid var(--border); background: var(--surface-subtle); cursor: pointer;
      transition: all 0.16s ease;
    }
    .preset-btn:hover { border-color: var(--brand); background: var(--brand-soft); transform: translateY(-2px); }
    .preset-btn .p-name { display: block; font-size: 0.82rem; font-weight: 700; color: var(--text); }
    .preset-btn .p-desc { display: block; font-size: 0.71rem; color: var(--text-muted); margin-top: 2px; }

    .input-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; }
    @media (max-width: 560px) { .input-grid { grid-template-columns: 1fr; } }

    .field-card {
      background: var(--surface-subtle); border: 1px solid var(--border);
      border-radius: var(--radius-md); padding: 12px 14px; transition: border-color 0.15s;
    }
    .field-card:focus-within { border-color: var(--brand); background: var(--surface); }
    .field-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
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
      background: linear-gradient(135deg, #0c6b40, #15803d); color: #fff; border: none;
      padding: 14px 20px; border-radius: var(--radius-md); font-family: inherit;
      font-size: 0.94rem; font-weight: 700; cursor: pointer;
      box-shadow: 0 8px 20px -6px rgba(12, 107, 64, 0.45);
      transition: transform 0.15s, opacity 0.15s;
    }
    .btn-primary:hover { transform: translateY(-1px); opacity: 0.96; }
    .btn-secondary {
      background: var(--surface-subtle); color: var(--text-secondary);
      border: 1px solid var(--border-strong); padding: 14px 16px;
      border-radius: var(--radius-md); font-family: inherit; font-size: 0.88rem; font-weight: 600; cursor: pointer;
    }
    .btn-secondary:hover { border-color: var(--brand); color: var(--text); }

    /* Results */
    .empty-state { text-align: center; padding: 48px 18px; }
    .empty-state h3 { font-size: 1.04rem; margin-top: 10px; }
    .empty-state p { font-size: 0.85rem; color: var(--text-muted); margin-top: 6px; max-width: 300px; margin-inline: auto; }

    .result-panel { display: none; }
    .result-panel.show { display: block; animation: fadeIn 0.25s ease; }

    .winner-card {
      background: linear-gradient(135deg, #084a2c 0%, #0f7a4b 100%);
      color: #fff; border-radius: var(--radius-md); padding: 22px;
      position: relative; overflow: hidden;
    }
    .winner-top { display: flex; justify-content: space-between; align-items: center; }
    .winner-eyebrow { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700; opacity: 0.85; }
    .conf-badge {
      font-family: 'JetBrains Mono', monospace; font-size: 0.76rem; font-weight: 600;
      background: rgba(255,255,255,0.2); padding: 4px 10px; border-radius: 999px;
    }
    .winner-name { font-size: 2.05rem; font-weight: 800; text-transform: capitalize; margin-top: 6px; display: flex; align-items: center; gap: 10px; }
    .winner-tip { margin-top: 8px; font-size: 0.86rem; opacity: 0.92; }

    .meta-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 14px; }
    .meta-box { background: var(--surface-subtle); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 10px 12px; }
    .meta-box .k { font-size: 0.68rem; text-transform: uppercase; color: var(--text-muted); font-weight: 700; }
    .meta-box .v { font-size: 0.82rem; font-weight: 700; margin-top: 2px; }

    .sub-block { margin-top: 18px; }
    .match-item { margin-top: 9px; }
    .match-head { display: flex; justify-content: space-between; font-size: 0.82rem; font-weight: 600; margin-bottom: 4px; text-transform: capitalize; }
    .bar-track { height: 8px; background: var(--border); border-radius: 999px; overflow: hidden; }
    .bar-fill { height: 100%; background: linear-gradient(90deg, #0c6b40, #22c55e); border-radius: 999px; }

    .advice-list { display: flex; flex-direction: column; gap: 8px; }
    .advice-item {
      padding: 10px 13px; border-radius: var(--radius-sm);
      background: var(--surface-subtle); border-left: 3px solid var(--brand); font-size: 0.82rem;
    }
    .advice-item strong { color: var(--brand-dark); display: block; font-size: 0.76rem; text-transform: uppercase; margin-bottom: 2px; }

    /* Crop Encyclopedia */
    .filter-bar {
      display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 20px; align-items: center;
    }
    .search-input {
      flex: 1; min-width: 220px; padding: 12px 15px; border-radius: var(--radius-md);
      border: 1px solid var(--border-strong); background: var(--surface); color: var(--text);
      font-family: inherit; font-size: 0.9rem;
    }
    .filter-select {
      padding: 12px 14px; border-radius: var(--radius-md);
      border: 1px solid var(--border-strong); background: var(--surface); color: var(--text);
      font-family: inherit; font-size: 0.86rem; font-weight: 600;
    }
    .crop-grid {
      display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 18px;
    }
    .crop-card {
      background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-lg);
      padding: 18px; display: flex; flex-direction: column; justify-content: space-between; gap: 12px;
      box-shadow: var(--shadow-sm);
      transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
    }
    .crop-card:hover { transform: translateY(-3px); border-color: var(--brand); box-shadow: var(--shadow-lg); }
    .crop-card-top { display: flex; justify-content: space-between; align-items: start; gap: 8px; }
    .crop-title-wrap { display: flex; align-items: center; gap: 10px; }
    .crop-emoji {
      width: 40px; height: 40px; border-radius: 11px; background: var(--brand-soft);
      display: grid; place-items: center; font-size: 1.3rem; flex-shrink: 0;
    }
    .crop-card h3 { font-size: 1.04rem; font-weight: 800; line-height: 1.2; }
    .badges-col { display: flex; flex-direction: column; align-items: flex-end; gap: 4px; }
    .cat-pill {
      font-size: 0.68rem; font-weight: 700; padding: 3px 9px; border-radius: 999px;
      background: var(--brand-soft); color: var(--brand-dark); border: 1px solid var(--brand-border);
    }
    .guide-pill {
      font-size: 0.66rem; font-weight: 700; padding: 2px 8px; border-radius: 999px;
      background: var(--amber-soft); color: var(--amber-text);
    }
    .crop-specs {
      display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px;
      font-size: 0.77rem; color: var(--text-secondary);
      background: var(--surface-subtle); padding: 10px 12px; border-radius: var(--radius-sm);
      border: 1px solid var(--border);
    }
    .crop-specs span strong { color: var(--text); }
    .crop-npk {
      font-family: 'JetBrains Mono', monospace; font-size: 0.73rem; color: var(--text-muted);
      background: var(--surface-subtle); padding: 7px 10px; border-radius: 7px;
    }
    .load-btn {
      width: 100%; padding: 10px 12px; border-radius: var(--radius-sm);
      border: 1px solid var(--brand-border); background: var(--brand-soft); color: var(--brand-dark);
      font-family: inherit; font-size: 0.82rem; font-weight: 700; cursor: pointer;
      transition: all 0.15s;
    }
    .load-btn:hover { background: var(--brand); color: #fff; }

    /* Footer */
    .footer {
      max-width: 1260px; margin: 0 auto; padding: 20px 24px 36px;
      border-top: 1px solid var(--border); display: flex; flex-wrap: wrap;
      justify-content: space-between; gap: 10px; font-size: 0.8rem; color: var(--text-muted);
    }
    .footer strong { color: var(--text-secondary); }

    @media print {
      .navbar, .presets-bar, .actions, .nav-tabs, #encyclopediaView, .footer, .hero-banner { display: none !important; }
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
        <button class="tab-btn" id="tabEncyclopedia" onclick="switchTab('encyclopedia')">All 30 Crops Guide</button>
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
      <section class="hero-banner">
        <div class="hero-copy">
          <div class="hero-pill">● Random Forest ML Engine Live</div>
          <h1>Precision Crop Recommendation</h1>
          <p>Enter soil N-P-K and local climate data to predict the highest-yield crop, inspect model confidence, and get tailored fertilizer advice.</p>
        </div>
        <div class="hero-stats">
          <div class="h-stat"><div class="v">97.5%</div><div class="l">RF Accuracy</div></div>
          <div class="h-stat"><div class="v">30 Crops</div><div class="l">Encyclopedia</div></div>
          <div class="h-stat"><div class="v">7 Inputs</div><div class="l">NPK + Climate</div></div>
        </div>
      </section>

      <section class="workspace">
        <div class="card">
          <div class="card-header">
            <div class="card-title">Soil &amp; Climate Parameters</div>
            <span style="font-size: 0.75rem; color: var(--text-muted); font-weight: 600;">Sliders or exact values</span>
          </div>
          <div class="card-body">
            <span class="section-eyebrow">Quick Regional Presets</span>
            <div class="preset-grid">
              <button type="button" class="preset-btn" onclick="applyPreset(90, 42, 43, 21, 82, 6.5, 225)">
                <span class="p-name">🌧️ Konkan Monsoon</span><span class="p-desc">High rain &amp; humidity</span>
              </button>
              <button type="button" class="preset-btn" onclick="applyPreset(118, 46, 20, 24, 80, 6.9, 80)">
                <span class="p-name">☁️ Vidarbha Black</span><span class="p-desc">High N, cotton belt</span>
              </button>
              <button type="button" class="preset-btn" onclick="applyPreset(100, 82, 50, 27, 80, 6.0, 105)">
                <span class="p-name">🍌 Jalgaon Banana</span><span class="p-desc">Rich organic loam</span>
              </button>
              <button type="button" class="preset-btn" onclick="applyPreset(23, 133, 200, 24, 82, 6.0, 70)">
                <span class="p-name">🍇 Nashik Vineyard</span><span class="p-desc">High P &amp; K orchard</span>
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
                <button type="submit" class="btn-primary" id="submitBtn">✨ Run AI Recommendation</button>
                <button type="button" class="btn-secondary" onclick="window.print()">🖨️ Print Report</button>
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
              <div style="font-size:2.4rem;">🌾</div>
              <h3>Ready to Analyze Soil</h3>
              <p>Click <strong>Run AI Recommendation</strong> or explore <strong>All 30 Crops Guide</strong> (including Sugarcane, Banana, Wheat &amp; Onion).</p>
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

    <!-- TAB 2: ALL 30 CROPS ENCYCLOPEDIA -->
    <div id="encyclopediaView" class="view-section">
      <section class="hero-banner">
        <div class="hero-copy">
          <div class="hero-pill">📚 30 Indian &amp; Global Crops</div>
          <h1>Complete Crop Encyclopedia</h1>
          <p>Search and filter all 22 ML-trained crops plus 8 major Maharashtra &amp; Indian crops (Sugarcane, Wheat, Soybean, Onion, Tomato, Groundnut, Jowar, Turmeric).</p>
        </div>
      </section>

      <div class="filter-bar">
        <input type="text" id="cropSearch" class="search-input" placeholder="Search crop (e.g., Sugarcane, Banana, Rice, Cotton, Onion)..." oninput="renderCrops()" />
        <select id="categoryFilter" class="filter-select" onchange="renderCrops()">
          <option value="ALL">All Categories</option>
          <option value="Cash Crop">Cash Crops (Sugarcane, Cotton)</option>
          <option value="Fruit">Fruits (Banana, Mango, Grapes...)</option>
          <option value="Cereal">Cereals (Rice, Wheat, Maize)</option>
          <option value="Pulse">Pulses</option>
          <option value="Vegetable">Vegetables (Onion, Tomato)</option>
          <option value="Oilseed">Oilseeds (Soybean, Groundnut)</option>
          <option value="Millet">Millets (Jowar)</option>
          <option value="Spice">Spices (Turmeric)</option>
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
              <div class="crop-title-wrap">
                <div class="crop-emoji">${c.icon || '🌱'}</div>
                <h3>${c.name}</h3>
              </div>
              <div class="badges-col">
                <span class="cat-pill">${c.category}</span>
                ${c.ml_trained ? '' : '<span class="guide-pill">Regional Guide</span>'}
              </div>
            </div>
            <p style="font-size:0.82rem;color:var(--text-secondary);margin:10px 0 12px;">${c.tip}</p>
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
      btn.textContent = 'Analyzing Soil...';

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
        document.getElementById('winnerName').textContent = `${data.details.icon || '🌱'} ${data.details.name || data.recommended_crop}`;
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
        btn.textContent = '✨ Run AI Recommendation';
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
            "name": prediction.title(), "icon": "🌱", "category": "Crop", "ml_trained": True,
            "season": "Regional", "water": "Moderate", "duration": "90–120 days", "soil": "Loamy",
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
