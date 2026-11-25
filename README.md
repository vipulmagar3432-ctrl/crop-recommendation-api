# AI Crop Recommendation System (FastAPI + n8n)

## Quick Deploy on Render (Free)
1. Upload all files in this folder to a new GitHub repository.
2. Go to https://render.com -> **New +** -> **Web Service** -> connect your repo.
3. Set:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
   - **Instance Type:** Free
4. Click **Deploy Web Service**.
5. Copy your Render URL and add `/predict` at the end (e.g., `https://your-app.onrender.com/predict`).
6. Paste that URL into the **Call ML Model API** node in n8n and test!
