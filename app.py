from fastapi import FastAPI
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

@app.get("/")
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
