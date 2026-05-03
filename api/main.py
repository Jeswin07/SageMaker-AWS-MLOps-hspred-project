from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

# Create app
app = FastAPI()

# Load model
model = pickle.load(open("model/model.pkl", "rb"))

# Define input schema (VERY IMPORTANT)
class HouseData(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float

# Root endpoint
@app.get("/")
def home():
    return {"message": "House Price Prediction API is running"}

# Prediction endpoint
@app.post("/predict")
def predict(data: HouseData):

    features = np.array([[
        data.MedInc,
        data.HouseAge,
        data.AveRooms,
        data.AveBedrms,
        data.Population,
        data.AveOccup,
        data.Latitude,
        data.Longitude
    ]])

    prediction = model.predict(features)

    return {
        "predicted_price": float(prediction[0])
    }