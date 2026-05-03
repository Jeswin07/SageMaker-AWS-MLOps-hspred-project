from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import boto3
import json
from typing import List
import os
ENDPOINT_NAME = os.getenv("ENDPOINT_NAME")

# -----------------------------
# Pydantic Request Model
# -----------------------------
class HouseRequest(BaseModel):
    MedInc: float = Field(..., example=3.5)
    HouseAge: float = Field(..., example=20)
    AveRooms: float = Field(..., example=5)
    AveBedrms: float = Field(..., example=1)
    Population: float = Field(..., example=800)
    AveOccup: float = Field(..., example=3)
    Latitude: float = Field(..., example=34)
    Longitude: float = Field(..., example=-118)


# -----------------------------
# Pydantic Response Model
# -----------------------------
class PredictionResponse(BaseModel):
    prediction: List[float]


# -----------------------------
# App Setup
# -----------------------------
app = FastAPI(title="House Price Prediction API")

runtime = boto3.client("sagemaker-runtime", region_name="eu-north-1")

ENDPOINT_NAME = "sagemaker-scikit-learn-2026-05-02-18-31-50-407"


# -----------------------------
# Routes
# -----------------------------
@app.get("/")
def home():
    return {"message": "ML API is running 🚀"}


@app.post("/predict", response_model=PredictionResponse)
def predict(data: HouseRequest):
    try:
        response = runtime.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType="application/json",
            Body=data.model_dump_json()
        )

        result = json.loads(response["Body"].read().decode())

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))