import os
import json
import pickle
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)


def model_fn(model_dir):
    model_path = os.path.join(model_dir, "model.pkl")
    logging.info(f"Loading model from {model_path}")

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    return model


def input_fn(request_body, request_content_type):
    if request_content_type == "application/json":
        data = json.loads(request_body)

        return np.array([[  
            data.get("MedInc", 0),
            data.get("HouseAge", 0),
            data.get("AveRooms", 0),
            data.get("AveBedrms", 0),
            data.get("Population", 0),
            data.get("AveOccup", 0),
            data.get("Latitude", 0),
            data.get("Longitude", 0)
        ]])
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")


def predict_fn(input_data, model):
    logging.info(f"Running prediction on {input_data}")
    return model.predict(input_data)


def output_fn(prediction, accept):
    return json.dumps({
        "prediction": prediction.tolist()
    }), "application/json"