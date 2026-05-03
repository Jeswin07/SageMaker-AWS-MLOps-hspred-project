import boto3
import json

runtime = boto3.client("sagemaker-runtime", region_name="eu-north-1")

endpoint_name = "sagemaker-scikit-learn-2026-05-01-22-49-25-559"

payload = {
    "MedInc": 3.5,
    "HouseAge": 20,
    "AveRooms": 5,
    "AveBedrms": 1,
    "Population": 800,
    "AveOccup": 3,
    "Latitude": 34,
    "Longitude": -118
}

response = runtime.invoke_endpoint(
    EndpointName=endpoint_name,
    ContentType="application/json",
    Body=json.dumps(payload)
)

print(response["Body"].read().decode())