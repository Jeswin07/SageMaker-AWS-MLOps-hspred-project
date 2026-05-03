import sagemaker
from sagemaker.sklearn import SKLearnModel

# Replace with your IAM role ARN
role = "arn:aws:iam::850533204018:role/SageMakerExecutionRole"

print("Step 1: Script started")
# Create model
model = SKLearnModel(
    model_data="s3://sagemaker-demo-jkr/model.tar.gz",
    role=role,
    entry_point="inference.py",
    framework_version="1.2-1"
)

print("Step 2: Model object created")
# Deploy model
predictor = model.deploy(
    instance_type="ml.m5.large",
    initial_instance_count=1
)

print("Endpoint deployed successfully")