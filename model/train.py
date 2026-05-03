import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Load CSV
df = pd.read_csv("housing.csv")

# Split features and target
X = df.drop("price", axis=1)
y = df["price"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved as model.pkl")