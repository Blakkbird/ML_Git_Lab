import pandas as pd
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("dataset.csv")

# Separate features and target
X = data[["Size"]]      # Feature
y = data["Price"]       # Target

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict for a new house size
new_data = pd.DataFrame({"Size": [1700]})
predicted_price = model.predict(new_data)

print("Predicted price for 1700 sq ft house:", predicted_price[0])