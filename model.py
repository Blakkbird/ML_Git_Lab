import pandas as pd
from sklearn.tree import DecisionTreeRegressor

# Load dataset
data = pd.read_csv("dataset.csv")

# Separate features and target
X = data[["Size"]]
y = data["Price"]

# Create Decision Tree model
model = DecisionTreeRegressor()

# Train model
model.fit(X, y)

# Predict for a new house size
new_data = pd.DataFrame({"Size": [1700]})
predicted_price = model.predict(new_data)

print("Predicted price using Decision Tree:", predicted_price[0])