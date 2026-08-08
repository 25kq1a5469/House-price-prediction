import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
data = pd.read_csv("data/Housing.csv")   # Change filename if needed

# Display first 5 rows
print(data.head())

# Display dataset information
print(data.info())

# Display summary statistics
print(data.describe())

# Display column names
print(data.columns)

# Check missing values
print(data.isnull().sum())

# ---------------------------------------
# Convert text columns to numbers
# ---------------------------------------

yes_no_columns = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea"
]

for column in yes_no_columns:
    data[column] = data[column].map({"yes": 1, "no": 0})

data["furnishingstatus"] = data["furnishingstatus"].map({
    "furnished": 2,
    "semi-furnished": 1,
    "unfurnished": 0
})

# Display the updated dataset
print(data.head())



# ---------------------------------------
# STEP 5: Split features and target
# ---------------------------------------

X = data.drop("price", axis=1)
y = data["price"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# ---------------------------------------
# STEP 6: Train the Linear Regression Model
# ---------------------------------------

model = LinearRegression()

model.fit(X_train, y_train)

print("Model trained successfully!")
# ---------------------------------------
# STEP 7: Make Predictions
# ---------------------------------------

y_pred = model.predict(X_test)

print("First 5 Predictions:")
print(y_pred[:5])

print("First 5 Actual Prices:")
print(y_test.head().values)
# ---------------------------------------
# STEP 8: Evaluate the Model
# ---------------------------------------

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)
# ---------------------------------------
# STEP 9: Save the Trained Model
# ---------------------------------------

joblib.dump(model, "models/house_price_model.pkl")

print("Model saved successfully!")