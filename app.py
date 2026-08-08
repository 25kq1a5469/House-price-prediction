import streamlit as st
import joblib
import pandas as pd

# Load trained model
model = joblib.load("models/house_price_model.pkl")

st.title("🏠 House Price Prediction")

st.write("Enter the house details below:")

# User Inputs
area = st.number_input("Area (sq ft)", min_value=500, max_value=20000, value=5000)
bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)
stories = st.number_input("Stories", min_value=1, max_value=5, value=2)

mainroad = st.selectbox("Main Road", ["Yes", "No"])
guestroom = st.selectbox("Guest Room", ["Yes", "No"])
basement = st.selectbox("Basement", ["Yes", "No"])
hotwaterheating = st.selectbox("Hot Water Heating", ["Yes", "No"])
airconditioning = st.selectbox("Air Conditioning", ["Yes", "No"])

parking = st.number_input("Parking Spaces", min_value=0, max_value=5, value=1)

prefarea = st.selectbox("Preferred Area", ["Yes", "No"])

furnishing = st.selectbox(
    "Furnishing Status",
    ["Furnished", "Semi-Furnished", "Unfurnished"]
)

# Convert inputs
mainroad = 1 if mainroad == "Yes" else 0
guestroom = 1 if guestroom == "Yes" else 0
basement = 1 if basement == "Yes" else 0
hotwaterheating = 1 if hotwaterheating == "Yes" else 0
airconditioning = 1 if airconditioning == "Yes" else 0
prefarea = 1 if prefarea == "Yes" else 0

furnishing_dict = {
    "Furnished": 2,
    "Semi-Furnished": 1,
    "Unfurnished": 0
}

furnishing = furnishing_dict[furnishing]

# Predict button
if st.button("Predict House Price"):

    input_data = pd.DataFrame([[
        area,
        bedrooms,
        bathrooms,
        stories,
        mainroad,
        guestroom,
        basement,
        hotwaterheating,
        airconditioning,
        parking,
        prefarea,
        furnishing
    ]], columns=[
        "area",
        "bedrooms",
        "bathrooms",
        "stories",
        "mainroad",
        "guestroom",
        "basement",
        "hotwaterheating",
        "airconditioning",
        "parking",
        "prefarea",
        "furnishingstatus"
    ])

    prediction = model.predict(input_data)

    st.success(f"Predicted House Price: ₹ {prediction[0]:,.2f}")