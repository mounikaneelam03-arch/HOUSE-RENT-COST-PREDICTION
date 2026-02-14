import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os

# Load model and scaler
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = pickle.load(open(os.path.join(BASE_DIR, "house_price_model.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(BASE_DIR, "scaler.pkl"), "rb"))

# Load training data to get feature names after preprocessing
training_data = pd.read_csv(os.path.join(BASE_DIR, "Hyderabad_House_Data.csv"))

# Apply EXACT same preprocessing as training notebook
# Extract numeric from Area (e.g., "1800 sqft" -> 1800)
training_data['Area'] = training_data['Area'].astype(str).str.extract('(\d+)')[0]
training_data['Area'] = pd.to_numeric(training_data['Area'], errors='coerce')
training_data['Area'] = training_data['Area'].fillna(training_data['Area'].median())

# Convert Washrooms to numeric
training_data['Washrooms'] = pd.to_numeric(training_data['Washrooms'], errors='coerce')
training_data['Washrooms'] = training_data['Washrooms'].fillna(training_data['Washrooms'].median())

# Convert Tennants to numeric if it exists
if 'Tennants' in training_data.columns:
    training_data['Tennants'] = pd.to_numeric(training_data['Tennants'], errors='coerce')
    training_data['Tennants'] = training_data['Tennants'].fillna(training_data['Tennants'].median())

# Get feature names by applying same preprocessing as training
X_train = training_data.drop('Price', axis=1)
X_train_encoded = pd.get_dummies(X_train, drop_first=True)
feature_names = X_train_encoded.columns.tolist()

st.set_page_config(page_title="House Price Prediction", layout="centered")

st.title("🏠 House Price Prediction")

# =============================
# USER INPUTS
# =============================
area = st.number_input("Area (sqft)", value=1000, min_value=100, max_value=10000, step=100)
bedrooms = st.selectbox("Bedrooms", sorted(training_data['Bedrooms'].unique()))
washrooms = st.number_input("Washrooms", value=2, min_value=1, max_value=10, step=1)
furnishing = st.selectbox("Furnishing Status", sorted(training_data['Furnishing'].unique()))
if 'Tennants' in training_data.columns:
    tennants = st.selectbox("Tennants", sorted(training_data['Tennants'].unique().astype(int)))

# =============================
# CREATE INPUT DATAFRAME WITH SAME COLUMNS AS TRAINING DATA
# =============================
input_dict = {
    'Bedrooms': [bedrooms],
    'Washrooms': [washrooms],
    'Furnishing': [furnishing],
    'Area': [area]
}
if 'Tennants' in training_data.columns:
    input_dict['Tennants'] = [tennants]

input_df = pd.DataFrame(input_dict)

# =============================
# APPLY SAME PREPROCESSING AS TRAINING
# =============================
# One-hot encode (same as training)
input_encoded = pd.get_dummies(input_df, drop_first=True)

# Add missing columns with 0 values (for categories not selected)
for col in feature_names:
    if col not in input_encoded.columns:
        input_encoded[col] = 0

# Reorder columns to match training data
input_encoded = input_encoded[feature_names]

# =============================
# PREDICTION
# =============================
if st.button("🔮 Predict House Price", use_container_width=True):
    scaled_data = scaler.transform(input_encoded)
    prediction = model.predict(scaled_data)
    
    st.success(f"🏡 Predicted House Price: ₹ {prediction[0]:,.2f}")
    
    # Display prediction details
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Area (sqft)", f"{area:,.0f}")
    with col2:
        st.metric("Bedrooms", bedrooms)
    with col3:
        st.metric("Washrooms", f"{washrooms:.0f}")
    
    st.divider()
    st.info(f"💰 Based on the input features, your house is estimated to be worth **₹ {prediction[0]:,.2f}**")
