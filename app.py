# Import libraries
import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Title
st.title("🌱 Sustainable Crop Recommendation System")

# Description
st.write("""
This system predicts the most suitable sustainable crops based on soil and climate conditions.
Enter the values below and click 'Predict Crop'.
""")

# Input fields
N = st.number_input("Nitrogen (N)", min_value=0, max_value=140, value=90)
P = st.number_input("Phosphorus (P)", min_value=0, max_value=140, value=42)
K = st.number_input("Potassium (K)", min_value=0, max_value=200, value=43)
temperature = st.number_input("Temperature (°C)", min_value=0, max_value=50, value=20)
humidity = st.number_input("Humidity (%)", min_value=0, max_value=100, value=80)
ph = st.number_input("pH Level", min_value=0.0, max_value=14.0, value=6.5)
rainfall = st.number_input("Rainfall (mm)", min_value=0, max_value=500, value=200)

# Button for prediction
if st.button("Predict Crop"):
    # Load dataset
    data = pd.read_csv("Crop_recommendation.csv")
    
    # Preprocessing
    # Handle missing values
    numeric_cols = data.select_dtypes(include='number').columns
    data[numeric_cols] = data[numeric_cols].fillna(data[numeric_cols].mean())
    
    categorical_cols = data.select_dtypes(include='object').columns
    for col in categorical_cols:
        data[col] = data[col].fillna(data[col].mode()[0])
    
    # Remove duplicates
    data = data.drop_duplicates()
    
    # Encode target
    le = LabelEncoder()
    data['label'] = le.fit_transform(data['label'])
    
    # Split features and target
    X = data.drop('label', axis=1)
    y = data['label']
    
    # Train Random Forest model
    model = RandomForestClassifier()
    model.fit(X, y)
    
    # Prepare input for prediction
    sample = [[N, P, K, temperature, humidity, ph, rainfall]]
    prediction = model.predict(sample)
    
    # Show result
    st.success(f"🌾 Recommended Crop: {le.inverse_transform(prediction)[0]}")
