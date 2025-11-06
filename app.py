import streamlit as st
import joblib

# Load saved model and vectorizer
model = joblib.load('models/personality_model.pkl')
vectorizer = joblib.load('models/vectorizer.pkl')

st.set_page_config(page_title="Personality Predictor", page_icon="🧠")
st.title("🧠 Personality Prediction from Social Media Posts")
st.write("Enter your social media post or any text below to predict your personality type:")

# Input text area
user_input = st.text_area("Write something...")

# Predict button
if st.button("Predict Personality"):
    if user_input.strip():
        # Convert text to features
        features = vectorizer.transform([user_input])
        # Make prediction
        prediction = model.predict(features)[0]
        st.success(f"Predicted Personality Type: *{prediction}*")
    else:
        st.warning("⚠ Please enter some text to analyze.")
