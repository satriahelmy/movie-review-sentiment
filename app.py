import streamlit as st
import pickle

# Load model & vectorizer
with open("sentiment_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# UI Streamlit
st.title("Sentiment Analysis (IMDB Reviews)")
st.write("Please insert the review in the textarea below")

# Input user
user_input = st.text_area("Review Movie:")

if user_input:
    X_new = vectorizer.transform([user_input])
    prediction = model.predict(X_new)[0]
    st.write(f"Sentiment: **{prediction.upper()}**")
