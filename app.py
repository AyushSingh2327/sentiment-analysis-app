import streamlit as st
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download necessary NLTK data
nltk.download('stopwords')
nltk.download('wordnet')

# Load the trained model and vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Text cleaning function
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_input(text):
    words = text.lower().split()
    words = [w for w in words if w.isalpha() and w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)

# Streamlit app UI
st.title("🎬 Movie Review Sentiment Analyzer")
st.write("Enter a movie review to predict its sentiment.")

user_input = st.text_input("📝 Your movie review:")

if st.button("🎯 Analyze"):
    if user_input.strip() == "":
        st.warning("Please enter a review.")
    else:
        cleaned_text = clean_input(user_input)
        transformed_input = vectorizer.transform([cleaned_text])
        prediction = model.predict(transformed_input)[0]

        if prediction == "positive":
            st.success("👍 Positive Review")
        elif prediction == "negative":
            st.error("👎 Negative Review")
        else:
            st.info("😐 Neutral Review")
