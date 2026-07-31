import streamlit as st
import pickle
import nltk
import string

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# NLTK Downloads
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("punkt_tab")

ps = PorterStemmer()

# Load Saved Model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Text Preprocessing Function
def transform_text(text):
    text = text.lower()

    text = nltk.word_tokenize(text)

    y = []

    for word in text:
        if word.isalnum():
            y.append(word)

    text = y[:]
    y.clear()

    for word in text:
        if word not in stopwords.words("english") and word not in string.punctuation:
            y.append(word)

    text = y[:]
    y.clear()

    for word in text:
        y.append(ps.stem(word))

    return " ".join(y)

# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(
    page_title="Spam Email Classifier",
    page_icon="📧"
)

st.title("📧 Spam Email Classifier")

st.write("Enter an Email or SMS below to check whether it is Spam or Not Spam.")

input_sms = st.text_area("Enter Message")

if st.button("Predict"):

    transformed_sms = transform_text(input_sms)

    vector_input = vectorizer.transform([transformed_sms])

    result = model.predict(vector_input)[0]

    if result == 1:
        st.error("🚨 Spam Message")
    else:
        st.success("✅ Not Spam")