# ===============================
# SMS Spam Detection - Streamlit App
# ===============================

import streamlit as st
import pandas as pd
import string
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# ✅ Must be the first Streamlit command
st.set_page_config(page_title="SMS Spam Detection", page_icon="📩", layout="centered")

# ===============================
# Text Cleaning Function
# ===============================
def clean_text(text):
    text = text.lower()
    text = re.sub(f'[{string.punctuation}]', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ===============================
# Load and Prepare Data
# ===============================
@st.cache_data
def load_data():
    df = pd.read_csv('spam.csv', encoding='latin-1')[['v1', 'v2']]
    df.columns = ['label', 'message']
    df['cleaned'] = df['message'].apply(clean_text)
    return df

df = load_data()

# Split and Train Model
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned'], df['label'], test_size=0.2, random_state=42
)

vectorizer = CountVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# ===============================
# Streamlit Interface
# ===============================
st.title("📩 SMS Spam Detection App")
st.write("Detect whether a message is **Spam** or **Not Spam (Ham)** using NLP and Naive Bayes.")

# User Input
user_input = st.text_area("✉️ Enter an SMS message below:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a message first!")
    else:
        cleaned_msg = clean_text(user_input)
        msg_vec = vectorizer.transform([cleaned_msg])
        prediction = model.predict(msg_vec)[0]

        if prediction == "spam":
            st.error("🚫 This message is **SPAM**!")
        else:
            st.success("✅ This message is **NOT SPAM (HAM)**!")

st.markdown("---")
st.caption("Built with ❤️ using Streamlit and Scikit-learn")
