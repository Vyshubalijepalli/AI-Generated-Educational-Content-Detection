import streamlit as st
import joblib

# Load models
text_model = joblib.load("models/text_model.pkl")
text_vectorizer = joblib.load("models/text_vectorizer.pkl")

code_model = joblib.load("models/code_model.pkl")
code_vectorizer = joblib.load("models/code_vectorizer.pkl")


def predict_text(user_input):
    vec = text_vectorizer.transform([user_input])
    prob_ai = text_model.predict_proba(vec)[0][1]
    prob_human = 1 - prob_ai
    return prob_ai, prob_human


def predict_code(user_input):
    vec = code_vectorizer.transform([user_input])
    prob_ai = code_model.predict_proba(vec)[0][1]
    prob_human = 1 - prob_ai
    return prob_ai, prob_human


# ---------------- UI ----------------
st.set_page_config(page_title="AI vs Human Detector", page_icon="🧠", layout="centered")

st.title("🧠 AI vs Human Content Detector")
st.write("Detect whether the input is AI-generated or Human-written with percentage scores.")

option = st.selectbox("Select Input Type:", ["Text", "Python Code"])

user_input = st.text_area("Paste your content here:", height=200)

if st.button("Check Result"):
    if user_input.strip() == "":
        st.warning("Enter something first.")
    else:
        if option == "Text":
            ai, human = predict_text(user_input)
        else:
            ai, human = predict_code(user_input)

        st.subheader("📊 Prediction Result")
        st.write(f"🤖 AI Generated: **{ai*100:.2f}%**")
        st.write(f"👤 Human Written: **{human*100:.2f}%**")

        st.progress(float(ai))

        if ai > human:
            st.error("🤖 Final Output: AI Generated")
        else:
            st.success("👤 Final Output: Human Written")