import streamlit as st
from pathlib import Path
import joblib

MODEL_PATH = Path("artifacts/phishing_model.joblib")

st.set_page_config(page_title="AI Cybercrime Detection", page_icon="🛡️", layout="centered")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

st.title("🛡️ AI Cybercrime Detection")
st.subheader("Phishing and spam message checker")
st.write(
    "Paste a message to estimate whether it resembles spam/phishing messages "
    "in the training dataset."
)

model = load_model()

if model is None:
    st.warning("The model has not been trained yet. Follow the README to train it first.")
    st.stop()

message = st.text_area(
    "Message to check",
    placeholder="Example: Congratulations! You won a prize. Click this link to claim it.",
    height=150,
)

if st.button("Analyze message", type="primary"):
    if not message.strip():
        st.error("Please enter a message first.")
    else:
        prediction = model.predict([message])[0]
        probabilities = model.predict_proba([message])[0]
        classes = list(model.classes_)
        spam_index = classes.index("spam")
        spam_score = float(probabilities[spam_index])

        st.metric("Estimated spam-like score", f"{spam_score:.1%}")

        if prediction == "spam":
            st.error("⚠️ This message resembles spam/phishing examples.")
        else:
            st.success("This message resembles legitimate examples in the dataset.")

        st.caption(
            "This is a machine-learning estimate, not proof that a message is safe "
            "or malicious. Do not click unexpected links or share passwords, OTPs, "
            "or banking details based only on this result."
        )

with st.expander("Example messages"):
    st.write("Spam-like example: “Congratulations! You have won a prize. Claim now.”")
    st.write("Legitimate-style example: “Hi, are we still meeting at 5 pm today?”")
