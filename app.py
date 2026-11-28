import streamlit as st
from transformers import pipeline

# ====== CHANGE THIS to your Hugging Face model repo ======
MODEL_ID = "Khadija-svg/fake-review-distilbert"
MAX_LEN = 128

st.set_page_config(page_title="Fake Review Detector", page_icon="🕵️", layout="centered")

@st.cache_resource(show_spinner="Loading model from Hugging Face...")
def load_model():
    return pipeline("text-classification", model=MODEL_ID, truncation=True, max_length=MAX_LEN)

clf = load_model()

st.title("🕵️ AI-Based Fake Product Review Detector")
st.write("Paste a product review. The model (fine-tuned DistilBERT) predicts whether it is "
         "**Genuine** (written by a human) or **Fake** (computer-generated).")

examples = {
    "Example 1 (generic praise)": "Great product, works as described. Very happy with my purchase. Highly recommend to everyone!",
    "Example 2 (detailed human style)": "I bought this for my son's birthday but the zipper broke after two weeks. Customer service replaced it, though, and the new one has been fine so far.",
}
choice = st.selectbox("Try an example (optional)", ["-- write my own --"] + list(examples.keys()))
default_text = examples.get(choice, "")
review = st.text_area("Review text", value=default_text, height=160, placeholder="Type or paste a review here...")

if st.button("Analyze review", type="primary"):
    if len(review.strip()) < 10:
        st.warning("Please enter a longer review (at least 10 characters).")
    else:
        with st.spinner("Analyzing..."):
            out = clf(review)[0]
        label, score = out["label"], out["score"]
        if label.lower().startswith("fake"):
            st.error(f"🚩 Prediction: FAKE (computer-generated) — confidence {score:.1%}")
        else:
            st.success(f"✅ Prediction: GENUINE (human-written) — confidence {score:.1%}")
        st.progress(float(score))

st.caption("Trained on the Fake Reviews Dataset (Salminen et al., 2022). The model detects "
           "computer-generated reviews and can make mistakes on other styles of fake reviews.")
