"""Step 4: a small web app.

Run:  streamlit run app.py
"""
from pathlib import Path

import streamlit as st

from step2_train import MODEL_PATH, train_final_model, verdict
from step3_predict import load_model, predict

st.set_page_config(page_title="SMS Spam Detector")


# cache_resource keeps the model in memory, so this runs once, not on every click.
@st.cache_resource(show_spinner="Getting the model ready. This takes a few seconds the first time.")
def get_model():
    if Path(MODEL_PATH).exists():
        return load_model()
    # A new server has no model.joblib, because it is not stored on GitHub.
    return train_final_model()


st.title("SMS Spam Detector")
st.write("Paste a text message to see whether it looks like a scam.")
st.caption(
    "Remove OTPs, names and account numbers first. This app does not save what you paste. "
    "It is a learning project and makes mistakes, so don't rely on it alone."
)

model = get_model()
message = st.text_area("Paste a message", placeholder="Congratulations! You have won...")

if st.button("Check") and message.strip():
    probability, words = predict(model, message)
    answer = verdict(probability)
    if answer == "spam":
        st.error(f"Looks like spam (spam score {probability:.0%})")
    elif answer == "normal":
        st.success(f"Looks normal (spam score {probability:.0%})")
    else:
        st.warning(
            f"Not sure (spam score {probability:.0%}). Don't tap links or call numbers in it. "
            "Check in the company's official app or website instead."
        )
    if words and answer != "normal":
        st.write("Words that looked spammy: " + ", ".join(f"**{w}**" for w, _ in words))
