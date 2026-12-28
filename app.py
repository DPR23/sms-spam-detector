"""Step 4: a small web app.

Run:  streamlit run app.py
"""
from pathlib import Path

import streamlit as st

from step2_train import MODEL_PATH, verdict
from step3_predict import load_model, predict

st.title("SMS Spam Detector")

if not Path(MODEL_PATH).exists():
    st.error("No trained model yet. Run `python step2_train.py` first.")
    st.stop()

model = st.cache_resource(load_model)()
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
