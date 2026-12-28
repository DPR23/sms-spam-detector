"""Step 4: a small web app.

Run:  streamlit run app.py
"""
from pathlib import Path

import streamlit as st

from step2_train import MODEL_PATH
from step3_predict import load_model, predict

st.title("SMS Spam Detector")

if not Path(MODEL_PATH).exists():
    st.error("No trained model yet. Run `python step2_train.py` first.")
    st.stop()

model = st.cache_resource(load_model)()
message = st.text_area("Paste a message", placeholder="Congratulations! You have won...")

if st.button("Check") and message.strip():
    probability, words = predict(model, message)
    if probability >= 0.5:
        st.error(f"Looks like spam (spam score {probability:.0%})")
    else:
        st.success(f"Looks normal (spam score {probability:.0%})")
    if words:
        st.write("Words that looked spammy: " + ", ".join(f"**{w}**" for w, _ in words))
