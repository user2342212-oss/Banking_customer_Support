
import json
import joblib
import numpy as np
import streamlit as st
from pathlib import Path

BASE = Path(__file__).parent
DATA = BASE / "banking_chatbot_files"

model = joblib.load(DATA / "banking77_intent_model.joblib")
with open(DATA / "intent_mapping.json", encoding="utf-8") as f:
    id_to_intent = {int(k): v for k, v in json.load(f).items()}
with open(DATA / "response_templates.json", encoding="utf-8") as f:
    responses = json.load(f)

st.set_page_config(page_title="Banking Support Chatbot", page_icon="🏦", layout="centered")
st.title("🏦 Banking Customer Support Chatbot")
st.caption("AI-powered demonstration using NLP and machine learning")
st.warning("Demo only: do not enter account numbers, passwords, PINs, OTPs or other sensitive information. This chatbot cannot access accounts or perform transactions.")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I can help with general banking questions. What would you like to know?"}
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("details"):
            st.caption(message["details"])

query = st.chat_input("Type a general banking question...")
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    probabilities = model.predict_proba([query])[0]
    class_id = int(np.argmax(probabilities))
    confidence = float(probabilities[class_id])
    intent = id_to_intent[class_id]

    if confidence < 0.35:
        answer = ("I am not sufficiently confident about this enquiry. Please rephrase it "
                  "or contact your bank through its official support channel.")
    else:
        answer = responses.get(
            intent,
            "Please contact your bank through its verified support channel for assistance."
        )

    details = f"Predicted intent: {intent.replace('_', ' ')} | Confidence: {confidence:.1%}"
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "details": details}
    )
    with st.chat_message("assistant"):
        st.write(answer)
        st.caption(details)

if st.button("Clear conversation"):
    st.session_state.messages = []
    st.rerun()
