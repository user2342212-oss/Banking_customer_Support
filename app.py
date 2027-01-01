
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


st.set_page_config(
    page_title="Banking Support Chatbot",
    page_icon="🏦",
    layout="centered"
)


# ==================================================
# COLOURFUL INTERFACE DESIGN - CSS ONLY
# ==================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(
        135deg,
        #eef2ff 0%,
        #f5f3ff 50%,
        #e0f2fe 100%
    );
}

/* Main content width */
.block-container {
    max-width: 900px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Gradient header */
.main-header {
    background: linear-gradient(
        120deg,
        #172554,
        #4f46e5,
        #7c3aed
    );
    padding: 30px;
    border-radius: 20px;
    color: white;
    text-align: center;
    box-shadow: 0 8px 25px rgba(49, 46, 129, 0.25);
    margin-bottom: 25px;
}

.main-header h1 {
    color: white !important;
    font-size: 32px !important;
    font-weight: 800 !important;
    margin-bottom: 10px;
}

.main-header p {
    color: #e0e7ff !important;
    font-size: 15px;
}

/* Welcome information card */
.info-card {
    background: white;
    border-left: 5px solid #6366f1;
    padding: 16px;
    border-radius: 12px;
    margin: 15px 0;
    box-shadow: 0 3px 12px rgba(30, 41, 59, 0.08);
    color: #334155;
}

/* Warning message */
[data-testid="stAlert"] {
    background-color: #fef3c7;
    border-radius: 12px;
}

/* Chat message cards */
[data-testid="stChatMessage"] {
    background: white;
    border: 1px solid #c7d2fe;
    border-radius: 15px;
    padding: 15px;
    margin-bottom: 12px;
    box-shadow: 0 3px 10px rgba(49, 46, 129, 0.07);
}

/* Chat input */
[data-testid="stChatInput"] {
    background: white;
    border: 2px solid #818cf8;
    border-radius: 14px;
}

/* Chat input focus */
[data-testid="stChatInput"]:focus-within {
    border-color: #6d28d9;
    box-shadow: 0 0 8px rgba(109, 40, 217, 0.2);
}

/* Buttons */
.stButton > button {
    background: linear-gradient(
        110deg,
        #4f46e5,
        #7c3aed
    );
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 10px 18px;
    transition: 0.2s ease;
}

/* Button hover */
.stButton > button:hover {
    background: linear-gradient(
        110deg,
        #3730a3,
        #6d28d9
    );
    color: white;
    border: none;
}

/* Divider */
hr {
    border-color: #c7d2fe;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# ORIGINAL CHATBOT INTERFACE
# ==================================================

st.markdown("""
<div class="main-header">
    <h1>🏦 Smart Banking Assistant</h1>
    <p>AI-Powered Customer Support Chatbot</p>
    <p>
        Natural Language Processing |
        TF-IDF |
        Logistic Regression
    </p>
</div>

<div class="info-card">
    <b>✨ Welcome to Smart Banking Support!</b><br>
    Ask questions about card services, payments,
    money transfers, cash withdrawals and general
    banking enquiries.
</div>
""", unsafe_allow_html=True)


st.warning(
    "🔒 Demonstration only: do not enter account numbers, "
    "passwords, PINs, OTPs or other sensitive information. "
    "This chatbot cannot access accounts or perform transactions."
)


# ==================================================
# ORIGINAL SESSION STATE FUNCTION
# ==================================================

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I can help with general banking questions. What would you like to know?"
        }
    ]


# ==================================================
# ORIGINAL CHAT HISTORY DISPLAY
# ==================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])

        if message.get("details"):
            st.caption(message["details"])


# ==================================================
# ORIGINAL CUSTOMER QUERY INPUT
# ==================================================

query = st.chat_input("💬 Type a general banking question...")


if query:

    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.write(query)


    # ORIGINAL MACHINE LEARNING PREDICTION
    probabilities = model.predict_proba([query])[0]

    class_id = int(np.argmax(probabilities))

    confidence = float(probabilities[class_id])

    intent = id_to_intent[class_id]


    # ORIGINAL RESPONSE GENERATION LOGIC
    if confidence < 0.35:

        answer = (
            "I am not sufficiently confident about this enquiry. "
            "Please rephrase it or contact your bank through "
            "its official support channel."
        )

    else:

        answer = responses.get(
            intent,
            "Please contact your bank through its verified "
            "support channel for assistance."
        )


    # ORIGINAL CONFIDENCE AND INTENT DETAILS
    details = (
        f"Predicted intent: {intent.replace('_', ' ')} "
        f"| Confidence: {confidence:.1%}"
    )


    # ORIGINAL MESSAGE STORAGE
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "details": details
        }
    )


    # ORIGINAL CHATBOT RESPONSE DISPLAY
    with st.chat_message("assistant"):

        st.write(answer)

        st.caption(details)


# ==================================================
# ORIGINAL CLEAR CONVERSATION FUNCTION
# ==================================================

if st.button("🗑️ Clear conversation"):

    st.session_state.messages = []

    st.rerun()


# ==================================================
# FOOTER - VISUAL DESIGN ONLY
# ==================================================

st.markdown("""
<div class="footer">
    <b>Smart Banking Assistant</b><br>
    Developed using Python, NLP, TF-IDF,
    Logistic Regression and Streamlit<br>
    AI-Based Banking Customer Support Prototype | 2027
</div>
""", unsafe_allow_html=True)
