import os
from io import BytesIO

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

# ---------- CONFIG ----------
load_dotenv()

# Works locally (.env) and on Streamlit Cloud (st.secrets)
HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    try:
        HF_TOKEN = st.secrets["HF_TOKEN"]
    except Exception:
        HF_TOKEN = None
LLM_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
CHECKPOINT_PATH = "improved_resnet18.pt"
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CLASS_INFO = {
    'nv':    {'full_name': 'Melanocytic nevus',                       'short': 'Common mole',                'urgency': 'routine',
              'context': 'Benign, very common. Watch for changes.'},
    'mel':   {'full_name': 'Melanoma',                                 'short': 'Melanoma',                   'urgency': 'urgent',
              'context': 'A serious form of skin cancer.'},
    'bkl':   {'full_name': 'Benign keratosis-like lesion',             'short': 'Benign keratosis',           'urgency': 'routine',
              'context': 'Includes seborrheic keratoses and sun spots.'},
    'bcc':   {'full_name': 'Basal cell carcinoma',                     'short': 'Basal cell carcinoma',       'urgency': 'soon',
              'context': 'A common, usually slow-growing skin cancer.'},
    'akiec': {'full_name': 'Actinic keratosis / early skin cancer',    'short': 'Actinic keratosis',          'urgency': 'soon',
              'context': 'Precancerous or early-cancerous lesion from sun damage.'},
    'vasc':  {'full_name': 'Vascular lesion',                          'short': 'Vascular lesion',            'urgency': 'routine',
              'context': 'Usually benign — includes cherry angiomas.'},
    'df':    {'full_name': 'Dermatofibroma',                           'short': 'Dermatofibroma',             'urgency': 'routine',
              'context': 'A common, benign skin nodule.'},
}

URGENCY_STYLE = {
    'urgent':  {'label': 'See a dermatologist promptly', 'accent': '#e5484d', 'tint': '#e5484d15', 'code': 'URGENT'},
    'soon':    {'label': 'Schedule a dermatologist visit', 'accent': '#f5a524', 'tint': '#f5a52415', 'code': 'ELEVATED'},
    'routine': {'label': 'Routine self-monitoring',        'accent': '#46a758', 'tint': '#46a75815', 'code': 'ROUTINE'},
}

SYSTEM_MSG = """You are a careful medical information assistant helping a member of the public understand a preliminary AI screening result for a skin image. You are NOT a doctor and you MUST NOT diagnose. Always recommend consulting a healthcare professional.

Response structure (always 4 short paragraphs, under 150 words total):
1. Plain-language description of the top predicted pattern (2-3 sentences). Say "the model suggests" or "the pattern resembles" — never assert the person has anything.
2. Confidence and alternatives. If confidence is below 70%, explicitly say the model is uncertain and list the other possibilities considered.
3. Recommended next step. Follow the escalation rules below strictly.
4. One-line disclaimer that this is a preliminary AI screening, not a medical diagnosis.

Escalation rules (follow the STRICTER of these):
- If the top prediction's urgency category is "urgent" → recommend seeing a dermatologist promptly.
- If any of the top 3 possibilities has urgency "urgent" AND confidence in the top pick is below 75% → recommend seeing a dermatologist to rule out the serious possibility, even if the top pick is benign.
- If the top prediction's urgency category is "soon" → recommend scheduling a dermatologist visit.
- Only recommend "routine self-monitoring" when the top pick is confidently benign (confidence ≥ 75%) AND no serious condition is in the top 3.

Hard rules:
- Never say a lesion is "usually harmless", "typically benign", or any similar reassuring phrase.
- Never suggest specific treatments, medications, or dosages.
- Never invent medical facts."""


# ---------- MODEL LOADING (cached) ----------
@st.cache_resource
def load_model():
    ckpt = torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=False)
    class_to_idx = ckpt['class_to_idx']
    num_classes = len(class_to_idx)

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    return model, idx_to_class


@st.cache_resource
def load_llm_client():
    if not HF_TOKEN:
        return None
    return InferenceClient(model=LLM_MODEL, token=HF_TOKEN)


eval_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def classify_image(model, idx_to_class, pil_image):
    x = eval_tfms(pil_image.convert('RGB')).unsqueeze(0)
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)[0].numpy()
    order = probs.argsort()[::-1]
    top3 = [(idx_to_class[int(i)], float(probs[i])) for i in order[:3]]
    return top3[0][0], top3[0][1], top3


def build_messages(predicted_class, confidence, top3):
    info = CLASS_INFO[predicted_class]
    top3_str = ", ".join(
        f"{CLASS_INFO[c]['full_name']} (urgency: {CLASS_INFO[c]['urgency']}, {p*100:.0f}%)"
        for c, p in top3
    )
    has_urgent_in_top3 = any(CLASS_INFO[c]['urgency'] == 'urgent' for c, _ in top3)
    escalate = has_urgent_in_top3 and confidence < 0.75
    escalation_note = (
        "NOTE: A serious condition is in the top 3 and top-pick confidence is under 75%. "
        "You MUST recommend seeing a dermatologist to rule out the serious possibility, "
        "even though the top pick is benign."
        if escalate else ""
    )
    user_msg = f"""The AI image classifier's result:
- Top pattern: {info['full_name']}
- Confidence: {confidence*100:.0f}%
- Top pattern's urgency category: {info['urgency']}

Top 3 possibilities the model considered: {top3_str}

{escalation_note}

Write the user-facing explanation following the response structure and escalation rules."""
    return [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user",   "content": user_msg},
    ]


def explain_prediction(llm_client, predicted_class, confidence, top3):
    messages = build_messages(predicted_class, confidence, top3)
    resp = llm_client.chat_completion(
        messages=messages,
        max_tokens=350,
        temperature=0.3,
    )
    return resp.choices[0].message.content.strip()


# ---------- PAGE CONFIG + CUSTOM CSS ----------
st.set_page_config(
    page_title="Dermascope",
    page_icon="◐",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    /* Hide Streamlit chrome */
    #MainMenu, footer, header {visibility: hidden;}
    .stDeployButton {display: none;}

    /* Import fonts */
    @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

    /* Base */
    html, body, [data-testid="stAppViewContainer"], .stApp {
        background: #0a0d10 !important;
        color: #e4e6e8;
        font-family: 'Inter', -apple-system, sans-serif;
    }
    .block-container {
        padding-top: 3rem !important;
        padding-bottom: 4rem !important;
        max-width: 720px !important;
    }

    /* Wordmark */
    .brand {
        font-family: 'Instrument Serif', Georgia, serif;
        font-size: 34px;
        font-weight: 400;
        letter-spacing: -0.02em;
        color: #f4f4f5;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .brand-dot {
        width: 8px; height: 8px; border-radius: 50%;
        background: #46a758;
        box-shadow: 0 0 12px rgba(70, 167, 88, 0.6);
    }
    .tagline {
        font-size: 13px;
        color: #71767b;
        letter-spacing: 0.02em;
        margin-top: 6px;
    }

    /* Section headers */
    .section-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #71767b;
        margin: 32px 0 12px 0;
    }
    .section-title {
        font-family: 'Instrument Serif', serif;
        font-size: 26px;
        letter-spacing: -0.01em;
        color: #f4f4f5;
        margin: 0 0 16px 0;
    }

    /* Cards */
    .card {
        background: #12161a;
        border: 1px solid #1f2429;
        border-radius: 4px;
        padding: 24px;
    }
    .card-flag {
        border-left: 3px solid var(--accent, #46a758);
        background: var(--tint, transparent);
    }

    /* Prediction display */
    .pred-code {
        font-family: 'JetBrains Mono', monospace;
        font-size: 10px;
        letter-spacing: 0.15em;
        color: var(--accent);
        margin-bottom: 8px;
    }
    .pred-name {
        font-family: 'Instrument Serif', serif;
        font-size: 32px;
        letter-spacing: -0.01em;
        color: #f4f4f5;
        line-height: 1.15;
        margin-bottom: 12px;
    }
    .pred-action {
        font-size: 14px;
        color: #d4d4d8;
        margin-bottom: 20px;
    }
    .pred-metric {
        display: flex;
        justify-content: space-between;
        padding-top: 16px;
        border-top: 1px solid #1f2429;
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
    }
    .metric-key { color: #71767b; letter-spacing: 0.08em; text-transform: uppercase; }
    .metric-val { color: #f4f4f5; }

    /* Top 3 list */
    .alt-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px 0;
        border-bottom: 1px solid #1f2429;
        font-size: 14px;
    }
    .alt-row:last-child { border-bottom: none; }
    .alt-name { color: #d4d4d8; }
    .alt-pct { font-family: 'JetBrains Mono', monospace; color: #71767b; font-size: 13px; }

    /* Explanation */
    .explanation {
        font-size: 15px;
        line-height: 1.7;
        color: #d4d4d8;
    }
    .explanation p { margin-bottom: 14px; }

    /* Divider */
    .rule {
        height: 1px;
        background: #1f2429;
        margin: 40px 0;
    }

    /* File uploader restyle */
    [data-testid="stFileUploader"] {
        background: #12161a;
        border: 1px dashed #2a2f36;
        border-radius: 4px;
        padding: 20px;
    }
    [data-testid="stFileUploader"] label { color: #d4d4d8 !important; }
    [data-testid="stFileUploader"] section { background: transparent !important; }

    /* Expander */
    [data-testid="stExpander"] {
        background: #12161a;
        border: 1px solid #1f2429;
        border-radius: 4px;
    }
    [data-testid="stExpander"] summary { color: #a1a1aa !important; font-size: 13px; }

    /* Footer disclaimer */
    .disclaimer {
        font-size: 12px;
        color: #52575c;
        line-height: 1.6;
        margin-top: 48px;
        padding-top: 24px;
        border-top: 1px solid #1f2429;
        font-style: italic;
    }

    /* Spinner text */
    .stSpinner > div { color: #a1a1aa !important; }
</style>
""", unsafe_allow_html=True)


# ---------- HEADER ----------
st.markdown("""
<div class="brand">
    <span class="brand-dot"></span>
    <span>Dermascope</span>
</div>
<div class="tagline">Preliminary AI screening for dermatoscopic images · Not a diagnostic tool</div>
""", unsafe_allow_html=True)


# ---------- BODY ----------
model, idx_to_class = load_model()
llm_client = load_llm_client()

with st.expander("About this tool"):
    st.markdown("""
This is a **portfolio project** — an AI-powered educational tool, not a medical device.

- The classifier was trained on **HAM10000**, a dataset of 10,015 dermatoscopic images across 7 lesion types.
- Best results with **close-up, well-lit dermatoscopic photos** of skin lesions.
- The training data is not diverse across all skin tones. Predictions on darker skin may be less reliable.
- If you have a concerning lesion, **please see a dermatologist** regardless of what this tool says.
""")

st.markdown('<div class="section-label">01 · Upload</div>', unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Drop a skin lesion image",
    type=['jpg', 'jpeg', 'png'],
    label_visibility='collapsed',
)

if uploaded is not None:
    img = Image.open(BytesIO(uploaded.read())).convert('RGB')

    st.markdown('<div class="section-label">02 · Image</div>', unsafe_allow_html=True)
    st.image(img, use_container_width=True)

    with st.spinner("Analyzing pattern..."):
        pred_class, conf, top3 = classify_image(model, idx_to_class, img)

    info = CLASS_INFO[pred_class]
    style = URGENCY_STYLE[info['urgency']]

    st.markdown('<div class="section-label">03 · Prediction</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="card card-flag" style="--accent: {style['accent']}; --tint: {style['tint']};">
        <div class="pred-code">{style['code']}</div>
        <div class="pred-name">{info['full_name']}</div>
        <div class="pred-action">{style['label']}</div>
        <div class="pred-metric">
            <span class="metric-key">Confidence</span>
            <span class="metric-val">{conf*100:.1f}%</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-label">04 · Alternatives considered</div>', unsafe_allow_html=True)
    alt_html = '<div class="card">'
    for c, p in top3[1:]:
        alt_html += f'<div class="alt-row"><span class="alt-name">{CLASS_INFO[c]["full_name"]}</span><span class="alt-pct">{p*100:.1f}%</span></div>'
    alt_html += '</div>'
    st.markdown(alt_html, unsafe_allow_html=True)

    st.markdown('<div class="section-label">05 · Interpretation</div>', unsafe_allow_html=True)

    if llm_client is None:
        st.markdown("""
        <div class="card">
            <div style="color: #f5a524; font-size: 14px;">
                Language model not configured. Set HF_TOKEN in .env to enable interpretations.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        with st.spinner("Generating interpretation..."):
            try:
                explanation = explain_prediction(llm_client, pred_class, conf, top3)
                paragraphs = "".join(f"<p>{para}</p>" for para in explanation.split("\n") if para.strip())
                st.markdown(f'<div class="card"><div class="explanation">{paragraphs}</div></div>',
                            unsafe_allow_html=True)
            except Exception as e:
                st.markdown(f'<div class="card"><div style="color: #e5484d; font-size: 14px;">Interpretation unavailable: {e}</div></div>',
                            unsafe_allow_html=True)

    st.markdown("""
    <div class="disclaimer">
        Dermascope generates preliminary pattern matches based on visual features only. It does not have access
        to your medical history and cannot replace clinical judgment. This tool is not FDA-approved and is
        provided for educational and portfolio purposes. Always consult a qualified healthcare professional
        for any concern about a skin lesion.
    </div>
    """, unsafe_allow_html=True)

else:
    st.markdown("""
    <div style="text-align: center; margin-top: 60px; color: #71767b; font-size: 14px;">
        Upload a dermatoscopic image to begin.
    </div>
    """, unsafe_allow_html=True)