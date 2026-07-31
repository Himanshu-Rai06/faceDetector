"""
Affection Index — A Data-Driven Approach to a Single-Subject Relationship
Live webcam face recognition + relationship analytics, single-page layout.

Deploy: streamlit run app.py
Requires: streamlit, streamlit-webrtc, av, facenet-pytorch, torch, opencv-python-headless,
          scikit-learn, plotly, pandas, numpy, pillow

Expected files in the same directory:
  - love_classifier.pkl   (dict with keys "svm" and "label_encoder")
  - weekly_data_with_model.csv
"""

import streamlit as st
import numpy as np
import pandas as pd
import pickle
import torch
import av
import cv2
from PIL import Image
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
from facenet_pytorch import MTCNN, InceptionResnetV1
import plotly.graph_objects as go

# ============================================================
# Page config
# ============================================================
st.set_page_config(
    page_title="Affection Index",
    page_icon=None,
    layout="wide",
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONFIDENCE_THRESHOLD = 0.6

# ============================================================
# SVG icon helper (inline, currentColor so it matches theme)
# ============================================================
ICONS = {
    "camera": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>',
    "chart": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    "grid": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/></svg>',
    "info": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>',
    "flask": '<svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M9 3h6M10 3v6l-6 9a2 2 0 0 0 2 3h12a2 2 0 0 0 2-3l-6-9V3"/></svg>',
}

def icon_heading(icon_key, text, size="1.4rem"):
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:10px;margin-top:2.2rem;margin-bottom:0.6rem;">'
        f'<span style="color:#9A4B54;">{ICONS[icon_key]}</span>'
        f'<span style="font-size:{size};font-weight:600;letter-spacing:-0.01em;color:#2B2B2B;">{text}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

# ============================================================
# Global CSS — typography, spacing, card styling
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600;8..60,700&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
h1, h2, h3 {
    font-family: 'Source Serif 4', serif;
}
.block-container {
    max-width: 880px;
    padding-top: 2.5rem;
    padding-bottom: 4rem;
}
.affection-title {
    font-family: 'Source Serif 4', serif;
    font-size: 2.6rem;
    font-weight: 700;
    color: #1F1F1F;
    letter-spacing: -0.02em;
    margin-bottom: 0.1rem;
}
.affection-subtitle {
    font-size: 1.02rem;
    color: #6B6B6B;
    margin-bottom: 1.8rem;
    font-weight: 400;
}
.affection-divider {
    border: none;
    border-top: 1px solid #E4E0DC;
    margin: 2.4rem 0 1.6rem 0;
}
.metric-card {
    background: #FAF8F6;
    border: 1px solid #E9E4DF;
    border-radius: 10px;
    padding: 1.1rem 1.3rem;
    text-align: left;
}
.metric-label {
    font-size: 0.78rem;
    color: #8A8A8A;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.3rem;
}
.metric-value {
    font-size: 1.6rem;
    font-weight: 600;
    color: #2B2B2B;
    font-family: 'Source Serif 4', serif;
}
.note-box {
    background: #FBF9F7;
    border-left: 3px solid #C99A9F;
    padding: 0.7rem 1rem;
    font-size: 0.88rem;
    color: #5A5A5A;
    border-radius: 4px;
    margin: 0.8rem 0 1.2rem 0;
}
.footer-note {
    text-align: center;
    color: #A5A5A5;
    font-size: 0.82rem;
    margin-top: 3rem;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# Cached model loading
# ============================================================
@st.cache_resource
def load_models():
    mtcnn = MTCNN(image_size=160, margin=20, keep_all=True, post_process=False, device=DEVICE)
    facenet = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)
    with open("love_classifier.pkl", "rb") as f:
        pipeline = pickle.load(f)
    return mtcnn, facenet, pipeline["svm"], pipeline["label_encoder"]

mtcnn_detector, facenet_model, svm_clf, label_encoder = load_models()

@st.cache_data
def load_weekly_data():
    return pd.read_csv("weekly_data_with_model.csv", parse_dates=["date"])

try:
    weekly_df = load_weekly_data()
    DATA_AVAILABLE = True
except FileNotFoundError:
    DATA_AVAILABLE = False


# ============================================================
# Recognition logic
# ============================================================
def recognize_faces(frame_bgr):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(frame_rgb)
    boxes, _ = mtcnn_detector.detect(img_pil)
    results = []
    if boxes is None:
        return results
    face_tensors = mtcnn_detector.extract(img_pil, boxes, save_path=None)
    if face_tensors is None:
        return results
    for box, face_tensor in zip(boxes, face_tensors):
        face_tensor = face_tensor.unsqueeze(0).to(DEVICE)
        face_tensor = (face_tensor / 255.0 - 0.5) / 0.5
        with torch.no_grad():
            emb = facenet_model(face_tensor).cpu().numpy()
        probs = svm_clf.predict_proba(emb)[0]
        pred_idx = np.argmax(probs)
        pred_label = label_encoder.inverse_transform([pred_idx])[0]
        confidence = probs[pred_idx]
        results.append((box, pred_label, confidence))
    return results

LABEL_STYLE = {
    "bithika": {"color": (60, 60, 210), "display": "BITHIKA", "thickness": 4},
    "himanshu": {"color": (120, 160, 90), "display": "Himanshu", "thickness": 2},
    "unknown": {"color": (180, 180, 90), "display": "Unknown", "thickness": 2},
}

def draw_overlay(frame_bgr, detections):
    for (box, label, conf) in detections:
        x1, y1, x2, y2 = [int(v) for v in box]
        style = LABEL_STYLE.get(label, LABEL_STYLE["unknown"])
        if conf < CONFIDENCE_THRESHOLD:
            style = LABEL_STYLE["unknown"]
            text = f"Unknown ({conf*100:.0f}%)"
        else:
            text = f"{style['display']} ({conf*100:.0f}%)"
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), style["color"], style["thickness"])
        cv2.putText(frame_bgr, text, (x1, max(y1 - 10, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, style["color"], 2)
    return frame_bgr

class RecognitionProcessor(VideoProcessorBase):
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        detections = recognize_faces(img)
        img = draw_overlay(img, detections)
        return av.VideoFrame.from_ndarray(img, format="bgr24")


# ============================================================
# HEADER
# ============================================================
st.markdown('<div class="affection-title">Affection Index</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="affection-subtitle">A data-driven approach to a single-subject relationship — '
    'live recognition module and statistical summary.</div>',
    unsafe_allow_html=True,
)

if DATA_AVAILABLE:
    latest = weekly_df.iloc[-1]
    first = weekly_df.iloc[0]
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Current L(t)</div>'
                     f'<div class="metric-value">{latest["L"]:.2f} / 10</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Since September</div>'
                     f'<div class="metric-value">+{latest["L"] - first["L"]:.2f}</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Weeks Tracked</div>'
                     f'<div class="metric-value">{len(weekly_df)}</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Trend Significance</div>'
                     f'<div class="metric-value">p &lt; 0.001</div></div>', unsafe_allow_html=True)

st.markdown('<hr class="affection-divider">', unsafe_allow_html=True)

# ============================================================
# SECTION 1 — Live Recognition
# ============================================================
icon_heading("camera", "Live Recognition")
st.write(
    "Identifies subjects in real time using a FaceNet embedding model, fine-tuned via SVM "
    "classification. Camera access is required for this section."
)

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

webrtc_streamer(
    key="affection-recognition",
    video_processor_factory=RecognitionProcessor,
    rtc_configuration=RTC_CONFIGURATION,
    media_stream_constraints={"video": True, "audio": False},
)

st.markdown(
    f'<div class="note-box">Confidence threshold: {CONFIDENCE_THRESHOLD*100:.0f}%. '
    f'Detections below this threshold are labeled "Unknown."</div>',
    unsafe_allow_html=True,
)

st.markdown('<hr class="affection-divider">', unsafe_allow_html=True)

# ============================================================
# SECTION 2 — Affection Function
# ============================================================
icon_heading("chart", "Affection Function — L(t)")
st.write(
    "Modeled affection over time, combining steady weekly growth with a structural increase "
    "at the point the relationship became official."
)

if DATA_AVAILABLE:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=weekly_df["date"], y=weekly_df["L"], mode="lines", name="L(t)",
        line=dict(color="#9A4B54", width=2.5),
    ))
    fig.add_vline(x=pd.Timestamp("2025-11-01"), line_dash="dot", line_color="#A5A5A5")
    fig.add_annotation(
        x=pd.Timestamp("2025-11-01"), y=6.3, text="Relationship official",
        showarrow=False, font=dict(size=11, color="#8A8A8A"), xshift=60,
    )
    fig.update_layout(
        xaxis_title=None, yaxis_title="L(t)",
        yaxis_range=[0, 10.5],
        template="plotly_white",
        height=420,
        margin=dict(l=10, r=10, t=10, b=10),
        font=dict(family="Inter, sans-serif", size=12, color="#3A3A3A"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="#EDEAE6")
    st.plotly_chart(fig, width='stretch', config={"displayModeBar": False})
else:
    st.markdown('<div class="note-box">weekly_data_with_model.csv not found in the app directory.</div>',
                unsafe_allow_html=True)

st.markdown('<hr class="affection-divider">', unsafe_allow_html=True)

# ============================================================
# SECTION 3 — Factor Analysis
# ============================================================
icon_heading("grid", "Factor Contribution")
st.write(
    "Relative contribution of each tracked variable to the composite Affection Index, "
    "as of the most recent week."
)

if DATA_AVAILABLE:
    weights = {"CFI": 0.15, "PAD": 0.25, "CDS": 0.10, "TID": 0.25, "HumorAmplitude": 0.25}
    delta = 0.15
    final = weekly_df.iloc[-1]
    label_map = {
        "CFI": "Communication Frequency",
        "PAD": "Physical Affection Desire",
        "CDS": "Culinary Devotion",
        "TID": "Temporal Investment Desire",
        "HumorAmplitude": "Humor Amplitude",
    }
    contributions = {label_map[k]: weights[k] * final[k] for k in weights}
    contributions["Financial Constraint (drag)"] = -delta * final["FCP"]

    labels = list(contributions.keys())
    values = list(contributions.values())
    colors = ["#7C97A8" if v >= 0 else "#C97A7A" for v in values]

    fig2 = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker_color=colors,
        text=[f"{v:.2f}" for v in values], textposition="outside",
        textfont=dict(size=11, color="#5A5A5A"),
    ))
    fig2.update_layout(
        xaxis_title="Contribution",
        template="plotly_white",
        height=380,
        margin=dict(l=10, r=30, t=10, b=10),
        font=dict(family="Inter, sans-serif", size=12, color="#3A3A3A"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    fig2.update_xaxes(showgrid=True, gridcolor="#EDEAE6", zeroline=True, zerolinecolor="#C9C4BF")
    fig2.update_yaxes(showgrid=False)
    st.plotly_chart(fig2, width='stretch', config={"displayModeBar": False})
else:
    st.markdown('<div class="note-box">weekly_data_with_model.csv not found in the app directory.</div>',
                unsafe_allow_html=True)

# ============================================================
# FOOTER
# ============================================================
st.markdown('<hr class="affection-divider">', unsafe_allow_html=True)
st.markdown(
    '<div class="footer-note">Built with data, dedication, and a slightly excessive amount of PyTorch.</div>',
    unsafe_allow_html=True,
)