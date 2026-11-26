"""
Suspicious Activity Detection System
=====================================
Supports 4 models:
  1. Hybrid LSTM         (final_model.keras)
  2. TimeDistributed CNN (td_cnn_best.keras)
  3. Keras GRU           (gru_best.keras)
  4. Conv3D              (conv3d_best.keras)

All models share the same input pipeline:
  - MobileNetV2 (PyTorch, ImageNet) → 1280-d features per frame
  - Sequence length : 16
  - Feature dim    : 1280
"""

# ─────────────────────────────────────────────────────────────────────────────
# Imports
# ─────────────────────────────────────────────────────────────────────────────
import os, time, threading, queue, tempfile, gc
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
import torch
import torchvision.models as tv_models
import torchvision.transforms as T
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🚨Suspicious Activity Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
SEQUENCE_LENGTH = 16
FEATURE_DIM     = 1280
OUTPUT_SIZE     = (224, 224)
FRAME_STEP      = 2   # sample every Nth frame from video

CLASSES = [
    "Abuse", "Arrest", "Arson", "Assault",
    "Burglary", "Explosion", "Fighting", "Road_Accidents",
    "Robbery", "Shooting", "Shoplifting", "Stealing",
    "Vandalism", "Normal", "Walking", "Walking_Using_Phone",
    "Walking_Reading_Book", "Standing_Still", "Sitting",
    "Meet_And_Split", "Clapping",
]

ANOMALY_CLASSES = {
    "Abuse", "Arrest", "Arson", "Assault",
    "Burglary", "Explosion", "Fighting", "Road_Accidents",
    "Robbery", "Shooting", "Shoplifting", "Stealing", "Vandalism",
}

NORMAL_CLASSES = {
    "Normal", "Walking", "Walking_Using_Phone",
    "Walking_Reading_Book", "Standing_Still", "Sitting",
    "Meet_And_Split", "Clapping",
}

MODEL_META = {
        "⚡ Keras GRU": {
        "file": "models/gru_best.keras",
        "desc": "Bidirectional stacked GRU — efficient with strong temporal context.",
        "color": "#FF6B6B",
    },
    "🧠 Hybrid LSTM": {
        "file": "models/final_model.keras",
        "desc": "Bidirectional LSTM with attention — highest accuracy, best for complex scenes.",
        "color": "#6C63FF",
    },
    "📡 TimeDistributed CNN": {
        "file": "models/td_cnn_best.keras",
        "desc": "Temporal Conv1D over MobileNetV2 features — fast and lightweight.",
        "color": "#00C9A7",
    },
    "🔲 Conv3D": {
        "file": "models/conv3d_best.keras",
        "desc": "3-D convolutions over feature volume — captures spatio-temporal patterns.",
        "color": "#FFA600",
    },
}

def build_alert_js(confidence: float) -> str:
    """
    Generate a confidence-scaled audio alert.

    Confidence tiers
    ────────────────
    LOW    30–50 %  → single soft beep (low volume, low pitch, once)
    MEDIUM 50–75 %  → double beep     (medium volume, mid pitch, 2×)
    HIGH   75–90 %  → triple alarm    (higher volume, high pitch, 3×, faster)
    CRITICAL 90 %+  → rapid siren     (max volume, alternating pitch, 5×, very fast)
    """
    c = confidence  # 0.0 – 1.0

    if c >= 0.90:
        # ── CRITICAL: rapid siren ──────────────────────────────────────────
        volume   = 0.55
        waveform = "sawtooth"
        pattern  = [
            (1200, 0.00, 0.12), (800, 0.13, 0.12),
            (1200, 0.26, 0.12), (800, 0.39, 0.12),
            (1200, 0.52, 0.12), (800, 0.65, 0.12),
            (1200, 0.78, 0.20),
        ]
        label = "CRITICAL"

    elif c >= 0.75:
        # ── HIGH: triple alarm ─────────────────────────────────────────────
        volume   = 0.40
        waveform = "square"
        pattern  = [
            (1000, 0.00, 0.18),
            (1000, 0.22, 0.18),
            (1000, 0.44, 0.28),
        ]
        label = "HIGH"

    elif c >= 0.50:
        # ── MEDIUM: double beep ────────────────────────────────────────────
        volume   = 0.28
        waveform = "square"
        pattern  = [
            (750, 0.00, 0.20),
            (750, 0.28, 0.20),
        ]
        label = "MEDIUM"

    else:
        # ── LOW: single soft beep ──────────────────────────────────────────
        volume   = 0.15
        waveform = "sine"
        pattern  = [
            (520, 0.00, 0.30),
        ]
        label = "LOW"

    # Build the JS beep calls from the pattern
    beep_calls = "\n    ".join(
        f"beep({freq}, {start}, {dur}, {volume}, '{waveform}');"
        for freq, start, dur in pattern
    )

    return f"""
<script>
(function() {{
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  function beep(freq, start, dur, vol, wave) {{
    const osc  = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.frequency.value = freq;
    osc.type = wave;
    gain.gain.setValueAtTime(vol, ctx.currentTime + start);
    gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + start + dur);
    osc.start(ctx.currentTime + start);
    osc.stop(ctx.currentTime + start + dur + 0.02);
  }}
  /* Alert tier: {label} | Confidence: {c*100:.1f}% */
  {beep_calls}
}})();
</script>
"""

# ─────────────────────────────────────────────────────────────────────────────
# CSS Styling
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
[data-testid="stAppViewContainer"] { background: #0D1117; color: #E6EDF3; }
[data-testid="stSidebar"] { background: #161B22; border-right: 1px solid #30363D; }
[data-testid="stHeader"] { background: transparent; }

/* ── Cards ── */
.sentinel-card {
    background: #161B22;
    border: 1px solid #30363D;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 16px;
}
.alert-card {
    background: linear-gradient(135deg, #3D0000 0%, #1a0000 100%);
    border: 2px solid #FF3333;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 16px;
    box-shadow: 0 0 24px rgba(255,51,51,0.4);
    animation: pulse 1.5s infinite;
}
.normal-card {
    background: linear-gradient(135deg, #003D1A 0%, #001a0a 100%);
    border: 2px solid #00CC66;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 16px;
    box-shadow: 0 0 24px rgba(0,204,102,0.25);
}
@keyframes pulse {
    0%   { box-shadow: 0 0 24px rgba(255,51,51,0.4); }
    50%  { box-shadow: 0 0 48px rgba(255,51,51,0.8); }
    100% { box-shadow: 0 0 24px rgba(255,51,51,0.4); }
}

/* ── Metric tiles ── */
.metric-tile {
    background: #21262D;
    border: 1px solid #30363D;
    border-radius: 10px;
    padding: 14px 18px;
    text-align: center;
}
.metric-tile .value { font-size: 2rem; font-weight: 700; }
.metric-tile .label { font-size: 0.78rem; color: #8B949E; margin-top: 2px; }

/* ── Probability bars ── */
.prob-row { display: flex; align-items: center; margin: 5px 0; gap: 10px; }
.prob-label { width: 170px; font-size: 0.82rem; color: #C9D1D9; text-align: right; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.prob-bar-bg { flex: 1; background: #21262D; border-radius: 6px; height: 16px; }
.prob-bar-fill { height: 100%; border-radius: 6px; transition: width 0.4s ease; }
.prob-pct { width: 50px; font-size: 0.82rem; color: #8B949E; }

/* ── Header ── */
.sentinel-header {
    background: linear-gradient(90deg, #1A1A2E 0%, #16213E 50%, #0F3460 100%);
    border-radius: 14px;
    padding: 28px 32px;
    margin-bottom: 24px;
    border: 1px solid #30363D;
}
.sentinel-header h1 { margin: 0; font-size: 2.2rem; font-weight: 800; }
.sentinel-header p  { margin: 6px 0 0; color: #8B949E; font-size: 1rem; }

/* ── Status badge ── */
.badge { display: inline-block; padding: 4px 12px; border-radius: 20px; font-size: 0.78rem; font-weight: 600; }
.badge-red   { background: #3D0000; color: #FF6B6B; border: 1px solid #FF3333; }
.badge-green { background: #003D1A; color: #00CC66; border: 1px solid #00CC66; }
.badge-blue  { background: #0D1F40; color: #58A6FF; border: 1px solid #1F6FEB; }

/* ── Scrollable results ── */
.history-item {
    background: #21262D;
    border-left: 4px solid;
    border-radius: 0 8px 8px 0;
    padding: 10px 14px;
    margin-bottom: 8px;
    font-size: 0.85rem;
}

/* ── Tabs ── */
button[data-baseweb="tab"] { color: #8B949E !important; }
button[data-baseweb="tab"][aria-selected="true"] { color: #E6EDF3 !important; border-bottom-color: #6C63FF !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Session State Defaults
# ─────────────────────────────────────────────────────────────────────────────
for key, val in {
    "history": [],
    "alert_active": False,
    "last_prediction": None,
    "mobilenet_loaded": False,
    "keras_model_loaded": None,
    "processing": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ─────────────────────────────────────────────────────────────────────────────
# Model Loading (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_mobilenet():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = tv_models.mobilenet_v2(weights=tv_models.MobileNet_V2_Weights.IMAGENET1K_V1)
    model.classifier = torch.nn.Identity()
    model = model.to(device).eval()
    transform = T.Compose([
        T.ToPILImage(),
        T.Resize(OUTPUT_SIZE),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return model, transform, device

@st.cache_resource(show_spinner=False)
def load_keras_model(path: str):
    return tf.keras.models.load_model(path)

# ─────────────────────────────────────────────────────────────────────────────
# Feature Extraction
# ─────────────────────────────────────────────────────────────────────────────
def extract_features_from_frames(frames: list, mn_model, transform, device) -> np.ndarray:
    """Extract MobileNetV2 features from a list of BGR frames → (N, 1280)."""
    tensors = []
    for f in frames:
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        t   = transform(rgb)
        tensors.append(t)
    batch = torch.stack(tensors).to(device)
    with torch.no_grad():
        feats = mn_model(batch)                   # (N, 1280)
    return feats.cpu().numpy()

def sample_frames_from_video(video_path: str, seq_len: int = SEQUENCE_LENGTH,
                              frame_step: int = FRAME_STEP) -> list:
    """Sample `seq_len` evenly-spaced frames from a video file."""
    cap    = cv2.VideoCapture(video_path)
    all_fr = []
    idx    = 0
    ok, fr = cap.read()
    while ok:
        if idx % frame_step == 0:
            resized = cv2.resize(fr, OUTPUT_SIZE)
            all_fr.append(resized)
        idx += 1
        ok, fr = cap.read()
    cap.release()

    if len(all_fr) == 0:
        return []
    if len(all_fr) >= seq_len:
        indices = np.linspace(0, len(all_fr) - 1, seq_len, dtype=int)
        return [all_fr[i] for i in indices]
    else:
        # Repeat last frame to pad
        pad = seq_len - len(all_fr)
        return all_fr + [all_fr[-1]] * pad

# ─────────────────────────────────────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────────────────────────────────────
def build_sequence_input(feats: np.ndarray, model_name: str) -> np.ndarray:
    """Shape the (16, 1280) array for the chosen model."""
    seq = feats[np.newaxis, :, :]           # (1, 16, 1280)
    return seq                              # all models accept this shape

def run_prediction(keras_model, feats: np.ndarray, model_name: str) -> dict:
    seq   = build_sequence_input(feats, model_name)
    probs = keras_model.predict(seq, verbose=0)[0]           # (21,)

    top5_idx  = np.argsort(probs)[::-1][:5]
    top5      = [(CLASSES[i], float(probs[i])) for i in top5_idx]
    pred_idx  = int(np.argmax(probs))
    pred_cls  = CLASSES[pred_idx]
    conf      = float(probs[pred_idx])
    is_anomaly = pred_cls in ANOMALY_CLASSES

    return {
        "class":      pred_cls,
        "confidence": conf,
        "is_anomaly": is_anomaly,
        "top5":       top5,
        "all_probs":  probs.tolist(),
        "timestamp":  time.strftime("%H:%M:%S"),
    }

# ─────────────────────────────────────────────────────────────────────────────
# UI Helpers
# ─────────────────────────────────────────────────────────────────────────────
def render_header():
    st.markdown("""
    <div class="sentinel-header">
      <h1>🚨Suspicious Activity Detector</h1>
      <p>Real-time Suspicious Activity Detection &nbsp;·&nbsp;
         Powered by Deep Learning (LSTM · GRU · CNN · Conv3D)</p>
    </div>
    """, unsafe_allow_html=True)

def render_result_card(result: dict):
    cls   = result["class"]
    conf  = result["confidence"]
    is_a  = result["is_anomaly"]
    top5  = result["top5"]
    probs = result["all_probs"]

    card_class = "alert-card" if is_a else "normal-card"
    icon       = "🚨" if is_a else "✅"
    status     = "SUSPICIOUS ACTIVITY DETECTED" if is_a else "NORMAL ACTIVITY"
    badge_cls  = "badge-red" if is_a else "badge-green"

    html = f"""
    <div class="{card_class}">
      <div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;">
        <span style="font-size:2.8rem">{icon}</span>
        <div>
          <div style="font-size:1.6rem;font-weight:800;letter-spacing:0.5px">{cls}</div>
          <div class="badge {badge_cls}" style="margin-top:6px">{status}</div>
        </div>
        <div style="margin-left:auto;text-align:right">
          <div style="font-size:2.4rem;font-weight:800;color:{'#FF6B6B' if is_a else '#00CC66'}">
            {conf*100:.1f}%
          </div>
          <div style="font-size:0.78rem;color:#8B949E">CONFIDENCE</div>
        </div>
      </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)

    if is_a:
        st.markdown(build_alert_js(conf), unsafe_allow_html=True)

    # Probability breakdown
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown("**📊 All Class Probabilities**")
        sorted_pairs = sorted(zip(CLASSES, probs), key=lambda x: x[1], reverse=True)
        bar_html = ""
        for c, p in sorted_pairs:
            color = "#FF3333" if c in ANOMALY_CLASSES else "#00CC66"
            width = p * 100
            bar_html += f"""
            <div class="prob-row">
              <div class="prob-label">{c}</div>
              <div class="prob-bar-bg">
                <div class="prob-bar-fill" style="width:{width:.1f}%;background:{color}"></div>
              </div>
              <div class="prob-pct">{p*100:.1f}%</div>
            </div>"""
        st.markdown(bar_html, unsafe_allow_html=True)

    with col2:
        st.markdown("**🏆 Top-5 Predictions**")
        labels = [t[0] for t in top5]
        values = [t[1]*100 for t in top5]
        colors = ["#FF3333" if l in ANOMALY_CLASSES else "#00CC66" for l in labels]
        fig = go.Figure(go.Bar(
            x=values, y=labels, orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
        ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#C9D1D9", size=12),
            margin=dict(l=0, r=40, t=10, b=10),
            xaxis=dict(showgrid=False, showticklabels=False, range=[0, max(values)*1.3]),
            yaxis=dict(autorange="reversed"),
            height=220,
        )
        st.plotly_chart(fig, use_container_width=True)

def render_metrics(history: list):
    if not history:
        return
    total     = len(history)
    anomalies = sum(1 for h in history if h["is_anomaly"])
    normals   = total - anomalies
    avg_conf  = np.mean([h["confidence"] for h in history]) * 100

    c1, c2, c3, c4 = st.columns(4)
    tiles = [
        (c1, str(total),    "Total Analyzed",    "#58A6FF"),
        (c2, str(anomalies),"Anomalies Detected", "#FF6B6B"),
        (c3, str(normals),  "Normal Activities",  "#00CC66"),
        (c4, f"{avg_conf:.1f}%", "Avg Confidence", "#FFA600"),
    ]
    for col, val, lbl, color in tiles:
        col.markdown(f"""
        <div class="metric-tile">
          <div class="value" style="color:{color}">{val}</div>
          <div class="label">{lbl}</div>
        </div>""", unsafe_allow_html=True)

def render_history(history: list):
    if not history:
        st.info("No predictions yet. Upload a video or use the webcam.")
        return
    for h in reversed(history[-20:]):
        color = "#FF3333" if h["is_anomaly"] else "#00CC66"
        icon  = "🚨" if h["is_anomaly"] else "✅"
        st.markdown(f"""
        <div class="history-item" style="border-color:{color}">
          {icon} <strong>{h['class']}</strong> &nbsp;
          <span style="color:{color}">{h['confidence']*100:.1f}%</span>
          <span style="float:right;color:#8B949E">{h['timestamp']}</span>
        </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("# 🚨Suspicious Activity Detector")
        st.markdown("---")

        st.markdown("### 🤖 Model Selection")
        model_choice = st.radio(
            "Choose detection model:",
            list(MODEL_META.keys()),
            index=0,
            label_visibility="collapsed",
        )
        meta = MODEL_META[model_choice]
        st.markdown(f"""
        <div style="background:#21262D;border-left:4px solid {meta['color']};
                    border-radius:0 8px 8px 0;padding:10px 14px;margin-top:8px;
                    font-size:0.82rem;color:#8B949E">
          {meta['desc']}
        </div>""", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### ⚙️ Settings")
        confidence_threshold = st.slider(
            "Alert Confidence Threshold", 0.30, 0.95, 0.50, 0.05,
            help="Predictions below this threshold will show a 'Low confidence' warning.",
        )
        frame_step = st.slider(
            "Frame Sampling Rate", 1, 6, FRAME_STEP, 1,
            help="Sample 1 out of every N frames. Lower = more detail, slower.",
        )

        st.markdown("---")
        st.markdown("### 📋 Legend")
        for cls in sorted(ANOMALY_CLASSES):
            st.markdown(f"<span style='color:#FF6B6B'>⚠ {cls}</span>", unsafe_allow_html=True)
        st.markdown("---")
        for cls in sorted(NORMAL_CLASSES):
            st.markdown(f"<span style='color:#00CC66'>✓ {cls}</span>", unsafe_allow_html=True)

        st.markdown("---")
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.history = []
            st.session_state.alert_active = False
            st.session_state.last_prediction = None
            st.rerun()

    return model_choice, confidence_threshold, frame_step

# ─────────────────────────────────────────────────────────────────────────────
# Main App
# ─────────────────────────────────────────────────────────────────────────────
def main():
    render_header()
    model_choice, conf_threshold, frame_step = render_sidebar()
    meta = MODEL_META[model_choice]

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab_upload, tab_webcam, tab_history, tab_about = st.tabs([
        "📁 Video Upload", "📷 Live Webcam", "📜 History & Stats", "ℹ️ About"
    ])

    # ── Load models (lazy) ────────────────────────────────────────────────────
    keras_path = meta["file"]
    model_ok   = os.path.isfile(keras_path)

    with st.spinner("🔄 Loading MobileNetV2 feature extractor…"):
        mn_model, transform, device = load_mobilenet()

    # ════════════════════════════════════════════════════════════════════════
    # TAB 1 — Video Upload
    # ════════════════════════════════════════════════════════════════════════
    with tab_upload:
        st.markdown(f"""
        <div class="sentinel-card">
          <strong>Active Model:</strong>
          <span style="color:{meta['color']}">{model_choice}</span> &nbsp;·&nbsp;
          <span style="color:{'#00CC66' if model_ok else '#FF6B6B'}">
            {'✓ Model file found' if model_ok else '✗ Model file not found: ' + keras_path}
          </span>
        </div>""", unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Upload a video file",
            type=["mp4", "avi", "mov", "mkv"],
            label_visibility="collapsed",
        )

        if uploaded and model_ok:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name

            col_vid, col_info = st.columns([3, 2])
            with col_vid:
                st.video(tmp_path)
            with col_info:
                st.markdown(f"**File:** `{uploaded.name}`")
                cap = cv2.VideoCapture(tmp_path)
                fps    = cap.get(cv2.CAP_PROP_FPS)
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                dur    = frames / fps if fps else 0
                cap.release()
                st.markdown(f"""
                | Property | Value |
                |---|---|
                | Resolution | {w}×{h} |
                | FPS | {fps:.1f} |
                | Frames | {frames} |
                | Duration | {dur:.1f}s |
                | Size | {uploaded.size/1024:.1f} KB |
                """)

            if st.button("🔍 Analyze Video", type="primary", use_container_width=True):
                with st.status("🔄 Processing video…", expanded=True) as status:
                    st.write("📽️ Sampling frames…")
                    sampled = sample_frames_from_video(tmp_path, SEQUENCE_LENGTH, frame_step)

                    if len(sampled) < SEQUENCE_LENGTH:
                        st.error(f"Video too short — need at least {SEQUENCE_LENGTH} frames after sampling.")
                        st.stop()

                    st.write("🧠 Extracting MobileNetV2 features…")
                    feats = extract_features_from_frames(sampled, mn_model, transform, device)

                    st.write(f"⚡ Running {model_choice}…")
                    keras_model = load_keras_model(keras_path)
                    result      = run_prediction(keras_model, feats, model_choice)
                    result["model"] = model_choice

                    st.session_state.history.append(result)
                    st.session_state.last_prediction = result
                    st.session_state.alert_active    = result["is_anomaly"]

                    status.update(label="✅ Analysis complete!", state="complete")

                os.unlink(tmp_path)

                # Confidence warning
                if result["confidence"] < conf_threshold:
                    st.warning(f"⚠️ Low confidence ({result['confidence']*100:.1f}%) — result may be unreliable.")

                render_result_card(result)

        elif not model_ok:
            st.error(f"""
            **Model file not found:** `{keras_path}`

            Place the `.keras` model files in the **same directory** as `app.py`, then restart.

            Expected files:
            ```
            final_model.keras      ← Hybrid LSTM
            td_cnn_best.keras      ← TimeDistributed CNN
            gru_best.keras         ← Keras GRU
            conv3d_best.keras      ← Conv3D
            ```
            """)

    # ════════════════════════════════════════════════════════════════════════
    # TAB 2 — Live Webcam
    # ════════════════════════════════════════════════════════════════════════
    with tab_webcam:
        st.markdown("""
        <div class="sentinel-card">
          <strong>📷 Live Webcam Detection</strong><br>
          <span style="color:#8B949E;font-size:0.88rem">
            Captures frames from your webcam, extracts features every
            <em>sequence_length</em> frames, and runs the selected model continuously.
          </span>
        </div>""", unsafe_allow_html=True)

        if not model_ok:
            st.error(f"Model file `{keras_path}` not found. See the Upload tab for help.")
        else:
            col_a, col_b = st.columns(2)
            start_btn = col_a.button("▶ Start Webcam Detection", type="primary", use_container_width=True)
            stop_btn  = col_b.button("⏹ Stop", use_container_width=True)

            if stop_btn:
                st.session_state.processing = False

            if start_btn:
                st.session_state.processing = True

            if st.session_state.processing:
                keras_model = load_keras_model(keras_path)
                cap         = cv2.VideoCapture(0)

                if not cap.isOpened():
                    st.error("Cannot open webcam. Check that a camera is connected and permissions are granted.")
                    st.session_state.processing = False
                else:
                    frame_placeholder  = st.empty()
                    result_placeholder = st.empty()
                    status_placeholder = st.empty()

                    frame_buffer = []
                    frame_idx    = 0
                    run_flag     = True

                    while st.session_state.processing and run_flag:
                        ok, frame = cap.read()
                        if not ok:
                            st.warning("Webcam feed lost.")
                            break

                        # Display live feed
                        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        frame_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

                        # Collect frames
                        resized = cv2.resize(frame, OUTPUT_SIZE)
                        frame_buffer.append(resized)
                        frame_idx += 1

                        # Run inference every SEQUENCE_LENGTH frames
                        if len(frame_buffer) >= SEQUENCE_LENGTH:
                            status_placeholder.info("🔄 Running inference…")
                            feats  = extract_features_from_frames(
                                frame_buffer[-SEQUENCE_LENGTH:], mn_model, transform, device)
                            result = run_prediction(keras_model, feats, model_choice)
                            result["model"] = model_choice

                            st.session_state.history.append(result)
                            st.session_state.last_prediction = result
                            st.session_state.alert_active    = result["is_anomaly"]

                            # Overlay result
                            color  = (0, 0, 255) if result["is_anomaly"] else (0, 200, 0)
                            label  = f"{result['class']} ({result['confidence']*100:.1f}%)"
                            cv2.putText(rgb_frame, label, (10, 30),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                            frame_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

                            status_placeholder.empty()
                            with result_placeholder.container():
                                if result["is_anomaly"]:
                                    st.markdown(build_alert_js(result["confidence"]), unsafe_allow_html=True)
                                render_result_card(result)

                            # Keep a rolling buffer
                            if len(frame_buffer) > SEQUENCE_LENGTH * 3:
                                frame_buffer = frame_buffer[-SEQUENCE_LENGTH:]

                    cap.release()
                    st.session_state.processing = False
                    st.info("Webcam stopped.")

    # ════════════════════════════════════════════════════════════════════════
    # TAB 3 — History & Stats
    # ════════════════════════════════════════════════════════════════════════
    with tab_history:
        history = st.session_state.history

        st.markdown("### 📈 Session Statistics")
        render_metrics(history)

        if history:
            st.markdown("---")
            col_left, col_right = st.columns(2)

            with col_left:
                st.markdown("### 🥧 Activity Distribution")
                class_counts = {}
                for h in history:
                    class_counts[h["class"]] = class_counts.get(h["class"], 0) + 1
                labels = list(class_counts.keys())
                values = list(class_counts.values())
                colors = ["#FF3333" if l in ANOMALY_CLASSES else "#00CC66" for l in labels]
                fig = go.Figure(go.Pie(
                    labels=labels, values=values,
                    marker=dict(colors=colors),
                    hole=0.4,
                ))
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#C9D1D9"),
                    margin=dict(l=0, r=0, t=20, b=0),
                    height=300,
                    showlegend=True,
                )
                st.plotly_chart(fig, use_container_width=True)

            with col_right:
                st.markdown("### 📉 Confidence Over Time")
                times = list(range(1, len(history) + 1))
                confs = [h["confidence"] * 100 for h in history]
                anoms = [h["is_anomaly"] for h in history]
                fig2  = go.Figure()
                fig2.add_trace(go.Scatter(
                    x=times, y=confs,
                    mode="lines+markers",
                    line=dict(color="#6C63FF", width=2),
                    marker=dict(
                        color=["#FF3333" if a else "#00CC66" for a in anoms],
                        size=8,
                    ),
                    name="Confidence",
                ))
                fig2.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#C9D1D9"),
                    xaxis=dict(title="Prediction #", gridcolor="#21262D"),
                    yaxis=dict(title="Confidence (%)", gridcolor="#21262D", range=[0, 105]),
                    margin=dict(l=0, r=0, t=20, b=0),
                    height=300,
                )
                st.plotly_chart(fig2, use_container_width=True)

            st.markdown("---")
            st.markdown("### 🗒️ Prediction Log")
            render_history(history)

        else:
            st.info("No predictions yet. Analyze a video or use the webcam.")

    # ════════════════════════════════════════════════════════════════════════
    # TAB 4 — About
    # ════════════════════════════════════════════════════════════════════════
    with tab_about:
        st.markdown("""
        ## 🚨Suspicious Activity Detector

        Detect anomalous or criminal activities in video footage.
        It combines a **PyTorch MobileNetV2** feature extractor with four different
        **TensorFlow/Keras** temporal classifiers.

        ### 🏗️ System Architecture
        ```
        Video / Webcam
            │
            ▼
        OpenCV frame sampler (16 frames)
            │
            ▼
        PyTorch MobileNetV2  →  (16 × 1280) feature sequence
            │
            ▼
        ┌──────────────────────────────────────┐
        │ Selected Keras Model                 │
        │  • Hybrid LSTM  (final_model.keras)  │
        │  • TD-CNN       (td_cnn_best.keras)  │
        │  • GRU          (gru_best.keras)     │
        │  • Conv3D       (conv3d_best.keras)  │
        └──────────────────────────────────────┘
            │
            ▼
        21-class Softmax → Alert / Normal
        ```

        ### 📦 21 Activity Classes
        | Type | Classes |
        |---|---|
        | 🚨 Suspicious | Abuse, Arrest, Arson, Assault, Burglary, Explosion, Fighting, Road_Accidents, Robbery, Shooting, Shoplifting, Stealing, Vandalism |
        | ✅ Normal | Normal, Walking, Walking_Using_Phone, Walking_Reading_Book, Standing_Still, Sitting, Meet_And_Split, Clapping |

        ### 🔧 Model Details
        | Model | Architecture | Strength |
        |---|---|---|
        | Hybrid LSTM | BiLSTM + Attention | Best accuracy, complex scenes |
        | TD-CNN | Temporal Conv1D | Fast, lightweight |
        | Keras GRU | Bidirectional GRU | Efficient, strong temporal context |
        | Conv3D | 3D Convolutions | Spatio-temporal patterns |

        ### 🚀 Setup
        ```bash
        pip install streamlit tensorflow torch torchvision opencv-python plotly
        streamlit run app.py
        ```

        Place all `.keras` files in the same directory as `app.py`.
        """)

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
