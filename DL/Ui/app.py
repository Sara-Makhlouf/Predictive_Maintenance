from pathlib import Path
import sys
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch

PROJECT_PATH = Path(__file__).resolve().parent.parent

if str(PROJECT_PATH) not in sys.path:
    sys.path.insert(0, str(PROJECT_PATH))

from Models.mlp import MLP
from Ui.styles import apply_styles, render_header
from Ui.components import render_prediction_result, render_envelope


MODEL_PATH = PROJECT_PATH / "Saved_Models" / "mlp_model.pth"
PREPROCESSOR_PATH = PROJECT_PATH / "Saved_Models" / "preprocessing_pipeline.joblib"
THRESHOLD_PATH = PROJECT_PATH / "Saved_Models" / "thresholds.json"

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULTS = dict(m_type="L", air=300.0, proc=310.0, rpm=1500, torque=40.0, wear=100)

PRESETS = {
    "Healthy run": dict(m_type="M", air=298.5, proc=308.8, rpm=1550, torque=38.0, wear=40),
    "Heat buildup": dict(m_type="L", air=302.5, proc=310.4, rpm=1340, torque=45.0, wear=80),
    "Worn tool": dict(m_type="H", air=300.0, proc=310.5, rpm=1450, torque=62.0, wear=235),
}

TYPE_LABELS = {"L": "Low", "M": "Medium", "H": "High"}

st.set_page_config(
    page_title="Foresight | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_styles()


@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    model = MLP().to(DEVICE)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(checkpoint)
    model.eval()

    with open(THRESHOLD_PATH, "r") as file:
        threshold = json.load(file)["MLP"]

    return model, preprocessor, float(threshold)


try:
    model, preprocessor, threshold = load_artifacts()
except Exception as error:
    st.error("Failed to load model artifacts.")
    st.exception(error)
    st.stop()


for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def apply_preset(name):
    st.session_state.update(PRESETS[name])


render_header(threshold, DEVICE)

left, right = st.columns([5, 6], gap="large")

with left:
    with st.container(border=True):
        st.markdown(
            '<div class="panel-title">Machine readings</div>'
            '<div class="panel-sub">Start from an example or set your own values.</div>',
            unsafe_allow_html=True,
        )

        cols = st.columns(3)
        for col, name in zip(cols, PRESETS):
            col.button(name, on_click=apply_preset, args=(name,), use_container_width=True)

        st.radio(
            "Product type",
            list(TYPE_LABELS),
            format_func=TYPE_LABELS.get,
            horizontal=True,
            key="m_type",
        )
        st.slider("Air temperature [K]", 295.0, 305.0, step=0.1, key="air")
        st.slider("Process temperature [K]", 305.0, 314.0, step=0.1, key="proc")
        st.slider("Rotational speed [rpm]", 1000, 3000, step=10, key="rpm")
        st.slider("Torque [Nm]", 3.0, 80.0, step=0.1, key="torque")
        st.slider("Tool wear [min]", 0, 260, step=1, key="wear")

input_data = pd.DataFrame(
    [[
        st.session_state.m_type,
        st.session_state.air,
        st.session_state.proc,
        st.session_state.rpm,
        st.session_state.torque,
        st.session_state.wear,
    ]],
    columns=FEATURES,
)

with right:
    try:
        transformed = np.asarray(preprocessor.transform(input_data), dtype=np.float32)
        tensor = torch.tensor(transformed, dtype=torch.float32, device=DEVICE)

        with torch.no_grad():
            probability = torch.sigmoid(model(tensor)).item()

        prediction = int(probability >= threshold)
        render_prediction_result(probability, prediction, threshold)

        render_envelope({
            "Air temperature": st.session_state.air,
            "Process temperature": st.session_state.proc,
            "Rotational speed": st.session_state.rpm,
            "Torque": st.session_state.torque,
            "Tool wear": st.session_state.wear,
        })

        with st.expander("Input data"):
            st.dataframe(input_data, use_container_width=True)

    except Exception as error:
        st.error("Prediction failed.")
        st.exception(error)