"""Pulsewise - hybrid predictive-maintenance workspace (SVM -> MLP).

Run from the project root:  streamlit run ML/app.py
"""
from pathlib import Path
import json
import math

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "DL" / "Saved_Models"
SVM_PATH = ARTIFACTS / "hybrid_svm_pipeline.joblib"
PREPROCESSOR_PATH = ARTIFACTS / "hybrid_preprocessing_pipeline.joblib"
MLP_PATH = ARTIFACTS / "hybrid_mlp_model.pth"
META_PATH = ARTIFACTS / "hybrid_metadata.json"
DATA_PATH = ROOT / "DL" / "Data" / "data.csv"
COMPARE_PATH = ROOT / "DL" / "Comparison" / "model_comparison.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FEATURES = ["Type", "Air temperature [K]", "Process temperature [K]",
            "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
SVM_COLS = ["type", "air_temperature_k", "process_temperature_k",
            "rotational_speed_rpm", "torque_nm", "tool_wear_min"]
DEFAULTS = dict(m_type="L", air=300.0, proc=310.0, rpm=1500, torque=40.0, wear=100)
OVERSTRAIN_LIMIT = {"L": 11000, "M": 12000, "H": 13000}

st.set_page_config(page_title="Pulsewise | Predictive Intelligence", page_icon="◈",
                   layout="wide", initial_sidebar_state="collapsed")


class HybridMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(9, 64), nn.ReLU(), nn.Linear(64, 32),
                                 nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x)


def html(markup: str) -> None:
    """Render HTML safely: strip indentation so Markdown never turns it into code."""
    flat = "".join(line.strip() for line in markup.strip().splitlines())
    st.markdown(flat, unsafe_allow_html=True)


def money(value: float) -> str:
    return f"&#36;{value:,.0f}"          # &#36; so Markdown never reads $ as LaTeX


STOPS = [(0.0, (255, 203, 86)), (0.45, (255, 162, 89)), (0.75, (255, 126, 126)), (1.0, (255, 126, 126))]


def blend(x: float) -> str:
    x = min(max(x, 0.0), 1.0)
    for (a, ca), (b, cb) in zip(STOPS, STOPS[1:]):
        if x <= b:
            k = (x - a) / (b - a)
            return "#%02X%02X%02X" % tuple(round(ca[i] + (cb[i] - ca[i]) * k) for i in range(3))
    return "#FF7E7E"


@st.cache_resource
def load_hybrid():
    missing = [str(p) for p in [SVM_PATH, PREPROCESSOR_PATH, MLP_PATH, META_PATH] if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing hybrid artifacts: " + ", ".join(missing))
    svm = joblib.load(SVM_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = HybridMLP().to(DEVICE)
    model.load_state_dict(torch.load(MLP_PATH, map_location=DEVICE, weights_only=True))
    model.eval()
    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    return svm, preprocessor, model, metadata


try:
    svm_model, preprocessor, mlp_model, metadata = load_hybrid()
except Exception as exc:
    st.error("The hybrid prediction engine could not be loaded.")
    st.exception(exc)
    st.stop()

THRESHOLD = float(metadata["threshold"])
METRICS = metadata["metrics"]


def predict_batch(frame: pd.DataFrame):
    """frame uses the original column names (FEATURES). Returns (svm_prob, final_prob)."""
    svm_frame = frame[FEATURES].copy()
    svm_frame.columns = SVM_COLS
    svm_p = svm_model.predict_proba(svm_frame)[:, 1]
    encoded = np.asarray(preprocessor.transform(frame[FEATURES]), dtype=np.float32)
    fused = np.column_stack([encoded, svm_p.astype(np.float32)]).astype(np.float32)
    with torch.no_grad():
        final = torch.sigmoid(mlp_model(torch.tensor(fused, device=DEVICE))).cpu().numpy().ravel()
    return svm_p, final


def make_row(m_type, air, proc, rpm, torque, wear) -> pd.DataFrame:
    return pd.DataFrame([{"Type": m_type, "Air temperature [K]": float(air),
                          "Process temperature [K]": float(proc), "Rotational speed [rpm]": float(rpm),
                          "Torque [Nm]": float(torque), "Tool wear [min]": float(wear)}])


@st.cache_resource(show_spinner="Scoring the held-out test fleet...")
def load_fleet():
    """Rebuild the exact held-out test split (stratified 70/15/15, seed 42) and score it."""
    if not DATA_PATH.exists():
        return None, None
    raw = pd.read_csv(DATA_PATH)
    X, y = raw[FEATURES], raw["Machine failure"]
    _, X_tmp, _, y_tmp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    _, X_test, _, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp)
    svm_p, final_p = predict_batch(X_test)
    fleet = raw.loc[X_test.index].copy()
    fleet["svm_p"], fleet["risk"] = svm_p, final_p
    fleet["alert"] = (final_p >= THRESHOLD).astype(int)
    return fleet.reset_index(drop=True), raw


fleet, raw_data = load_fleet()

def failure_modes(m_type, air, proc, rpm, torque, wear):
    power = torque * rpm * 2 * math.pi / 60
    delta = proc - air
    strain = wear * torque
    limit = OVERSTRAIN_LIMIT[m_type]
    clip = lambda v: max(0.0, v)
    modes = [
        dict(name="Tool wear", icon="◔", d=wear / 200,
             value=f"{wear:.0f} min", rule="Wear failures in the data occur at 198-253 min"),
        dict(name="Heat dissipation", icon="◬",
             d=min(1.2, clip((10.0 - delta) / 1.4)) * min(1.2, clip((1500 - rpm) / 120)),
             value=f"{delta:.1f} K gap · {rpm:.0f} rpm", rule="Fails when the gap is under 8.6 K and speed under 1,380 rpm"),
        dict(name="Power", icon="⚡", d=1 - min(power - 3500, 9000 - power) / 2750,
             value=f"{power / 1000:.2f} kW", rule="Safe band is 3.5 - 9.0 kW"),
        dict(name="Overstrain", icon="◉", d=strain / limit,
             value=f"{strain:,.0f} / {limit:,} minNm", rule=f"Wear × torque must stay under {limit:,} for type {m_type}"),
    ]
    for m in modes:
        m["d"] = max(0.0, m["d"])
        m["status"] = "crit" if m["d"] >= 1 else "watch" if m["d"] >= 0.7 else "ok"
    return modes


ACTIONS = {
    "Tool wear": "Swap the cutting tool before the next cycle.",
    "Heat dissipation": "Check coolant flow and ventilation, or raise spindle speed.",
    "Power": "Reduce the load: torque and speed together are outside the safe power band.",
    "Overstrain": "Lower torque or replace the worn tool: wear × torque is over its limit.",
}

CASES = [
    dict(key="healthy", tag="Healthy", cls="t-ok", udi=1530, title="The quiet Tuesday",
         vals=dict(m_type="L", air=298.1, proc=309.0, rpm=1557, torque=36.0, wear=56),
         story="Line 2, early shift. The tool is young, the air is cool and the torque is gentle. "
               "Nothing beeps, nobody looks up, and that is exactly the point: the best maintenance "
               "event is the one that never has to happen.",
         outcome="Ran without failure"),
    dict(key="heat", tag="Heat dissipation", cls="t-heat", udi=4571, title="Midnight heat",
         vals=dict(m_type="L", air=302.8, proc=310.9, rpm=1312, torque=52.2, wear=40),
         story="At 2 a.m. the hall warms up and the spindle slows to 1,312 rpm. Less airflow, less cooling: "
               "the gap between air and process temperature shrinks to 8.1 K, under the 8.6 K line. "
               "The operator hears nothing. The model sees it coming.",
         outcome="Heat dissipation failure"),
    dict(key="power", tag="Power surge", cls="t-power", udi=8583, title="The surge nobody felt",
         vals=dict(m_type="M", air=297.5, proc=308.1, rpm=1334, torque=72.0, wear=151),
         story="A heavy batch pushes torque to 72 Nm at 1,334 rpm, about 10 kW of mechanical power. "
               "That is well past the 9 kW safe band, yet the tool is only halfway through its life, "
               "so a wear-based schedule would never have flagged it.",
         outcome="Power failure"),
    dict(key="wear", tag="Tool wear", cls="t-wear", udi=2865, title="The tool that overstayed",
         vals=dict(m_type="H", air=300.6, proc=309.4, rpm=1380, torque=47.6, wear=246),
         story="Everyone knew the tool was due for a change. It was also Friday. At 246 minutes it was "
               "deep inside the window where wear failures happen, and the model raised its hand "
               "while there was still time to swap it.",
         outcome="Tool wear failure"),
    dict(key="strain", tag="Overstrain", cls="t-strain", udi=3685, title="Too much, too long",
         vals=dict(m_type="L", air=302.0, proc=311.2, rpm=1270, torque=65.3, wear=182),
         story="Torque of 65 Nm on a tool with 182 minutes behind it multiplies to 11,885 minNm, over the "
               "11,000 limit for a low-grade product. Neither number looked alarming alone. Together, they were.",
         outcome="Overstrain failure"),
    dict(key="miss", tag="Honest miss", cls="t-miss", udi=9415, title="The one that got away",
         vals=dict(m_type="L", air=298.1, proc=308.6, rpm=1354, torque=53.9, wear=207),
         story="Risk came back at 94.48%, and the alert limit is 94.50%. The machine failed anyway. "
               "No model catches everything, and showing the misses is how you learn to trust the catches.",
         outcome="Failed (overstrain), not flagged"),
    dict(key="false", tag="Cautious alarm", cls="t-false", udi=6613, title="The cautious alarm",
         vals=dict(m_type="L", air=301.6, proc=310.6, rpm=1222, torque=70.0, wear=62),
         story="Torque of 70 Nm at 1,222 rpm sits just 42 W under the power limit. The model sounded the "
               "alarm, an inspector walked over, and the machine was fine. A false alarm costs a few "
               "minutes; a missed failure costs a shutdown.",
         outcome="No failure (false alarm)"),
]


def apply_values(values: dict):
    for k, v in values.items():
        st.session_state[k] = v


def load_case(key: str):
    case = next(c for c in CASES if c["key"] == key)
    apply_values(case["vals"])
    st.session_state["scenario"] = "Custom readings"
    st.toast(f"Loaded “{case['title']}”. See the live assessment above.", icon="✅")


SCENARIOS = {
    "Custom readings": None,
    "Healthy operation": dict(m_type="M", air=298.5, proc=308.8, rpm=1550, torque=38.0, wear=40),
    "Thermal stress": dict(m_type="L", air=302.5, proc=312.4, rpm=1340, torque=45.0, wear=80),
    "High torque & tool wear": dict(m_type="H", air=300.0, proc=310.5, rpm=1450, torque=62.0, wear=235),
}


def apply_scenario():
    values = SCENARIOS.get(st.session_state.get("scenario"))
    if values:
        apply_values(values)


for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');
:root{--bg:#FFFAEF;--panel:#FFFFFF;--panel2:#FFF7E4;--line:#F1E4C8;--ink:#493A31;--muted:#927E6D;--yellow:#FFCB56;--orange:#FFA259;--coral:#FF7E7E;--cream:#FFEDB9;--green:#668A68;--shadow:0 12px 34px rgba(125,91,43,.09);color-scheme:light}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp.stApp{color:var(--ink);background:radial-gradient(ellipse at 10% 0%,rgba(255,237,185,.65),transparent 38%),radial-gradient(ellipse at 95% 15%,rgba(255,162,89,.12),transparent 32%),var(--bg)}
[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:transparent}
.block-container{max-width:1440px;padding-top:1.4rem;padding-bottom:3rem}
header[data-testid="stHeader"]{background:transparent}#MainMenu,footer{visibility:hidden}
h1,h2,h3,h4,p,span,label,li{color:var(--ink)}
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li{color:var(--ink)}
[data-testid="stWidgetLabel"] p,[data-testid="stWidgetLabel"] label{color:var(--muted)!important;font-weight:700!important;font-size:.76rem!important;letter-spacing:.035em}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *{color:var(--muted)!important}
[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="select"]>div{background:#FFFCF6!important;border:1px solid var(--line)!important;border-radius:12px!important}
[data-baseweb="input"] input,[data-baseweb="select"] *{color:var(--ink)!important;-webkit-text-fill-color:var(--ink);font-weight:600;font-family:'JetBrains Mono',monospace}
[data-baseweb="input"]:focus-within,[data-baseweb="select"]>div:focus-within{border-color:var(--orange)!important;box-shadow:0 0 0 3px rgba(255,162,89,.18)!important}
[data-testid="stNumberInput"] button{background:var(--cream)!important;color:#80551D!important;border-color:var(--line)!important}
[data-baseweb="popover"] [data-baseweb="menu"],[data-baseweb="popover"] ul{background:#FFFCF6!important;border:1px solid var(--line);border-radius:12px}
[data-baseweb="popover"] li,[data-baseweb="popover"] li *{color:var(--ink)!important}
[data-baseweb="popover"] li:hover,[data-baseweb="popover"] li[aria-selected="true"]{background:var(--cream)!important}
[data-testid="stRadio"] label p,[data-testid="stToggle"] label p,[data-testid="stSelectSlider"] *{color:var(--ink)!important}
.stButton>button{border:1px solid #F0DDAF;background:#FFF8E8;color:#60452E;border-radius:12px;font-weight:700;transition:.15s}
.stButton>button *{color:#60452E!important}.stButton>button:hover{border-color:var(--orange);background:#FFF0D0;transform:translateY(-1px)}
.stDownloadButton>button{background:linear-gradient(110deg,var(--yellow),var(--orange));border:0;border-radius:12px;color:#573A20;font-weight:800;box-shadow:0 10px 22px rgba(255,162,89,.2)}
.stDownloadButton>button *{color:#573A20!important}.stDownloadButton>button:hover{filter:brightness(1.03);transform:translateY(-1px)}
button:focus-visible{outline:2px solid var(--orange)!important;outline-offset:2px}
hr{border-color:var(--line)}
[data-testid="stVerticalBlockBorderWrapper"]{background:var(--panel);border:1px solid var(--line)!important;border-radius:18px;box-shadow:var(--shadow)}
[data-testid="stExpander"]{background:#FFFDF8;border:1px solid var(--line);border-radius:14px}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary *{color:var(--ink)!important;font-weight:700}
[data-testid="stCode"],[data-testid="stCode"] pre{background:#FFF7E8!important;border-radius:12px}
[data-testid="stCode"] *{color:#80551D!important}
[data-baseweb="tab-list"]{gap:1.25rem;border-bottom:1px solid var(--line)}
[data-baseweb="tab-border"]{display:none!important}[data-baseweb="tab-highlight"]{background:var(--orange)!important;height:3px!important}
button[data-baseweb="tab"]{background:transparent;padding:.7rem .2rem;height:auto}
button[data-baseweb="tab"] p{font-family:'Manrope',sans-serif;font-weight:700;color:var(--muted)!important;font-size:.96rem}
button[data-baseweb="tab"][aria-selected="true"] p{color:#B56B31!important}[data-baseweb="tab-panel"]{padding-top:1.4rem}
@keyframes rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
@keyframes sweep{from{transform:rotate(0deg)}to{transform:rotate(var(--a))}}
@keyframes blink{50%{opacity:.35}}@keyframes ring{0%{box-shadow:0 0 0 0 rgba(255,126,126,.35)}100%{box-shadow:0 0 0 10px rgba(255,126,126,0)}}
.topbar{display:flex;justify-content:space-between;align-items:center;gap:1rem;flex-wrap:wrap;padding:.8rem 1rem;background:rgba(255,255,255,.88);border:1px solid var(--line);border-radius:17px;box-shadow:var(--shadow);animation:rise .45s both}
.brand{display:flex;align-items:center;gap:.8rem}.logo{display:grid;place-items:center;width:42px;height:42px;border-radius:13px;background:linear-gradient(140deg,var(--yellow),var(--orange));color:#69451F;font-size:1.3rem;font-weight:800;box-shadow:0 5px 15px rgba(255,162,89,.22)}
.brand b{display:block;font-family:'Manrope',sans-serif;letter-spacing:.14em;font-size:1rem;color:#493A31}.brand small{color:var(--muted);font-size:.74rem}
.chips{display:flex;gap:.5rem;flex-wrap:wrap}.chip{display:inline-flex;align-items:center;gap:.5rem;padding:.4rem .75rem;border-radius:10px;background:#FFF8E8;border:1px solid var(--line);font-size:.75rem;color:var(--muted);font-weight:700}.chip b{color:#A9652D;font-family:'JetBrains Mono',monospace;font-weight:600}.chip.live i{width:8px;height:8px;border-radius:50%;background:var(--green);animation:blink 1.6s infinite}
.headline{display:grid;grid-template-columns:1.15fr 1fr;gap:1.5rem;align-items:center;margin:1.7rem 0 1.5rem}.headline h1{font-family:'Manrope',sans-serif;font-size:clamp(2.2rem,4vw,3.5rem);line-height:1.06;letter-spacing:-.04em;margin:0 0 .7rem;font-weight:800;color:#493A31}.headline h1 em{font-style:normal;background:linear-gradient(100deg,#D58B35,#F07870);-webkit-background-clip:text;background-clip:text;color:transparent}.headline p{color:var(--muted);line-height:1.7;max-width:620px;margin:0}
.kpis{display:grid;grid-template-columns:1fr 1fr;gap:.75rem}.kpi{background:#FFFFFF;border:1px solid var(--line);border-radius:15px;padding:.9rem 1rem;box-shadow:var(--shadow);animation:rise .5s both}.kpi:first-child{grid-column:span 2;background:linear-gradient(115deg,#FFF0C7,#FFE0B1);border-color:#F3D28B}.kpi b{display:block;font-family:'Manrope',sans-serif;font-size:1.65rem;font-weight:800;color:#493A31}.kpi:first-child b{font-size:2.45rem;color:#A75D2D}.kpi span{font-size:.72rem;color:#927E6D;font-weight:700}.kpi:nth-child(2){border-top:3px solid var(--yellow)}.kpi:nth-child(3){border-top:3px solid var(--orange)}.kpi:nth-child(4){border-top:3px solid var(--coral)}
.eyebrow{display:inline-block;font-family:'JetBrains Mono',monospace;font-size:.7rem;letter-spacing:.13em;text-transform:uppercase;color:#B56B31;font-weight:600}.eyebrow:before{content:'// '}.section-title{font-family:'Manrope',sans-serif;font-size:1.4rem;font-weight:800;margin:.25rem 0;color:#493A31}.section-sub{color:var(--muted);font-size:.9rem;margin-bottom:1rem;line-height:1.6;max-width:780px}.panel-h{font-family:'Manrope',sans-serif;font-size:.78rem;letter-spacing:.12em;text-transform:uppercase;color:#A56F43;font-weight:800;margin:.1rem 0 .7rem}
.stage{background:#FFFDF8;border:1px solid var(--line);border-radius:16px;padding:1.2rem 1.3rem;height:100%;transition:.2s}.stage:hover{border-color:var(--orange);transform:translateY(-2px)}.stage .num{color:#B56B31;font-family:'JetBrains Mono',monospace;font-size:.7rem;letter-spacing:.1em}.stage .name{font-family:'Manrope',sans-serif;font-size:1.15rem;font-weight:800;margin:.4rem 0}.stage .desc{font-size:.86rem;color:var(--muted);line-height:1.55}.stage.final{background:linear-gradient(135deg,#FFF0C7,#FFE2CF);border-color:#F0CC91}
.result{position:relative;overflow:hidden;background:linear-gradient(180deg,#FFF5D9,#FFFFFF 70%);border:1px solid #F0D99F;border-radius:20px;padding:1.3rem 1.4rem;box-shadow:var(--shadow)}.result.alert{background:linear-gradient(180deg,#FFE5DF,#FFFFFF 70%);border-color:#F4B0A7}
.result-label{font-family:'JetBrains Mono',monospace;font-size:.68rem;letter-spacing:.1em;text-transform:uppercase;color:var(--muted)}.gauge{width:min(100%,400px);display:block;margin:.4rem auto .2rem;overflow:visible}.gauge .needle{animation:sweep 1.1s cubic-bezier(.2,.9,.3,1.15) both}
.pill{display:inline-block;padding:.38rem .9rem;border-radius:8px;font-weight:800;font-size:.76rem;letter-spacing:.06em;text-transform:uppercase}.low{background:#E8F0E3;color:#557653;border:1px solid #C7D8BE}.high{background:#FFE3DE;color:#C65F5B;border:1px solid #F4B5AA}
.bar{height:8px;border-radius:99px;background:#F5EAD6;overflow:hidden;margin:.9rem 0 .5rem}.bar>div{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--yellow),var(--orange),var(--coral))}
.metric{background:#FFFFFF;border:1px solid var(--line);border-radius:14px;padding:.9rem 1rem;height:100%;box-shadow:0 6px 18px rgba(125,91,43,.05)}.metric .label{font-family:'JetBrains Mono',monospace;font-size:.64rem;color:var(--muted);letter-spacing:.08em;text-transform:uppercase}.metric .value{font-family:'Manrope',sans-serif;color:#B56B31;font-size:1.6rem;font-weight:800;margin-top:.25rem}.metric .note{color:var(--muted);font-size:.76rem}.actions{margin:.6rem 0 0;padding-left:1.1rem;font-size:.9rem;line-height:1.7}
.modes{display:grid;grid-template-columns:1fr;gap:.65rem}
.panel-heading{display:flex;align-items:center;gap:.85rem;margin:0 0 .9rem;padding:.15rem .1rem}
.panel-icon{display:grid;place-items:center;flex:0 0 42px;height:42px;border-radius:14px;background:linear-gradient(140deg,#FFF0C7,#FFE0B1);border:1px solid #F1D69B;color:#A9652D;font-size:1.35rem;font-weight:800}
.verdict-icon{background:linear-gradient(140deg,#FFE8D7,#FFE0B1)}
.panel-heading .panel-h{margin:0 0 .2rem}
.panel-desc{font-size:.82rem;color:var(--muted);line-height:1.45}
.verdict-foot{display:flex;justify-content:space-between;align-items:center;color:var(--muted);font-family:'JetBrains Mono',monospace;font-size:.74rem}
.verdict-foot b{color:#A9652D;font-size:.85rem}
.why-heading{display:flex;justify-content:space-between;align-items:flex-end;gap:1rem;flex-wrap:wrap;margin:1.5rem 0 .85rem;padding:1.15rem 1.3rem;background:linear-gradient(110deg,#FFF7E4,#FFFFFF);border:1px solid var(--line);border-radius:18px}
.why-heading .section-title{margin:.25rem 0}
.why-heading .section-sub{margin:0;max-width:800px}
.why-tag{padding:.45rem .7rem;border:1px solid #F1D9AC;border-radius:9px;background:#FFF8E8;color:#A9652D;font-family:'JetBrains Mono',monospace;font-size:.64rem;font-weight:700;letter-spacing:.06em}
.diagnostics-grid{grid-template-columns:repeat(4,minmax(0,1fr));gap:.8rem}
.diagnostics-grid .mode{padding:1rem 1.05rem;min-width:0}
.diagnostics-grid .mode .m-top{align-items:flex-start}
.diagnostics-grid .mode .m-name{font-size:.88rem}
.diagnostics-grid .mode .m-rule{min-height:3.2em}
@media(max-width:1100px){.diagnostics-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:650px){.diagnostics-grid{grid-template-columns:1fr}.why-heading{align-items:flex-start}.why-tag{display:none}}
.mode{background:#FFFFFF;border:1px solid var(--line);border-left:4px solid var(--yellow);border-radius:14px;padding:.8rem 1rem}.mode.watch{border-left-color:var(--orange)}.mode.crit{border-left-color:var(--coral);animation:ring 1.6s ease-out infinite}.mode .m-top{display:flex;justify-content:space-between;align-items:center;gap:.4rem}.mode .m-name{font-weight:800;font-size:.9rem}.mode .m-val{font-family:'JetBrains Mono',monospace;font-size:.78rem;color:#B56B31;margin:.3rem 0 .1rem}.mode .m-rule{font-size:.72rem;color:var(--muted);line-height:1.4}.mode .m-bar{height:5px;border-radius:99px;background:#F5EAD6;margin-top:.5rem;overflow:hidden}.mode .m-bar i{display:block;height:100%;border-radius:99px}.st-ok{background:#E8F0E3;color:#557653}.st-watch{background:#FFF0C7;color:#9A6A21}.st-crit{background:#FFE3DE;color:#C65F5B}.st-pill{font-size:.62rem;font-weight:800;border-radius:6px;padding:.15rem .5rem;letter-spacing:.06em;text-transform:uppercase}
.story{padding:.3rem .4rem .1rem}.story h3{font-family:'Manrope',sans-serif;font-size:1.25rem;font-weight:800;margin:.55rem 0 .4rem}.story p{color:#78685B;font-size:.9rem;line-height:1.65;margin:0 0 .8rem}.story .meta{display:flex;flex-wrap:wrap;gap:.4rem;margin-bottom:.4rem}.story .meta span{font-family:'JetBrains Mono',monospace;font-size:.68rem;color:var(--muted);background:#FFF8E8;border:1px solid var(--line);border-radius:6px;padding:.2rem .55rem}
.tagpill{display:inline-block;font-size:.66rem;font-weight:800;border-radius:6px;padding:.22rem .65rem;letter-spacing:.08em;text-transform:uppercase}.t-ok{background:#E8F0E3;color:#557653}.t-heat{background:#FFE6CE;color:#B56B31}.t-power{background:#FFF0C7;color:#9A6A21}.t-wear{background:#FFE4DC;color:#BD6955}.t-strain{background:#FFE3DE;color:#C65F5B}.t-miss{background:#FFE3DE;color:#C65F5B}.t-false{background:#F3EDE4;color:#78685B}
.note-box{background:#FFF5DF;border:1px dashed #E9BE72;border-radius:12px;padding:.8rem 1rem;color:#78542E;font-size:.86rem;line-height:1.55;margin-top:.8rem}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(112px,1fr));gap:.55rem}.cell{position:relative;border-radius:12px;padding:.6rem .7rem;background:linear-gradient(160deg,color-mix(in srgb,var(--c) 18%,#FFFFFF),#FFFFFF);border:1px solid color-mix(in srgb,var(--c) 55%,transparent);transition:.15s}.cell:hover{transform:translateY(-2px)}.cell .id{font-family:'JetBrains Mono',monospace;font-size:.64rem;color:var(--muted)}.cell .rk{font-family:'Manrope',sans-serif;font-weight:800;font-size:1.3rem;color:var(--c)}.cell .rv{position:absolute;top:.5rem;right:.55rem;font-size:.8rem;font-weight:800}.cell.alert{animation:ring 1.8s ease-out infinite}.legend{display:flex;gap:1rem;flex-wrap:wrap;font-size:.76rem;color:var(--muted);margin:.6rem 0 1rem}
.board{width:100%;border-collapse:separate;border-spacing:0 .4rem}.board td,.board th{padding:.7rem .9rem;font-size:.88rem;text-align:left}.board th{font-family:'JetBrains Mono',monospace;font-size:.64rem;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);font-weight:600}.board tr.row td{background:#FFFFFF;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}.board tr.row td:first-child{border-left:1px solid var(--line);border-radius:12px 0 0 12px;font-weight:800}.board tr.row td:last-child{border-right:1px solid var(--line);border-radius:0 12px 12px 0}.board tr.live td{background:#FFF0D0;border-color:#EBCB8D}.mini{height:6px;width:80px;border-radius:99px;background:#F5EAD6;display:inline-block;vertical-align:middle;margin-right:.5rem;overflow:hidden}.mini i{display:block;height:100%;background:linear-gradient(90deg,var(--yellow),var(--orange));border-radius:99px}.badge{font-size:.6rem;font-weight:800;background:var(--yellow);color:#69451F;border-radius:6px;padding:.12rem .5rem;margin-left:.5rem;vertical-align:middle;letter-spacing:.05em;text-transform:uppercase}
.cm{display:grid;grid-template-columns:1fr 1fr;gap:.6rem}.cm div{border-radius:14px;padding:1rem 1.1rem;border:1px solid var(--line);background:#FFFFFF}.cm b{display:block;font-family:'Manrope',sans-serif;font-size:1.9rem;font-weight:800}.cm span{font-size:.74rem;color:var(--muted);font-weight:700}.cm .tn b{color:#668A68}.cm .fp b{color:#D99A35}.cm .fn b{color:var(--coral)}.cm .tp{background:#FFF0D0;border-color:#EBCB8D}.cm .tp b{color:#B56B31}
.save{background:linear-gradient(135deg,#FFF0C7,#FFE0C8);border:1px solid #EBCB8D;border-radius:20px;padding:1.4rem 1.6rem;box-shadow:var(--shadow)}.save span{font-family:'JetBrains Mono',monospace;font-size:.7rem;letter-spacing:.1em;text-transform:uppercase;color:#A9652D}.save b{display:block;font-family:'Manrope',sans-serif;font-size:2.8rem;font-weight:800;letter-spacing:-.03em;color:#493A31}.save p{color:#78685B;font-size:.88rem;margin:.2rem 0 0;line-height:1.55}.cmp{display:grid;grid-template-columns:140px 1fr 96px;align-items:center;gap:.8rem;font-size:.86rem;margin:.55rem 0}.cmp .tr{height:12px;border-radius:99px;background:#F5EAD6;overflow:hidden}.cmp .tr i{display:block;height:100%;border-radius:99px}.cmp b{font-family:'JetBrains Mono',monospace;text-align:right;font-weight:600}.footer{color:var(--muted);font-family:'JetBrains Mono',monospace;font-size:.7rem;letter-spacing:.12em;text-align:center;padding:2rem 0 .4rem}
@media(max-width:900px){.headline{grid-template-columns:1fr}.cmp{grid-template-columns:100px 1fr 84px}}@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}

/* CREATIVE EDITION — editorial industrial instrument panel */
.stApp.stApp{background:radial-gradient(circle at 84% 5%,rgba(255,203,86,.22),transparent 24%),radial-gradient(circle at 4% 42%,rgba(255,126,126,.10),transparent 26%),linear-gradient(135deg,#FFFAEF 0%,#FFF7E8 48%,#FFFAEF 100%)}
.block-container{max-width:1500px;padding-top:1.15rem;padding-bottom:3.5rem}
.topbar{background:rgba(255,255,255,.72);backdrop-filter:blur(14px);border:1px solid rgba(241,228,200,.9);border-radius:22px;padding:.85rem 1.15rem;box-shadow:0 16px 45px rgba(73,58,49,.07)}
.logo{width:48px;height:48px;border-radius:16px;background:#493A31;color:#FFCB56;box-shadow:5px 5px 0 #FFCB56;font-size:1.45rem}
.brand b{letter-spacing:.2em;font-size:1.05rem}.brand small{letter-spacing:.04em}
.chip{border-radius:999px;padding:.48rem .85rem;background:#FFFAEF}.chip.live{background:#EDF3E8;border-color:#D5E2CB;color:#668A68}
.headline{grid-template-columns:1.22fr .9fr;gap:1.15rem;margin:1.3rem 0 1.7rem;align-items:stretch}
.headline>div:first-child{position:relative;isolation:isolate;overflow:hidden;display:flex;flex-direction:column;justify-content:center;min-height:300px;padding:2.2rem 2.25rem;border-radius:28px;background:linear-gradient(125deg,#493A31 0%,#604536 58%,#80533B 100%);box-shadow:0 24px 55px rgba(73,58,49,.17)}
.headline>div:first-child:before{content:' ';position:absolute;z-index:-1;width:340px;height:340px;border:1px solid rgba(255,203,86,.36);border-radius:50%;right:-90px;top:-120px;box-shadow:0 0 0 22px rgba(255,203,86,.045),0 0 0 52px rgba(255,203,86,.035),0 0 0 88px rgba(255,203,86,.025)}
.headline>div:first-child:after{content:'PREDICT / PREVENT / PROTECT';position:absolute;right:1.5rem;bottom:1.2rem;color:rgba(255,237,185,.55);font:600 .58rem 'JetBrains Mono',monospace;letter-spacing:.18em}
.headline h1{color:#FFFAEF;font-size:clamp(2.5rem,4.3vw,4.35rem);max-width:700px;letter-spacing:-.065em;line-height:.99;margin-bottom:1rem}
.headline h1 em{background:linear-gradient(90deg,#FFCB56,#FFA259,#FF7E7E);-webkit-background-clip:text;background-clip:text}
.headline p{color:#F5E6D2;max-width:570px;font-size:.97rem;line-height:1.8}
.kpis{grid-template-columns:1fr 1fr;gap:.65rem;align-content:stretch}
.kpi,.kpi:first-child{position:relative;overflow:hidden;display:flex;flex-direction:column;justify-content:space-between;min-height:135px;padding:1.05rem 1.1rem;border-radius:21px;background:rgba(255,255,255,.84);border:1px solid #F1E4C8;box-shadow:0 12px 30px rgba(73,58,49,.055)}
.kpi:first-child{grid-column:span 2;min-height:142px;background:linear-gradient(120deg,#FFEDB9,#FFE2C5);border:1px solid #F0D28E}
.kpi:after{content:' ';position:absolute;width:90px;height:90px;border:1px solid rgba(255,162,89,.25);border-radius:50%;right:-28px;bottom:-38px;box-shadow:0 0 0 12px rgba(255,162,89,.05),0 0 0 25px rgba(255,162,89,.035)}
.kpi b{font-size:2rem;letter-spacing:-.055em;color:#493A31;line-height:1}
.kpi:first-child b{font-size:3.1rem;color:#A75D2D}
.kpi span{font:700 .65rem 'JetBrains Mono',monospace;letter-spacing:.08em;color:#927E6D;line-height:1.45}
.eyebrow{padding:.35rem .65rem;border:1px solid #EBD9B8;border-radius:999px;background:#FFF8E8;letter-spacing:.16em}
.eyebrow:before{content:'✳  '}
.section-title{font-size:1.65rem;letter-spacing:-.045em}
.panel-heading{padding:.1rem 0 .9rem;border-bottom:1px solid #EADCC2;margin-bottom:1rem}
.panel-icon{width:44px;height:44px;border-radius:15px;background:#493A31;color:#FFCB56;box-shadow:4px 4px 0 #FFCB56;font-size:1.35rem}
.panel-h{font-size:.68rem;letter-spacing:.17em;color:#B56B31}
.panel-desc{font-size:.88rem;color:#927E6D}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:22px!important;border-color:#EADCC2!important;box-shadow:0 15px 40px rgba(73,58,49,.055)!important}
[data-testid="stVerticalBlockBorderWrapper"]>div{padding:1.1rem}
[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="select"]>div{border-radius:15px!important;background:#FFFCF6!important;min-height:44px}
[data-testid="stNumberInput"] button{border-radius:10px!important}
.result{border-radius:26px;padding:1.5rem 1.65rem;background:linear-gradient(155deg,#FFF0C7 0%,#FFFFFF 54%,#FFF9EE 100%);box-shadow:0 18px 42px rgba(73,58,49,.09);border:1px solid #EED8A8}
.result:before{content:'LIVE';position:absolute;right:1.1rem;top:1rem;font:700 .62rem 'JetBrains Mono',monospace;letter-spacing:.16em;color:#668A68;background:#EDF3E8;border:1px solid #D5E2CB;border-radius:99px;padding:.3rem .55rem}
.result.alert{background:linear-gradient(155deg,#FFE3DE 0%,#FFFFFF 58%,#FFF8F0 100%);border-color:#F0B9AE}
.result.alert:before{content:'ATTENTION';color:#C65F5B;background:#FFF0ED;border-color:#F4C7BE}
.result-label{letter-spacing:.16em;font-weight:700}
.gauge{max-width:350px;margin:.6rem auto .1rem}
.metric{border-radius:18px;background:#FFFEFA;box-shadow:0 8px 22px rgba(73,58,49,.045);padding:1rem 1.05rem}
.metric .value{font-size:1.85rem;letter-spacing:-.05em}
.modes{gap:.8rem}
.mode{border-radius:19px!important;padding:1.05rem 1.1rem!important;background:rgba(255,255,255,.9)!important;box-shadow:0 9px 24px rgba(73,58,49,.045)}
.mode:before{width:5px!important;border-radius:8px!important}
.mode .m-name{font-size:.94rem!important;letter-spacing:-.02em}
.st-pill{border-radius:99px!important}
[data-baseweb="tab-list"]{gap:.4rem;padding:.42rem;background:#F5EAD6;border:1px solid #EADCC2;border-radius:17px;width:fit-content;max-width:100%;flex-wrap:wrap}
button[data-baseweb="tab"]{border-radius:12px;padding:.65rem 1rem;transition:.2s}
button[data-baseweb="tab"] p{font-size:.82rem;letter-spacing:.015em}
button[data-baseweb="tab"][aria-selected="true"]{background:#493A31;box-shadow:0 5px 12px rgba(73,58,49,.14)}
button[data-baseweb="tab"][aria-selected="true"] p{color:#FFEDB9!important}
[data-baseweb="tab-panel"]{padding-top:1.7rem}
.stButton>button{border-radius:14px;padding:.62rem 1rem;background:#FFF8E8;border-color:#EAD8B6;letter-spacing:.01em}
.stDownloadButton>button{border-radius:15px;padding:.75rem 1rem;background:linear-gradient(105deg,#FFCB56,#FFA259);box-shadow:0 9px 22px rgba(255,162,89,.24)}
.story{padding:.35rem .1rem .7rem}
.story h3{font-size:1.28rem;letter-spacing:-.035em}
.story .tagpill{border-radius:99px;padding:.32rem .65rem}
.stage{border-radius:21px;padding:1.35rem;background:linear-gradient(145deg,#FFFFFF,#FFF9EC);box-shadow:0 10px 25px rgba(73,58,49,.045)}
.stage.final{background:linear-gradient(140deg,#FFF0C7,#FFE2CF)}
.save{border-radius:25px;box-shadow:0 18px 40px rgba(73,58,49,.09)}
.footer{letter-spacing:.2em;border-top:1px solid #EADCC2;margin-top:2rem}
@media(max-width:900px){.headline{grid-template-columns:1fr}.headline>div:first-child{min-height:250px;padding:1.6rem}.kpis{grid-template-columns:1fr 1fr}.kpi:first-child{grid-column:span 2}}
@media(max-width:560px){.headline h1{font-size:2.55rem}.headline>div:first-child{padding:1.35rem}.kpi b{font-size:1.55rem}.kpi:first-child b{font-size:2.4rem}.kpi{min-height:112px}.chips{gap:.3rem}.chip{font-size:.67rem;padding:.35rem .55rem}}

/* LOWER WORKSPACE — unified editorial card system */
[data-baseweb="tab-panel"]{padding-top:1.25rem!important}
[data-baseweb="tab-list"]{position:relative;gap:.45rem!important;padding:.42rem!important;background:rgba(255,255,255,.72)!important;border:1px solid #EADCC2!important;border-radius:16px!important;box-shadow:0 7px 20px rgba(73,58,49,.035)}
button[data-baseweb="tab"]{min-height:42px!important;padding:.62rem .95rem!important;border:1px solid transparent!important}
button[data-baseweb="tab"]:hover{background:#FFF4D9!important}
button[data-baseweb="tab"][aria-selected="true"]{background:#493A31!important;border-color:#493A31!important}
[data-testid="stTabPanel"] .section-title{font-size:clamp(1.35rem,2vw,1.8rem)!important;letter-spacing:-.045em!important;margin:.35rem 0 .45rem!important}
[data-testid="stTabPanel"] .section-sub{font-size:.88rem!important;line-height:1.7!important;max-width:850px!important;margin-bottom:1.25rem!important}
[data-testid="stTabPanel"] .eyebrow{padding:.32rem .68rem!important;border:1px solid #EADCC2!important;border-radius:99px!important;background:#FFF9EC!important;font-size:.62rem!important;letter-spacing:.12em!important}
[data-testid="stTabPanel"] [data-testid="stVerticalBlockBorderWrapper"]{background:linear-gradient(150deg,#FFFFFF 0%,#FFFCF5 100%)!important;border:1px solid #EADCC2!important;border-radius:20px!important;box-shadow:0 10px 28px rgba(73,58,49,.055)!important;transition:transform .2s ease,box-shadow .2s ease!important}
[data-testid="stTabPanel"] [data-testid="stVerticalBlockBorderWrapper"]:hover{box-shadow:0 15px 34px rgba(73,58,49,.085)!important}
.story{padding:.35rem .15rem .55rem!important;min-height:190px}
.story h3{font-size:1.22rem!important;margin:.65rem 0 .55rem!important}
.story p{font-size:.84rem!important;line-height:1.65!important;min-height:4.8em}
.story .meta{gap:.38rem!important}
.story .meta span{font-size:.62rem!important;border-radius:8px!important;padding:.28rem .5rem!important}
.tagpill{font-size:.6rem!important;letter-spacing:.09em!important}
[data-testid="stTabPanel"] .stButton>button{width:100%;min-height:42px!important;border-radius:12px!important;background:linear-gradient(110deg,#FFFCF4,#FFF6E4)!important;border:1px solid #EAD8B6!important;box-shadow:0 4px 12px rgba(73,58,49,.035)!important}
[data-testid="stTabPanel"] .stButton>button:hover{background:#FFF0D0!important;border-color:#E8BD75!important}
[data-testid="stTabPanel"] [data-testid="stRadio"]>div{gap:.45rem!important;flex-wrap:wrap!important}
[data-testid="stTabPanel"] [data-testid="stRadio"] label{background:#FFF9EF!important;border:1px solid #EADCC2!important;border-radius:10px!important;padding:.38rem .65rem!important}
[data-testid="stTabPanel"] [data-testid="stRadio"] label:has(input:checked){background:#FFF0C7!important;border-color:#E8BD75!important}
.note-box{border-radius:14px!important;padding:1rem 1.15rem!important;background:linear-gradient(110deg,#FFF3D5,#FFFCF5)!important;border:1px solid #EAD8B6!important;box-shadow:0 6px 18px rgba(73,58,49,.04)!important}
.grid{grid-template-columns:repeat(auto-fill,minmax(125px,1fr))!important;gap:.65rem!important}
.cell{border-radius:15px!important;padding:.8rem!important;min-height:82px;box-shadow:0 5px 15px rgba(73,58,49,.035)}
.cell .rk{font-size:1.45rem!important}
.legend{padding:.7rem .85rem!important;background:#FFF9EF!important;border:1px solid #EADCC2!important;border-radius:12px!important;gap:.8rem 1.2rem!important}
.metric{border-radius:17px!important}
.save{padding:1.5rem!important}
.board{border-spacing:0 .55rem!important}
.board td,.board th{padding:.8rem .85rem!important}
.cm div{border-radius:16px!important;box-shadow:0 6px 18px rgba(73,58,49,.035)!important}
.stage{min-height:180px!important}
@media(max-width:760px){[data-baseweb="tab-list"]{width:100%!important;overflow-x:auto!important;flex-wrap:nowrap!important}button[data-baseweb="tab"]{white-space:nowrap!important}.story p{min-height:0}}

</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def gauge_svg(p, t):
    cx, cy, r, w, n = 150, 165, 118, 24, 30

    def pt(f, rho):
        a = math.pi * (1 - f)
        return cx + rho * math.cos(a), cy - rho * math.sin(a)

    segs = ""
    for i in range(n):
        x0, y0 = pt(i / n + 0.004, r)
        x1, y1 = pt((i + 1) / n - 0.004, r)
        mid = (i + 0.5) / n
        segs += (f'<path d="M{x0:.1f} {y0:.1f} A{r} {r} 0 0 1 {x1:.1f} {y1:.1f}" fill="none" stroke="{blend(mid)}" '
                 f'stroke-width="{w}" opacity="{1 if mid <= p else .18}"/>')
    ticks = ""
    for k in range(11):
        major = k % 5 == 0
        a, b = pt(k / 10, r - w / 2 - 5), pt(k / 10, r - w / 2 - (15 if major else 10))
        ticks += (f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="#493A31" '
                  f'stroke-width="{2.2 if major else 1.2}" stroke-linecap="round" opacity="{.85 if major else .4}"/>')
    labels = ""
    for f, s in ((0, "0"), (.5, "50"), (1, "100")):
        x, y = pt(f, r - w / 2 - 28)
        labels += f'<text x="{x:.1f}" y="{y + 3:.1f}" text-anchor="middle" font-size="10" fill="#927E6D">{s}</text>'
    m0, m1, ml = pt(t, r + w / 2 + 3), pt(t, r + w / 2 + 14), pt(t, r + w / 2 + 25)
    limit = (f'<line x1="{m0[0]:.1f}" y1="{m0[1]:.1f}" x2="{m1[0]:.1f}" y2="{m1[1]:.1f}" stroke="#493A31" '
             f'stroke-width="3.5" stroke-linecap="round"/><text x="{ml[0]:.1f}" y="{ml[1] + 3:.1f}" text-anchor="middle" '
             'font-size="9" fill="#493A31" font-weight="700">limit</text>')
    deg, length = p * 180, r - w / 2 - 22
    needle = (f'<g class="needle" style="--a:{deg:.1f}deg;transform:rotate({deg:.1f}deg);transform-origin:{cx}px {cy}px">'
              f'<polygon points="{cx - length},{cy} {cx},{cy - 6} {cx + 14},{cy} {cx},{cy + 6}" fill="#493A31"/></g>'
              f'<circle cx="{cx}" cy="{cy}" r="13" fill="#FFFFFF" stroke="#493A31" stroke-width="4"/>'
              f'<circle cx="{cx}" cy="{cy}" r="4.5" fill="{blend(p)}"/>')
    return (f'<svg class="gauge" viewBox="0 0 300 250" role="img" aria-label="Failure probability {p:.1%}, threshold {t:.1%}">'
            f'{segs}{ticks}{labels}{limit}{needle}'
            f'<text x="{cx}" y="{cy + 58}" text-anchor="middle" font-size="46" font-weight="800" fill="#493A31" '
            f'font-family="Space Grotesk,sans-serif">{p * 100:.0f}<tspan font-size="20" fill="#927E6D">%</tspan></text>'
            f'<text x="{cx}" y="{cy + 78}" text-anchor="middle" font-size="11" fill="#927E6D">failure risk</text></svg>')


def curve_svg(xs, ys, thr, cur_x, cur_y, unit):
    W, H, L, R, T, B = 700, 300, 54, 18, 18, 44
    xmin, xmax = min(xs), max(xs)
    X = lambda v: L + (v - xmin) / (xmax - xmin) * (W - L - R)
    Y = lambda v: T + (1 - v) * (H - T - B)
    pts = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs, ys))
    area = f"M{X(xs[0]):.1f},{Y(0):.1f} L{pts.replace(' ', ' L')} L{X(xs[-1]):.1f},{Y(0):.1f}Z"
    grid = "".join(
        f'<line x1="{L}" y1="{Y(g):.1f}" x2="{W - R}" y2="{Y(g):.1f}" stroke="#F1E4C8" stroke-width="1"/>'
        f'<text x="{L - 10}" y="{Y(g) + 4:.1f}" text-anchor="end" font-size="11" fill="#927E6D">{g:.0%}</text>'
        for g in (0, .25, .5, .75, 1))
    xt = "".join(
        f'<text x="{X(v):.1f}" y="{H - 16}" text-anchor="middle" font-size="11" fill="#927E6D">{v:,.1f}</text>'
        for v in np.linspace(xmin, xmax, 6))
    ty = Y(thr)
    return (
        f'<svg viewBox="0 0 {W} {H}" style="width:100%;height:auto;display:block" role="img" aria-label="Risk sweep">'
        '<defs><linearGradient id="fillg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#FFA259" stop-opacity=".38"/>'
        '<stop offset="1" stop-color="#FFA259" stop-opacity="0"/></linearGradient></defs>'
        f'<rect x="{L}" y="{T}" width="{W - L - R}" height="{ty - T:.1f}" fill="#FF7E7E" opacity=".10"/>{grid}{xt}'
        f'<line x1="{L}" y1="{ty:.1f}" x2="{W - R}" y2="{ty:.1f}" stroke="#FF7E7E" stroke-width="1.6" stroke-dasharray="6 5"/>'
        f'<text x="{W - R - 4}" y="{ty - 6:.1f}" text-anchor="end" font-size="11" font-weight="700" fill="#FF7E7E">alert limit {thr:.1%}</text>'
        f'<path d="{area}" fill="url(#fillg)"/>'
        f'<polyline points="{pts}" fill="none" stroke="#FFA259" stroke-width="3.2" stroke-linejoin="round" stroke-linecap="round"/>'
        f'<line x1="{X(cur_x):.1f}" y1="{T}" x2="{X(cur_x):.1f}" y2="{H - B}" stroke="#493A31" stroke-width="1.2" stroke-dasharray="3 4" opacity=".5"/>'
        f'<circle cx="{X(cur_x):.1f}" cy="{Y(cur_y):.1f}" r="8" fill="#FFFFFF" stroke="#493A31" stroke-width="3.5"/>'
        f'<circle cx="{X(cur_x):.1f}" cy="{Y(cur_y):.1f}" r="3" fill="{blend(cur_y)}"/>'
        f'<text x="{(L + W - R) / 2}" y="{H - 2}" text-anchor="middle" font-size="11" fill="#927E6D" font-weight="700">{unit}</text></svg>')


n_records = len(raw_data) if raw_data is not None else METRICS["train_rows"] + METRICS["validation_rows"] + METRICS["test_rows"]
n_fail = int(raw_data["Machine failure"].sum()) if raw_data is not None else 339
tn, fp = METRICS["confusion_matrix"][0]
fn, tp = METRICS["confusion_matrix"][1]
html(f"""
<div class="topbar"><div class="brand"><span class="logo">◈</span><div><b>PULSEWISE</b><small>Predictive maintenance · command center</small></div></div>
<div class="chips"><span class="chip live"><i></i>Model online</span><span class="chip">Alert limit <b>{THRESHOLD:.1%}</b></span>
<span class="chip">Engine <b>{str(DEVICE).upper()}</b></span><span class="chip">Pipeline <b>SVM → MLP</b></span></div></div>
<div class="headline"><div><div class="eyebrow" style="align-self:flex-start;margin-bottom:1rem;background:rgba(255,237,185,.10);border-color:rgba(255,237,185,.24);color:#FFEDB9">PREDICTIVE INTELLIGENCE SYSTEM</div><h1>Hear the machine <em>before it breaks.</em></h1>
<p>Pulsewise fuses a calibrated Support Vector Machine with a neural Perceptron to turn raw operating readings
into an early, explainable failure warning, so maintenance happens on your schedule, not the machine's.</p></div>
<div class="kpis">
<div class="kpi"><b>{METRICS['accuracy']:.2%}</b><span>TEST ACCURACY · HELD-OUT DATA</span></div>
<div class="kpi"><b>{n_records:,}</b><span>machine records studied</span></div>
<div class="kpi"><b>{n_fail:,}</b><span>real failures in dataset</span></div>
<div class="kpi"><b>{METRICS['recall']:.1%}</b><span>failure recall on held-out data</span></div>
</div></div>
""")

col_in, col_out = st.columns([0.92, 1.08], gap="large")

with col_in:
    html("""
    <div class="panel-heading">
        <div class="panel-icon">⌁</div>
        <div>
            <div class="panel-h">01 · SENSOR INPUT</div>
            <div class="panel-desc">Configure the machine's operating conditions.</div>
        </div>
    </div>
    """)
    st.selectbox("Quick scenario", list(SCENARIOS), key="scenario", on_change=apply_scenario)
    with st.container(border=True):
        sensor_left, sensor_right = st.columns(2, gap="medium")
        with sensor_left:
            st.selectbox("Machine type", ["L", "M", "H"], key="m_type")
            st.number_input("Air temperature (K)", 295.0, 305.0, step=0.1, format="%.1f", key="air")
            st.number_input("Rotational speed (rpm)", 1000, 3000, step=10, key="rpm")
        with sensor_right:
            st.number_input("Process temperature (K)", 305.0, 315.0, step=0.1, format="%.1f", key="proc")
            st.number_input("Torque (Nm)", 3.0, 80.0, step=0.1, format="%.1f", key="torque")
            st.number_input("Tool wear (min)", 0, 260, step=1, key="wear")
    st.caption("Choose a preset or adjust the readings manually. The assessment updates automatically.")

S = st.session_state
current = (S.m_type, S.air, S.proc, S.rpm, S.torque, S.wear)
input_frame = make_row(*current)

try:
    svm_p, final = predict_batch(input_frame)
    svm_probability, final_probability = float(svm_p[0]), float(final[0])
    is_risk = final_probability >= THRESHOLD
    modes = failure_modes(*current)
except Exception as exc:
    st.error("Prediction could not be completed. Check the hybrid model artifacts.")
    st.exception(exc)
    st.stop()

with col_out:
    html("""
    <div class="panel-heading">
        <div class="panel-icon verdict-icon">◈</div>
        <div>
            <div class="panel-h">02 · LIVE VERDICT</div>
            <div class="panel-desc">Hybrid model assessment for the current readings.</div>
        </div>
    </div>
    """)
    pill, label = ("high", "Elevated risk") if is_risk else ("low", "Normal operating range")
    if is_risk:
        steps = [ACTIONS[m["name"]] for m in modes if m["status"] == "crit"] or [
            "The combination of readings looks like past failures even though no single rule is broken. Schedule an inspection."
        ]
        actions = "<ul class='actions'>" + "".join(f"<li>{x}</li>" for x in steps[:3]) + "<li>Prioritise this machine before the next production cycle.</li></ul>"
    else:
        watch = [m["name"].lower() for m in modes if m["status"] == "watch"]
        extra = f" Keep an eye on {', '.join(watch)}." if watch else ""
        actions = f"<p style='margin:.4rem 0 0;font-size:.9rem;line-height:1.6'>Continue routine monitoring. No alert at the current threshold.{extra}</p>"
    html(f"""
    <div class="result{' alert' if is_risk else ''}">
        <div class="result-label">FINAL FAILURE PROBABILITY · MLP</div>
        {gauge_svg(final_probability, THRESHOLD)}
        <div style="text-align:center"><span class="pill {pill}">{label}</span></div>
        <div class="bar"><div style="width:{final_probability * 100:.1f}%"></div></div>
        <div class="verdict-foot">
            <span>Decision threshold</span><b>{THRESHOLD:.1%}</b>
        </div>
        <hr>
        <b>Recommended response</b>{actions}
    </div>
    """)
    st.write("")
    x, y = st.columns(2, gap="small")
    with x:
        html(f'<div class="metric"><div class="label">STAGE 1 · SVM SIGNAL</div><div class="value">{svm_probability:.1%}</div><div class="note">Intermediate probability</div></div>')
    with y:
        html('<div class="metric"><div class="label">STAGE 2 · MLP INPUT</div><div class="value">9 features</div><div class="note">8 sensor features + SVM score</div></div>')
    export = input_frame.copy()
    export["svm_probability"], export["final_failure_probability"] = svm_probability, final_probability
    export["decision_threshold"], export["final_prediction"] = THRESHOLD, int(is_risk)
    st.write("")
    st.download_button("Download assessment", export.to_csv(index=False).encode("utf-8"),
                       file_name="pulsewise_assessment.csv", mime="text/csv", use_container_width=True)

col_why = st.container()
with col_why:
    html("""
    <div class="why-heading">
        <div>
            <div class="eyebrow">LIVE DIAGNOSTICS</div>
            <div class="section-title">03 · Why it reacts</div>
            <div class="section-sub">Four operating rules provide context for the model's prediction. Each indicator shows how close the current reading is to its observed failure boundary.</div>
        </div>
        <div class="why-tag">RULE-BASED EXPLANATION</div>
    </div>
    """)
    cards = ""
    for m in modes:
        state_label = {"ok": "Healthy", "watch": "Watch", "crit": "Over limit"}[m["status"]]
        bar_color = {"ok": "#668A68", "watch": "#FFCB56", "crit": "#FF7E7E"}[m["status"]]
        cards += (f'<div class="mode {m["status"]}"><div class="m-top"><span class="m-name">{m["icon"]} {m["name"]}</span>'
                  f'<span class="st-pill st-{m["status"]}">{state_label}</span></div>'
                  f'<div class="m-val">{m["value"]}</div><div class="m-rule">{m["rule"]}</div>'
                  f'<div class="m-bar"><i style="width:{min(m["d"], 1) * 100:.0f}%;background:{bar_color}"></i></div></div>')
    html(f'<div class="modes diagnostics-grid">{cards}</div>')
    st.caption("These rules are explanatory indicators derived from patterns in the historical data. The hybrid SVM → MLP model remains responsible for the final probability.")

st.write("")
st.write("")
st.write("")
st.write("")

tab_story, tab_lab, tab_fleet, tab_impact, tab_hood = st.tabs(
    ["Case files", "What-if lab", "Fleet monitor", "Business impact", "Under the hood"])

with tab_story:
    html('<div class="eyebrow">Case files</div><div class="section-title">Seven machines, seven stories</div>'
         '<div class="section-sub">Every set of readings below is a <b>real record</b> from the held-out test data, '
         'which the model never saw during training. The narrative around it is illustrative. '
         'Press a button and watch the live assessment above react.</div>')
    cols = st.columns(2, gap="large")
    for i, case in enumerate(CASES):
        with cols[i % 2]:
            with st.container(border=True):
                v = case["vals"]
                html(f"""
                <div class="story"><span class="tagpill {case['cls']}">{case['tag']}</span>
                <h3>{case['title']}</h3><p>{case['story']}</p>
                <div class="meta"><span>Record UDI {case['udi']}</span><span>Type {v['m_type']}</span>
                <span>{v['rpm']:,} rpm</span><span>{v['torque']} Nm</span><span>{v['wear']} min wear</span>
                <span>Real outcome: {case['outcome']}</span></div></div>
                """)
                st.button("Load into live assessment", key=f"case_{case['key']}",
                          on_click=load_case, args=(case["key"],), use_container_width=True)

with tab_lab:
    html('<div class="eyebrow">What-if lab</div><div class="section-title">Slide one reading, watch the risk move</div>'
         '<div class="section-sub">Keep every other reading as set above and sweep a single one across its full range. '
         'The dot is your machine right now.</div>')
    sweeps = {
        "Tool wear (min)": ("wear", 0, 260, "Tool wear [min]"),
        "Torque (Nm)": ("torque", 3.0, 80.0, "Torque [Nm]"),
        "Rotational speed (rpm)": ("rpm", 1000, 3000, "Rotational speed [rpm]"),
        "Process temperature (K)": ("proc", 305.0, 315.0, "Process temperature [K]"),
        "Air temperature (K)": ("air", 295.0, 305.0, "Air temperature [K]"),
    }
    choice = st.radio("Reading to sweep", list(sweeps), horizontal=True, label_visibility="collapsed")
    skey, lo, hi, col_name = sweeps[choice]
    xs = np.linspace(lo, hi, 70)
    sweep_frame = pd.concat([input_frame] * len(xs), ignore_index=True)
    sweep_frame[col_name] = xs
    _, ys = predict_batch(sweep_frame)
    cross = next((float(x) for x, yv in zip(xs, ys) if yv >= THRESHOLD), None)
    with st.container(border=True):
        html(curve_svg(list(xs), list(map(float, ys)), THRESHOLD, float(S[skey]), final_probability, choice))
    if cross is None:
        msg = f"Across the full range of {choice.lower()}, the risk never reaches the alert limit with your other readings."
    elif final_probability >= THRESHOLD:
        msg = f"Your machine is already over the alert limit. The risk first crosses it near <b>{cross:,.1f}</b>."
    else:
        msg = f"With your other readings, the alert fires once {choice.lower()} reaches about <b>{cross:,.1f}</b>."
    html(f'<div class="note-box">{msg}</div>')

with tab_fleet:
    html('<div class="eyebrow">Fleet monitor</div><div class="section-title">1,500 unseen machines, scored live</div>'
         '<div class="section-sub">This is the held-out test fleet, rebuilt with the exact split used for validation and scored by the hybrid model right now. '
         'Reveal the real outcomes to see how the alerts held up.</div>')
    if fleet is None:
        st.info("Add DL/Data/data.csv to enable the fleet monitor.")
    else:
        alerts = int(fleet["alert"].sum())
        caught = int(((fleet["alert"] == 1) & (fleet["Machine failure"] == 1)).sum())
        total_fail = int(fleet["Machine failure"].sum())
        k = st.columns(4)
        for col, (lab, val, note) in zip(k, [("Machines scored", f"{len(fleet):,}", "held-out test split"),
                                             ("Alerts raised", f"{alerts}", f"{alerts / len(fleet):.1%} of the fleet"),
                                             ("Real failures", f"{total_fail}", "in this fleet"),
                                             ("Caught in advance", f"{caught}", f"{caught / total_fail:.0%} recall")]):
            col.markdown(f'<div class="metric"><div class="label">{lab}</div><div class="value">{val}</div><div class="note">{note}</div></div>',
                         unsafe_allow_html=True)
        st.write("")
        c1, c2, c3 = st.columns([1.2, 1, 1])
        view = c1.radio("Show", ["Highest risk first", "Random sample"], horizontal=True)
        count = c2.select_slider("Machines", options=[24, 36, 48, 72, 96], value=48)
        reveal = c3.toggle("Reveal real outcomes", value=False)
        sample = fleet.sort_values("risk", ascending=False).head(count) if view == "Highest risk first" \
            else fleet.sample(count, random_state=7).sort_values("risk", ascending=False)
        cells = ""
        for _, row in sample.iterrows():
            mark = ""
            if reveal:
                failed = row["Machine failure"] == 1
                mark = f'<span class="rv" style="color:{"#FF7E7E" if failed else "#668A68"}">{"✕" if failed else "✓"}</span>'
            cells += (f'<div class="cell{" alert" if row["alert"] else ""}" style="--c:{blend(row["risk"])}">'
                      f'<div class="id">M-{int(row["UDI"]):05d}</div><div class="rk">{row["risk"]:.0%}</div>{mark}</div>')
        legend = ('<div class="legend"><span>Tile colour = failure risk (green low, orange high)</span>'
                  '<span>Pulsing ring = alert raised</span>' +
                  ('<span>✕ failed · ✓ ran fine</span>' if reveal else '') + '</div>')
        html(legend + f'<div class="grid">{cells}</div>')

with tab_impact:
    html('<div class="eyebrow">Business impact</div><div class="section-title">What does an early warning save?</div>'
         '<div class="section-sub">Detection rates come from the held-out test results. The costs are <b>placeholders</b>: replace them with your plant\'s real numbers.</div>')
    base_rate = n_fail / n_records
    recall, precision = METRICS["recall"], METRICS["precision"]
    a, b = st.columns([1, 1.15], gap="large")
    with a:
        with st.container(border=True):
            runs = st.number_input("Machine runs per year", 1000, 5_000_000, 50_000, 1000)
            c_fail = st.number_input("Cost of an unplanned failure (USD)", 100, 5_000_000, 5000, 100)
            c_plan = st.number_input("Cost of a planned repair (USD)", 0, 1_000_000, 800, 50)
            c_insp = st.number_input("Cost of one inspection (USD)", 0, 100_000, 60, 10)
            st.caption(f"Failure rate {base_rate:.2%} (from data) · recall {recall:.1%} · precision {precision:.1%} (held-out test).")
    failures = runs * base_rate
    caught_n = failures * recall
    missed_n = failures - caught_n
    alerts_n = caught_n / precision
    false_n = alerts_n - caught_n
    cost_without = failures * c_fail
    cost_with = caught_n * c_plan + missed_n * c_fail + alerts_n * c_insp
    saving = cost_without - cost_with
    with b:
        verdict = "estimated annual saving" if saving >= 0 else "estimated annual loss at these costs"
        html(f"""
        <div class="save"><span>{verdict}</span><b>{money(abs(saving))}</b>
        <p>{caught_n:,.0f} of {failures:,.0f} expected failures are turned into planned repairs.
        {false_n:,.0f} false alarms cost {money(false_n * c_insp)} in inspections.</p></div>
        """)
        top = max(cost_without, cost_with, 1)
        html(f"""
        <div style="margin-top:1.1rem">
        <div class="cmp"><span>Without Pulsewise</span><div class="tr"><i style="width:{cost_without / top * 100:.0f}%;background:#FF7E7E"></i></div><b>{money(cost_without)}</b></div>
        <div class="cmp"><span>With Pulsewise</span><div class="tr"><i style="width:{cost_with / top * 100:.0f}%;background:#668A68"></i></div><b>{money(cost_with)}</b></div></div>
        """)
    st.caption("A simplified estimate: it assumes every alert is inspected and every caught failure becomes one planned repair. It is not a financial guarantee.")

with tab_hood:
    html('<div class="eyebrow">One intelligent pipeline</div><div class="section-title">How Pulsewise makes a decision</div>'
         '<div class="section-sub">No model switching. The machine-learning stage feeds the deep-learning stage automatically.</div>')
    p1, p2, p3 = st.columns(3, gap="medium")
    p1.markdown('<div class="stage"><div class="num">01 · MACHINE LEARNING</div><div class="name">SVM signal</div><div class="desc">Estimates an initial failure probability from the six machine readings.</div></div>', unsafe_allow_html=True)
    p2.markdown('<div class="stage"><div class="num">02 · FEATURE FUSION</div><div class="name">Context enrichment</div><div class="desc">Appends the SVM probability to eight encoded and scaled sensor features.</div></div>', unsafe_allow_html=True)
    p3.markdown('<div class="stage final"><div class="num">03 · DEEP LEARNING</div><div class="name">MLP final decision</div><div class="desc">Learns from all nine signals and produces the final risk probability.</div></div>', unsafe_allow_html=True)
    st.write("")

    l, r = st.columns([1.35, 1], gap="large")
    with l:
        html('<div class="section-title" style="font-size:1.2rem">Model leaderboard</div>'
             '<div class="section-sub">Every model was scored on the same held-out test set, each with a threshold chosen on validation data only.</div>')
        rows = [("Hybrid SVM → MLP", METRICS["precision"], METRICS["recall"], METRICS["f1"], METRICS["roc_auc"], True)]
        if COMPARE_PATH.exists():
            for _, m in pd.read_csv(COMPARE_PATH).iterrows():
                rows.append((m["Model"], m["precision"], m["recall"], m["f1"], m["roc_auc"], False))
        rows.sort(key=lambda t: -t[3])
        body = ""
        for name, pr, rc, f1, auc, live in rows:
            badge = '<span class="badge">serving here</span>' if live else ""
            body += (f'<tr class="row{" live" if live else ""}"><td>{name}{badge}</td>'
                     f'<td>{pr:.1%}</td><td><span class="mini"><i style="width:{rc * 100:.0f}%"></i></span>{rc:.1%}</td>'
                     f'<td>{f1:.1%}</td><td>{auc:.1%}</td></tr>')
        html(f'<table class="board"><tr><th>Model</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th></tr>{body}</table>')
    with r:
        html('<div class="section-title" style="font-size:1.2rem">What happened on the test set</div>'
             f'<div class="section-sub">Of {tp + fn} real failures, {tp} were flagged in advance.</div>'
             f'<div class="cm"><div class="tn"><b>{tn:,}</b><span>Healthy, no alarm</span></div>'
             f'<div class="fp"><b>{fp}</b><span>False alarms</span></div>'
             f'<div class="fn"><b>{fn}</b><span>Missed failures</span></div>'
             f'<div class="tp"><b>{tp}</b><span>Failures caught</span></div></div>')
    st.write("")
    html('<div class="section-title" style="font-size:1.2rem">Test performance</div>')
    mc = st.columns(6)
    for col, (lab, key) in zip(mc, [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
                                    ("F1 score", "f1"), ("PR-AUC", "pr_auc"), ("ROC-AUC", "roc_auc")]):
        col.markdown(f'<div class="metric"><div class="label">{lab}</div><div class="value">{METRICS[key]:.1%}</div></div>', unsafe_allow_html=True)
    st.caption(f"Test set: {METRICS['test_rows']:,} observations · Training set: {METRICS['train_rows']:,} · "
               f"Validation set: {METRICS['validation_rows']:,} · Validation-selected threshold: {THRESHOLD:.3f}")
    with st.expander("Technical details & evaluation notes"):
        st.write("**Architecture:** calibrated SVM probability + transformed sensor features → 9-input MLP → final failure probability.")
        st.write("**Leakage control:** MLP training used five-fold out-of-fold SVM probabilities. SVM was then refitted on the full training split for validation, test and inference.")
        st.write("**Threshold:** selected using validation data only; the held-out test set was reserved for final reporting.")
        st.write("**Class imbalance:** failures are about 3.4% of records, so accuracy alone is misleading; precision, recall and PR-AUC are the metrics to watch.")
        st.code(json.dumps({k: v for k, v in METRICS.items() if k != "confusion_matrix"}, indent=2), language="json")

html('<div class="footer">PULSEWISE · HYBRID PREDICTIVE MAINTENANCE · SVM + MULTI-LAYER PERCEPTRON</div>')
