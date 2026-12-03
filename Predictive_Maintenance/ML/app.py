from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import to_rgba
from sklearn.metrics import (
    confusion_matrix, classification_report, average_precision_score, roc_auc_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_curve, precision_recall_curve,
)

BASE = Path(__file__).resolve().parent
OUT = BASE / "final_model_results"
MODEL_PATH = OUT / "final_model.joblib"
TEST_PATH = OUT / "holdout_test.csv"
RESULTS_PATH = OUT / "model_comparison.csv"

CREAM, RED, OLIVE, AMBER = "#FFFAF0", "#E03F4F", "#81912F", "#F8C463"
INK, MUTED, LINE, SOFT, GOLD = "#2B2A22", "#7A7566", "#EADFC6", "#FBF0D9", "#D99A1E"
BRAND = "Pulsewise"

st.set_page_config(page_title=f"{BRAND} | Predict machine failures before they happen", page_icon="⚙️",
                   layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,800&family=DM+Sans:wght@400;500;700&display=swap');
:root{--cream:#FFFAF0;--red:#E03F4F;--olive:#81912F;--amber:#F8C463;--ink:#2B2A22;--muted:#7A7566;--line:#EADFC6;--soft:#FBF0D9;color-scheme:light;}
html{scroll-behavior:smooth;}
html,body,[class*="css"],.stApp{font-family:'DM Sans',system-ui,sans-serif;color:var(--ink);}
.stApp{background:radial-gradient(circle at 95% -5%,rgba(248,196,99,.40) 0,transparent 36%),radial-gradient(circle at -5% 100%,rgba(129,145,47,.20) 0,transparent 40%),radial-gradient(circle at 50% 50%,rgba(224,63,79,.04) 0,transparent 50%),var(--cream);}
.block-container{padding-top:1rem;padding-bottom:3rem;max-width:1380px;}
header[data-testid="stHeader"]{background:transparent;}
h1,h2,h3,h4{font-family:'Fraunces',Georgia,serif;letter-spacing:-.02em;color:var(--ink) !important;}
a{text-decoration:none;}

/* NAV */
.nav{display:flex;align-items:center;justify-content:space-between;gap:1rem;background:#fff;border:1px solid var(--line);border-radius:18px;padding:.6rem .8rem .6rem 1.1rem;margin-bottom:1rem;box-shadow:0 8px 20px rgba(129,145,47,.10);flex-wrap:wrap;}
.brand{display:flex;align-items:center;gap:.55rem;font-family:'Fraunces',serif;font-weight:800;font-size:1.35rem;color:var(--ink) !important;}
.logo{width:34px;height:34px;border-radius:11px;display:grid;place-items:center;background:linear-gradient(135deg,var(--amber),var(--red));color:#fff;font-size:1rem;}
.navlinks{display:flex;gap:1.4rem;flex-wrap:wrap;}
.navlinks a{color:var(--muted) !important;font-weight:700;font-size:.9rem;}
.navlinks a:hover{color:var(--ink) !important;}
.btn{display:inline-block;padding:.65rem 1.25rem;border-radius:13px;font-weight:700;font-size:.92rem;transition:transform .15s ease,box-shadow .15s ease;}
.btn:hover{transform:translateY(-2px);}
.btn-dark{background:var(--ink);color:#FFFAF0 !important;}
.btn-amber{background:var(--amber);color:#2B2A22 !important;box-shadow:0 10px 22px rgba(248,196,99,.35);}
.btn-ghost{background:rgba(255,250,240,.12);color:#FFFAF0 !important;border:1px solid rgba(255,250,240,.3);}

/* HERO */
.hero{position:relative;overflow:hidden;border-radius:30px;padding:2.4rem 2.4rem 1.6rem;margin-bottom:1.2rem;
 background:linear-gradient(125deg,#25241c 0%,#363526 55%,#4a4a2c 100%);box-shadow:0 24px 50px rgba(43,42,34,.25);}
.blob{position:absolute;border-radius:50%;filter:blur(.5px);animation:float 9s ease-in-out infinite;}
.b1{width:300px;height:300px;right:-80px;top:-90px;background:var(--amber);}
.b2{width:190px;height:190px;right:150px;bottom:-110px;background:var(--red);animation-delay:-3s;}
.b3{width:90px;height:90px;right:330px;top:30px;background:var(--olive);animation-delay:-6s;opacity:.9;}
@keyframes float{0%,100%{transform:translateY(0) scale(1)}50%{transform:translateY(16px) scale(1.05)}}
.hero-top{display:flex;gap:.6rem;align-items:center;position:relative;z-index:2;flex-wrap:wrap;}
.badge{background:var(--olive);color:#fff !important;font-size:.7rem;font-weight:700;letter-spacing:.16em;text-transform:uppercase;padding:.32rem .8rem;border-radius:999px;}
.live{display:inline-flex;gap:.45rem;align-items:center;color:#FFFAF0 !important;font-size:.78rem;font-weight:600;background:rgba(255,250,240,.12);padding:.3rem .8rem;border-radius:999px;}
.pulse{width:9px;height:9px;border-radius:50%;background:#B6CB4A;animation:pulse 1.8s infinite;}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(182,203,74,.7)}100%{box-shadow:0 0 0 12px rgba(182,203,74,0)}}
.hero-title{font-family:'Fraunces',serif;font-size:3.4rem;font-weight:800;line-height:1.05;margin:.9rem 0 .5rem;color:#FFFAF0 !important;position:relative;z-index:2;}
.hero-title em{font-style:normal;color:var(--amber);}
.hero-sub{color:#e9e0c8 !important;max-width:620px;margin:0 0 1.2rem;position:relative;z-index:2;font-size:1.05rem;}
.hero-cta{display:flex;gap:.7rem;flex-wrap:wrap;margin-bottom:1.6rem;position:relative;z-index:2;}
.kstrip{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.8rem;position:relative;z-index:2;}
.kitem{background:rgba(255,250,240,.10);border:1px solid rgba(255,250,240,.18);border-radius:16px;padding:.75rem 1rem;backdrop-filter:blur(6px);}
.kitem .k{font-size:.68rem;letter-spacing:.12em;text-transform:uppercase;color:#d8cfb4 !important;font-weight:700;}
.kitem .v{font-family:'Fraunces',serif;font-size:1.55rem;font-weight:800;color:#FFFAF0 !important;}
@media(max-width:800px){.kstrip{grid-template-columns:repeat(2,1fr);}.hero-title{font-size:2.2rem;}.navlinks{display:none;}}

/* INDUSTRY STRIP */
.strip{display:flex;align-items:center;justify-content:center;gap:.6rem 1.6rem;flex-wrap:wrap;padding:.6rem 0 1.2rem;color:var(--muted) !important;font-weight:700;font-size:.88rem;}
.strip span.lead{font-weight:500;}
.strip .chip{background:#fff;border:1px solid var(--line);border-radius:999px;padding:.3rem .9rem;color:var(--ink) !important;}

/* SECTION HEAD */
.sec{margin:3.2rem 0 1.2rem;max-width:760px;scroll-margin-top:20px;}
.sec .kick{display:inline-block;background:var(--soft);border:1px solid var(--amber);color:#8a5d0c !important;font-weight:700;font-size:.78rem;padding:.25rem .8rem;border-radius:999px;margin-bottom:.7rem;}
.sec h2{font-size:2.3rem;line-height:1.1;margin:0 0 .6rem;}
.sec p{color:var(--muted) !important;font-size:1.02rem;margin:0;}

/* STORY */
.story{display:grid;grid-template-columns:1.15fr 1fr;gap:1.2rem;}
@media(max-width:900px){.story{grid-template-columns:1fr;}}
.tl{background:#fff;border:1px solid var(--line);border-radius:24px;padding:1.5rem 1.6rem;box-shadow:0 10px 26px rgba(129,145,47,.09);}
.tl .ev{display:grid;grid-template-columns:72px 1fr;gap:1rem;position:relative;padding-bottom:1.3rem;}
.tl .ev:last-child{padding-bottom:0;}
.tl .ev:before{content:"";position:absolute;left:79px;top:.9rem;bottom:-.3rem;width:2px;background:var(--line);}
.tl .ev:last-child:before{display:none;}
.tl .tm{font-family:'Fraunces',serif;font-weight:800;font-size:1.05rem;color:var(--ink) !important;}
.tl .tx b{color:var(--ink) !important;}
.tl .tx{color:#4b493e !important;font-size:.95rem;position:relative;padding-left:1.3rem;}
.tl .tx:before{content:"";position:absolute;left:-.55rem;top:.4rem;width:12px;height:12px;border-radius:50%;background:var(--dot,var(--amber));border:3px solid #fff;box-shadow:0 0 0 1px var(--line);}
.tl .bad{--dot:var(--red);}.tl .good{--dot:var(--olive);}
.vs{display:grid;gap:1rem;}
.vsbox{border-radius:22px;padding:1.2rem 1.4rem;border:1px solid var(--line);background:#fff;box-shadow:0 10px 26px rgba(129,145,47,.09);}
.vsbox.before{background:#FFF1F2;border-color:#F4C5CA;}
.vsbox.after{background:#F6F9E8;border-color:#D5DEA6;}
.vsbox h4{margin:0 0 .5rem;font-size:1.15rem;}
.vsbox ul{margin:0;padding-left:1.1rem;color:#3b392f !important;font-size:.93rem;}
.vsbox li{margin:.25rem 0;color:#3b392f !important;}
.disc{color:var(--muted) !important;font-size:.78rem;margin-top:.6rem;}

/* GRIDS */
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:1rem;}
.feat{background:#fff;border:1px solid var(--line);border-radius:20px;padding:1.2rem 1.3rem;box-shadow:0 10px 26px rgba(129,145,47,.08);transition:transform .2s ease,box-shadow .2s ease;}
.feat:hover{transform:translateY(-4px);box-shadow:0 16px 34px rgba(129,145,47,.18);}
.feat .ic{width:46px;height:46px;border-radius:14px;display:grid;place-items:center;font-size:1.35rem;background:var(--soft);margin-bottom:.7rem;}
.feat h4{margin:0 0 .3rem;font-size:1.1rem;}
.feat p{margin:0;color:var(--muted) !important;font-size:.92rem;}
.flow{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:1rem;}
.flow .st{background:#fff;border:1px solid var(--line);border-radius:22px;padding:1.3rem;position:relative;}
.flow .st .n{width:40px;height:40px;border-radius:12px;background:var(--olive);color:#fff !important;display:grid;place-items:center;font-weight:800;margin-bottom:.7rem;}
.flow .st h4{margin:0 0 .3rem;}
.flow .st p{margin:0;color:var(--muted) !important;font-size:.92rem;}

/* PERSONA */
.persona{display:grid;grid-template-columns:auto 1fr;gap:1.3rem;align-items:center;background:linear-gradient(120deg,#fff,var(--soft));border:1px solid var(--line);border-radius:26px;padding:1.6rem 1.8rem;box-shadow:0 10px 26px rgba(129,145,47,.09);}
.avatar{width:84px;height:84px;border-radius:50%;background:linear-gradient(135deg,var(--olive),var(--amber));display:grid;place-items:center;font-size:2.2rem;}
.persona q{font-family:'Fraunces',serif;font-size:1.35rem;line-height:1.35;color:var(--ink) !important;quotes:none;display:block;}
.persona .who{margin-top:.6rem;color:var(--muted) !important;font-size:.85rem;font-weight:700;}
@media(max-width:700px){.persona{grid-template-columns:1fr;}}

/* ROADMAP */
.road{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:1rem;}
.rcol{background:#fff;border:1px solid var(--line);border-radius:22px;padding:1.2rem 1.3rem;border-top:6px solid var(--c,var(--olive));}
.rcol h4{margin:0 0 .6rem;font-size:1.1rem;}
.rcol ul{margin:0;padding-left:1.1rem;color:#3b392f !important;font-size:.92rem;}
.rcol li{margin:.3rem 0;color:#3b392f !important;}

/* CTA + FOOTER */
.cta{margin-top:3rem;border-radius:30px;padding:2.6rem 2rem;text-align:center;background:linear-gradient(120deg,var(--olive),#9aab3b 60%,var(--amber));box-shadow:0 18px 40px rgba(129,145,47,.30);position:relative;overflow:hidden;}
.cta h2{color:#fff !important;font-size:2.4rem;margin:0 0 .5rem;}
.cta p{color:#FFFAF0 !important;max-width:560px;margin:0 auto 1.3rem;}
.footer{display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap;margin-top:2rem;padding-top:1.2rem;border-top:1px solid var(--line);color:var(--muted) !important;font-size:.85rem;}
.footer a{color:var(--muted) !important;margin-left:1.2rem;font-weight:700;}

/* TABS */
.stTabs [data-baseweb="tab-list"]{gap:.4rem;background:#fff;border:1px solid var(--line);padding:.4rem;border-radius:18px;width:fit-content;box-shadow:0 8px 20px rgba(129,145,47,.10);margin-bottom:1rem;}
.stTabs [data-baseweb="tab"]{height:2.7rem;border-radius:13px;padding:0 1.2rem;background:transparent;}
.stTabs [data-baseweb="tab"] p{color:#2B2A22 !important;font-weight:700;}
.stTabs [aria-selected="true"]{background:var(--ink) !important;}
.stTabs [aria-selected="true"] p{color:#FFFAF0 !important;}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none;}

/* CARDS */
.card{background:#fff;border:1px solid var(--line);border-radius:20px;padding:1.05rem 1.3rem;box-shadow:0 10px 26px rgba(129,145,47,.09);position:relative;overflow:hidden;height:100%;transition:transform .2s ease,box-shadow .2s ease;}
.card:hover{transform:translateY(-4px);box-shadow:0 16px 34px rgba(129,145,47,.18);}
.card:before{content:"";position:absolute;left:0;top:0;bottom:0;width:6px;background:var(--accent,var(--amber));}
.card .lbl{color:#7A7566 !important;font-size:.74rem;font-weight:700;letter-spacing:.09em;text-transform:uppercase;}
.card .val{font-family:'Fraunces',serif;font-size:2.05rem;font-weight:800;margin-top:.2rem;color:#2B2A22 !important;}
.card .sub{color:#7A7566 !important;font-size:.8rem;}
.tone-red{--accent:var(--red);}.tone-olive{--accent:var(--olive);}.tone-amber{--accent:var(--amber);}
.panel{background:#fff;border:1px solid var(--line);border-radius:24px;padding:1.3rem 1.5rem;box-shadow:0 10px 26px rgba(129,145,47,.09);}
.section-title{display:flex;align-items:center;gap:.6rem;margin:.2rem 0 .8rem;}
.section-title > span.bar{width:12px;height:28px;border-radius:6px;background:linear-gradient(var(--amber),var(--red));}
.section-title h3{margin:0;}

/* RISK */
.risk{border-radius:28px;padding:1.4rem 1.6rem 1.5rem;border:2px solid var(--tone);background:var(--bg);box-shadow:0 18px 38px var(--shadow);text-align:center;}
.gauge-svg{width:100%;max-width:430px;display:block;margin:0 auto;}
.arc-fill{animation:fillarc 1.3s cubic-bezier(.2,.9,.2,1);}
@keyframes fillarc{from{stroke-dasharray:0 100}}
.needle{animation:sweep 1.4s cubic-bezier(.2,.9,.2,1);}
@keyframes sweep{from{transform:rotate(-90deg)}}
.risk-pct{font-family:'Fraunces',serif;font-size:4.2rem;font-weight:800;line-height:1;color:var(--tone) !important;margin-top:-.4rem;}
.risk-cap{font-size:.74rem;letter-spacing:.14em;font-weight:700;color:#7A7566 !important;}
.pill{display:inline-block;margin-top:.7rem;padding:.45rem 1.2rem;border-radius:999px;background:var(--tone);color:#fff !important;font-weight:700;letter-spacing:.06em;font-size:.85rem;}
.action{margin-top:1rem;text-align:left;background:rgba(255,255,255,.75);border-left:6px solid var(--tone);border-radius:14px;padding:.8rem 1rem;font-size:.9rem;color:#2B2A22 !important;}
.action b{color:#2B2A22 !important;}
.note{background:var(--soft);border:1px dashed var(--amber);border-radius:14px;padding:.8rem 1rem;color:#2B2A22 !important;font-size:.88rem;}
.step{background:#fff;border:1px solid var(--line);border-radius:18px;padding:1rem;height:100%;text-align:center;}
.step .n{width:38px;height:38px;border-radius:12px;background:var(--olive);color:#fff !important;display:grid;place-items:center;margin:0 auto .5rem;font-weight:800;}
.step .t{font-weight:700;color:#2B2A22 !important;font-size:.9rem;}
.winner{background:linear-gradient(120deg,var(--olive),#9aab3b);border-radius:22px;padding:1.2rem 1.5rem;color:#fff !important;box-shadow:0 14px 30px rgba(129,145,47,.35);}
.winner *{color:#fff !important;}
.winner .big{font-family:'Fraunces',serif;font-size:2rem;font-weight:800;}

/* BUTTONS */
div.stButton > button{border-radius:13px;border:2px solid var(--line);background:#fff;color:#2B2A22 !important;font-weight:700;transition:all .15s ease;}
div.stButton > button p{color:#2B2A22 !important;}
div.stButton > button:hover{border-color:var(--red);transform:translateY(-2px);box-shadow:0 8px 16px rgba(224,63,79,.18);}
[data-testid="stDownloadButton"] button{border-radius:13px;border:2px solid var(--olive);background:var(--olive);font-weight:700;}
[data-testid="stDownloadButton"] button p{color:#fff !important;}
[data-testid="stDownloadButton"] button:hover{background:#6b7a22;border-color:#6b7a22;}

/* FORCE LIGHT LOOK (even if Streamlit is in dark theme) */
[data-testid="stWidgetLabel"] p,[data-testid="stWidgetLabel"] label,[data-testid="stWidgetLabel"] span,
[data-testid="stSliderThumbValue"],[data-testid="stTickBarMin"],[data-testid="stTickBarMax"],
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li,
[data-testid="stMetricLabel"],[data-testid="stMetricValue"]{color:#2B2A22 !important;}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:#7A7566 !important;}
[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="select"] > div{background:#fff !important;border:1px solid #E3D6B5 !important;border-radius:12px !important;}
[data-baseweb="input"] input,[data-baseweb="select"] div,[data-baseweb="select"] span{color:#2B2A22 !important;-webkit-text-fill-color:#2B2A22 !important;}
[data-testid="stNumberInput"] button{background:#FBF0D9 !important;color:#2B2A22 !important;border:0 !important;}
[data-testid="stNumberInput"] button svg{fill:#2B2A22 !important;}
[data-baseweb="popover"] ul,[data-baseweb="popover"] li,[data-baseweb="menu"]{background:#fff !important;color:#2B2A22 !important;}
[data-baseweb="popover"] li:hover{background:#FBF0D9 !important;}
[data-testid="stAlert"] p{color:#2B2A22 !important;}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:14px;background:#fff;}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary p{color:#2B2A22 !important;}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden;}
hr{border-color:#EADFC6 !important;}
@media (prefers-reduced-motion:reduce){.blob,.pulse,.arc-fill,.needle{animation:none !important;}html{scroll-behavior:auto;}}
</style>
""", unsafe_allow_html=True)


def H(s):
    return "".join(x.strip() for x in s.splitlines())


def card(label, value, tone="amber", sub=""):
    return H(f'<div class="card tone-{tone}"><div class="lbl">{label}</div><div class="val">{value}</div><div class="sub">{sub}</div></div>')


def section(title):
    st.markdown(f'<div class="section-title"><span class="bar"></span><h3>{title}</h3></div>', unsafe_allow_html=True)


def sec_head(kicker, title, sub="", anchor=""):
    st.markdown(H(f'<div class="sec" id="{anchor}"><span class="kick">{kicker}</span><h2>{title}</h2><p>{sub}</p></div>'),
                unsafe_allow_html=True)


def gauge_svg(p, thr, color):
    arc = "M20 110 A90 90 0 0 1 200 110"
    ang, tang = -90 + 180 * p, -90 + 180 * thr
    return H(f"""
    <svg viewBox="0 0 220 128" class="gauge-svg">
      <defs><linearGradient id="gg" x1="0" x2="1" y1="0" y2="0">
        <stop offset="0" stop-color="{OLIVE}"/><stop offset=".55" stop-color="{AMBER}"/><stop offset="1" stop-color="{RED}"/>
      </linearGradient></defs>
      <path d="{arc}" pathLength="100" fill="none" stroke="{LINE}" stroke-width="16" stroke-linecap="round"/>
      <path class="arc-fill" d="{arc}" pathLength="100" fill="none" stroke="url(#gg)" stroke-width="16" stroke-linecap="round" stroke-dasharray="{max(p*100, 0.6):.2f} 100"/>
      <g transform="rotate({tang:.1f} 110 110)"><line x1="110" y1="12" x2="110" y2="34" stroke="{INK}" stroke-width="2.5" stroke-dasharray="3 2.5" opacity=".7"/></g>
      <g class="needle" style="transform:rotate({ang:.1f}deg);transform-origin:110px 110px;">
        <line x1="110" y1="110" x2="110" y2="34" stroke="{color}" stroke-width="5" stroke-linecap="round"/></g>
      <circle cx="110" cy="110" r="11" fill="{INK}"/><circle cx="110" cy="110" r="4.5" fill="{CREAM}"/>
      <text x="14" y="126" font-size="8" fill="{MUTED}" font-weight="700">0%</text>
      <text x="186" y="126" font-size="8" fill="{MUTED}" font-weight="700">100%</text>
    </svg>""")


C_OK, C_BAD, C_AMB, C_DEEP, C_SAND = "#7F9238", "#E5707B", "#F2BB55", "#56631F", "#D9C9A0"
plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.5,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
})


def style_ax(fig, ax, grid_axis="y"):
    fig.patch.set_facecolor(CREAM)
    ax.set_facecolor(CREAM)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(C_SAND)
    ax.tick_params(length=0, pad=6)
    ax.grid(axis=grid_axis, color=LINE, lw=.9, ls=(0, (4, 4)))
    ax.grid(axis="x" if grid_axis == "y" else "y", visible=False)
    ax.set_axisbelow(True)


def plot_confusion(tn, fp, fn, tp):
    m = np.array([[tn, fp], [fn, tp]])
    tones = [[C_OK, C_BAD], [C_BAD, C_OK]]
    names = [["True healthy", "False alarm"], ["Missed failure", "Caught failure"]]
    mx = max(m.max(), 1)
    fig, ax = plt.subplots(figsize=(4.6, 3.7))
    fig.patch.set_facecolor(CREAM)
    ax.set_facecolor(CREAM)
    for i in range(2):
        for j in range(2):
            a = 0.14 + 0.42 * (m[i, j] / mx) ** 0.4
            ax.add_patch(FancyBboxPatch((j + .05, 1 - i + .05), .86, .86,
                                        boxstyle="round,pad=0,rounding_size=.09",
                                        fc=to_rgba(tones[i][j], a), ec=to_rgba(tones[i][j], .75), lw=1.3))
            ax.text(j + .48, 1 - i + .55, f"{m[i, j]:,}", ha="center", va="center", fontsize=20, fontweight="bold", color=INK)
            ax.text(j + .48, 1 - i + .27, names[i][j], ha="center", fontsize=8.5, color=MUTED)
    ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.set_aspect("equal")
    ax.set_xticks([.48, 1.48]); ax.set_xticklabels(["Predicted healthy", "Predicted failure"], color=INK, fontsize=9)
    ax.set_yticks([.48, 1.48]); ax.set_yticklabels(["Actual failure", "Actual healthy"], color=INK, fontsize=9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return fig


def plot_curves(y, probs):
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    fpr, tpr, _ = roc_curve(y, probs)
    pr, rc, _ = precision_recall_curve(y, probs)
    for a in axs:
        style_ax(fig, a)
    axs[0].plot([0, 1], [0, 1], color=C_SAND, lw=1.4, ls=(0, (4, 4)))
    axs[0].plot(fpr, tpr, color=C_OK, lw=2.6, solid_capstyle="round")
    axs[0].fill_between(fpr, tpr, color=C_OK, alpha=.14, lw=0)
    axs[0].set_title(f"ROC curve  ·  AUC {roc_auc_score(y, probs):.3f}", loc="left", color=INK)
    axs[0].set_xlabel("False positive rate"); axs[0].set_ylabel("True positive rate")
    axs[1].plot(rc, pr, color=GOLD, lw=2.6, solid_capstyle="round")
    axs[1].fill_between(rc, pr, color=C_AMB, alpha=.25, lw=0)
    axs[1].set_title(f"Precision-Recall  ·  AP {average_precision_score(y, probs):.3f}", loc="left", color=INK)
    axs[1].set_xlabel("Recall"); axs[1].set_ylabel("Precision")
    for a in axs:
        a.set_xlim(0, 1); a.set_ylim(0, 1.03)
    fig.tight_layout()
    return fig


def plot_sweep(y, probs, thr):
    ths = np.linspace(.05, .95, 91)
    yy = np.asarray(y)
    pred = probs[:, None] >= ths[None, :]
    tp = (pred & (yy[:, None] == 1)).sum(0)
    fp = (pred & (yy[:, None] == 0)).sum(0)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(yy.sum(), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    k = int(np.argmin(np.abs(ths - thr)))
    fig, ax = plt.subplots(figsize=(9, 3.4))
    style_ax(fig, ax)
    for vals, col, lab in [(prec, C_OK, "Precision"), (rec, C_BAD, "Recall"), (f1, GOLD, "F1")]:
        ax.plot(ths, vals, color=col, lw=2.4, label=lab, solid_capstyle="round")
        ax.scatter([ths[k]], [vals[k]], s=55, color=col, edgecolor=CREAM, linewidth=2, zorder=5)
    ax.axvline(thr, color=INK, ls=(0, (2, 3)), lw=1.2, alpha=.7)
    ax.text(thr + .012, 1.05, f"threshold {thr:.2f}", color=INK, fontsize=9, fontweight="bold")
    ax.set_ylim(0, 1.14); ax.set_xlim(.05, .95); ax.set_xlabel("Decision threshold")
    ax.legend(frameon=False, ncol=3, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    return fig


def plot_drivers(deltas):
    items = sorted(deltas.items(), key=lambda kv: abs(kv[1]))
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    style_ax(fig, ax, grid_axis="x")
    vals = [v for _, v in items]
    ax.barh([k for k, _ in items], vals, color=[C_BAD if v > 0 else C_OK for v in vals], height=.5)
    span = max(max(abs(v) for v in vals), 1e-6)
    for i, v in enumerate(vals):
        ax.text(v + (span * .05 if v >= 0 else -span * .05), i, f"{v:+.1%}", va="center",
                ha="left" if v >= 0 else "right", fontsize=9, color=INK, fontweight="bold")
    ax.axvline(0, color=C_SAND, lw=1.4)
    ax.set_xlim(-span * 1.45, span * 1.45)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel("Change in failure probability")
    fig.tight_layout()
    return fig


def plot_comparison(results, cols):
    palette = [C_OK, C_AMB, C_BAD, C_DEEP, C_SAND]
    data = results.set_index("Model")[cols]
    n_models, n_cols = data.shape
    w = .8 / n_cols
    x = np.arange(n_models)
    fig, ax = plt.subplots(figsize=(9, 4))
    style_ax(fig, ax)
    for k, c in enumerate(cols):
        ax.bar(x + k * w - .4 + w / 2, data[c].values, w * .88, label=c, color=palette[k % 5], zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(data.index, rotation=15, ha="right", color=INK)
    ax.legend(frameon=False, ncol=n_cols, loc="upper center", bbox_to_anchor=(.5, 1.14), labelcolor=INK)
    fig.tight_layout()
    return fig


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_metadata():
    return json.loads((OUT / "model_metadata.json").read_text(encoding="utf-8"))

@st.cache_data
def load_comparison():
    return pd.read_csv(RESULTS_PATH)

@st.cache_data
def load_test():
    return pd.read_csv(TEST_PATH)

@st.cache_data
def test_scores(_model):
    t = load_test()
    return _model.predict_proba(t.drop(columns=["machine_failure"]))[:, 1], t["machine_failure"].astype(int).values


if not MODEL_PATH.exists():
    st.error("Final model not found. Run `py train_final.py` first.")
    st.stop()

model = load_model()
meta = load_metadata()
default_thr = float(meta.get("default_threshold", 0.50))

st.markdown(H(f"""
<div class="nav">
  <div class="brand"><span class="logo">⚙</span>{BRAND}</div>
  <div class="navlinks">
    <a href="#story" target="_self">The story</a><a href="#how" target="_self">How it works</a>
    <a href="#demo" target="_self">Live demo</a><a href="#roadmap" target="_self">Roadmap</a><a href="#faq" target="_self">FAQ</a>
  </div>
  <a class="btn btn-dark" href="#demo" target="_self">Try the demo</a>
</div>"""), unsafe_allow_html=True)

n_fail_test, recall_hold = None, None
k_extra = ""
try:
    _p, _y = test_scores(model)
    _pred = (_p >= default_thr).astype(int)
    n_fail_test = int(_y.sum())
    recall_hold = recall_score(_y, _pred, zero_division=0)
    k_extra = H(f"""
      <div class="kitem"><div class="k">Recall (failures caught)</div><div class="v">{recall_hold:.0%}</div></div>
      <div class="kitem"><div class="k">PR-AUC (hold-out)</div><div class="v">{average_precision_score(_y, _p):.3f}</div></div>""")
except Exception:
    k_extra = H(f"""
      <div class="kitem"><div class="k">Training rows</div><div class="v">{meta.get('training_rows', 0):,}</div></div>
      <div class="kitem"><div class="k">Test rows</div><div class="v">{meta.get('test_rows', 0):,}</div></div>""")

st.markdown(H(f"""
<div class="hero">
  <div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>
  <div class="hero-top"><span class="badge">Predictive maintenance</span><span class="live"><span class="pulse"></span>Model live</span></div>
  <div class="hero-title">Hear the machine<br>before it <em>breaks.</em></div>
  <p class="hero-sub">{BRAND} turns six everyday machine readings into a failure-risk score your team can act on, so the 3 AM breakdown becomes a 2 PM inspection.</p>
  <div class="hero-cta"><a class="btn btn-amber" href="#demo" target="_self">Score a machine now</a><a class="btn btn-ghost" href="#story" target="_self">Read the story</a></div>
  <div class="kstrip">
    <div class="kitem"><div class="k">Active model</div><div class="v">{meta['model_name']}</div></div>
    <div class="kitem"><div class="k">Test machines</div><div class="v">{meta.get('test_rows', 0):,}</div></div>
    {k_extra}
  </div>
</div>"""), unsafe_allow_html=True)

st.markdown(H("""
<div class="strip"><span class="lead">Built for teams that run</span>
<span class="chip">CNC machining</span><span class="chip">Packaging lines</span><span class="chip">Food processing</span><span class="chip">Textile mills</span><span class="chip">Assembly plants</span></div>"""),
            unsafe_allow_html=True)

sec_head("The story", "Every plant has a 3:12 AM story",
         "Breakdowns rarely arrive without warning. The warning is just buried in numbers nobody has time to read. Here is how one night plays out, with and without a risk score.",
         "story")

fail_line = f"{n_fail_test:,} real failures sat in our held-out test data, and the model was scored on every one." if n_fail_test is not None else "The model was scored on machines it had never seen."
st.markdown(H(f"""
<div class="story">
  <div class="tl">
    <div class="ev"><div class="tm">1:40 AM</div><div class="tx"><b>Torque creeps up.</b> Tool wear passes 200 minutes. Nothing alarming on any single dial.</div></div>
    <div class="ev"><div class="tm">2:25 AM</div><div class="tx bad"><b>The old way:</b> the shift keeps running. Nobody sees the pattern because each value is still "in range".</div></div>
    <div class="ev"><div class="tm">2:25 AM</div><div class="tx good"><b>The {BRAND} way:</b> the risk gauge crosses the threshold and the dashboard says "inspect this machine, start with tool wear".</div></div>
    <div class="ev"><div class="tm">3:12 AM</div><div class="tx bad"><b>The old way:</b> the spindle seizes. The line stops, the phone rings, a technician drives in.</div></div>
    <div class="ev"><div class="tm">3:12 AM</div><div class="tx good"><b>The {BRAND} way:</b> a 10-minute tool swap is already done. The line never noticed.</div></div>
    <div class="disc">An illustrative scenario to show how the product is meant to be used, not a recorded customer incident. {fail_line}</div>
  </div>
  <div class="vs">
    <div class="vsbox before"><h4>Without a risk score</h4><ul><li>Fixed schedules replace parts too early or too late</li><li>Failures are discovered by the line stopping</li><li>Experience lives in a few people's heads</li></ul></div>
    <div class="vsbox after"><h4>With {BRAND}</h4><ul><li>Inspect the machines that actually look risky</li><li>See which reading is pushing the score up</li><li>Tune the alert threshold to your tolerance for false alarms</li></ul></div>
  </div>
</div>"""), unsafe_allow_html=True)

sec_head("How it works", "From six numbers to one clear decision",
         "No new sensors and no data science team needed on the shop floor. Enter what you already measure.", "how")
st.markdown(H("""
<div class="flow">
  <div class="st"><div class="n">1</div><h4>Enter the readings</h4><p>Machine type, air and process temperature, speed, torque and tool wear.</p></div>
  <div class="st"><div class="n">2</div><h4>Get a risk score</h4><p>The model returns a failure probability from 0 to 100% in a fraction of a second.</p></div>
  <div class="st"><div class="n">3</div><h4>Act on the explanation</h4><p>A what-if test shows which reading moves the score most, so the technician knows where to look first.</p></div>
</div>"""), unsafe_allow_html=True)

st.write("")
st.markdown(H("""
<div class="grid3">
  <div class="feat"><div class="ic">⚡</div><h4>Instant scoring</h4><p>Change any input and the gauge updates immediately. Presets let you try a scenario in one click.</p></div>
  <div class="feat"><div class="ic">🔍</div><h4>Explains itself</h4><p>See how the score shifts if temperature, torque, speed or wear rise by 10%.</p></div>
  <div class="feat"><div class="ic">🎚</div><h4>Your threshold</h4><p>Catch more failures or cut false alarms. You decide where the alert line sits.</p></div>
  <div class="feat"><div class="ic">🎯</div><h4>Honest validation</h4><p>Every number is measured on held-out machines the model never saw during training.</p></div>
  <div class="feat"><div class="ic">📊</div><h4>Models compared</h4><p>Several candidates were trained and compared. The winner was chosen on PR-AUC, which suits rare failures.</p></div>
  <div class="feat"><div class="ic">⬇</div><h4>Take it with you</h4><p>Download any assessment as a CSV for your maintenance log.</p></div>
</div>"""), unsafe_allow_html=True)

sec_head("Live demo", "Try it on a machine of your own",
         "Pick a scenario or type in your readings. Then check how the model performed on data it had never seen.", "demo")

tab_mon, tab_val, tab_cmp, tab_about = st.tabs(["🛠  Machine Monitor", "🎯  Validation", "📊  Model Comparison", "📘  About"])

with tab_mon:
    DEFAULTS = {"k_type": "L", "k_air": 300.0, "k_proc": 310.0, "k_rpm": 1500, "k_torque": 40.0, "k_wear": 100, "k_thr": default_thr}
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    PRESETS = {
        "✅ Healthy run": {"k_type": "L", "k_air": 298.5, "k_proc": 309.5, "k_rpm": 1550, "k_torque": 40.0, "k_wear": 40},
        "🌡 Poor cooling": {"k_type": "L", "k_air": 302.0, "k_proc": 309.5, "k_rpm": 1300, "k_torque": 45.0, "k_wear": 80},
        "🔧 Worn tool": {"k_type": "M", "k_air": 300.0, "k_proc": 310.0, "k_rpm": 1450, "k_torque": 50.0, "k_wear": 235},
        "⚡ High torque": {"k_type": "L", "k_air": 300.0, "k_proc": 310.0, "k_rpm": 1350, "k_torque": 65.0, "k_wear": 190},
    }

    def apply_preset(vals):
        for k, v in vals.items():
            st.session_state[k] = v

    section("Live machine risk assessment")
    st.caption("Try a scenario or adjust the values. The result updates instantly. Presets are illustrative inputs, not guaranteed outcomes.")
    pc = st.columns(len(PRESETS))
    for col, (name, vals) in zip(pc, PRESETS.items()):
        col.button(name, key=f"pre_{name}", on_click=apply_preset, args=(vals,), use_container_width=True)
    st.write("")

    left, right = st.columns([1, 1.1], gap="large")
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        a, b = st.columns(2)
        machine_type = a.selectbox("Machine type", ["L", "M", "H"], key="k_type")
        rpm = b.number_input("Rotational speed (rpm)", min_value=500, max_value=4000, step=10, key="k_rpm")
        air = a.number_input("Air temperature (K)", min_value=250.0, max_value=400.0, step=0.1, key="k_air")
        process = b.number_input("Process temperature (K)", min_value=250.0, max_value=400.0, step=0.1, key="k_proc")
        torque = a.number_input("Torque (Nm)", min_value=0.0, max_value=100.0, step=0.1, key="k_torque")
        wear = b.number_input("Tool wear (min)", min_value=0, max_value=300, step=1, key="k_wear")
        threshold = st.slider("Decision threshold", 0.05, 0.95, step=0.01, key="k_thr",
                              help="Lower = catches more possible failures but raises false alarms.")
        st.markdown('</div>', unsafe_allow_html=True)

    row = {"type": machine_type, "air_temperature_k": air, "process_temperature_k": process,
           "rotational_speed_rpm": rpm, "torque_nm": torque, "tool_wear_min": wear}
    sample = pd.DataFrame([row])
    prob = float(model.predict_proba(sample)[0, 1])
    flagged = int(prob >= threshold)

    labels = {"air_temperature_k": "Air temp", "process_temperature_k": "Process temp",
              "rotational_speed_rpm": "Speed", "torque_nm": "Torque", "tool_wear_min": "Tool wear"}
    pert = pd.DataFrame([{**row, f: row[f] * 1.10} for f in labels])
    pp = model.predict_proba(pert)[:, 1]
    deltas = {labels[f]: float(pp[i] - prob) for i, f in enumerate(labels)}
    top = max(deltas, key=lambda k: abs(deltas[k]))

    if flagged:
        tone, bg, sh, level = RED, "#FFF1F2", "rgba(224,63,79,.22)", "HIGH RISK"
        act = f"<b>Recommended action:</b> schedule an inspection this shift. Start with <b>{top.lower()}</b>, the value this score reacts to most."
    elif prob >= threshold * 0.6:
        tone, bg, sh, level = GOLD, "#FFF7E3", "rgba(248,196,99,.35)", "ELEVATED"
        act = f"<b>Recommended action:</b> increase monitoring frequency and keep an eye on <b>{top.lower()}</b>."
    else:
        tone, bg, sh, level = OLIVE, "#F6F9E8", "rgba(129,145,47,.22)", "HEALTHY"
        act = "<b>Recommended action:</b> continue routine monitoring. No intervention needed."

    with right:
        st.markdown(H(f"""
        <div class="risk" style="--tone:{tone};--bg:{bg};--shadow:{sh};">
          {gauge_svg(prob, threshold, tone)}
          <div class="risk-pct">{prob:.1%}</div>
          <div class="risk-cap">ESTIMATED FAILURE PROBABILITY · THRESHOLD {threshold:.0%}</div>
          <span class="pill">{level}</span>
          <div class="action">{act}</div>
        </div>"""), unsafe_allow_html=True)

    st.write("")
    d1, d2 = st.columns([1, 1.1], gap="large")
    with d1:
        section("What drives this score?")
        st.pyplot(plot_drivers(deltas), use_container_width=True)
        st.caption("What-if test: how much the failure probability moves if each value rises by 10%. Red raises risk, green lowers it.")
    with d2:
        section("Summary")
        s1, s2 = st.columns(2)
        s1.markdown(card("Decision", "Inspect" if flagged else "Normal", "red" if flagged else "olive", "Model verdict"), unsafe_allow_html=True)
        s2.markdown(card("Margin", f"{prob - threshold:+.1%}", "red" if flagged else "olive", "Score minus threshold"), unsafe_allow_html=True)
        st.write("")
        s3, s4 = st.columns(2)
        s3.markdown(card("Temp gap", f"{process - air:.1f} K", "amber", "Process minus air"), unsafe_allow_html=True)
        s4.markdown(card("Power", f"{torque * rpm * 2 * np.pi / 60 / 1000:.2f} kW", "amber", "Torque × speed"), unsafe_allow_html=True)
        st.write("")
        st.download_button("⬇  Download this assessment (CSV)",
                           data=sample.assign(failure_probability=prob, threshold=threshold, predicted_failure=flagged).to_csv(index=False).encode("utf-8"),
                           file_name="machine_assessment.csv", mime="text/csv", use_container_width=True)
    st.caption(f"Model: {meta['model_name']} · A model estimate, not a guaranteed real-world failure probability or a confirmed diagnosis.")

def render_validation():
    section("Hold-out test validation")
    st.write("The saved model is scored on reserved test data whose true outcomes are known.")
    test = load_test()
    if "machine_failure" not in test.columns:
        st.error("The hold-out file does not contain the `machine_failure` target column.")
        return
    probs, y = test_scores(model)
    vthr = st.slider("Validation threshold", 0.05, 0.95, 0.50, 0.01, key="validation_threshold")
    preds = (probs >= vthr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()

    c = st.columns(4)
    c[0].markdown(card("Accuracy", f"{accuracy_score(y, preds):.1%}", "amber", "Overall correct"), unsafe_allow_html=True)
    c[1].markdown(card("Precision", f"{precision_score(y, preds, zero_division=0):.1%}", "olive", "Alerts that were real"), unsafe_allow_html=True)
    c[2].markdown(card("Recall", f"{recall_score(y, preds, zero_division=0):.1%}", "red", "Failures caught"), unsafe_allow_html=True)
    c[3].markdown(card("F1 score", f"{f1_score(y, preds, zero_division=0):.3f}", "amber", "Balance of both"), unsafe_allow_html=True)
    st.write("")

    l, r = st.columns([1, 1.5], gap="large")
    with l:
        section("Confusion matrix")
        st.pyplot(plot_confusion(tn, fp, fn, tp), use_container_width=True)
        st.caption(f"Missed failures: {fn} · False alarms: {fp}")
    with r:
        section("Threshold trade-off")
        st.pyplot(plot_sweep(y, probs, vthr), use_container_width=True)
        st.caption("Moving the threshold trades false alarms against missed failures.")
    section("Ranking quality")
    st.pyplot(plot_curves(y, probs), use_container_width=True)
    with st.expander("Detailed classification report"):
        rep = classification_report(y, preds, output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(rep).transpose().round(3), use_container_width=True)
    st.warning("These results come from this project's held-out test set. They estimate performance on similar data and do not guarantee performance on every real machine.")


with tab_val:
    render_validation()

with tab_cmp:
    section("Candidate models")
    results = load_comparison()
    st.markdown(H(f"""<div class="winner"><div style="font-size:.75rem;letter-spacing:.14em;font-weight:700;">SELECTED MODEL · BEST CROSS-VALIDATION PR-AUC</div>
        <div class="big">🏆 {meta['model_name']}</div></div>"""), unsafe_allow_html=True)
    st.write("")
    metric_cols = [c for c in ["Precision", "Recall", "F1", "PR-AUC", "ROC-AUC"] if c in results.columns]
    if metric_cols and "Model" in results.columns:
        st.pyplot(plot_comparison(results, metric_cols), use_container_width=True)
    st.dataframe(results, use_container_width=True, hide_index=True)
    st.caption("Accuracy is shown for context only. Because failures are rare, compare Precision, Recall, F1, PR-AUC, and the confusion matrix together.")

with tab_about:
    section("Project overview")
    x = st.columns(3)
    x[0].markdown(card("Training rows", f"{meta['training_rows']:,}", "olive", "Used to fit the model"), unsafe_allow_html=True)
    x[1].markdown(card("Held-out test rows", f"{meta['test_rows']:,}", "amber", "Never seen in training"), unsafe_allow_html=True)
    x[2].markdown(card("Input features", "6", "red", "Type, temps, speed, torque, wear"), unsafe_allow_html=True)
    st.write("")
    st.markdown("**Objective:** estimate the risk of machine failure from six operating measurements. "
                "**Target:** `machine_failure` (0 = no recorded failure, 1 = recorded failure).")
    steps = ["Data preparation", "Preprocessing", "Imbalance handling", "Model training", "Evaluation", "Prediction interface"]
    for col, (i, s) in zip(st.columns(6), enumerate(steps, 1)):
        col.markdown(H(f'<div class="step"><div class="n">{i}</div><div class="t">{s}</div></div>'), unsafe_allow_html=True)
    st.write("")
    st.warning("This application is an academic decision-support prototype, not a certified industrial safety system. Validate it with real operational data and engineering expertise before operational use.")

sec_head("Who it is for", "Meet Layla, maintenance lead",
         "A fictional persona that shows the day-to-day job this product is designed around.")
st.markdown(H(f"""
<div class="persona">
  <div class="avatar">👩‍🔧</div>
  <div>
    <q>I do not need another dashboard full of charts. I need to know which machine to walk to first, and why. A number I can argue with beats a hunch I cannot.</q>
    <div class="who">Layla, maintenance lead · fictional persona, not a customer testimonial</div>
  </div>
</div>"""), unsafe_allow_html=True)

sec_head("Roadmap", "Where {0} is headed".format(BRAND),
         "This is a prototype today. Here is what we would build next if it moves toward real plant use.", "roadmap")
st.markdown(H("""
<div class="road">
  <div class="rcol" style="--c:#81912F"><h4>Now</h4><ul><li>Manual entry of six readings</li><li>Failure-risk gauge with an editable threshold</li><li>What-if explanations and CSV export</li><li>Hold-out validation inside the app</li></ul></div>
  <div class="rcol" style="--c:#F8C463"><h4>Next</h4><ul><li>Upload a CSV and score a whole line at once</li><li>Risk history per machine over time</li><li>Email or chat alerts when a machine crosses the threshold</li></ul></div>
  <div class="rcol" style="--c:#E03F4F"><h4>Later</h4><ul><li>Live connection to PLC and sensor feeds</li><li>Retraining on a plant's own failure records</li><li>Estimated cost of each missed or avoided failure</li></ul></div>
</div>"""), unsafe_allow_html=True)

sec_head("FAQ", "Questions people ask first", "", "faq")
faq = [
    ("Can I rely on this to run my plant?",
     "Not yet. It is an academic decision-support prototype. Use it to learn how risk scoring behaves, and validate it on your own operational data before any real use."),
    ("What data does it need?",
     "Six values: machine type (L, M or H), air temperature, process temperature, rotational speed, torque and tool wear."),
    ("Why look at PR-AUC and recall instead of accuracy?",
     "Failures are rare, so a model that always says 'healthy' would look very accurate while catching nothing. Recall and PR-AUC show how well real failures are found."),
    ("What does the threshold do?",
     "It is the alert line. Lower it and you catch more failures but get more false alarms. Raise it and you get fewer alarms but may miss real problems."),
    ("Does the 'what drives this score' chart prove cause and effect?",
     "No. It is a what-if test on the model: it shows how the score reacts if one input rises by 10%, not what physically causes a failure."),
]
for q, a_ in faq:
    with st.expander(q):
        st.write(a_)

st.markdown(H(f"""
<div class="cta">
  <h2>See your first risk score in ten seconds</h2>
  <p>Pick a preset, nudge a slider, and watch the gauge move. No sign-up, no setup.</p>
  <a class="btn btn-dark" href="#demo" target="_self">Back to the live demo</a>
</div>
<div class="footer">
  <div><b>{BRAND}</b> · Academic predictive-maintenance prototype · Model: {meta['model_name']}</div>
  <div><a href="#story" target="_self">Story</a><a href="#how" target="_self">How it works</a><a href="#faq" target="_self">FAQ</a></div>
</div>"""), unsafe_allow_html=True)