import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=DM+Sans:wght@400;500;700&family=DM+Mono:wght@500&display=swap');

:root {
    --gold: #FED24F;
    --sun: #FFF449;
    --lime: #B2D959;
    --leaf: #7EC151;
    --bg: #FEFCE3;
    --ink: #17220F;
    --muted: #5B6B4A;
    --line: rgba(23,34,15,.14);
    --card: #162010;
    --card-2: #202E16;
    --card-line: #2F4220;
    --card-text: #FBFADF;
    --card-muted: #A5B494;
}

html, body, [class*="css"], .stApp { font-family: 'DM Sans', system-ui, sans-serif; color: var(--ink); }
.stApp { background: var(--bg); }

#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none !important; }
.block-container { max-width: 1180px; padding: 1.5rem 1.5rem 4rem; }

/* ---------- Top bar + hero ---------- */
.topbar { display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap; margin-bottom: 2.6rem; }
.brand { display: flex; align-items: center; gap: .7rem; font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.4rem; letter-spacing: -.02em; }
.logo { display: grid; grid-template-columns: 1fr 1fr; width: 30px; height: 30px; gap: 3px; }
.logo i { border-radius: 50%; display: block; }
.logo i:nth-child(1) { background: var(--gold); } .logo i:nth-child(2) { background: var(--sun); }
.logo i:nth-child(3) { background: var(--lime); } .logo i:nth-child(4) { background: var(--leaf); }
.chips { display: flex; gap: .5rem; flex-wrap: wrap; }
.chip { display: inline-flex; align-items: center; gap: .5rem; padding: .4rem .85rem; border: 1px solid var(--line);
    border-radius: 999px; background: #fff; font-size: .82rem; color: var(--muted); font-weight: 500; }
.chip b { color: var(--ink); font-family: 'DM Mono', monospace; font-weight: 500; }
.chip .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--leaf); box-shadow: 0 0 0 3px rgba(126,193,81,.3); }

.hero h1 { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: clamp(2.5rem, 6vw, 4.8rem);
    line-height: .98; letter-spacing: -.04em; margin: 0 0 1.1rem; color: var(--ink); }
.hero h1 .mark { background: linear-gradient(transparent 58%, var(--sun) 58% 92%, transparent 92%); padding: 0 .1em; }
.hero p { max-width: 52ch; color: var(--muted); font-size: 1.1rem; line-height: 1.6; margin: 0 0 2.2rem; }

/* ---------- Controls panel ---------- */
[data-testid="stVerticalBlockBorderWrapper"] { background: #fff; border: 1px solid var(--line) !important; border-radius: 24px;
    padding: .7rem .6rem; box-shadow: 0 14px 40px -22px rgba(23,34,15,.35); }
.panel-title { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.25rem; letter-spacing: -.02em; margin: .2rem 0 .1rem; }
.panel-sub { color: var(--muted); font-size: .9rem; margin-bottom: .9rem; }

[data-testid="stWidgetLabel"] p { color: var(--muted) !important; font-size: .86rem !important; font-weight: 700 !important; }
[data-testid="stSliderThumbValue"], [data-testid="stThumbValue"] { font-family: 'DM Mono', monospace; font-size: .85rem; color: var(--ink) !important; }
[data-testid="stTickBarMin"], [data-testid="stTickBarMax"] { color: var(--muted); font-size: .72rem; }

[data-testid="stRadio"] [role="radiogroup"] { gap: .5rem; }
[data-testid="stRadio"] label { flex: 1; justify-content: center; padding: .55rem 1rem; border: 1.5px solid var(--line);
    border-radius: 12px; background: #fff; cursor: pointer; transition: background .15s, border-color .15s; }
[data-testid="stRadio"] label > div:first-child { display: none; }
[data-testid="stRadio"] label:has(input:checked) { background: var(--leaf); border-color: var(--ink); }
[data-testid="stRadio"] label:hover { border-color: var(--ink); }

[data-testid="stBaseButton-secondary"] { background: #fff; border: 1.5px solid var(--line); color: var(--ink);
    border-radius: 12px; font-weight: 700; font-size: .85rem; padding: .5rem .4rem; transition: background .15s, transform .15s, border-color .15s; }
[data-testid="stBaseButton-secondary"]:hover { background: var(--gold); border-color: var(--ink); color: var(--ink); transform: translateY(-2px); }
button:focus-visible { outline: 3px solid var(--ink) !important; outline-offset: 2px; }

/* ---------- Result card ---------- */
.res { position: relative; background: var(--card); color: var(--card-text); border-radius: 28px; padding: 0 1.8rem 1.8rem; overflow: hidden;
    box-shadow: 0 24px 50px -24px rgba(23,34,15,.7); }
.res::before { content: ""; position: absolute; inset: 0; background: radial-gradient(420px 280px at 50% 30%, var(--glow), transparent 70%); opacity: .22; pointer-events: none; }
.res > * { position: relative; }
.strip { height: 12px; margin: 0 -1.8rem 1.4rem; background: linear-gradient(90deg, var(--leaf), var(--lime), var(--sun), var(--gold)); }
.strip.alert { background: repeating-linear-gradient(-45deg, var(--gold) 0 14px, var(--card) 14px 28px); }
.res-top { display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap; }
.res .panel-title { color: var(--card-text); }
.status { display: inline-flex; align-items: center; gap: .55rem; padding: .45rem .95rem; border-radius: 999px; font-weight: 700; font-size: .86rem;
    background: var(--accent); color: var(--ink); }
.status i { width: 8px; height: 8px; border-radius: 50%; background: var(--ink); }
.status.alert i { animation: pulse 1.3s ease-in-out infinite; }
@keyframes pulse { 50% { transform: scale(1.7); opacity: .5; } }

.ring { width: min(100%, 300px); display: block; margin: 1rem auto .4rem; }
.verdict { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; letter-spacing: -.02em; font-size: clamp(1.7rem, 3vw, 2.3rem); text-align: center; margin: .2rem 0 .5rem; }
.advice { text-align: center; color: var(--card-muted); max-width: 44ch; margin: 0 auto 1.4rem; line-height: 1.55; }

.tiles { display: grid; grid-template-columns: repeat(3, 1fr); gap: .7rem; }
.tile { background: var(--card-2); border: 1px solid var(--card-line); border-radius: 16px; padding: .8rem .95rem; }
.tile span { display: block; font-size: .76rem; color: var(--card-muted); margin-bottom: .2rem; }
.tile b { font-family: 'DM Mono', monospace; font-size: 1.2rem; font-weight: 500; color: var(--sun); }

/* ---------- Operating envelope ---------- */
.env { margin-top: 1.2rem; background: #fff; border: 1px solid var(--line); border-radius: 24px; padding: 1.2rem 1.5rem; }
.env h4 { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.1rem; margin: 0 0 .8rem; }
.env-row { display: grid; grid-template-columns: 150px 1fr 90px; align-items: center; gap: .9rem; padding: .4rem 0; font-size: .86rem; }
.env-row span { color: var(--muted); font-weight: 500; }
.env-row b { font-family: 'DM Mono', monospace; font-weight: 500; text-align: right; }
.bar { position: relative; height: 8px; border-radius: 8px; background: linear-gradient(90deg, var(--leaf), var(--lime), var(--sun), var(--gold)); }
.bar i { position: absolute; top: 50%; width: 16px; height: 16px; border-radius: 50%; background: var(--ink); border: 3px solid #fff; transform: translate(-50%, -50%); box-shadow: 0 1px 4px rgba(0,0,0,.3); }

@media (max-width: 760px) {
    .tiles { grid-template-columns: 1fr; }
    .env-row { grid-template-columns: 1fr 80px; }
    .env-row .bar { grid-column: 1 / -1; order: 3; }
}
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
"""


def apply_styles():
    st.markdown(CSS, unsafe_allow_html=True)


def render_header(threshold, device):
    html = (
        '<div class="topbar">'
        '<div class="brand"><span class="logo"><i></i><i></i><i></i><i></i></span>Foresight</div>'
        '<div class="chips">'
        '<span class="chip"><span class="dot"></span>Model online</span>'
        f'<span class="chip">Alert limit <b>{threshold:.0%}</b></span>'
        f'<span class="chip">Running on <b>{str(device).upper()}</b></span>'
        '</div></div>'
        '<div class="hero">'
        '<h1>Fix machines<br><span class="mark">before they fail.</span></h1>'
        '<p>Set your machine\'s live readings and get an instant failure risk, '
        'with a clear call on whether it needs attention.</p>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)