import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=DM+Sans:wght@400;500;700&family=DM+Mono:wght@500&display=swap');

:root {
    --mint: #A3DC9A; --lime: #DEE791; --cream: #FFF9BD; --peach: #FFD6BA;
    --deep: #2F7D4F;
    --mid: #5FAE72;
    --bg: #FFFBEC;
    --ink: #1E3A2B;
    --muted: #7C9080;
    --line: #F6DFCB;
    --shadow: 0 16px 38px -26px rgba(47,125,79,.45);
    color-scheme: light;
}

html, body, [class*="css"] { font-family: 'DM Sans', system-ui, sans-serif; }
.stApp.stApp { color: var(--ink); background-color: var(--bg);
    background-image: radial-gradient(45% 40% at 0% 0%, rgba(163,220,154,.45), transparent 70%), radial-gradient(40% 40% at 100% 0%, rgba(255,214,186,.6), transparent 70%), radial-gradient(45% 40% at 60% 100%, rgba(222,231,145,.5), transparent 70%);
    background-attachment: fixed; }
[data-testid="stAppViewContainer"], [data-testid="stMain"] { background: transparent; overflow-x: hidden; }

#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none !important; }
.block-container { max-width: 1180px; padding: 0 1.5rem 4rem; }

/* ---------- Header ---------- */
.topbar { display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap;
    margin: 1.2rem 0 2.6rem; padding: .7rem .8rem .7rem 1rem; background: #fff; border: 1px solid var(--line); border-radius: 24px; box-shadow: var(--shadow); }
.brand { display: flex; align-items: center; gap: .8rem; color: var(--ink); }
.brand-name { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.3rem; letter-spacing: -.01em; line-height: 1.1; }
.brand-sub { font-size: .78rem; color: var(--muted); font-weight: 500; }
.logo { display: grid; grid-template-columns: 1fr 1fr; width: 44px; height: 44px; gap: 4px; padding: 8px; background: linear-gradient(135deg, #2F7D4F, #5FAE72); border-radius: 14px; }
.logo i { border-radius: 50%; display: block; }
.logo i:nth-child(1) { background: var(--cream); } .logo i:nth-child(2) { background: var(--lime); }
.logo i:nth-child(3) { background: var(--mint); } .logo i:nth-child(4) { background: var(--peach); }
.chips { display: flex; gap: .5rem; flex-wrap: wrap; }
.chip { display: inline-flex; align-items: center; gap: .5rem; padding: .45rem .95rem; border-radius: 999px; background: #F3FAEF; border: 1px solid #DCEFD5;
    font-size: .82rem; color: var(--muted); font-weight: 700; }
.chip b { color: var(--deep); font-family: 'DM Mono', monospace; font-weight: 500; }
.chip .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--mid); box-shadow: 0 0 0 3px rgba(163,220,154,.6); }

.hero h1 { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: clamp(2.4rem, 5.4vw, 4.2rem);
    line-height: 1.04; letter-spacing: -.04em; margin: 0 0 .9rem; color: var(--ink); }
.hero h1 .mark { background: linear-gradient(transparent 60%, var(--lime) 60% 92%, transparent 92%); padding: 0 .1em; }
.hero p { max-width: 54ch; color: var(--muted); font-size: 1.08rem; line-height: 1.6; margin: 0 0 2rem; }

/* ---------- Cards ---------- */
[data-testid="stVerticalBlockBorderWrapper"] { background: #fff; border: 1px solid var(--line) !important; border-radius: 26px; padding: .9rem .7rem; box-shadow: var(--shadow); }
.panel-title { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.3rem; letter-spacing: -.02em; margin: .2rem 0 .1rem; color: var(--ink); }
.panel-sub { color: var(--muted); font-size: .92rem; margin-bottom: 1rem; }

[data-testid="stWidgetLabel"] p { color: var(--ink) !important; font-size: .86rem !important; font-weight: 700 !important; }
[data-testid="stSliderThumbValue"], [data-testid="stThumbValue"] { font-family: 'DM Mono', monospace; font-size: .85rem; color: var(--deep) !important; }
[data-testid="stTickBarMin"], [data-testid="stTickBarMax"] { color: var(--muted) !important; font-size: .72rem; }

/* slider: Streamlit's default red becomes the palette green */
[data-testid="stSlider"] [data-baseweb="slider"] div[style*="linear-gradient"] { filter: hue-rotate(112deg) saturate(.85) brightness(.95); }

[data-testid="stRadio"] [role="radiogroup"] { gap: .5rem; }
[data-testid="stRadio"] label { flex: 1; justify-content: center; padding: .5rem 1rem; border: 1px solid var(--line);
    border-radius: 999px; background: #fff; cursor: pointer; transition: background .15s, border-color .15s; }
[data-testid="stRadio"] label p { color: var(--ink) !important; font-weight: 700; }
[data-testid="stRadio"] label > div:first-child { display: none; }
[data-testid="stRadio"] label:has(input:checked) { background: linear-gradient(120deg, var(--deep), var(--mid)); border-color: transparent; box-shadow: 0 10px 20px -12px rgba(47,125,79,.8); }
[data-testid="stRadio"] label:has(input:checked) p { color: #fff !important; }
[data-testid="stRadio"] label:hover { border-color: var(--mid); }

[data-testid="stBaseButton-secondary"] { background: #fff; border: 1px solid var(--line); color: var(--ink);
    border-radius: 999px; font-weight: 700; font-size: .85rem; padding: .5rem .4rem; transition: background .15s, border-color .15s, transform .15s; }
[data-testid="stBaseButton-secondary"] p { color: var(--ink) !important; }
[data-testid="stBaseButton-secondary"]:hover { background: #EAF7E4; border-color: var(--mid); color: var(--ink); transform: translateY(-1px); }
button:focus-visible { outline: 3px solid var(--mid) !important; outline-offset: 2px; }

/* ---------- Result card ---------- */
.res { --tint: #E8F6E2; background: linear-gradient(180deg, var(--tint) 0%, #fff 70%); border: 1px solid var(--line); border-radius: 30px; padding: 1.4rem 1.5rem 1.6rem; box-shadow: var(--shadow); }
.res.alert { --tint: #FFE7D6; }
.res-top { display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap; }
.res-top .panel-title { margin: 0; }
.status { display: inline-flex; align-items: center; gap: .5rem; padding: .4rem .9rem; border-radius: 999px; font-weight: 800; font-size: .82rem; background: #fff; color: var(--deep); border: 1px solid #CDE9C5; }
.status i { width: 9px; height: 9px; border-radius: 50%; background: var(--mid); }
.status.alert { color: #B4491F; border-color: #F6C9AE; }
.status.alert i { background: #F07846; animation: pulse 1.3s ease-in-out infinite; }
@keyframes pulse { 50% { transform: scale(1.7); opacity: .5; } }
@keyframes sweep { from { transform: rotate(0deg); } to { transform: rotate(var(--a)); } }
.gauge { width: min(100%, 440px); display: block; margin: .6rem auto 0; overflow: visible; }
.gauge .needle { animation: sweep 1.1s cubic-bezier(.2, .9, .3, 1.15) both; }
.verdict { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; letter-spacing: -.03em; font-size: clamp(1.7rem, 3vw, 2.3rem); text-align: center; margin: .1rem 0 .4rem; color: var(--ink); }
.advice { text-align: center; color: var(--muted); max-width: 44ch; margin: 0 auto 1.4rem; line-height: 1.55; }

.tiles { display: grid; grid-template-columns: repeat(3, 1fr); gap: .8rem; }
.tile { background: #fff; border: 1px solid var(--line); border-radius: 20px; padding: .9rem 1.05rem; }
.tile span { display: block; font-size: .7rem; letter-spacing: .05em; text-transform: uppercase; color: var(--muted); margin-bottom: .3rem; font-weight: 700; }
.tile b { font-family: 'DM Sans', sans-serif; font-size: 1.6rem; font-weight: 800; color: var(--deep); }
.tile.hot { background: linear-gradient(135deg, #2F7D4F, #6DBA80); border: 0; }
.tile.hot span { color: rgba(255,255,255,.85); } .tile.hot b { color: #fff; }
.res.alert .tile.hot { background: linear-gradient(135deg, #D9622F, #F29A6E); }

/* ---------- Operating envelope ---------- */
.env { margin-top: 1.2rem; background: #fff; border: 1px solid var(--line); border-radius: 26px; padding: 1.3rem 1.6rem; box-shadow: var(--shadow); }
.env h4 { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.1rem; margin: 0 0 .8rem; color: var(--ink); }
.env-row { display: grid; grid-template-columns: 150px 1fr 90px; align-items: center; gap: .9rem; padding: .45rem 0; font-size: .86rem; }
.env-row span { color: var(--muted); font-weight: 700; }
.env-row b { font-family: 'DM Mono', monospace; font-weight: 500; text-align: right; color: var(--ink); }
.bar { position: relative; height: 10px; border-radius: 999px; background: linear-gradient(90deg, var(--mint), var(--lime), var(--cream), var(--peach)); box-shadow: inset 0 0 0 1px rgba(47,125,79,.12); }
.bar i { position: absolute; top: 50%; width: 18px; height: 18px; border-radius: 50%; background: var(--deep); border: 3px solid #fff; transform: translate(-50%, -50%); box-shadow: 0 2px 8px rgba(47,125,79,.5); }

[data-testid="stExpander"] { background: #fff; border: 1px solid var(--line); border-radius: 20px; margin-top: 1.2rem; box-shadow: var(--shadow); }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--ink) !important; font-weight: 700; }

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
        '<div class="brand"><span class="logo"><i></i><i></i><i></i><i></i></span><div><div class="brand-name">Foresight</div><div class="brand-sub">Predictive maintenance workspace</div></div></div>'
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