import math

import streamlit as st

STOPS = [(0.0, (126, 193, 81)), (0.35, (178, 217, 89)), (0.7, (255, 244, 73)), (1.0, (254, 210, 79))]

RANGES = {
    "Air temperature": ("K", 295.0, 305.0, 1),
    "Process temperature": ("K", 305.0, 314.0, 1),
    "Rotational speed": ("rpm", 1000, 3000, 0),
    "Torque": ("Nm", 3.0, 80.0, 1),
    "Tool wear": ("min", 0, 260, 0),
}


def thermal(x):
    x = min(max(x, 0.0), 1.0)
    for (a, ca), (b, cb) in zip(STOPS, STOPS[1:]):
        if x <= b:
            k = (x - a) / (b - a)
            return "#%02X%02X%02X" % tuple(round(ca[i] + (cb[i] - ca[i]) * k) for i in range(3))
    return "#FED24F"


def _ring_svg(p, t, color):
    c, r = 130, 96
    circ = 2 * math.pi * r
    ang = 2 * math.pi * t - math.pi / 2

    def pt(rho):
        return c + rho * math.cos(ang), c + rho * math.sin(ang)

    a, b, lab = pt(r - 14), pt(r + 14), pt(r + 24)
    return (
        '<svg class="ring" viewBox="0 0 260 260" role="img" '
        f'aria-label="Failure probability {p:.1%}, alert limit {t:.1%}">'
        f'<defs><filter id="glow" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="6"/></filter></defs>'
        f'<circle cx="{c}" cy="{c}" r="{r}" fill="none" stroke="rgba(251,250,223,.1)" stroke-width="16"/>'
        f'<circle cx="{c}" cy="{c}" r="{r}" fill="none" stroke="{color}" stroke-width="16" opacity=".55" filter="url(#glow)" '
        f'stroke-linecap="round" stroke-dasharray="{p * circ:.1f} {circ:.1f}" transform="rotate(-90 {c} {c})"/>'
        f'<circle cx="{c}" cy="{c}" r="{r}" fill="none" stroke="{color}" stroke-width="16" '
        f'stroke-linecap="round" stroke-dasharray="{p * circ:.1f} {circ:.1f}" transform="rotate(-90 {c} {c})"/>'
        f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="#FBFADF" stroke-width="3" stroke-linecap="round"/>'
        f'<text x="{lab[0]:.1f}" y="{lab[1] + 3:.1f}" text-anchor="middle" font-size="9" fill="#A5B494" '
        'font-family="DM Mono, monospace">limit</text>'
        f'<text x="{c}" y="{c + 8}" text-anchor="middle" font-size="46" font-weight="700" fill="#FBFADF" '
        f'font-family="Bricolage Grotesque, sans-serif">{p * 100:.0f}<tspan font-size="20" fill="#A5B494">%</tspan></text>'
        f'<text x="{c}" y="{c + 32}" text-anchor="middle" font-size="11" fill="#A5B494" '
        'font-family="DM Sans, sans-serif">failure risk</text>'
        '</svg>'
    )


def render_prediction_result(probability, prediction, threshold):
    alert = bool(prediction)
    color = thermal(probability)
    accent = "#FED24F" if alert else "#7EC151"

    if alert:
        status, verdict = "Action needed", "Failure likely"
        advice = "Risk has reached the alert limit. Inspect the machine and tool before the next run."
    else:
        status, verdict = "Stable", "Running normally"
        advice = "Risk is below the alert limit. No action needed for these readings."

    headroom = threshold - probability
    html = (
        f'<div class="res" style="--glow:{color};--accent:{accent}">'
        f'<div class="strip{" alert" if alert else ""}"></div>'
        '<div class="res-top"><div class="panel-title">Live prediction</div>'
        f'<span class="status{" alert" if alert else ""}"><i></i>{status}</span></div>'
        f'{_ring_svg(probability, threshold, color)}'
        f'<div class="verdict">{verdict}</div>'
        f'<p class="advice">{advice}</p>'
        '<div class="tiles">'
        f'<div class="tile"><span>Failure probability</span><b>{probability:.1%}</b></div>'
        f'<div class="tile"><span>Alert limit</span><b>{threshold:.1%}</b></div>'
        f'<div class="tile"><span>Headroom</span><b>{headroom:+.1%}</b></div>'
        '</div></div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_envelope(values):
    rows = ""
    for label, value in values.items():
        unit, lo, hi, dec = RANGES[label]
        pos = min(max((value - lo) / (hi - lo), 0), 1) * 100
        rows += (
            f'<div class="env-row"><span>{label}</span>'
            f'<div class="bar"><i style="left:{pos:.1f}%"></i></div>'
            f'<b>{value:.{dec}f} {unit}</b></div>'
        )
    st.markdown(f'<div class="env"><h4>Operating envelope</h4>{rows}</div>', unsafe_allow_html=True)