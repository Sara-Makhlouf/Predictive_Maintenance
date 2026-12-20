import math

import streamlit as st

STOPS = [(0.0, (95, 174, 114)), (0.35, (190, 212, 90)), (0.7, (247, 196, 90)), (1.0, (240, 120, 70))]
GAUGE_STOPS = [(0.0, (163, 220, 154)), (0.38, (222, 231, 145)), (0.7, (255, 214, 110)), (1.0, (255, 150, 105))]

RANGES = {
    "Air temperature": ("K", 295.0, 305.0, 1),
    "Process temperature": ("K", 305.0, 314.0, 1),
    "Rotational speed": ("rpm", 1000, 3000, 0),
    "Torque": ("Nm", 3.0, 80.0, 1),
    "Tool wear": ("min", 0, 260, 0),
}


def _blend(stops, x):
    x = min(max(x, 0.0), 1.0)
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if x <= b:
            k = (x - a) / (b - a)
            return "#%02X%02X%02X" % tuple(round(ca[i] + (cb[i] - ca[i]) * k) for i in range(3))
    return "#%02X%02X%02X" % stops[-1][1]


def thermal(x):
    return _blend(STOPS, x)


def _gauge_svg(p, t, color):
    cx, cy, r, w = 150, 165, 118, 24
    n = 30

    def pt(f, rho):
        a = math.pi * (1 - f)
        return cx + rho * math.cos(a), cy - rho * math.sin(a)

    segs = ""
    for i in range(n):
        f0, f1, mid = i / n + 0.004, (i + 1) / n - 0.004, (i + 0.5) / n
        x0, y0 = pt(f0, r)
        x1, y1 = pt(f1, r)
        op = 1 if mid <= p else 0.25
        segs += (
            f'<path d="M{x0:.1f} {y0:.1f} A{r} {r} 0 0 1 {x1:.1f} {y1:.1f}" fill="none" '
            f'stroke="{_blend(GAUGE_STOPS, mid)}" stroke-width="{w}" opacity="{op}"/>'
        )

    ticks = ""
    for k in range(11):
        f = k / 10
        major = k % 5 == 0
        a, b = pt(f, r - w / 2 - 5), pt(f, r - w / 2 - (15 if major else 10))
        ticks += (
            f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" '
            f'stroke="#1E3A2B" stroke-width="{2.2 if major else 1.2}" stroke-linecap="round" opacity="{.85 if major else .4}"/>'
        )
    labels = ""
    for f, txt in ((0, "0"), (0.5, "50"), (1, "100")):
        x, y = pt(f, r - w / 2 - 28)
        labels += (
            f'<text x="{x:.1f}" y="{y + 3:.1f}" text-anchor="middle" font-size="10" fill="#7C9080" '
            f'font-family="DM Mono, monospace">{txt}</text>'
        )

    m0, m1, ml = pt(t, r + w / 2 + 3), pt(t, r + w / 2 + 14), pt(t, r + w / 2 + 25)
    limit = (
        f'<line x1="{m0[0]:.1f}" y1="{m0[1]:.1f}" x2="{m1[0]:.1f}" y2="{m1[1]:.1f}" stroke="#1E3A2B" stroke-width="3.5" stroke-linecap="round"/>'
        f'<text x="{ml[0]:.1f}" y="{ml[1] + 3:.1f}" text-anchor="middle" font-size="9" fill="#1E3A2B" font-weight="700" '
        'font-family="DM Sans, sans-serif">limit</text>'
    )

    deg = p * 180
    length = r - w / 2 - 22
    needle = (
        f'<g class="needle" style="--a:{deg:.1f}deg;transform:rotate({deg:.1f}deg);transform-origin:{cx}px {cy}px">'
        f'<polygon points="{cx - length},{cy} {cx},{cy - 6} {cx + 14},{cy} {cx},{cy + 6}" fill="#1E3A2B"/>'
        '</g>'
        f'<circle cx="{cx}" cy="{cy}" r="13" fill="#fff" stroke="#1E3A2B" stroke-width="4"/>'
        f'<circle cx="{cx}" cy="{cy}" r="4.5" fill="{color}"/>'
    )
    return (
        '<svg class="gauge" viewBox="0 0 300 250" role="img" '
        f'aria-label="Failure probability {p:.1%}, alert limit {t:.1%}">'
        f'<path d="M{cx - r - w / 2 - 6} {cy + 4} A{r + w / 2 + 6} {r + w / 2 + 6} 0 0 1 {cx + r + w / 2 + 6} {cy + 4}" fill="none" stroke="rgba(47,125,79,.08)" stroke-width="2"/>'
        f'{segs}{ticks}{labels}{limit}{needle}'
        f'<text x="{cx}" y="{cy + 58}" text-anchor="middle" font-size="46" font-weight="800" fill="#1E3A2B" '
        f'font-family="Bricolage Grotesque, sans-serif">{p * 100:.0f}<tspan font-size="20" fill="#7C9080">%</tspan></text>'
        f'<text x="{cx}" y="{cy + 78}" text-anchor="middle" font-size="11" fill="#7C9080" '
        'font-family="DM Sans, sans-serif">failure risk</text>'
        '</svg>'
    )


def render_prediction_result(probability, prediction, threshold):
    alert = bool(prediction)
    color = thermal(probability)

    if alert:
        status, verdict = "Action needed", "Failure likely"
        advice = "Risk has reached the alert limit. Inspect the machine and tool before the next run."
    else:
        status, verdict = "Stable", "Running normally"
        advice = "Risk is below the alert limit. No action needed for these readings."

    headroom = threshold - probability
    cls = " alert" if alert else ""
    html = (
        f'<div class="res{cls}" style="--glow:{color}">'
        '<div class="res-top"><div class="panel-title">Live prediction</div>'
        f'<span class="status{cls}"><i></i>{status}</span></div>'
        f'{_gauge_svg(probability, threshold, color)}'
        f'<div class="verdict">{verdict}</div>'
        f'<p class="advice">{advice}</p>'
        '<div class="tiles">'
        f'<div class="tile hot"><span>Failure probability</span><b>{probability:.1%}</b></div>'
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
