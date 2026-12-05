"""KaliSure dashboard (Stage 9). Screening aid, not a diagnosis. Simulated demo data only.

Run from the project root:
    python scripts/stage9_build_demo.py --lead II      # once: builds demo/kalisure_demo_II.npz
    streamlit run app/streamlit_app.py

Layout:  left = single-lead ECG with T-wave and attribution highlight | centre = potassium range, severity
badge, disclaimer | right = accepted vs abstained.  Three presets: confident correct, abstained, failure.
The app reads a prebuilt bundle; it runs no model and loads no dataset.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from kalisure.demo import (ABSTAIN_MESSAGE, ATTRIBUTION_NOTE, BAND_COLORS, CLASS_LABELS, DISCLAIMER,
                           SYNTHETIC_BANNER, DemoSafetyError, badge_for, ecg_view, interval_text, load_bundle,
                           outcome_text, sample_counts, select_presets)

st.set_page_config(page_title="KaliSure (demo)", layout="wide")

PRESET_TITLES = {"confident_correct": "Confident and correct", "abstained": "Abstained (referred)",
                 "failure": "Failure case"}


def show(fig):
    """Streamlit renamed the width argument across versions; try the new one first."""
    try:
        st.plotly_chart(fig, width="stretch")
    except Exception:                                    # older Streamlit: unknown argument
        st.plotly_chart(fig, use_container_width=True)


def ecg_figure(v, show_t, show_attr):
    fig = go.Figure()
    if show_t:
        for a, b in v["twave_windows_s"]:
            fig.add_vrect(x0=a, x1=b, fillcolor="rgba(0,114,178,0.14)", line_width=0, layer="below")
    if show_attr:
        fig.add_trace(go.Scatter(x=v["t"], y=v["attr"], yaxis="y2", mode="lines", line=dict(width=0),
                                 fill="tozeroy", fillcolor="rgba(204,51,17,0.40)", name="attribution",
                                 hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=v["t"], y=v["signal"], mode="lines", line=dict(color="black", width=1),
                             name="ECG"))
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=30), showlegend=False,
                      xaxis=dict(title="time (s)"), yaxis=dict(title="mV"),
                      yaxis2=dict(overlaying="y", range=[0, 3.2], visible=False))
    return fig


def range_figure(lo, hi, k_pred, k_true, reveal, thr, abstained):
    xmin, xmax = min(2.5, lo - 0.3, k_true - 0.3), max(7.5, hi + 0.3, k_true + 1.0)
    edges = [xmin, 3.5, 5.0, thr, xmax]
    fig = go.Figure()
    for j in range(4):
        fig.add_vrect(x0=edges[j], x1=edges[j + 1], fillcolor=BAND_COLORS[j], opacity=0.55, line_width=0, layer="below")
    fig.add_vline(x=thr, line_dash="dash", line_color="#444", annotation_text="6.0", annotation_position="top")
    color = "#7A5195" if abstained else "#222"
    fig.add_trace(go.Scatter(x=[lo, hi], y=[0, 0], mode="lines", line=dict(width=12, color=color), name="range"))
    fig.add_trace(go.Scatter(x=[k_pred], y=[0], mode="markers", marker=dict(symbol="diamond", size=14, color="white",
                             line=dict(color="black", width=2)), name="estimate"))
    if reveal:
        fig.add_trace(go.Scatter(x=[k_true], y=[0.35], mode="markers+text", text=["lab (simulated)"],
                                 textposition="top center", marker=dict(symbol="star", size=14, color="#B3261E"),
                                 name="laboratory value"))
    fig.update_layout(height=190, margin=dict(l=10, r=10, t=25, b=30), showlegend=False,
                      xaxis=dict(title="potassium (mEq/L)", range=[xmin, xmax]),
                      yaxis=dict(visible=False, range=[-0.6, 0.9]))
    return fig


def counts_figure(c):
    fig = go.Figure()
    fig.add_trace(go.Bar(y=["demo sample"], x=[c["accepted"]], orientation="h", name="accepted", marker_color="#3E8E4A"))
    fig.add_trace(go.Bar(y=["demo sample"], x=[c["abstained"]], orientation="h", name="abstained", marker_color="#7A5195"))
    fig.update_layout(barmode="stack", height=150, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=-0.15), xaxis=dict(title=None))
    return fig


# ---------------------------------------------------------------------------------------------
st.error(SYNTHETIC_BANNER)
st.title("KaliSure: single-lead ECG triage for hyperkalemia (research demo)")
st.caption(DISCLAIMER)

bundles = sorted((ROOT / "demo").glob("kalisure_demo_*.npz"))
if not bundles:
    st.warning("No demo bundle found. Run:  python scripts/stage9_build_demo.py --lead II")
    st.stop()
choice = st.sidebar.selectbox("Lead", [p.stem.replace("kalisure_demo_", "") for p in bundles])
try:
    b = load_bundle(ROOT / "demo" / f"kalisure_demo_{choice}.npz")
except DemoSafetyError as e:
    st.error(str(e))
    st.stop()
thr = float(b.meta["threshold"])
presets = select_presets(b.a["k_true"], b.a["k_pred"], b.a["lo"], b.a["hi"], b.a["abstain"], thr)

st.sidebar.markdown("### Case")
mode = st.sidebar.radio("Choose", list(PRESET_TITLES) + ["browse"],
                        format_func=lambda m: PRESET_TITLES.get(m, "Browse all demo ECGs"))
if mode == "browse":
    i = st.sidebar.number_input("Case number", 0, b.n - 1, 0)
    why = "Any ECG from the demo sample."
else:
    i, why = presets[mode]
    if i is None:
        st.warning(why)
        st.stop()
i = int(i)
reveal = st.sidebar.checkbox("Reveal laboratory value (simulated)", value=True)
show_t = st.sidebar.checkbox("Show T-wave windows", value=True)
show_attr = st.sidebar.checkbox("Show attribution", value=True)
st.sidebar.markdown("---")
st.sidebar.caption(f"Signal: Lead {b.meta['lead'] if b.meta['lead'] != '12lead' else 'II'} taken from a 12-lead recording. Model: {b.meta['model']}. "
                   f"Interval level: {(1 - b.meta['alpha']):.0%} (split conformal, calibrated on {b.meta['n_cal']} ECGs).")

k_true, k_pred = float(b.a["k_true"][i]), float(b.a["k_pred"][i])
lo, hi, ab = float(b.a["lo"][i]), float(b.a["hi"][i]), bool(b.a["abstain"][i])
text, colour = badge_for(k_pred, ab)

left, centre, right = st.columns([5, 4, 3])
with left:
    st.subheader("ECG and T-wave attribution")
    show(ecg_figure(ecg_view(b, i), show_t, show_attr))
    st.caption(ATTRIBUTION_NOTE)
with centre:
    st.subheader("Estimated potassium range")
    st.markdown(f"<div style='display:inline-block;padding:6px 16px;border-radius:6px;background:{colour};"
                f"color:white;font-weight:700;font-size:1.1rem'>{text}</div>", unsafe_allow_html=True)
    st.markdown(f"### {interval_text(lo, hi)}")
    st.caption(f"Point estimate {k_pred:.1f} mEq/L. The range is a statistical interval, not a measurement.")
    show(range_figure(lo, hi, k_pred, k_true, reveal, thr, ab))
    if ab:
        st.warning(ABSTAIN_MESSAGE)
    if reveal:
        st.info(outcome_text(k_true, k_pred, lo, hi, ab, thr))
    st.markdown(f"**{DISCLAIMER}**")
with right:
    st.subheader("Accepted vs abstained")
    if ab:
        st.markdown(f"**This case: ABSTAINED.** {ABSTAIN_MESSAGE}.")
    else:
        st.markdown("**This case: ACCEPTED.** The range does not contain 6.0.")
    st.caption(f"Rule: abstain when the range contains {thr:.1f} mEq/L"
               + (f" or is wider than {b.meta['max_width']} mEq/L." if b.meta.get("max_width") else "."))
    c = sample_counts(b)
    show(counts_figure(c))
    st.caption(f"Demo sample of {c['n']} test ECGs, chosen to include severe cases. This is an illustration, "
               "not an evaluation: see the Stage 8 tables for results with confidence intervals.")
    st.markdown(f"**Why this case:** {why}")
