"""Image analyzer page."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from components.shared import add_history, analyze_image_cached, detectors_or_stop
from components.styling import PLOTLY_LAYOUT, VERDICT_HEX, evidence_meter, pill, stats_row, verdict_block
from utils.helpers import format_duration
from utils.validators import ValidationError


def probability_chart(faces) -> go.Figure:
    names = [f"Face {f.index}" for f in faces]
    fig = go.Figure()
    fig.add_bar(y=names, x=[f.p_real for f in faces], name="Real", orientation="h",
                marker_color=VERDICT_HEX["Real"], hovertemplate="%{y}: real %{x:.3f}<extra></extra>")
    fig.add_bar(y=names, x=[f.p_fake for f in faces], name="Fake", orientation="h",
                marker_color=VERDICT_HEX["Fake"], hovertemplate="%{y}: fake %{x:.3f}<extra></extra>")
    fig.update_layout(**PLOTLY_LAYOUT, barmode="stack", height=90 + 46 * len(faces),
                      legend=dict(orientation="h", y=1.15, x=0))
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    fig.update_yaxes(autorange="reversed")
    return fig


def render() -> None:
    st.title("Image analyzer")
    st.markdown('<p class="df-lede">Each detected face is cropped and scored separately. '
                "If faces disagree, you will see every result, not just a single label.</p>", unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("#### Image settings")
        margin = st.slider("Uncertain band (± around threshold)", 0.0, 0.25, config.UNCERTAINTY_MARGIN, 0.01,
                           help="Probabilities this close to the threshold are reported as Uncertain.")

    upload = st.file_uploader("Upload an image", type=list(config.ALLOWED_IMAGE_EXT),
                              help=f"Up to {config.MAX_IMAGE_MB} MB.")
    if upload is None:
        st.info("Choose a JPG, PNG or WEBP file with at least one clearly visible face.")
        return

    detectors_or_stop()
    data = upload.getvalue()
    try:
        with st.spinner("Detecting and classifying faces..."):
            result = analyze_image_cached(upload.name, data, margin)
    except ValidationError as exc:
        st.error(str(exc))
        return

    # record each distinct analysis once per session
    key = (upload.name, len(data), margin)
    if st.session_state.get("last_image_key") != key:
        st.session_state["last_image_key"] = key
        top = max((f.p_fake for f in result.faces), default=None)
        add_history("Image", upload.name, result.summary.verdict, top, result.seconds)

    top_p = max((f.p_fake for f in result.faces), default=None)
    verdict_block(result.summary.verdict, result.summary.explanation, top_p, result.threshold, margin,
                  score_label="highest face fake probability")

    stats_row([("Faces analysed", str(len(result.faces))), ("Image size", f"{result.width}×{result.height}"),
               ("Processing time", format_duration(result.seconds)), ("Threshold", f"{result.threshold:.3f}")])

    skipped = result.extra.get("skipped_small_faces", 0)
    if skipped:
        st.warning(f"{skipped} face(s) smaller than {config.FACE_MIN_SIZE}px were ignored: they are too small "
                   "to judge reliably. Use a higher-resolution or closer crop.")

    left, right = st.columns(2)
    left.image(data, caption="Original", width="stretch")
    right.image(result.annotated, caption="Detected faces", width="stretch")

    if not result.faces:
        return

    st.markdown("#### Per-face results")
    if len(result.faces) > 1:
        st.plotly_chart(probability_chart(result.faces), width="stretch", config={"displayModeBar": False})
    for face in result.faces:
        with st.container(border=True):
            c1, c2 = st.columns([1, 4])
            c1.image(face.crop, caption=f"Face {face.index}", width="stretch")
            with c2:
                st.markdown(pill(f"Face {face.index}: {face.verdict}", VERDICT_HEX[face.verdict]),
                            unsafe_allow_html=True)
                stats_row([("Real probability", f"{face.p_real:.1%}"), ("Fake probability", f"{face.p_fake:.1%}"),
                           ("Confidence", f"{face.confidence:.1%}"), ("Detector score", f"{face.box.score:.2f}")])
                st.markdown(evidence_meter(face.p_fake, result.threshold, margin), unsafe_allow_html=True)

    table = pd.DataFrame([{"Face": f.index, "Verdict": f.verdict, "Real": round(f.p_real, 4), "Fake": round(f.p_fake, 4),
                           "Box (x, y, w, h)": str(f.box.as_tuple())} for f in result.faces])
    st.download_button("Download face results (CSV)", table.to_csv(index=False),
                       file_name=f"{upload.name.rsplit('.', 1)[0]}_faces.csv", mime="text/csv")
