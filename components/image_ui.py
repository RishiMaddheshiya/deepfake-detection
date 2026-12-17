"""Image analyzer page."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from components.shared import (
    add_history, analyze_image_cached, detectors_or_stop, image_ai_name, image_ai_note, show_ai_unavailable,
)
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
    st.markdown('<p class="df-lede">Two independent checks run on every image: whether the whole picture was made by an '
                "AI image generator, and whether any face in it was swapped or reenacted. Every face gets its own result.</p>",
                unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("#### Image settings")
        margin = st.slider("Uncertain band (± around threshold)", 0.0, 0.25, config.UNCERTAINTY_MARGIN, 0.01,
                           help="Probabilities this close to a detector's threshold are reported as Uncertain.")

    upload = st.file_uploader("Upload an image", type=list(config.ALLOWED_IMAGE_EXT),
                              help=f"Up to {config.MAX_IMAGE_MB} MB.")
    if upload is None:
        st.info("Choose a JPG, PNG or WEBP file. Photos with a clearly visible face get both checks; "
                "other images get the AI-generated check only.")
        return

    detectors_or_stop(for_images=True)
    data = upload.getvalue()
    try:
        with st.spinner("Running the AI-generated and face-swap checks..."):
            result = analyze_image_cached(upload.name, data, margin)
    except ValidationError as exc:
        st.error(str(exc))
        return

    top_p = max((f.p_fake for f in result.faces), default=None)
    overall = result.overall
    key = (upload.name, len(data), margin)
    if st.session_state.get("last_image_key") != key:  # record each distinct analysis once per session
        st.session_state["last_image_key"] = key
        add_history("Image", upload.name, overall.verdict, result.seconds, ai_p=result.ai_p, face_p=top_p)

    verdict_block(overall.verdict, overall.explanation, None, result.threshold, margin)

    ai_col, face_col = st.columns(2)
    with ai_col:
        with st.container(border=True):
            st.markdown("#### AI-generated check")
            model = image_ai_name()
            if model and "/" in model:
                st.caption(f"Whole image, pretrained SwinV2 detector ([{model}](https://huggingface.co/{model})), "
                           "chosen for still images in a comparison on held-out data.")
            else:
                st.caption("Whole image, CLIP-based detector.")
            if image_ai_note():
                st.caption(image_ai_note())
            if result.ai_p is None:
                st.markdown(pill("Not available", VERDICT_HEX["No face detected"]), unsafe_allow_html=True)
                show_ai_unavailable()
            else:
                st.markdown(pill(result.ai_verdict, VERDICT_HEX[result.ai_verdict]), unsafe_allow_html=True)
                stats_row([("AI-generated probability", f"{result.ai_p:.1%}"), ("Threshold", f"{result.ai_threshold:.3f}")])
                st.markdown(evidence_meter(result.ai_p, result.ai_threshold, margin), unsafe_allow_html=True)
    with face_col:
        with st.container(border=True):
            st.markdown("#### Face-swap check")
            st.caption("Each face, EfficientNet-B0 trained on FaceForensics++.")
            st.markdown(pill(result.summary.verdict, VERDICT_HEX.get(result.summary.verdict, VERDICT_HEX["No face detected"])),
                        unsafe_allow_html=True)
            if top_p is None:
                st.caption(result.summary.explanation)
            else:
                stats_row([("Highest face fake probability", f"{top_p:.1%}"), ("Threshold", f"{result.threshold:.3f}")])
                st.markdown(evidence_meter(top_p, result.threshold, margin), unsafe_allow_html=True)

    stats_row([("Faces analysed", str(len(result.faces))), ("Image size", f"{result.width}×{result.height}"),
               ("Processing time", format_duration(result.seconds))])

    skipped = result.extra.get("skipped_small_faces", 0)
    if skipped:
        st.warning(f"{skipped} face(s) smaller than {config.FACE_MIN_SIZE}px were ignored by the face-swap check: they are "
                   "too small to judge reliably. Use a higher-resolution or closer crop.")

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
