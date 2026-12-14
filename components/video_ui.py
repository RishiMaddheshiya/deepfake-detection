"""Video analyzer page."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from components.shared import add_history, detectors_or_stop
from components.styling import PLOTLY_LAYOUT, VERDICT_HEX, stats_row, verdict_block
from core.aggregation import face_verdict
from core.frame_extraction import read_video_info
from utils.helpers import format_duration, format_timestamp, sha1, temporary_file
from utils.validators import ValidationError, check_video

GALLERY_MAX = 12


def timeline_chart(result) -> go.Figure:
    t, m = result.threshold, result.margin
    with_face = [f for f in result.frames if f.score is not None]
    no_face = [f for f in result.frames if f.score is None]
    fig = go.Figure()
    fig.add_hrect(y0=max(0, t - m), y1=min(1, t + m), fillcolor=VERDICT_HEX["Uncertain"], opacity=0.10, line_width=0)
    fig.add_hline(y=t, line_dash="dash", line_color="rgba(230,236,248,0.6)",
                  annotation_text=f"threshold {t:.2f}", annotation_position="top left")
    fig.add_scatter(x=[f.timestamp for f in with_face], y=[f.score for f in with_face], mode="lines+markers",
                    name="Frame fake probability", line=dict(color="rgba(143,168,255,0.7)", width=2),
                    marker=dict(size=9, color=[VERDICT_HEX[face_verdict(f.score, t, m)] for f in with_face],
                                line=dict(width=1, color="#0B1426")),
                    customdata=[[format_timestamp(f.timestamp), f.frame_index, len(f.faces)] for f in with_face],
                    hovertemplate="%{customdata[0]} (frame %{customdata[1]})<br>P(fake) %{y:.3f}"
                                  "<br>%{customdata[2]} face(s)<extra></extra>")
    if no_face:
        fig.add_scatter(x=[f.timestamp for f in no_face], y=[0] * len(no_face), mode="markers", name="No face found",
                        marker=dict(symbol="x", size=8, color="rgba(140,154,184,0.7)"),
                        hovertemplate="%{x:.2f}s: no face<extra></extra>")
    fig.update_layout(**PLOTLY_LAYOUT, height=340, legend=dict(orientation="h", y=1.12, x=0))
    fig.update_yaxes(range=[-0.03, 1.03], title="P(fake)")
    fig.update_xaxes(title="Time (s)")
    return fig


def render() -> None:
    st.title("Video analyzer")
    st.markdown('<p class="df-lede">Frames are sampled evenly across the clip. Each face is scored, and the clip is called '
                "Fake only when the average is high and a sizeable share of frames is suspicious, "
                "never because of a single frame.</p>", unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("#### Video settings")
        n_frames = st.slider("Frames to sample", 8, config.MAX_SAMPLED_FRAMES, config.DEFAULT_SAMPLED_FRAMES, 4,
                             help="More frames give a steadier verdict but take longer on CPU.")
        margin = st.slider("Uncertain band (± around threshold)", 0.0, 0.25, config.UNCERTAINTY_MARGIN, 0.01)
        min_fraction = st.slider("Suspicious frames needed for a Fake verdict", 0.1, 0.8,
                                 config.MIN_SUSPICIOUS_FRACTION, 0.05, format="%.2f")

    upload = st.file_uploader("Upload a short video", type=list(config.ALLOWED_VIDEO_EXT),
                              help=f"Up to {config.MAX_VIDEO_MB} MB and {config.MAX_VIDEO_SECONDS} seconds.")
    if upload is None:
        st.info("Choose an MP4, MOV or AVI clip in which a face is visible for most of the time.")
        return

    data = upload.getvalue()
    try:
        ext = check_video(upload.name, len(data))
        with temporary_file(data, ext) as path:
            info = read_video_info(path)
    except (ValidationError, ValueError) as exc:
        st.error(str(exc))
        return

    left, right = st.columns([3, 2])
    with left:
        if ext == "avi":
            st.caption("Browsers can't preview AVI files, but the analysis works normally.")
        else:
            st.video(data)
    with right:
        with st.container(border=True):
            st.markdown("#### Clip details")
            stats_row([("Duration", f"{info.duration:.1f} s"), ("FPS", f"{info.fps:.1f}")])
            stats_row([("Resolution", f"{info.width}×{info.height}"), ("Frames", f"{info.frame_count}")])
            if info.duration > config.MAX_VIDEO_SECONDS:
                st.error(f"This clip is longer than {config.MAX_VIDEO_SECONDS} s. Trim it and upload again.")
                return
            run = st.button("Analyse video", type="primary", width="stretch")

    key = (sha1(data), n_frames, margin, min_fraction)
    cache = st.session_state.setdefault("video_results", {})
    if run and key not in cache:
        _, video_detector = detectors_or_stop()
        bar = st.progress(0.0, text="Sampling frames...")
        try:
            with temporary_file(data, ext) as path:
                result = video_detector.analyze(path, n_frames, margin, min_fraction,
                                                progress=lambda f, msg: bar.progress(f, text=msg))
        except ValueError as exc:
            bar.empty()
            st.error(str(exc))
            return
        bar.empty()
        cache.clear()  # keep memory bounded: one video result per session
        cache[key] = result
        add_history("Video", upload.name, result.summary.verdict, result.summary.video_score, result.seconds)

    result = cache.get(key)
    if result is None:
        st.caption("Adjust the settings in the sidebar if needed, then choose Analyse video.")
        return

    s = result.summary
    verdict_block(s.verdict, s.explanation, s.video_score, result.threshold, margin,
                  score_label="mean frame fake probability")
    stats_row([("Frames analysed", str(s.frames_analysed)), ("Frames with faces", str(s.frames_with_faces)),
               ("Faces detected", str(result.total_faces)), ("Suspicious frames", f"{s.suspicious_fraction:.0%}"),
               ("Processing time", format_duration(result.seconds))])

    st.markdown("#### Confidence timeline")
    st.plotly_chart(timeline_chart(result), width="stretch", config={"displayModeBar": False})

    st.markdown("#### Suspicious frames")
    suspicious = result.suspicious_frames()
    if not suspicious:
        st.markdown('<p class="df-muted">No sampled frame scored above the uncertain band.</p>', unsafe_allow_html=True)
    else:
        if len(suspicious) > GALLERY_MAX:
            st.caption(f"Showing the {GALLERY_MAX} highest-scoring of {len(suspicious)} suspicious frames.")
        cols = st.columns(3)
        for i, fr in enumerate(suspicious[:GALLERY_MAX]):
            cols[i % 3].image(fr.thumbnail, width="stretch",
                              caption=f"{format_timestamp(fr.timestamp)}, frame {fr.frame_index}: P(fake) {fr.score:.3f}")

    st.markdown("#### Frame-level predictions")
    rows = [{"Frame": f.frame_index, "Time": format_timestamp(f.timestamp), "Faces": len(f.faces),
             "Max fake probability": None if f.score is None else round(f.score, 4),
             "Verdict": "No face" if f.score is None else face_verdict(f.score, result.threshold, margin)}
            for f in result.frames]
    table = pd.DataFrame(rows)
    st.dataframe(table, hide_index=True, width="stretch", height=280)
    st.download_button("Download frame predictions (CSV)", table.to_csv(index=False),
                       file_name=f"{upload.name.rsplit('.', 1)[0]}_frames.csv", mime="text/csv")
