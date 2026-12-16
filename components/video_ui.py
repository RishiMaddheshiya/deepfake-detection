"""Video analyzer page."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import config
from components.shared import add_history, show_ai_unavailable, detectors_or_stop
from components.styling import PLOTLY_LAYOUT, VERDICT_HEX, evidence_meter, pill, stats_row, verdict_block
from core.aggregation import face_verdict
from core.frame_extraction import read_video_info
from utils.helpers import format_duration, format_timestamp, sha1, temporary_file
from utils.validators import ValidationError, check_video

GALLERY_MAX = 12


def timeline_chart(result) -> go.Figure:
    """Top panel: face-swap score (highest face per frame). Bottom panel: AI-generated score (whole frame)."""
    m = result.margin
    panels = [("Face-swap", result.threshold, [(f, f.score) for f in result.frames])]
    if result.ai_threshold is not None:
        panels.append(("AI-generated", result.ai_threshold, [(f, f.ai_score) for f in result.frames]))
    fig = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=[f"{name} score (threshold {t:.2f})" for name, t, _ in panels])
    for row, (name, t, pts) in enumerate(panels, start=1):
        fig.add_hrect(y0=max(0, t - m), y1=min(1, t + m), fillcolor=VERDICT_HEX["Uncertain"], opacity=0.10,
                      line_width=0, row=row, col=1)
        fig.add_hline(y=t, line_dash="dash", line_color="rgba(230,236,248,0.6)", row=row, col=1)
        have = [(f, v) for f, v in pts if v is not None]
        missing = [f for f, v in pts if v is None]
        fig.add_scatter(x=[f.timestamp for f, _ in have], y=[v for _, v in have], mode="lines+markers", name=name,
                        line=dict(color="rgba(143,168,255,0.7)", width=2),
                        marker=dict(size=8, color=[VERDICT_HEX[face_verdict(v, t, m)] for _, v in have],
                                    line=dict(width=1, color="#0B1426")),
                        customdata=[[format_timestamp(f.timestamp), f.frame_index] for f, _ in have],
                        hovertemplate="%{customdata[0]} (frame %{customdata[1]})<br>" + name + " P %{y:.3f}<extra></extra>",
                        showlegend=False, row=row, col=1)
        if missing:
            fig.add_scatter(x=[f.timestamp for f in missing], y=[0] * len(missing), mode="markers", showlegend=False,
                            marker=dict(symbol="x", size=7, color="rgba(140,154,184,0.7)"),
                            hovertemplate="%{x:.2f}s: no face<extra></extra>", row=row, col=1)
        fig.update_yaxes(range=[-0.03, 1.03], title_text="P", row=row, col=1)
    fig.update_layout(**PLOTLY_LAYOUT, height=240 * len(panels) + 40)
    fig.update_xaxes(title_text="Time (s)", row=len(panels), col=1)
    fig.update_annotations(font=dict(size=13, color="#8C9AB8"))
    return fig


def render() -> None:
    st.title("Video analyzer")
    st.markdown('<p class="df-lede">Frames are sampled evenly across the clip. Every frame is checked for AI generation and '
                "every face for face swapping. A check calls the clip Fake only when its average is high and a sizeable "
                "share of frames is suspicious, never because of a single frame.</p>", unsafe_allow_html=True)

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
        add_history("Video", upload.name, result.overall.verdict, result.seconds,
                    ai_p=result.ai_summary.video_score if result.ai_summary else None, face_p=result.summary.video_score)

    result = cache.get(key)
    if result is None:
        st.caption("Adjust the settings in the sidebar if needed, then choose Analyse video.")
        return

    s, a = result.summary, result.ai_summary
    verdict_block(result.overall.verdict, result.overall.explanation, None, result.threshold, margin)

    ai_col, face_col = st.columns(2)
    with ai_col:
        with st.container(border=True):
            st.markdown("#### AI-generated check")
            st.caption("Every sampled frame, CLIP-based detector.")
            if a is None:
                st.markdown(pill("Not available", VERDICT_HEX["No face detected"]), unsafe_allow_html=True)
                show_ai_unavailable()
            else:
                st.markdown(pill(a.verdict, VERDICT_HEX.get(a.verdict, VERDICT_HEX["No face detected"])), unsafe_allow_html=True)
                st.caption(a.explanation)
                if a.video_score is not None:
                    st.markdown(evidence_meter(a.video_score, result.ai_threshold, margin), unsafe_allow_html=True)
    with face_col:
        with st.container(border=True):
            st.markdown("#### Face-swap check")
            st.caption("Every face in the sampled frames, EfficientNet-B0.")
            st.markdown(pill(s.verdict, VERDICT_HEX.get(s.verdict, VERDICT_HEX["No face detected"])), unsafe_allow_html=True)
            st.caption(s.explanation)
            if s.video_score is not None:
                st.markdown(evidence_meter(s.video_score, result.threshold, margin), unsafe_allow_html=True)

    stats_row([("Frames analysed", str(s.frames_analysed)), ("Frames with faces", str(s.frames_with_faces)),
               ("Faces detected", str(result.total_faces)), ("Processing time", format_duration(result.seconds))])
    n_small = sum(f.small_model for fr in result.frames for f in fr.faces)
    if n_small:
        st.caption(f"{n_small} of {result.total_faces} faces were under {config.SMALL_FACE_MAX_PX} px and were judged by "
                   "the small-face model; the rest by the main face-swap model.")

    st.markdown("#### Confidence timeline")
    st.plotly_chart(timeline_chart(result), width="stretch", config={"displayModeBar": False})

    st.markdown("#### Suspicious frames")
    suspicious = result.suspicious_frames()
    if not suspicious:
        st.markdown('<p class="df-muted">No sampled frame scored above the uncertain band of either check.</p>',
                    unsafe_allow_html=True)
    else:
        if len(suspicious) > GALLERY_MAX:
            st.caption(f"Showing the {GALLERY_MAX} highest-scoring of {len(suspicious)} suspicious frames.")
        cols = st.columns(3)
        for i, fr in enumerate(suspicious[:GALLERY_MAX]):
            parts = [f"{format_timestamp(fr.timestamp)}, frame {fr.frame_index}"]
            if fr.ai_score is not None:
                parts.append(f"AI-generated {fr.ai_score:.2f}")
            if fr.score is not None:
                parts.append(f"face-swap {fr.score:.2f}")
            cols[i % 3].image(fr.thumbnail, width="stretch", caption=": ".join([parts[0], ", ".join(parts[1:])]))

    st.markdown("#### Frame-level predictions")
    rows = [{"Frame": f.frame_index, "Time": format_timestamp(f.timestamp), "Faces": len(f.faces),
             "AI-generated prob.": None if f.ai_score is None else round(f.ai_score, 4),
             "AI-generated verdict": "n/a" if f.ai_score is None else face_verdict(f.ai_score, result.ai_threshold, margin),
             "Face-swap prob. (max face)": None if f.score is None else round(f.score, 4),
             "Face-swap verdict": "No face" if f.score is None else face_verdict(f.score, result.threshold, margin)}
            for f in result.frames]
    table = pd.DataFrame(rows)
    st.dataframe(table, hide_index=True, width="stretch", height=280)
    st.download_button("Download frame predictions (CSV)", table.to_csv(index=False),
                       file_name=f"{upload.name.rsplit('.', 1)[0]}_frames.csv", mime="text/csv")
