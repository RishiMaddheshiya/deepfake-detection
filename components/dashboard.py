"""Dashboard: model status, headline results, shortcuts and recent analyses."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import config

from components.shared import cached_ai_model_status, cached_model_status, go_to, load_evaluation
from components.styling import ACCENT, VERDICT_HEX, esc, pill, pretty_arch, stats_row


def _ai_card(status: dict, evaluation: dict | None) -> None:
    with st.container(border=True):
        st.markdown("#### AI-generated detector")
        meta = status.get("meta")
        if not status["available"]:
            st.markdown(pill("Not loaded", VERDICT_HEX["Fake"]), unsafe_allow_html=True)
            st.markdown(f'<p class="df-muted">{esc(status.get("note", ""))}</p>', unsafe_allow_html=True)
            return
        st.markdown(pill("Ready" if meta else status.get("note", "Configured"), VERDICT_HEX["Real"]), unsafe_allow_html=True)
        if evaluation:
            ev = evaluation["evaluations"]
            items = []
            if "openfake_test" in ev:
                items.append(("ROC-AUC, unseen image generators", f"{ev['openfake_test']['image'].get('roc_auc', 0):.3f}"))
            if "df26" in ev:
                items.append(("ROC-AUC, 2026 video generators", f"{ev['df26']['video'].get('roc_auc', 0):.3f}"))
            if items:
                stats_row(items)
        st.caption("Video frames: CLIP vision transformer + linear head (numbers above). "
                   f"Still images: pretrained SwinV2 ({config.IMAGE_AI_MODEL_REPO_ID}), image ROC-AUC 0.957 on the same "
                   f"OpenFake test images in the comparison on Model performance. Source: {status['source']}."
                   if config.IMAGE_AI_MODEL_REPO_ID else
                   "CLIP vision transformer + linear head, run on the whole image or frame. "
                   f"Source: {status['source']}.")


def _model_card(status: dict) -> None:
    with st.container(border=True):
        st.markdown("#### Face-swap model")
        if not status["available"]:
            st.markdown(pill("Not loaded", VERDICT_HEX["Fake"]), unsafe_allow_html=True)
            st.markdown(f'<p class="df-muted">{esc(status.get("note", ""))}</p>', unsafe_allow_html=True)
            return
        meta = status.get("meta")
        st.markdown(pill("Ready" if meta else status.get("note", "Configured"), VERDICT_HEX["Real"]),
                    unsafe_allow_html=True)
        if meta:
            params = meta.get("parameters")
            stats_row([("Architecture", pretty_arch(meta["arch"])),
                       ("Parameters", f"{params / 1e6:.1f} M" if params else "n/a"),
                       ("Decision threshold", f"{meta['threshold']:.3f}")], widths=[1.6, 1, 1.2])
            st.caption(f"Source: {status['source']}. Threshold: {meta.get('threshold_source', 'not recorded')}.")
        else:
            st.caption(f"Source: {status['source']}")


def _results_card(evaluation: dict | None) -> None:
    with st.container(border=True):
        st.markdown("#### Face-swap model: held-out test results")
        if not evaluation:
            st.markdown('<p class="df-muted">No evaluation has been run for this model yet, so no accuracy is shown. '
                        "Run training/evaluate.py to produce outputs/evaluation/metrics.json.</p>", unsafe_allow_html=True)
            return
        video = evaluation["evaluations"]["ffpp_test"]["video"]
        stats_row([("Balanced accuracy", f"{video['balanced_accuracy']:.1%}"),
                   ("ROC-AUC", f"{video.get('roc_auc', 0):.3f}"),
                   (f"Test videos ({video['n_real']} real, {video['n_fake']} fake)", f"{video['n']}")], widths=[1, 0.9, 1.3])
        st.caption("Video level on the FaceForensics++ c23 test split, which the model never saw during training. "
                   "Accuracy drops on unseen methods and other datasets: see Model performance.")
        if st.button("See all metrics", key="dash_perf"):
            go_to("performance")


def render() -> None:
    st.title("Deepfake forensics")
    st.markdown('<p class="df-lede">Upload a photo or a short clip. Two detectors check it: one for images and videos made '
                "by AI generators, one for swapped or reenacted faces. Every frame and face is shown with its probability "
                "so you can check the reasoning yourself.</p>", unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("#### Check an image")
            st.markdown('<p class="df-muted">JPG, PNG or WEBP. Each face gets its own verdict.</p>',
                        unsafe_allow_html=True)
            if st.button("Analyse an image", type="primary", key="dash_img", width="stretch"):
                go_to("image")
    with right:
        with st.container(border=True):
            st.markdown("#### Check a video")
            st.markdown('<p class="df-muted">MP4, MOV or AVI up to two minutes. Frames are sampled and scored over time.</p>',
                        unsafe_allow_html=True)
            if st.button("Analyse a video", type="primary", key="dash_vid", width="stretch"):
                go_to("video")

    col1, col2 = st.columns(2)
    with col1:
        _ai_card(cached_ai_model_status(), load_evaluation("ai"))
        _model_card(cached_model_status())
    with col2:
        _results_card(load_evaluation())

    st.markdown("#### Recent analyses")
    history = st.session_state.get("history", [])
    if not history:
        st.markdown('<p class="df-muted">Nothing analysed in this session yet. Results appear here as you go.</p>',
                    unsafe_allow_html=True)
    else:
        df = pd.DataFrame(history)
        st.dataframe(df.style.map(lambda v: f"color: {VERDICT_HEX.get(v, ACCENT)}", subset=["Verdict"]),
                     hide_index=True, width="stretch",
                     column_config={"AI-generated prob.": st.column_config.NumberColumn(format="%.3f"),
                                    "Face-swap prob.": st.column_config.NumberColumn(format="%.3f")})
