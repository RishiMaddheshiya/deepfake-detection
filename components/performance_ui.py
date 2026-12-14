"""Model performance page: everything shown here is read from outputs/evaluation/metrics.json."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.shared import cached_model_status, load_evaluation
from components.styling import ACCENT, PLOTLY_LAYOUT, VERDICT_HEX, pretty_arch, stats_row

CURVE_COLORS = [ACCENT, VERDICT_HEX["Uncertain"], VERDICT_HEX["Fake"]]


def confusion_figure(cm: dict) -> go.Figure:
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig = go.Figure(go.Heatmap(z=z, x=["Predicted real", "Predicted fake"], y=["Actually real", "Actually fake"],
                               colorscale=[[0, "#121E36"], [1, ACCENT]], showscale=False,
                               text=z, texttemplate="%{text}", textfont=dict(size=20)))
    fig.update_layout(**PLOTLY_LAYOUT, height=320)
    fig.update_yaxes(autorange="reversed")
    return fig


def roc_figure(evaluations: dict, level: str) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="rgba(140,154,184,0.5)"),
                    name="Chance", hoverinfo="skip")
    for color, ev in zip(CURVE_COLORS, evaluations.values()):
        m = ev[level]
        if "roc" in m:
            fig.add_scatter(x=m["roc"]["fpr"], y=m["roc"]["tpr"], mode="lines", line=dict(color=color, width=2.5),
                            name=f"{ev['description']} (AUC {m['roc_auc']:.3f})")
    fig.update_layout(**PLOTLY_LAYOUT, height=380, legend=dict(orientation="h", y=-0.22, x=0))
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate", range=[0, 1.02])
    return fig


def render() -> None:
    st.title("Model performance")
    evaluation = load_evaluation()
    status = cached_model_status()
    meta = status.get("meta") or {}

    with st.container(border=True):
        st.markdown("#### Architecture")
        model = (evaluation or {}).get("model", {})
        arch = model.get("arch") or meta.get("arch", "not available")
        params = model.get("parameters") or meta.get("parameters")
        stats_row([("Backbone", pretty_arch(arch)), ("Parameters", f"{params / 1e6:.1f} M" if params else "n/a"),
                   ("Input", f"{model.get('input_size', meta.get('input_size', 224))} px face crop"),
                   ("Threshold", f"{model.get('threshold', meta.get('threshold', 0.5)):.3f}")])
        st.markdown(
            "EfficientNet-B0 pretrained on ImageNet and fine-tuned end to end with a single sigmoid output "
            "(probability that the face is manipulated). Faces come from OpenCV's YuNet detector, enlarged by "
            "1.3× and resized to 256 px, and the centre 224 px goes to the network. The same steps are used "
            "for training and in this app.")

    if not evaluation:
        st.warning("No evaluation results are available for this model yet. Accuracy figures appear here only "
                   "after training/evaluate.py has written outputs/evaluation/metrics.json; nothing is estimated.")
        return

    ds = evaluation["dataset"]
    with st.container(border=True):
        st.markdown("#### Dataset")
        st.markdown(f"**{ds['name']} ({ds['compression']})**, {ds['split_protocol']}. Frames sampled: {ds['frames_per_video']}.")
        counts = pd.DataFrame(ds["counts"])
        counts["label"] = counts["label"].map({0: "Real", 1: "Fake"})
        counts = counts.pivot(index="split", columns="label", values=["videos", "frames"]).fillna(0).astype(int)
        counts.columns = [f"{b} {a}" for a, b in counts.columns]
        counts.index.name = "Split"
        st.dataframe(counts, width="stretch")

    evals = evaluation["evaluations"]
    names = {k: v["description"] for k, v in evals.items()}
    c1, c2 = st.columns([3, 1])
    choice = c1.selectbox("Evaluation set", list(names), format_func=names.get)
    level = c2.radio("Level", ["video", "frame"], horizontal=True,
                     help="Video level averages the frame probabilities of each video.")
    m = evals[choice][level]

    stats_row([("Accuracy", f"{m['accuracy']:.1%}"), ("Precision", f"{m['precision']:.3f}"),
               ("Recall", f"{m['recall']:.3f}"), ("F1-score", f"{m['f1']:.3f}"),
               ("ROC-AUC", f"{m['roc_auc']:.3f}" if "roc_auc" in m else "n/a")])
    stats_row([("False positive rate", f"{m['false_positive_rate']:.1%}"),
               ("False negative rate", f"{m['false_negative_rate']:.1%}"),
               ("Balanced accuracy", f"{m['balanced_accuracy']:.1%}"),
               ("Real / fake samples", f"{m['n_real']} / {m['n_fake']}")])

    left, right = st.columns(2)
    with left:
        st.markdown("#### Confusion matrix")
        st.plotly_chart(confusion_figure(m["confusion_matrix"]), width="stretch", config={"displayModeBar": False})
    with right:
        st.markdown(f"#### ROC curves ({level} level)")
        st.plotly_chart(roc_figure(evals, level), width="stretch", config={"displayModeBar": False})

    if evaluation.get("per_method"):
        st.markdown("#### FF++ test split by manipulation method")
        pm = pd.DataFrame(evaluation["per_method"]).T.rename(columns={
            "n_fake_videos": "Fake videos", "frame_auc": "Frame AUC", "video_auc": "Video AUC", "video_recall": "Video recall"})
        st.dataframe(pm, width="stretch")

    training = evaluation.get("training")
    if training:
        st.markdown("#### Training history")
        hist = pd.DataFrame(training["history"])
        fig = go.Figure()
        fig.add_scatter(x=hist["epoch"], y=hist["train_acc"], name="Training accuracy (augmented)", line=dict(color=ACCENT))
        fig.add_scatter(x=hist["epoch"], y=hist["val_frame_acc"], name="Validation frame accuracy",
                        line=dict(color=VERDICT_HEX["Real"]))
        fig.add_scatter(x=hist["epoch"], y=hist["val_video_auc"], name="Validation video AUC",
                        line=dict(color=VERDICT_HEX["Uncertain"], dash="dot"))
        fig.add_vline(x=training["best_epoch"], line_dash="dash", line_color="rgba(230,236,248,0.4)",
                      annotation_text="checkpoint kept")
        fig.update_layout(**PLOTLY_LAYOUT, height=320, legend=dict(orientation="h", y=1.15, x=0))
        fig.update_xaxes(title="Epoch", dtick=1)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption("Training and validation figures are shown for transparency only. The headline numbers above "
                   "come from test data that played no part in training, model selection or threshold choice.")
    st.caption(f"Results generated {evaluation['generated_at']}.")
