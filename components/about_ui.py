"""About page: problem, method, stack and limitations."""
from __future__ import annotations

import streamlit as st

import config

PIPELINE = [
    ("Check for AI generation", "Each sampled video frame goes through a frozen CLIP vision transformer with a linear "
                                "head. Still images go through a pretrained SwinV2 classifier from Hugging Face, which "
                                "scored best on still images in a comparison on held-out data. Both estimate the "
                                "probability that the picture was made by an AI generator."),
    ("Detect faces", "OpenCV YuNet finds every face; faces under 40 px are skipped as too small to judge."),
    ("Crop", "Each box is enlarged 1.3× to keep blending edges in view, then resized to 256 px."),
    ("Classify", "EfficientNet-B0 scores the centre 224 px and returns the probability that the face is fake."),
    ("Decide", "Scores near each detector's calibrated threshold are reported as Uncertain. A video's verdict needs a "
               "high average score and a minimum share of suspicious frames. The overall verdict is Fake if either "
               "detector is confident, Real only if every check that could run says Real."),
]


def render() -> None:
    st.title("About this project")
    st.markdown('<p class="df-lede">Face-swap and face-reenactment tools now produce convincing video with very '
                "little effort. This project is an end-to-end, inspectable detector: it shows which face and which "
                "moment drove a decision instead of returning a bare label.</p>", unsafe_allow_html=True)

    st.markdown("#### How a prediction is made")
    for i, (title, text) in enumerate(PIPELINE, 1):
        st.markdown(f"**{i}. {title}.** {text}")

    st.markdown("#### Training method")
    st.markdown(
        "- **Data:** FaceForensics++ c23 (compressed, as shared online): 1,000 YouTube videos and four manipulation "
        "methods (Deepfakes, Face2Face, FaceSwap, NeuralTextures).\n"
        "- **No leakage:** the official identity-level splits (720 / 140 / 140) keep every person in only one split.\n"
        "- **Augmentation:** flips, random crops, colour jitter, blur, JPEG re-compression and down-scaling, to cope "
        "with re-encoded uploads.\n"
        "- **Evaluation:** a held-out test split, an unseen method (FaceShifter) and a different dataset "
        "(Google's DeepFakeDetection), to measure generalisation honestly.")

    st.markdown("#### Technology")
    st.markdown("Python, PyTorch, timm, Hugging Face Transformers (CLIP), OpenCV, NumPy, scikit-learn, pandas, Streamlit "
                "and Plotly, running on CPU on Streamlit Community Cloud, with weights stored in Hugging Face model repositories.")

    st.markdown("#### Limitations")
    st.markdown(
        "- The face-swap model was trained on one dataset and generalises poorly to new face-swap methods.\n"
        "- The AI-generated detector is trained on many generators but still misses some new ones, and heavy "
        "editing, screenshots or strong compression weaken it. Per-generator results are on the Model performance page.\n"
        "- It judges faces only. Voice cloning, fully synthetic scenes and edits away from the face are not detected.\n"
        "- Heavy compression, tiny or side-on faces, strong filters and occlusion lower reliability.\n"
        "- Treat a result as a lead for further checking, not as proof. Never use it as the sole basis for an "
        "accusation or decision about a person.")

    links = []
    if config.GITHUB_URL:
        links.append(f"[Source code on GitHub]({config.GITHUB_URL})")
    if config.APP_URL:
        links.append(f"[Live app]({config.APP_URL})")
    if config.MODEL_REPO_ID:
        links.append(f"[Model weights on Hugging Face](https://huggingface.co/{config.MODEL_REPO_ID})")
    if links:
        st.markdown("#### Links\n" + "\n".join(f"- {link}" for link in links))
