---
title: Deepfake Forensics
emoji: 🔍
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 8501
pinned: false
short_description: Face-level deepfake detection for images and short videos
---

# Deepfake Detection: Image & Video Analyzer

An end-to-end deepfake detector with a Streamlit interface. It finds every face in an uploaded image or short video, crops it, scores it with a classifier fine-tuned on **FaceForensics++**, and explains the result per face and per frame. Probabilities close to the decision threshold are reported as **Uncertain** instead of being forced into Real or Fake.

**Live demo:** `<add your Space URL>` | **Model weights:** `<add your Hugging Face model repo URL>`

## Features

- **Image analysis:** face detection, per-face crops, Real/Fake probabilities, confidence, annotated boxes and an image-level summary that never hides disagreeing faces.
- **Video analysis:** configurable frame sampling, per-frame scores, a confidence timeline, a gallery of suspicious frames with timestamps, and a video verdict that needs both a high average and a minimum share of suspicious frames (one odd frame can't flip it).
- **Honest failure modes:** "No face detected", "Insufficient evidence" and "Uncertain" outcomes, with input validation and clear error messages.
- **Model performance page:** confusion matrix, ROC curves, per-method results and training history, read directly from the evaluation output (nothing hard-coded).
- **CPU-friendly:** EfficientNet-B0 (4.0 M parameters, 16 MB) with YuNet face detection runs a 24-frame video analysis in a few seconds on 2 vCPUs.

## How it works

```mermaid
flowchart LR
    A[Image / video upload] --> B[Validate & decode]
    B --> C[Sample frames<br/>evenly spaced]
    C --> D[YuNet face detection]
    B --> D
    D --> E[Square crop x1.3<br/>256 px -> centre 224 px]
    E --> F[EfficientNet-B0<br/>P fake]
    F --> G[Face verdicts<br/>threshold +/- uncertain band]
    G --> H[Image summary]
    G --> I[Frame score = max face<br/>Video score = mean frame]
    I --> J[Video verdict + timeline]
```

The same detector, crop geometry and normalisation are used to build the training set and at inference time (`core/face_detection.py`, `core/preprocessing.py`), so the model sees faces prepared exactly as it saw them in training.

### Model

| | |
|---|---|
| Backbone | `efficientnet_b0.ra_in1k` (timm), ImageNet-pretrained, single-logit head |
| Input | 224 x 224 RGB face crop, ImageNet mean/std |
| Loss / optimiser | BCE with logits, AdamW (lr 3e-4, wd 1e-2), 1-epoch warmup + cosine decay, AMP |
| Regularisation | dropout 0.3, stochastic depth 0.1, early stopping on validation video AUC (patience 3) |
| Augmentation | random resized crop, horizontal flip, colour jitter, Gaussian blur, JPEG re-compression (q 30-95), down-scaling, grayscale |
| Threshold | chosen on the validation split with Youden's J, stored in `model_meta.json` |

EfficientNet-B0 was picked over XceptionNet (22.9 M params), larger EfficientNets and ViT-B/16 (86 M) because it is a strong FaceForensics++ baseline that fits the free Spaces CPU budget with fast inference.

### Dataset

**FaceForensics++ (c23)**, which is compressed the way shared videos usually are. It has 1,000 YouTube source videos and four training manipulations: Deepfakes, Face2Face, FaceSwap and NeuralTextures.

- **Leakage prevention:** the official pair splits (720 train / 140 val / 140 test source videos) assign each identity, and every fake made from it, to exactly one split. `training/train.py` refuses to run if an identity appears in both train and validation.
- **Class balance:** 32 frames per real video and 8 per fake video, giving about the same number of real and fake training frames.
- **Generalisation tests:** FaceShifter test videos (a method never used in training) and a class-balanced sample of Google/Jigsaw **DeepFakeDetection** videos (a different dataset), both evaluation only.

Access to FaceForensics++ requires accepting its terms via the [request form](https://github.com/ondyari/FaceForensics). The data is not redistributed in this repository.

## Results

> Results are produced by `training/evaluate.py` on held-out data and written to [`outputs/evaluation/RESULTS.md`](outputs/evaluation/RESULTS.md) and `metrics.json`. Copy the table here after training. No numbers in this README are estimated.

<!-- Paste the tables from outputs/evaluation/RESULTS.md here -->

**Training vs. test accuracy.** Training accuracy is measured on augmented training frames and is reported only to show fitting behaviour. All headline metrics come from the test split, which played no part in training, checkpoint selection or threshold choice.

## Screenshots

<!-- Add after deploying with the trained model:
![Dashboard](docs/screenshots/dashboard.png)
![Image analyzer](docs/screenshots/image.png)
![Video analyzer](docs/screenshots/video.png)
![Model performance](docs/screenshots/performance.png)
-->

## Project structure

```
app.py                     Streamlit entry point (multipage navigation)
config.py                  all settings, overridable by environment variables
core/
  face_detection.py        YuNet wrapper, square face cropping, box drawing
  preprocessing.py         crop -> normalised tensor (shared by evaluation and app)
  frame_extraction.py      video metadata and evenly spaced frame sampling
  model.py                 timm backbone with single-logit head
  inference.py             batched, device-aware classifier
  aggregation.py           face / image / video verdict rules
models/
  model_loader.py          finds weights locally or on the Hugging Face Hub
  image_detector.py        image pipeline
  video_detector.py        video pipeline (batched across frames)
components/                Streamlit pages and theme
training/
  prepare_faceforensics.py face extraction + split-aware manifest
  dataset.py               datasets and augmentations
  train.py                 fine-tuning with early stopping
  evaluate.py              metrics, plots, threshold calibration
  upload_model.py          push weights to a Hugging Face model repo
notebooks/kaggle_train.ipynb  full training run on a free Kaggle GPU
utils/                     upload validation and helpers
assets/                    YuNet face detector (MIT licence, 230 KB)
outputs/evaluation/        metrics.json, RESULTS.md, plots
Dockerfile                 Hugging Face Spaces (Docker SDK) image
```

## Installation (local)

Python 3.12 or newer.

```bash
git clone https://github.com/RishiMaddheshiya/deepfake-detection.git
cd deepfake-detection
python -m venv .venv && .venv\Scripts\activate      # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```

Point the app at the trained weights, either:
- put `model.safetensors` and `model_meta.json` in a `weights/` folder, or
- set `MODEL_REPO_ID=<your-hf-username>/deepfake-effnet-b0-ffpp` to download them from the Hugging Face Hub.

```bash
streamlit run app.py
```

## Training and evaluation

The easiest route is `notebooks/kaggle_train.ipynb` on a free Kaggle GPU. It downloads FF++ c23 with the official script, extracts faces, trains, evaluates and packages everything. On any CUDA machine, the same steps are:

```bash
pip install -r requirements-train.txt
python -m training.prepare_faceforensics --ff-root /data/ff --out /data/faces --workers 8
python -m training.train    --data /data/faces --out weights --epochs 12 --batch-size 64
python -m training.evaluate --data /data/faces --weights weights --out outputs/evaluation
python -m training.upload_model --repo <your-hf-username>/deepfake-effnet-b0-ffpp --weights weights
```

`evaluate.py` reports accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, the confusion matrix, false positive rate and false negative rate. It does this at frame and video level for each evaluation set, plus per manipulation method, and also writes `classification_report.txt`, `confusion_matrix.png`, `roc_curve.png` and per-frame `predictions.csv`.

## Deployment (Hugging Face Spaces)

1. Create a **model** repo and upload the weights: `python -m training.upload_model --repo <your-hf-username>/deepfake-effnet-b0-ffpp` (after `hf auth login`).
2. Create a new **Space** with SDK **Docker** (blank template), CPU basic.
3. In the Space's *Settings → Variables and secrets*, add the variables `MODEL_REPO_ID=<your-hf-username>/deepfake-effnet-b0-ffpp`, `GITHUB_URL` and `SPACE_URL`. Add a secret `HF_TOKEN` only if the model repo is private.
4. Push this repository to the Space (binary files use Git LFS):
   ```bash
   git lfs install
   git remote add space https://huggingface.co/spaces/<your-hf-username>/deepfake-forensics
   git push space main
   ```
5. Open the Space URL and verify that an image and a short video analyse correctly.

The model is loaded lazily on the first analysis and cached with `st.cache_resource`; repeated image analyses are cached with `st.cache_data`. Uploaded videos are written to temporary files that are always deleted, frames are sampled (8–96) rather than fully decoded into memory, and only downscaled thumbnails are kept.

## Limitations

- Trained on a single dataset of face-swap and reenactment fakes from 2018–2019 methods. Performance drops on unseen methods and other datasets (see the FaceShifter and DeepFakeDetection rows), and fully synthetic (GAN/diffusion) faces are out of scope.
- Only faces are analysed. Audio, body and background manipulations are not.
- Small (< 40 px), profile, occluded or heavily filtered faces reduce reliability.
- A probability is not proof. Use results as one signal among others, never as the sole basis for a decision about a person.

## Future improvements

- Train on more diverse data (Celeb-DF v2, DFDC) and evaluate cross-dataset in both directions.
- Temporal models (per-track sequence models) that use motion consistency across frames.
- Face tracking so each person in a multi-face video gets their own verdict.
- Probability calibration (temperature scaling) and explanation heatmaps (Grad-CAM).
- ONNX / INT8 export for faster CPU inference.

## Acknowledgements

FaceForensics++ (Rössler et al., ICCV 2019), the DeepFakeDetection dataset (Google/Jigsaw), YuNet (Shiqi Yu et al., OpenCV Zoo), and timm (Ross Wightman).
