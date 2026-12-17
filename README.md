# Deepfake Detection: Image & Video Analyzer

An end-to-end deepfake detector with a Streamlit interface. Every uploaded image or short video goes through two independent checks:

1. **AI-generated check:** a frozen CLIP vision transformer plus a linear head scores the whole image, or every sampled video frame, for signs of an AI image or video generator.
2. **Face-swap check:** every face is detected, cropped and scored by an EfficientNet-B0 fine-tuned on **FaceForensics++**.

Results are explained per face and per frame. Probabilities close to a detector's threshold are reported as **Uncertain** instead of being forced into Real or Fake, and the overall verdict is Fake when either check is confident.

**Live demo:** [deepfake-detection-byrishi.streamlit.app](https://deepfake-detection-byrishi.streamlit.app) | **Model weights:** [metallurgical/deepfake-effnet-b0-ffpp](https://huggingface.co/metallurgical/deepfake-effnet-b0-ffpp) on Hugging Face

## Features

- **Image analysis:** face detection, per-face crops, Real/Fake probabilities, confidence, annotated boxes and an image-level summary that never hides disagreeing faces.
- **Video analysis:** configurable frame sampling, per-frame scores, a confidence timeline, a gallery of suspicious frames with timestamps, and a video verdict that needs both a high average and a minimum share of suspicious frames (one odd frame can't flip it).
- **Honest failure modes:** "No face detected", "Insufficient evidence" and "Uncertain" outcomes, with input validation and clear error messages.
- **Model performance page:** confusion matrix, ROC curves, per-method results and training history, read directly from the evaluation output (nothing hard-coded).
- **CPU-friendly:** EfficientNet-B0 (4.0 M parameters, 16 MB) with YuNet face detection analyses an image in about 0.1 s and a 24-frame video in about 1.5 s on 2 vCPUs.
- **Measured accuracy:** video-level ROC-AUC 0.988 and balanced accuracy 94.7% on the FaceForensics++ c23 test split, with honest reporting of weaker results on unseen methods and datasets (see [Results](#results)).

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

EfficientNet-B0 was picked over XceptionNet (22.9 M params), larger EfficientNets and ViT-B/16 (86 M) because it is a strong FaceForensics++ baseline that fits free CPU hosting with fast inference.

### Dataset

**FaceForensics++ (c23)**, which is compressed the way shared videos usually are. It has 1,000 YouTube source videos and four training manipulations: Deepfakes, Face2Face, FaceSwap and NeuralTextures.

- **Leakage prevention:** the official pair splits (720 train / 140 val / 140 test source videos) assign each identity, and every fake made from it, to exactly one split. `training/train.py` refuses to run if an identity appears in both train and validation.
- **Class balance:** 32 frames per real video and 8 per fake video, giving about the same number of real and fake training frames.
- **Generalisation tests:** FaceShifter test videos (a method never used in training) and a class-balanced sample of Google/Jigsaw **DeepFakeDetection** videos (a different dataset), both evaluation only.

Access to FaceForensics++ requires accepting its terms via the [request form](https://github.com/ondyari/FaceForensics). The data is not redistributed in this repository.

## AI-generated image and video detector

Face-swap detectors do not see fully generated images: nothing was swapped, so the blending artefacts they look for are absent. The second detector targets these.

| | |
|---|---|
| Backbone | CLIP ViT-B/16 or ViT-L/14 (Hugging Face Transformers), **frozen**; ViT-B/16 is kept unless ViT-L/14 is at least 0.02 better on validation (4x faster on CPU) |
| Features | v1: pooled output. v2: CLS tokens of intermediate blocks + pooled output (RINE, Koutlis & Papadopoulos, ECCV 2024), layer set chosen on validation |
| Head | class-balanced, L2-regularised logistic regression |
| Training data | v1: OpenFake, Community Forensics-Small, real FF++ video frames. v2 adds **AI video frames** (TIP-I2V: CogVideoX-5B, SVD, Open-Sora), real video frames (FF++, Google DFD actors and, from v2.2, general YouTube clips from MSR-VTT) and real COCO photos. Every training image is re-encoded as JPEG so file format cannot leak the label |
| Validation | v1: held-out Community Forensics generators. v2: also held-out video generators (TIP-I2V Pika, I2VGen-XL) and held-out real photos/videos; selects backbone, layers, C and threshold |
| Test (used once per version) | OpenFake held-out generators (e.g. Nano Banana Pro, GPT-image, Midjourney 7, Ideogram), DF26 2026 video generators (Veo 3.1, Kling 3.0, Grok Imagine, Wan, Hunyuan, LTX), StyleGAN faces (140k Real and Fake Faces), real FF++ test videos (false-alarm rate) |

Frozen CLIP features are used because they generalise to unseen generators far better than detectors trained end to end (Ojha et al., CVPR 2023; Cozzolino et al., CVPRW 2024). Training runs in `notebooks/kaggle_ai_detector.ipynb`; results are written to `outputs/evaluation_ai/` and shown on the Model performance page.

### Results (current model: v2.2, ViT-B/16, all 12 block CLS tokens + pooled output)

From [`outputs/evaluation_ai/RESULTS.md`](outputs/evaluation_ai/RESULTS.md). Threshold 0.331, chosen on validation. Training accuracy was 0.975.

| Evaluation set | Level | Real / Fake | Accuracy | Balanced acc. | Recall | ROC-AUC | FPR |
|---|---|---|---|---|---|---|---|
| OpenFake: held-out image generators | image | 2,999 / 3,000 | 0.823 | 0.823 | 0.902 | 0.924 | 0.256 |
| DF26: 2026 video generators | video | 271 / 2,420 | 0.594 | 0.692 | 0.569 | 0.772 | 0.184 |
| StyleGAN faces (140k Real and Fake Faces) | image | 2,000 / 2,000 | 0.506 | 0.506 | 0.017 | 0.682 | 0.004 |
| OpenFake validation: seen generators | image | 1,497 / 1,500 | 0.910 | 0.910 | 0.968 | 0.982 | 0.148 |
| FF++ real test videos | video | 140 / 0 | 0.993 | n/a | n/a | n/a | 0.007 |

**What this means.**

- **Images.** On image generators it never saw, it reaches AUC 0.92. It catches GPT-image-1.5 (0.97), Nano Banana Pro (0.98), Sora 2 (0.99) and Seedream v5 (1.00) well. It is weaker on Recraft v3 (0.69), FLUX.2-klein (0.73) and Midjourney 7 (0.80). It flags **26% of real photos** from unfamiliar sources.
- **Videos.** It catches 57% of 2026 AI videos and flags 18% of real ones. Closed generators are caught most often: Veo 3.1 0.88, Wan 2.6 0.88, Grok Imagine 0.85, Kling 3.0 0.74. Open image-to-video models, which start from a real photo, are mostly missed: Wan 2.2 i2v 0.20, HunyuanVideo i2v 0.26, LTX 2.3 i2v 0.37.
- **GAN faces.** StyleGAN faces are almost never caught (recall 0.02). The training data is from diffusion-era generators.
- **Caveat on validation.** Video validation AUC is still about 1.0 (0.999). Its AI videos come from older TIP-I2V generators (Pika, I2VGen-XL), which are easy compared with the 2026 generators in DF26. Validation therefore says little about how the model ranks hard videos.
- **Not fully blind.** v2, v2.1 and v2.2 were designed after seeing earlier test results. The test sets did not change, so they are no longer fully blind.
- **Mixed precision.** The v2.2 training features were extracted on CPU (float32) and the DF26 and StyleGAN test features on GPU (float16). The two give very slightly different features.

#### Why v2.2 was deployed although one rule failed

Three rules were set before the v2.2 results were seen:

1. DF26 video balanced accuracy must beat v2.1 (0.659): v2.2 reached **0.692**. Passed.
2. OpenFake image AUC may not fall by more than 0.01 (0.923): v2.2 reached **0.924**. Passed.
3. False alarms on real videos may not rise: FF++ real stayed at 0.007, but DF26 real rose from 0.173 to **0.184**. **Failed.**

The third rule failed by 3 of 271 real DF26 videos (47 → 50 flagged). False alarms on real photos also rose, from 23.3% to 25.6% (OpenFake test); no rule covered photos. In exchange, v2.2 catches more AI videos from every DF26 generator (recall 0.491 → 0.569; for example, LTX 2.3 t2v 0.37 → 0.55 and Wan 2.6 0.80 → 0.88). Video AUC rose from 0.753 to 0.772. The project owner chose v2.2 for its better detection of AI videos and accepted the slightly higher false-alarm rate. v2.1 remains available at [metallurgical/ai-generated-detector-clip](https://huggingface.co/metallurgical/ai-generated-detector-clip) and can be restored by setting `AI_MODEL_REPO_ID`.

### Comparison with pretrained detectors from Hugging Face

The app's detector (v2.2) and four popular pretrained detectors scored **the same held-out data**: OpenFake test images (1,000 real, 999 AI) and a fixed DF26 subset (all 271 real clips plus 60 clips per generator, 4 frames each, judged per video). The rule was fixed before the run: a candidate replaces v2.2 only if its ROC-AUC is higher on **both** sets. Full results: [`outputs/evaluation_pretrained/RESULTS.md`](outputs/evaluation_pretrained/RESULTS.md); script: `training/compare_pretrained.py`.

| Model | OpenFake image AUC | DF26 video AUC | DF26 real videos flagged | DF26 AI videos caught |
|---|---|---|---|---|
| **This app (v2.2, CLIP ViT-B/16)** | 0.930 | **0.786** | 18% | 59% |
| [haywoodsloan/ai-image-detector-deploy](https://huggingface.co/haywoodsloan/ai-image-detector-deploy) (SwinV2) | **0.957** | 0.729 | 11% | 46% |
| [OwensLab/commfor-model-384](https://huggingface.co/OwensLab/commfor-model-384) (Community Forensics, CVPR 2025) | 0.935 | 0.728 | 4% | 21% |
| [Smogy/SMOGY-Ai-images-detector](https://huggingface.co/Smogy/SMOGY-Ai-images-detector) (Swin) | 0.845 | 0.739 | 28% | 66% |
| [Ateeqq/ai-vs-human-image-detector](https://huggingface.co/Ateeqq/ai-vs-human-image-detector) (SigLIP) | 0.898 | 0.666 | 98% | 99% |

Flag rates use each model's own threshold (0.331 for v2.2, 0.5 for the others). AUC needs no threshold.

- **Verdict: no candidate replaces v2.2.** v2.2 has the best video AUC. Two candidates score higher on still images: SwinV2 (0.957) and Community Forensics (0.935).
- **Still images.** SwinV2 is clearly stronger on some image generators, for example Midjourney 7 (AUC 0.997 vs. 0.869) and Recraft v3 (0.987 vs. 0.778). Its model card does not say what it was trained on, so these test generators may be in its training data.
- **Videos.** Ateeqq calls almost every video frame AI-generated (98% of real videos flagged). Community Forensics is cautious and misses most 2026 AI videos at its default threshold.
- The DF26 numbers for v2.2 here (AUC 0.786) differ from the full evaluation above (0.772) because this is a subset with 4 frames per clip instead of 8.

**What the app uses now: SwinV2 for still images, v2.2 for video frames.** By the rule above v2.2 would have stayed for everything. The project owner chose to split the work instead, because SwinV2 was clearly better on still images and v2.2 on videos. Points to keep in mind:

- The split was chosen **after** seeing these test results, so the image numbers for SwinV2 are not blind.
- SwinV2's training data is not documented. If it saw these generators during training, its real-world advantage is smaller than the table shows.
- On the OpenFake test images, at its default threshold 0.5, SwinV2 flagged 1.8% of real photos and caught 77% of AI images. v2.2 flagged 24% and caught 90%.
- SwinV2 is large (195 M parameters, about 780 MB), so the first image analysis after the app starts takes longer while it downloads.
- It is pinned to the evaluated revision (`4ae1822`). Set `IMAGE_AI_MODEL_REPO_ID=""` to use v2.2 for images again. If SwinV2 cannot be loaded, the app falls back to v2.2 and says so on the result.

### Version history

| Version | Change | OpenFake AUC / FPR | DF26 video recall / FPR | Files |
|---|---|---|---|---|
| v1 | pooled CLIP features; only real video frames in training | 0.809 / 0.575 | 0.302 / 0.126 | [`v1`](outputs/evaluation_ai_history/v1/RESULTS.md) |
| v2 | intermediate-layer features, AI video frames. **Bug:** the real-video sources did not load, so training had AI video frames only | 0.930 / 0.200 | 0.909 / **0.627** | [`v2`](outputs/evaluation_ai_history/v2/RESULTS.md) |
| v2.1 | v2 with FF++ and DFD real video frames (MSR-VTT failed to download) | 0.923 / 0.233 | 0.491 / 0.173 | [`v2.1`](outputs/evaluation_ai_history/v2.1/RESULTS.md) |
| v2.2 | v2.1 plus 1,500 real MSR-VTT YouTube clips; ViT-B/16 only | 0.924 / 0.256 | 0.569 / 0.184 | [`current`](outputs/evaluation_ai/RESULTS.md) |

v1 learned "video frame = real" and v2 learned "video frame = AI", two opposite shortcuts. v2's high video recall came from flagging almost every video, including 63% of real ones. A check in `training/ai_train_eval.py` now refuses to train when only one class of video frames is present.

## Results (face-swap model)

All numbers below come from held-out data via `training/evaluate.py` (full output: [`outputs/evaluation/RESULTS.md`](outputs/evaluation/RESULTS.md), [`metrics.json`](outputs/evaluation/metrics.json)). The decision threshold (**0.652**) was chosen on the validation split; test data played no part in training, checkpoint selection or threshold choice.

### FaceForensics++ c23 test split (4 manipulation methods seen in training)

| Level | Real / Fake | Accuracy | Balanced acc. | Precision | Recall | F1 | ROC-AUC | FPR | FNR |
|---|---|---|---|---|---|---|---|---|---|
| Video | 140 / 560 | 0.929 | 0.947 | 0.994 | 0.916 | 0.954 | **0.988** | 0.021 | 0.084 |
| Frame | 4,480 / 4,480 | 0.929 | 0.929 | 0.950 | 0.906 | 0.927 | 0.978 | 0.048 | 0.094 |

Video-level confusion matrix: 137 real correct, 3 real flagged as fake, 47 fakes missed, 513 fakes caught. Accuracy on the video set is weighted by its 1:4 real/fake ratio, so balanced accuracy is the fairer single number.

| Method (test) | Frame AUC | Video AUC | Video recall |
|---|---|---|---|
| Deepfakes | 0.987 | 0.995 | 0.943 |
| Face2Face | 0.985 | 0.995 | 0.957 |
| FaceSwap | 0.987 | 0.992 | 0.971 |
| NeuralTextures | 0.953 | 0.969 | 0.793 |

### Generalisation to unseen manipulations and datasets

| Evaluation set | Level | Real / Fake | Accuracy | Recall (fake) | ROC-AUC | FPR |
|---|---|---|---|---|---|---|
| FaceShifter (method not used in training) | video | 140 / 140 | 0.507 | 0.036 | 0.697 | 0.021 |
| DeepFakeDetection (different dataset) | video | 300 / 300 | 0.770 | 0.640 | 0.857 | 0.100 |

**What this means.** The model is strong on the manipulation types it was trained on, but it does **not** generalise to FaceShifter: it ranks FaceShifter videos somewhat above real ones (AUC 0.70), but at the calibrated threshold it catches only 4%. On Google's DeepFakeDetection data it keeps useful but much weaker performance (AUC 0.86). This gap is the usual weakness of frame-level detectors trained on one dataset.

### Training vs. test

Training stopped early after 9 epochs; the checkpoint from epoch 6 was kept. At that epoch the training accuracy was 0.944 (on augmented frames), validation frame accuracy 0.942 and validation video AUC 0.989, close to the test figures, so there is no sign of overfitting to the FF++ training identities.

| Confusion matrices (FF++ test) | ROC curves (video level) |
|---|---|
| ![Confusion matrices](outputs/evaluation/confusion_matrix.png) | ![ROC curves](outputs/evaluation/roc_curve.png) |

## Screenshots

![Dashboard](docs/screenshots/dashboard.png)

![Model performance](docs/screenshots/performance.png)

## Project structure

```
app.py                     Streamlit entry point (multipage navigation)
config.py                  all settings, overridable by environment variables
core/
  face_detection.py        YuNet wrapper, square face cropping, box drawing
  preprocessing.py         crop -> normalised tensor (shared by evaluation and app)
  frame_extraction.py      video metadata and evenly spaced frame sampling
  model.py                 timm backbone with single-logit head
  inference.py             batched, device-aware face-swap classifier
  ai_detector.py           CLIP-based AI-generated image / frame detector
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
  upload_model.py          push weights to a Hugging Face model repo (--kind face | ai)
  ai_prepare_features.py   stream real/AI images + video frames, extract CLIP features
  ai_train_eval.py         train the AI-generated head, select on unseen generators, test, export
notebooks/kaggle_train.ipynb        face-swap model training on a free Kaggle GPU
notebooks/kaggle_ai_detector.ipynb  AI-generated detector training on a free Kaggle GPU
utils/                     upload validation and helpers
assets/                    YuNet face detector (MIT licence, 230 KB)
outputs/evaluation/        metrics.json, RESULTS.md, plots
Dockerfile                 optional container image (any Docker host, or a paid Hugging Face Docker Space)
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
- do nothing: by default the app downloads them from [`metallurgical/deepfake-effnet-b0-ffpp`](https://huggingface.co/metallurgical/deepfake-effnet-b0-ffpp) on first use (override with the `MODEL_REPO_ID` environment variable).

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

## Deployment (Streamlit Community Cloud)

The app runs on the free Streamlit Community Cloud straight from this GitHub repository; the model weights stay in the Hugging Face model repository and are downloaded on first use.

1. Upload the weights once: `python -m training.upload_model --repo <hf-username>/deepfake-effnet-b0-ffpp` (after `hf auth login`).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and choose **Create app → Deploy a public app from GitHub**.
3. Repository `RishiMaddheshiya/deepfake-detection`, branch `main`, main file `app.py`.
4. Under **Advanced settings**, pick **Python 3.12**. No secrets are needed for a public model repo. To use a different model, add `MODEL_REPO_ID = "<repo>"` in Secrets (top-level secrets are exposed as environment variables), and `HF_TOKEN` only if that repo is private.
5. Deploy, then open the app URL and check that an image and a short video analyse correctly.

`requirements.txt` pulls CPU-only PyTorch, which keeps the install small. The model is loaded lazily on the first analysis and cached with `st.cache_resource`; repeated image analyses are cached with `st.cache_data`. Uploaded videos go to temporary files that are always deleted, frames are sampled (8–96) instead of decoding the whole clip, and only downscaled thumbnails are kept in memory.

**Hugging Face Spaces.** Hugging Face no longer offers a built-in Streamlit SDK, and Docker Spaces need a paid plan. With one, the included `Dockerfile` can be used: create a Docker Space, add `sdk: docker` and `app_port: 8501` to its README header, and push the repository.

## Limitations

- The face-swap model was trained on a single dataset of face-swap and reenactment fakes from 2018–2019 methods. Performance drops on unseen methods and other datasets (see the FaceShifter and DeepFakeDetection rows). Fully generated images are handled by the separate AI-generated detector, which also misses some new generators.
- Only faces are analysed. Audio, body and background manipulations are not.
- Small (< 40 px), profile, occluded or heavily filtered faces reduce reliability.
- Sensitive to compression it never saw in training. In our checks, a real face that scored 0.004 as a still photo scored 0.65 on average after re-encoding with the old MPEG-4 Part 2 (`mp4v`) codec, while the same clip encoded with H.264 scored 0.11 (Real). Old scanned photos can land in the Uncertain band for the same reason.
- A probability is not proof. Use results as one signal among others, never as the sole basis for a decision about a person.

## Future improvements

- Train on more diverse data (Celeb-DF v2, DFDC) and evaluate cross-dataset in both directions.
- Temporal models (per-track sequence models) that use motion consistency across frames.
- Face tracking so each person in a multi-face video gets their own verdict.
- Probability calibration (temperature scaling) and explanation heatmaps (Grad-CAM).
- ONNX / INT8 export for faster CPU inference.

## Acknowledgements

FaceForensics++ (Rössler et al., ICCV 2019), the DeepFakeDetection dataset (Google/Jigsaw), YuNet (Shiqi Yu et al., OpenCV Zoo), and timm (Ross Wightman).
