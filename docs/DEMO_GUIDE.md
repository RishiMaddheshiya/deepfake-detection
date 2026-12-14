# 2-minute demo video: recording guide

Record this against the **deployed app with the trained model**, so every prediction on screen is a real one.

## Prepare (10 minutes)

- **Media.** You need one real clip of yourself (a 10-second webcam recording, so no consent issues) and one fake video from the FF++ *test* split, which the model never saw in training. Trim it to about 10 s and keep it local; don't publish FF++ files. You also need one photo with two or more faces.
- **Recorder.** On Windows, use the **Xbox Game Bar** (`Win + Alt + R`) or **Clipchamp** (built in), or **OBS Studio** for webcam overlay. Record at 1920×1080 in the browser at 100 % zoom.
- **Warm-up.** Run one analysis before recording so the model is already loaded and nothing stalls on camera.
- **Tabs.** Open the live app, the GitHub repo and the model repo in tabs, in that order.

## Script

| Time | Screen | Say (roughly) |
|---|---|---|
| 0:00–0:15 | Dashboard | "Deepfakes are cheap to make and hard to spot. This app detects manipulated faces in images and short videos and shows the evidence behind each decision." |
| 0:15–0:35 | Dashboard, then sidebar | "There are pages for images, videos, model performance and the project itself. The model status card shows the trained EfficientNet-B0 and its calibrated threshold." |
| 0:35–1:00 | Image analyzer | Upload the multi-face photo. Point at the boxes, the per-face crops and the meter: "Each face is scored separately. The needle shows the fake probability against the threshold, and anything in the shaded band is reported as uncertain." |
| 1:00–1:30 | Video analyzer | Upload the FF++ fake and choose *Analyse video*. "Frames are sampled across the clip. The timeline shows each frame's score, the suspicious frames are listed with timestamps, and the verdict needs a high average plus enough suspicious frames, so a single frame can't decide it." If time allows, show your real clip coming back Real. |
| 1:30–1:50 | Model performance | Switch between video and frame level, and point at the confusion matrix and ROC: "These are held-out test results. Here's how it holds up on an unseen method and on a different dataset." |
| 1:50–2:00 | App URL, then GitHub | "It's live on Streamlit Community Cloud with the model on Hugging Face, and the code, training notebook and evaluation are on GitHub." |

## Export

Trim in Clipchamp, export **1080p MP4** and name it `demo.mp4`. Upload it to YouTube (unlisted) or LinkedIn and link it from the README rather than committing a large video to the repository.
