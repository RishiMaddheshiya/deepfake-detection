# AI-generated image / video detector: evaluation

Generated 2026-12-15T22:42:30+00:00 by `training/ai_train_eval.py`. Test sets were not used for any choice.

Backbone **openai/clip-vit-base-patch16** (frozen) + logistic regression, threshold **0.370** (Youden's J on validation: unseen image and video generators, held-out real photos and videos).

## Model selection (validation: unseen image and video generators, held-out real photos and videos)

| Backbone | Layers | Best C | Image val AUC | Video val AUC | Score |
|---|---|---|---|---|---|
| B16 | all | 10.0 | 0.9947 | 0.9995 | 0.9971 |
| L14 | every_other+pooled | 3.0 | 0.9985 | 1.0000 | 0.9992 |

_Designed after seeing version-1 test results; test sets are unchanged, so they are not fully blind._

## Test results

| Evaluation set | Level | Real / Fake | Accuracy | Balanced acc. | Precision | Recall | F1 | ROC-AUC | FPR | FNR |
|---|---|---|---|---|---|---|---|---|---|---|
| OpenFake test: held-out image generators | image | 2999 / 3000 | 0.828 | 0.828 | 0.792 | 0.888 | 0.838 | 0.923 | 0.233 | 0.112 |
| DF26: held-out video generators (2026) | frame | 2168 / 19360 | 0.509 | 0.655 | 0.963 | 0.472 | 0.634 | 0.745 | 0.162 | 0.528 |
| DF26: held-out video generators (2026) | video | 271 / 2420 | 0.525 | 0.659 | 0.962 | 0.491 | 0.650 | 0.753 | 0.173 | 0.509 |
| 140k faces: StyleGAN vs FFHQ | image | 2000 / 2000 | 0.505 | 0.505 | 0.788 | 0.013 | 0.026 | 0.686 | 0.004 | 0.987 |
| OpenFake validation: seen generators | image | 1497 / 1500 | 0.920 | 0.920 | 0.886 | 0.963 | 0.923 | 0.983 | 0.124 | 0.037 |
| FF++ real test videos (false alarms only) | frame | 1120 / 0 | 0.990 | 0.495 | 0.000 | 0.000 | 0.000 | n/a | 0.010 | 0.000 |
| FF++ real test videos (false alarms only) | video | 140 / 0 | 0.993 | 0.496 | 0.000 | 0.000 | 0.000 | n/a | 0.007 | 0.000 |
| TIP-I2V Pika + I2VGen-XL (validation, unseen in training) | frame | 0 / 2400 | 0.996 | 0.498 | 1.000 | 0.996 | 0.998 | n/a | 0.000 | 0.004 |
| TIP-I2V Pika + I2VGen-XL (validation, unseen in training) | video | 0 / 600 | 0.997 | 0.498 | 1.000 | 0.997 | 0.998 | n/a | 0.000 | 0.003 |

### OpenFake test: held-out image generators: per generator

| Generator | Fake images | Recall | ROC-AUC vs real |
|---|---|---|---|
| flux.2-klein-9b | 360 | 0.683 | 0.808 |
| gpt-image-1.5 | 360 | 0.967 | 0.976 |
| illustrious | 360 | 1.000 | 0.997 |
| midjourney-7 | 360 | 0.778 | 0.849 |
| z-image-turbo | 360 | 0.903 | 0.928 |
| veo-3 | 312 | 0.974 | 0.977 |
| wan-video-2.5 | 164 | 0.994 | 0.986 |
| recraft-v3 | 141 | 0.667 | 0.777 |
| sora-2 | 83 | 0.976 | 0.976 |
| ernie-image-turbo | 82 | 0.902 | 0.937 |
| lumina-17-2-25 | 74 | 0.946 | 0.963 |
| gpt-image-2 | 60 | 0.900 | 0.951 |
| nano-banana-pro | 47 | 0.979 | 0.974 |
| seedream-v5.0 | 46 | 1.000 | 0.981 |
| aurora-20-1-25 | 42 | 0.952 | 0.948 |
| recraft-v2 | 38 | 1.000 | 0.952 |
| ernie-image | 34 | 0.971 | 0.962 |
| ideogram-2.0 | 33 | 0.849 | 0.890 |
| frames-23-1-25 | 24 | 1.000 | 0.961 |
| halfmoon-4-4-25 | 20 | 0.550 | 0.752 |

### DF26: held-out video generators (2026): per generator

| Generator | Fake videos | Recall | ROC-AUC vs real |
|---|---|---|---|
| HunyuanVideo_1.5_14b_i2v | 271 | 0.229 | 0.589 |
| HunyuanVideo_1.5_14b_t2v | 271 | 0.546 | 0.796 |
| LTX_2.3_distilled_i2v | 271 | 0.284 | 0.659 |
| LTX_2.3_distilled_t2v | 271 | 0.369 | 0.740 |
| Wan_2.2_14b_i2v | 271 | 0.177 | 0.530 |
| Wan_2.2_14b_t2v | 271 | 0.491 | 0.788 |
| Veo_3.1 | 200 | 0.850 | 0.907 |
| Grok_Imagine | 199 | 0.794 | 0.906 |
| Kling_3.0 | 198 | 0.677 | 0.858 |
| Wan_2.6 | 197 | 0.802 | 0.906 |

### 140k faces: StyleGAN vs FFHQ: per generator

| Generator | Fake images | Recall | ROC-AUC vs real |
|---|---|---|---|
| stylegan | 2000 | 0.013 | 0.686 |

### OpenFake validation: seen generators: per generator

| Generator | Fake images | Recall | ROC-AUC vs real |
|---|---|---|---|
| novaanimexl_ilv140 | 37 | 1.000 | 0.999 |
| cyberrealistic-pony-v14.1 | 36 | 1.000 | 0.996 |
| sdxl-juggernaut | 35 | 0.971 | 0.990 |
| flux.1-dev | 33 | 1.000 | 0.993 |
| sdxl | 33 | 1.000 | 0.998 |
| seedream-v4.5 | 33 | 0.909 | 0.967 |
| dalle-3 | 32 | 1.000 | 0.999 |
| sd-turbo | 32 | 1.000 | 0.996 |
| cyberrealistic-pony-v15.0 | 31 | 1.000 | 0.989 |
| seedream-v4.0 | 31 | 0.935 | 0.971 |
| studio-ghibli-wan2.1-t2v-14b-v1.0 | 31 | 1.000 | 1.000 |
| animagine-xl-3.1 | 30 | 1.000 | 0.999 |
| playground-v2.5-1024px-aesthetic | 30 | 1.000 | 0.999 |
| sd-1.5-epicdream | 30 | 1.000 | 0.994 |
| sd-xl-v1.0-vae-fix | 30 | 1.000 | 0.997 |
| flux-amateursnapshotphotos | 29 | 0.759 | 0.918 |
| flux.2-klein-4b | 29 | 0.793 | 0.913 |
| flux.2-klein-base-4b | 29 | 0.966 | 0.987 |
| flux.2-dev | 28 | 0.964 | 0.984 |
| one-obsession-17-red-sdxl | 28 | 1.000 | 0.994 |
| realistic_vision_v5.1_novae | 28 | 1.000 | 0.996 |
| sd-3.5 | 28 | 1.000 | 0.988 |
| stable-diffusion-v1-5 | 28 | 1.000 | 0.995 |
| cyberrealistic-pony-v14.0 | 27 | 1.000 | 0.995 |
| imagen-3.0-002 | 27 | 0.889 | 0.970 |
| wan-video-2.2 | 27 | 1.000 | 0.994 |
| cyberrealistic-pony-v16.0 | 25 | 1.000 | 0.995 |
| flux-1.1-pro | 25 | 0.880 | 0.974 |
| sd-1.5 | 25 | 0.920 | 0.979 |
| sdxl-epic-realism | 25 | 1.000 | 0.991 |
| stable-diffusion-v1-4 | 25 | 1.000 | 0.992 |
| chroma | 24 | 0.958 | 0.977 |
| kolors-v1.0 | 24 | 1.000 | 0.988 |
| sd-2.1 | 24 | 0.958 | 0.990 |
| anima-preview2 | 23 | 1.000 | 0.993 |
| gpt-image-1 | 23 | 0.913 | 0.958 |
| grok-2-image-1212 | 23 | 1.000 | 0.992 |
| ideogram-3.0 | 23 | 0.957 | 0.972 |
| midjourney-6 | 23 | 0.870 | 0.973 |
| mystic | 23 | 0.957 | 0.984 |
| sd-1.5-dreamshaper | 23 | 1.000 | 0.996 |
| anima-preview | 22 | 1.000 | 0.995 |
| animagine-xl-4.0 | 22 | 1.000 | 1.000 |
| flux-realism | 22 | 0.909 | 0.954 |
| imagen-4.0 | 22 | 0.955 | 0.982 |
| qwen-image | 22 | 0.727 | 0.905 |
| sdxl-realvis-v5 | 22 | 0.955 | 0.951 |
| stable-diffusion-xl-base-1.0 | 22 | 1.000 | 0.998 |
| tiny-random-sana | 22 | 1.000 | 1.000 |
| flux.1-schnell | 21 | 1.000 | 0.995 |
| nano-banana-2 | 21 | 0.905 | 0.956 |
| hidream-i1-full | 20 | 0.900 | 0.963 |
| sdxl-touchofrealism | 20 | 1.000 | 0.998 |
| sdxl-turbo | 20 | 0.950 | 0.981 |
| animagine-xl-3.0 | 19 | 1.000 | 0.998 |
| flux-mvc5000 | 19 | 0.895 | 0.965 |
| sdxl-1.0 | 18 | 1.000 | 0.999 |
| cyberrealistic-xl-v9.0 | 16 | 1.000 | 0.985 |

### TIP-I2V Pika + I2VGen-XL (validation, unseen in training): per generator

| Generator | Fake videos | Recall | ROC-AUC vs real |
|---|---|---|---|
| i2vgen-xl | 300 | 0.993 | nan |
| pika | 300 | 1.000 | nan |

## Training vs. test

Training accuracy 0.979 on 27977 real / 30000 fake training images (JPEG re-encoded, same threshold). Compare with the test rows above.

![ROC curves](roc_curve.png)
