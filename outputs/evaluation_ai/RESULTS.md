# AI-generated image / video detector: evaluation

Generated 2026-12-17T10:12:10+00:00 by `training/ai_train_eval.py`. Test sets were not used for any choice.

Backbone **openai/clip-vit-base-patch16** (frozen) + logistic regression, threshold **0.331** (Youden's J on validation: unseen image and video generators, held-out real photos and videos).

## Model selection (validation: unseen image and video generators, held-out real photos and videos)

| Backbone | Layers | Best C | Image val AUC | Video val AUC | Score |
|---|---|---|---|---|---|
| B16 | all | 10.0 | 0.9948 | 0.9990 | 0.9969 |

_Designed after seeing version-1 test results; test sets are unchanged, so they are not fully blind._

## Test results

| Evaluation set | Level | Real / Fake | Accuracy | Balanced acc. | Precision | Recall | F1 | ROC-AUC | FPR | FNR |
|---|---|---|---|---|---|---|---|---|---|---|
| OpenFake test: held-out image generators | image | 2999 / 3000 | 0.823 | 0.823 | 0.779 | 0.902 | 0.836 | 0.924 | 0.256 | 0.098 |
| DF26: held-out video generators (2026) | frame | 2168 / 19360 | 0.577 | 0.684 | 0.964 | 0.550 | 0.700 | 0.763 | 0.182 | 0.450 |
| DF26: held-out video generators (2026) | video | 271 / 2420 | 0.594 | 0.692 | 0.965 | 0.569 | 0.716 | 0.772 | 0.184 | 0.431 |
| 140k faces: StyleGAN vs FFHQ | image | 2000 / 2000 | 0.506 | 0.506 | 0.791 | 0.017 | 0.033 | 0.682 | 0.004 | 0.983 |
| OpenFake validation: seen generators | image | 1497 / 1500 | 0.910 | 0.910 | 0.868 | 0.968 | 0.915 | 0.982 | 0.148 | 0.032 |
| FF++ real test videos (false alarms only) | frame | 1120 / 0 | 0.990 | 0.495 | 0.000 | 0.000 | 0.000 | n/a | 0.010 | 0.000 |
| FF++ real test videos (false alarms only) | video | 140 / 0 | 0.993 | 0.496 | 0.000 | 0.000 | 0.000 | n/a | 0.007 | 0.000 |
| TIP-I2V Pika + I2VGen-XL (validation, unseen in training) | frame | 0 / 2400 | 0.995 | 0.497 | 1.000 | 0.995 | 0.997 | n/a | 0.000 | 0.005 |
| TIP-I2V Pika + I2VGen-XL (validation, unseen in training) | video | 0 / 600 | 0.997 | 0.498 | 1.000 | 0.997 | 0.998 | n/a | 0.000 | 0.003 |

### OpenFake test: held-out image generators: per generator

| Generator | Fake images | Recall | ROC-AUC vs real |
|---|---|---|---|
| flux.2-klein-9b | 360 | 0.731 | 0.814 |
| gpt-image-1.5 | 360 | 0.969 | 0.973 |
| illustrious | 360 | 1.000 | 0.996 |
| midjourney-7 | 360 | 0.803 | 0.850 |
| z-image-turbo | 360 | 0.917 | 0.933 |
| veo-3 | 312 | 0.981 | 0.976 |
| wan-video-2.5 | 164 | 0.994 | 0.986 |
| recraft-v3 | 141 | 0.688 | 0.777 |
| sora-2 | 83 | 0.988 | 0.973 |
| ernie-image-turbo | 82 | 0.902 | 0.935 |
| lumina-17-2-25 | 74 | 0.946 | 0.957 |
| gpt-image-2 | 60 | 0.917 | 0.949 |
| nano-banana-pro | 47 | 0.979 | 0.965 |
| seedream-v5.0 | 46 | 1.000 | 0.980 |
| aurora-20-1-25 | 42 | 0.952 | 0.959 |
| recraft-v2 | 38 | 1.000 | 0.949 |
| ernie-image | 34 | 0.971 | 0.959 |
| ideogram-2.0 | 33 | 0.879 | 0.889 |
| frames-23-1-25 | 24 | 1.000 | 0.967 |
| halfmoon-4-4-25 | 20 | 0.600 | 0.761 |

### DF26: held-out video generators (2026): per generator

| Generator | Fake videos | Recall | ROC-AUC vs real |
|---|---|---|---|
| HunyuanVideo_1.5_14b_i2v | 271 | 0.262 | 0.608 |
| HunyuanVideo_1.5_14b_t2v | 271 | 0.638 | 0.809 |
| LTX_2.3_distilled_i2v | 271 | 0.373 | 0.685 |
| LTX_2.3_distilled_t2v | 271 | 0.553 | 0.788 |
| Wan_2.2_14b_i2v | 271 | 0.199 | 0.557 |
| Wan_2.2_14b_t2v | 271 | 0.598 | 0.819 |
| Veo_3.1 | 200 | 0.880 | 0.908 |
| Grok_Imagine | 199 | 0.854 | 0.903 |
| Kling_3.0 | 198 | 0.742 | 0.862 |
| Wan_2.6 | 197 | 0.878 | 0.917 |

### 140k faces: StyleGAN vs FFHQ: per generator

| Generator | Fake images | Recall | ROC-AUC vs real |
|---|---|---|---|
| stylegan | 2000 | 0.017 | 0.682 |

### OpenFake validation: seen generators: per generator

| Generator | Fake images | Recall | ROC-AUC vs real |
|---|---|---|---|
| novaanimexl_ilv140 | 37 | 1.000 | 0.998 |
| cyberrealistic-pony-v14.1 | 36 | 1.000 | 0.995 |
| sdxl-juggernaut | 35 | 0.971 | 0.988 |
| flux.1-dev | 33 | 1.000 | 0.995 |
| sdxl | 33 | 1.000 | 0.997 |
| seedream-v4.5 | 33 | 0.939 | 0.966 |
| dalle-3 | 32 | 1.000 | 0.999 |
| sd-turbo | 32 | 1.000 | 0.997 |
| cyberrealistic-pony-v15.0 | 31 | 1.000 | 0.989 |
| seedream-v4.0 | 31 | 0.935 | 0.957 |
| studio-ghibli-wan2.1-t2v-14b-v1.0 | 31 | 1.000 | 0.999 |
| animagine-xl-3.1 | 30 | 1.000 | 0.999 |
| playground-v2.5-1024px-aesthetic | 30 | 1.000 | 0.999 |
| sd-1.5-epicdream | 30 | 1.000 | 0.994 |
| sd-xl-v1.0-vae-fix | 30 | 1.000 | 0.998 |
| flux-amateursnapshotphotos | 29 | 0.793 | 0.918 |
| flux.2-klein-4b | 29 | 0.759 | 0.909 |
| flux.2-klein-base-4b | 29 | 0.966 | 0.986 |
| flux.2-dev | 28 | 0.964 | 0.981 |
| one-obsession-17-red-sdxl | 28 | 1.000 | 0.994 |
| realistic_vision_v5.1_novae | 28 | 1.000 | 0.996 |
| sd-3.5 | 28 | 1.000 | 0.987 |
| stable-diffusion-v1-5 | 28 | 1.000 | 0.995 |
| cyberrealistic-pony-v14.0 | 27 | 1.000 | 0.995 |
| imagen-3.0-002 | 27 | 0.963 | 0.968 |
| wan-video-2.2 | 27 | 1.000 | 0.995 |
| cyberrealistic-pony-v16.0 | 25 | 1.000 | 0.994 |
| flux-1.1-pro | 25 | 0.840 | 0.957 |
| sd-1.5 | 25 | 0.920 | 0.983 |
| sdxl-epic-realism | 25 | 1.000 | 0.988 |
| stable-diffusion-v1-4 | 25 | 1.000 | 0.994 |
| chroma | 24 | 0.958 | 0.978 |
| kolors-v1.0 | 24 | 1.000 | 0.988 |
| sd-2.1 | 24 | 0.958 | 0.987 |
| anima-preview2 | 23 | 1.000 | 0.989 |
| gpt-image-1 | 23 | 0.913 | 0.962 |
| grok-2-image-1212 | 23 | 1.000 | 0.990 |
| ideogram-3.0 | 23 | 0.957 | 0.972 |
| midjourney-6 | 23 | 0.913 | 0.975 |
| mystic | 23 | 0.957 | 0.987 |
| sd-1.5-dreamshaper | 23 | 1.000 | 0.997 |
| anima-preview | 22 | 1.000 | 0.990 |
| animagine-xl-4.0 | 22 | 1.000 | 1.000 |
| flux-realism | 22 | 0.909 | 0.954 |
| imagen-4.0 | 22 | 0.955 | 0.976 |
| qwen-image | 22 | 0.864 | 0.909 |
| sdxl-realvis-v5 | 22 | 0.955 | 0.949 |
| stable-diffusion-xl-base-1.0 | 22 | 1.000 | 0.998 |
| tiny-random-sana | 22 | 1.000 | 0.999 |
| flux.1-schnell | 21 | 1.000 | 0.995 |
| nano-banana-2 | 21 | 0.857 | 0.954 |
| hidream-i1-full | 20 | 0.900 | 0.965 |
| sdxl-touchofrealism | 20 | 1.000 | 0.997 |
| sdxl-turbo | 20 | 0.950 | 0.987 |
| animagine-xl-3.0 | 19 | 1.000 | 0.997 |
| flux-mvc5000 | 19 | 1.000 | 0.966 |
| sdxl-1.0 | 18 | 1.000 | 0.998 |
| cyberrealistic-xl-v9.0 | 16 | 1.000 | 0.982 |

### TIP-I2V Pika + I2VGen-XL (validation, unseen in training): per generator

| Generator | Fake videos | Recall | ROC-AUC vs real |
|---|---|---|---|
| i2vgen-xl | 300 | 0.993 | nan |
| pika | 300 | 1.000 | nan |

## Training vs. test

Training accuracy 0.975 on 33977 real / 30000 fake training images (JPEG re-encoded, same threshold). Compare with the test rows above.

![ROC curves](roc_curve.png)
