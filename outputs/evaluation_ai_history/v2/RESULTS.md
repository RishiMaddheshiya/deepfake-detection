# AI-generated image / video detector: evaluation

Generated 2026-12-15T19:53:28+00:00 by `training/ai_train_eval.py`. Test sets were not used for any choice.

Backbone **openai/clip-vit-base-patch16** (frozen) + logistic regression, threshold **0.384** (Youden's J on unseen-generator validation (Community Forensics)).

## Model selection (validation: unseen image and video generators, held-out real photos and videos)

| Backbone | Layers | Best C | Image val AUC | Video val AUC | Score |
|---|---|---|---|---|---|
| B16 | all | 10.0 | 0.9953 | nan | 0.9953 |
| L14 | every_other+pooled | 3.0 | 0.9987 | nan | 0.9987 |

_Designed after seeing version-1 test results; test sets are unchanged, so they are not fully blind._

## Test results

| Evaluation set | Level | Real / Fake | Accuracy | Balanced acc. | Precision | Recall | F1 | ROC-AUC | FPR | FNR |
|---|---|---|---|---|---|---|---|---|---|---|
| OpenFake test: held-out image generators | image | 2999 / 3000 | 0.841 | 0.841 | 0.816 | 0.882 | 0.848 | 0.930 | 0.200 | 0.118 |
| DF26: held-out video generators (2026) | frame | 2168 / 19360 | 0.843 | 0.641 | 0.929 | 0.894 | 0.911 | 0.732 | 0.613 | 0.106 |
| DF26: held-out video generators (2026) | video | 271 / 2420 | 0.855 | 0.641 | 0.928 | 0.909 | 0.919 | 0.741 | 0.627 | 0.091 |
| 140k faces: StyleGAN vs FFHQ | image | 2000 / 2000 | 0.504 | 0.504 | 0.743 | 0.013 | 0.026 | 0.695 | 0.004 | 0.987 |
| OpenFake validation: seen generators | image | 1497 / 1500 | 0.923 | 0.923 | 0.895 | 0.958 | 0.925 | 0.984 | 0.113 | 0.042 |
| TIP-I2V Pika + I2VGen-XL (validation, unseen in training) | frame | 0 / 2400 | 0.996 | 0.498 | 1.000 | 0.996 | 0.998 | n/a | 0.000 | 0.004 |
| TIP-I2V Pika + I2VGen-XL (validation, unseen in training) | video | 0 / 600 | 0.998 | 0.499 | 1.000 | 0.998 | 0.999 | n/a | 0.000 | 0.002 |

### OpenFake test: held-out image generators: per generator

| Generator | Fake images | Recall | ROC-AUC vs real |
|---|---|---|---|
| flux.2-klein-9b | 360 | 0.672 | 0.829 |
| gpt-image-1.5 | 360 | 0.967 | 0.977 |
| illustrious | 360 | 1.000 | 0.998 |
| midjourney-7 | 360 | 0.756 | 0.856 |
| z-image-turbo | 360 | 0.897 | 0.936 |
| veo-3 | 312 | 0.987 | 0.985 |
| wan-video-2.5 | 164 | 0.994 | 0.989 |
| recraft-v3 | 141 | 0.645 | 0.790 |
| sora-2 | 83 | 0.976 | 0.981 |
| ernie-image-turbo | 82 | 0.878 | 0.938 |
| lumina-17-2-25 | 74 | 0.946 | 0.964 |
| gpt-image-2 | 60 | 0.917 | 0.951 |
| nano-banana-pro | 47 | 0.979 | 0.976 |
| seedream-v5.0 | 46 | 0.978 | 0.981 |
| aurora-20-1-25 | 42 | 0.952 | 0.950 |
| recraft-v2 | 38 | 0.974 | 0.955 |
| ernie-image | 34 | 0.971 | 0.966 |
| ideogram-2.0 | 33 | 0.788 | 0.895 |
| frames-23-1-25 | 24 | 1.000 | 0.969 |
| halfmoon-4-4-25 | 20 | 0.550 | 0.763 |

### DF26: held-out video generators (2026): per generator

| Generator | Fake videos | Recall | ROC-AUC vs real |
|---|---|---|---|
| HunyuanVideo_1.5_14b_i2v | 271 | 0.812 | 0.633 |
| HunyuanVideo_1.5_14b_t2v | 271 | 0.959 | 0.766 |
| LTX_2.3_distilled_i2v | 271 | 0.834 | 0.655 |
| LTX_2.3_distilled_t2v | 271 | 0.930 | 0.727 |
| Wan_2.2_14b_i2v | 271 | 0.697 | 0.562 |
| Wan_2.2_14b_t2v | 271 | 0.985 | 0.803 |
| Veo_3.1 | 200 | 0.995 | 0.862 |
| Grok_Imagine | 199 | 0.985 | 0.795 |
| Kling_3.0 | 198 | 0.980 | 0.799 |
| Wan_2.6 | 197 | 1.000 | 0.913 |

### 140k faces: StyleGAN vs FFHQ: per generator

| Generator | Fake images | Recall | ROC-AUC vs real |
|---|---|---|---|
| stylegan | 2000 | 0.013 | 0.695 |

### OpenFake validation: seen generators: per generator

| Generator | Fake images | Recall | ROC-AUC vs real |
|---|---|---|---|
| novaanimexl_ilv140 | 37 | 1.000 | 0.998 |
| cyberrealistic-pony-v14.1 | 36 | 1.000 | 0.996 |
| sdxl-juggernaut | 35 | 0.971 | 0.989 |
| flux.1-dev | 33 | 0.970 | 0.993 |
| sdxl | 33 | 1.000 | 0.997 |
| seedream-v4.5 | 33 | 0.909 | 0.965 |
| dalle-3 | 32 | 1.000 | 0.999 |
| sd-turbo | 32 | 1.000 | 0.997 |
| cyberrealistic-pony-v15.0 | 31 | 0.935 | 0.988 |
| seedream-v4.0 | 31 | 0.935 | 0.969 |
| studio-ghibli-wan2.1-t2v-14b-v1.0 | 31 | 1.000 | 1.000 |
| animagine-xl-3.1 | 30 | 1.000 | 0.999 |
| playground-v2.5-1024px-aesthetic | 30 | 1.000 | 0.999 |
| sd-1.5-epicdream | 30 | 1.000 | 0.995 |
| sd-xl-v1.0-vae-fix | 30 | 1.000 | 0.997 |
| flux-amateursnapshotphotos | 29 | 0.759 | 0.922 |
| flux.2-klein-4b | 29 | 0.793 | 0.910 |
| flux.2-klein-base-4b | 29 | 0.966 | 0.989 |
| flux.2-dev | 28 | 0.964 | 0.983 |
| one-obsession-17-red-sdxl | 28 | 0.964 | 0.994 |
| realistic_vision_v5.1_novae | 28 | 1.000 | 0.995 |
| sd-3.5 | 28 | 1.000 | 0.987 |
| stable-diffusion-v1-5 | 28 | 1.000 | 0.995 |
| cyberrealistic-pony-v14.0 | 27 | 1.000 | 0.994 |
| imagen-3.0-002 | 27 | 0.889 | 0.970 |
| wan-video-2.2 | 27 | 1.000 | 0.994 |
| cyberrealistic-pony-v16.0 | 25 | 1.000 | 0.994 |
| flux-1.1-pro | 25 | 0.920 | 0.981 |
| sd-1.5 | 25 | 0.920 | 0.977 |
| sdxl-epic-realism | 25 | 1.000 | 0.990 |
| stable-diffusion-v1-4 | 25 | 1.000 | 0.992 |
| chroma | 24 | 0.958 | 0.977 |
| kolors-v1.0 | 24 | 0.958 | 0.987 |
| sd-2.1 | 24 | 0.958 | 0.991 |
| anima-preview2 | 23 | 1.000 | 0.991 |
| gpt-image-1 | 23 | 0.870 | 0.964 |
| grok-2-image-1212 | 23 | 1.000 | 0.991 |
| ideogram-3.0 | 23 | 0.957 | 0.971 |
| midjourney-6 | 23 | 0.870 | 0.975 |
| mystic | 23 | 0.957 | 0.984 |
| sd-1.5-dreamshaper | 23 | 1.000 | 0.997 |
| anima-preview | 22 | 1.000 | 0.994 |
| animagine-xl-4.0 | 22 | 1.000 | 1.000 |
| flux-realism | 22 | 0.909 | 0.960 |
| imagen-4.0 | 22 | 0.955 | 0.978 |
| qwen-image | 22 | 0.773 | 0.910 |
| sdxl-realvis-v5 | 22 | 0.818 | 0.956 |
| stable-diffusion-xl-base-1.0 | 22 | 1.000 | 0.998 |
| tiny-random-sana | 22 | 1.000 | 0.999 |
| flux.1-schnell | 21 | 1.000 | 0.995 |
| nano-banana-2 | 21 | 0.857 | 0.956 |
| hidream-i1-full | 20 | 0.900 | 0.965 |
| sdxl-touchofrealism | 20 | 1.000 | 0.998 |
| sdxl-turbo | 20 | 0.950 | 0.984 |
| animagine-xl-3.0 | 19 | 1.000 | 0.997 |
| flux-mvc5000 | 19 | 0.895 | 0.969 |
| sdxl-1.0 | 18 | 1.000 | 0.999 |
| cyberrealistic-xl-v9.0 | 16 | 1.000 | 0.985 |

### TIP-I2V Pika + I2VGen-XL (validation, unseen in training): per generator

| Generator | Fake videos | Recall | ROC-AUC vs real |
|---|---|---|---|
| i2vgen-xl | 300 | 0.997 | nan |
| pika | 300 | 1.000 | nan |

## Training vs. test

Training accuracy 0.979 on 23997 real / 30000 fake training images (JPEG re-encoded, same threshold). Compare with the test rows above.

![ROC curves](roc_curve.png)
