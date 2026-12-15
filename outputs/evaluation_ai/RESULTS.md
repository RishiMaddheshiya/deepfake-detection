# AI-generated image / video detector: evaluation

Generated 2026-12-14T23:57:24+00:00 by `training/ai_train_eval.py`. Test sets were not used for any choice.

Backbone **openai/clip-vit-base-patch16** (frozen) + logistic regression, threshold **0.469** (Youden's J on unseen-generator validation (Community Forensics)).

## Backbone selection (validation: unseen Community Forensics generators)

| Backbone | Best C | Validation ROC-AUC |
|---|---|---|
| B16 | 10.0 | 0.9593 |
| L14 | 3.0 | 0.9791 |

## Test results

| Evaluation set | Level | Real / Fake | Accuracy | Balanced acc. | Precision | Recall | F1 | ROC-AUC | FPR | FNR |
|---|---|---|---|---|---|---|---|---|---|---|
| OpenFake test: held-out image generators | image | 2999 / 3000 | 0.658 | 0.658 | 0.608 | 0.890 | 0.722 | 0.809 | 0.575 | 0.110 |
| DF26: held-out video generators (2026) | frame | 2168 / 19360 | 0.363 | 0.589 | 0.955 | 0.306 | 0.463 | 0.679 | 0.129 | 0.694 |
| DF26: held-out video generators (2026) | video | 271 / 2420 | 0.359 | 0.588 | 0.956 | 0.302 | 0.459 | 0.685 | 0.126 | 0.698 |
| OpenFake validation: seen generators | image | 1498 / 1500 | 0.828 | 0.828 | 0.781 | 0.911 | 0.841 | 0.921 | 0.256 | 0.089 |
| FF++ real test videos (false alarms only) | frame | 1120 / 0 | 0.997 | 0.499 | 0.000 | 0.000 | 0.000 | n/a | 0.003 | 0.000 |
| FF++ real test videos (false alarms only) | video | 140 / 0 | 1.000 | 0.500 | 0.000 | 0.000 | 0.000 | n/a | 0.000 | 0.000 |

### OpenFake test: held-out image generators: per generator

| Generator | Fake images | Recall | ROC-AUC vs real |
|---|---|---|---|
| flux.2-klein-9b | 360 | 0.814 | 0.704 |
| gpt-image-1.5 | 360 | 0.972 | 0.922 |
| illustrious | 360 | 0.994 | 0.957 |
| midjourney-7 | 360 | 0.794 | 0.679 |
| z-image-turbo | 360 | 0.883 | 0.781 |
| veo-3 | 313 | 0.920 | 0.837 |
| wan-video-2.5 | 161 | 0.969 | 0.910 |
| recraft-v3 | 136 | 0.559 | 0.516 |
| ernie-image-turbo | 84 | 0.905 | 0.848 |
| sora-2 | 84 | 0.941 | 0.867 |
| lumina-17-2-25 | 74 | 1.000 | 0.929 |
| gpt-image-2 | 63 | 0.889 | 0.844 |
| nano-banana-pro | 48 | 0.958 | 0.855 |
| seedream-v5.0 | 47 | 0.979 | 0.931 |
| aurora-20-1-25 | 41 | 0.829 | 0.700 |
| recraft-v2 | 36 | 0.917 | 0.761 |
| ideogram-2.0 | 35 | 0.829 | 0.691 |
| ernie-image | 34 | 0.971 | 0.860 |
| frames-23-1-25 | 26 | 1.000 | 0.847 |
| halfmoon-4-4-25 | 18 | 0.722 | 0.604 |

### DF26: held-out video generators (2026): per generator

| Generator | Fake videos | Recall | ROC-AUC vs real |
|---|---|---|---|
| HunyuanVideo_1.5_14b_i2v | 271 | 0.140 | 0.542 |
| HunyuanVideo_1.5_14b_t2v | 271 | 0.181 | 0.632 |
| LTX_2.3_distilled_i2v | 271 | 0.114 | 0.524 |
| LTX_2.3_distilled_t2v | 271 | 0.173 | 0.610 |
| Wan_2.2_14b_i2v | 271 | 0.129 | 0.532 |
| Wan_2.2_14b_t2v | 271 | 0.354 | 0.766 |
| Veo_3.1 | 200 | 0.410 | 0.813 |
| Grok_Imagine | 199 | 0.899 | 0.951 |
| Kling_3.0 | 198 | 0.384 | 0.814 |
| Wan_2.6 | 197 | 0.492 | 0.849 |

### OpenFake validation: seen generators: per generator

| Generator | Fake images | Recall | ROC-AUC vs real |
|---|---|---|---|
| one-obsession-17-red-sdxl | 37 | 1.000 | 0.981 |
| cyberrealistic-pony-v14.1 | 36 | 0.917 | 0.918 |
| novaanimexl_ilv140 | 35 | 1.000 | 0.995 |
| playground-v2.5-1024px-aesthetic | 35 | 0.971 | 0.958 |
| sdxl-juggernaut | 34 | 0.912 | 0.919 |
| animagine-xl-3.1 | 33 | 0.970 | 0.970 |
| sd-3.5 | 33 | 0.849 | 0.879 |
| seedream-v4.5 | 33 | 0.909 | 0.953 |
| cyberrealistic-pony-v14.0 | 32 | 1.000 | 0.956 |
| cyberrealistic-pony-v15.0 | 32 | 0.938 | 0.937 |
| sd-xl-v1.0-vae-fix | 32 | 1.000 | 0.993 |
| sd-1.5-epicdream | 31 | 0.903 | 0.888 |
| studio-ghibli-wan2.1-t2v-14b-v1.0 | 31 | 1.000 | 0.986 |
| dalle-3 | 30 | 0.967 | 0.969 |
| sd-turbo | 30 | 0.867 | 0.915 |
| seedream-v4.0 | 30 | 0.933 | 0.947 |
| sdxl | 29 | 0.931 | 0.935 |
| flux-amateursnapshotphotos | 28 | 0.714 | 0.787 |
| flux.1-dev | 28 | 0.929 | 0.920 |
| midjourney-6 | 28 | 0.857 | 0.887 |
| flux.2-klein-4b | 27 | 0.815 | 0.885 |
| sdxl-epic-realism | 27 | 0.852 | 0.867 |
| wan-video-2.2 | 27 | 0.963 | 0.967 |
| cyberrealistic-pony-v16.0 | 26 | 0.962 | 0.946 |
| grok-2-image-1212 | 26 | 0.885 | 0.909 |
| realistic_vision_v5.1_novae | 26 | 0.846 | 0.887 |
| sd-2.1 | 26 | 0.885 | 0.907 |
| stable-diffusion-xl-base-1.0 | 26 | 0.962 | 0.927 |
| flux.2-dev | 25 | 0.760 | 0.871 |
| flux.2-klein-base-4b | 25 | 0.920 | 0.926 |
| imagen-3.0-002 | 25 | 0.880 | 0.881 |
| mystic | 25 | 0.880 | 0.889 |
| animagine-xl-3.0 | 24 | 0.958 | 0.946 |
| stable-diffusion-v1-5 | 24 | 0.833 | 0.909 |
| anima-preview2 | 23 | 0.957 | 0.959 |
| flux-realism | 23 | 0.783 | 0.866 |
| nano-banana-2 | 23 | 0.913 | 0.924 |
| sdxl-1.0 | 23 | 1.000 | 0.989 |
| tiny-random-sana | 23 | 1.000 | 0.976 |
| chroma | 22 | 0.955 | 0.919 |
| gpt-image-1 | 22 | 0.955 | 0.915 |
| ideogram-3.0 | 22 | 0.818 | 0.859 |
| sd-1.5 | 22 | 0.864 | 0.856 |
| sdxl-realvis-v5 | 22 | 0.818 | 0.842 |
| stable-diffusion-v1-4 | 22 | 0.818 | 0.881 |
| cyberrealistic-xl-v9.0 | 21 | 1.000 | 0.964 |
| flux-1.1-pro | 21 | 0.905 | 0.880 |
| hidream-i1-full | 21 | 0.809 | 0.846 |
| sd-1.5-dreamshaper | 21 | 1.000 | 0.976 |
| anima-preview | 20 | 0.950 | 0.954 |
| imagen-4.0 | 20 | 0.900 | 0.931 |
| kolors-v1.0 | 20 | 0.950 | 0.976 |
| qwen-image | 20 | 0.650 | 0.685 |
| flux-mvc5000 | 19 | 0.789 | 0.866 |
| sdxl-touchofrealism | 19 | 1.000 | 0.947 |
| sdxl-turbo | 19 | 0.947 | 0.913 |
| animagine-xl-4.0 | 18 | 1.000 | 0.998 |
| flux.1-schnell | 18 | 0.944 | 0.922 |

## Training vs. test

Training accuracy 0.895 on 20877 real / 18000 fake training images (JPEG re-encoded, same threshold). Compare with the test rows above.

![ROC curves](roc_curve.png)
