# AI-generated detector vs. pretrained Hugging Face detectors

Generated 2026-12-17 16:07 UTC by `training/compare_pretrained.py`. Data: {'df26': 3484, 'openfake_test': 1999}.

Decision rule (fixed before running): a candidate replaces the app's detector only if its ROC-AUC is higher on both OpenFake test images and DF26 videos.

| Model | OpenFake AUC | OpenFake acc. | OpenFake FPR | OpenFake recall | DF26 video AUC | DF26 bal. acc. | DF26 FPR | DF26 recall | Threshold |
|---|---|---|---|---|---|---|---|---|---|
| ours_v2.2 | 0.930 | 0.831 | 0.241 | 0.903 | 0.786 | 0.702 | 0.181 | 0.585 | 0.331 |
| CommunityForensics_ViT-S_384 | 0.935 | 0.676 | 0.004 | 0.357 | 0.728 | 0.584 | 0.041 | 0.208 | 0.500 |
| Ateeqq_SigLIP2 | 0.898 | 0.821 | 0.139 | 0.781 | 0.666 | 0.504 | 0.982 | 0.990 | 0.500 |
| haywoodsloan_SwinV2 | 0.957 | 0.878 | 0.018 | 0.774 | 0.729 | 0.676 | 0.107 | 0.460 | 0.500 |
| Smogy | 0.845 | 0.779 | 0.080 | 0.638 | 0.739 | 0.687 | 0.280 | 0.655 | 0.500 |

## Verdict

- CommunityForensics_ViT-S_384: OpenFake AUC higher, DF26 video AUC not higher than ours_v2.2 -> does not replace it
- Ateeqq_SigLIP2: OpenFake AUC not higher, DF26 video AUC not higher than ours_v2.2 -> does not replace it
- haywoodsloan_SwinV2: OpenFake AUC higher, DF26 video AUC not higher than ours_v2.2 -> does not replace it
- Smogy: OpenFake AUC not higher, DF26 video AUC not higher than ours_v2.2 -> does not replace it

## Models

- **ours_v2.2**: CLIP ViT-B/16 + linear head, threshold 0.331
- **CommunityForensics_ViT-S_384**: timm vit_small_patch16_384, 1 logit
- **Ateeqq_SigLIP2**: SiglipForImageClassification, labels {0: 'ai', 1: 'hum'}, fake class 0
- **haywoodsloan_SwinV2**: Swinv2ForImageClassification, labels {0: 'artificial', 1: 'real'}, fake class 0
- **Smogy**: SwinForImageClassification, labels {0: 'artificial', 1: 'human'}, fake class 0

## DF26 recall per generator (at each model's own threshold)

| Generator | ours_v2.2 | CommunityForensics_ViT-S_384 | Ateeqq_SigLIP2 | haywoodsloan_SwinV2 | Smogy |
|---|---|---|---|---|---|
| Grok_Imagine | 0.867 | 0.200 | 1.000 | 0.850 | 0.750 |
| HunyuanVideo_1.5_14b_i2v | 0.200 | 0.100 | 1.000 | 0.200 | 0.550 |
| HunyuanVideo_1.5_14b_t2v | 0.717 | 0.133 | 0.983 | 0.283 | 0.783 |
| Kling_3.0 | 0.700 | 0.300 | 1.000 | 0.750 | 0.417 |
| LTX_2.3_distilled_i2v | 0.267 | 0.050 | 0.950 | 0.117 | 0.417 |
| LTX_2.3_distilled_t2v | 0.483 | 0.050 | 1.000 | 0.433 | 0.600 |
| Veo_3.1 | 0.933 | 0.167 | 0.983 | 0.733 | 0.900 |
| Wan_2.2_14b_i2v | 0.183 | 0.083 | 0.983 | 0.133 | 0.500 |
| Wan_2.2_14b_t2v | 0.567 | 0.133 | 1.000 | 0.250 | 0.683 |
| Wan_2.6 | 0.933 | 0.867 | 1.000 | 0.850 | 0.950 |
