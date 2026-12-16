# Evaluation results

Generated 2026-12-16T16:48:32+00:00 by `training/evaluate.py`. All numbers come from held-out data.

Model: `efficientnet_b0.ra_in1k` (4.0 M parameters), decision threshold **0.900** (Youden's J on the FF++ c23/c40 validation split (frame level)).

| Evaluation set | Level | Real / Fake | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR | FNR |
|---|---|---|---|---|---|---|---|---|---|
| FF++ c23 test (4 seen methods) | frame | 4480 / 4480 | 0.904 | 0.917 | 0.887 | 0.902 | 0.963 | 0.080 | 0.113 |
| FF++ c23 test (4 seen methods) | video | 140 / 560 | 0.863 | 0.996 | 0.832 | 0.907 | 0.979 | 0.014 | 0.168 |
| FF++ c40 test (heavy compression) | frame | 4480 / 4480 | 0.833 | 0.855 | 0.800 | 0.827 | 0.913 | 0.136 | 0.200 |
| FF++ c40 test (heavy compression) | video | 140 / 560 | 0.760 | 0.985 | 0.711 | 0.826 | 0.955 | 0.043 | 0.289 |
| FF++ c23 test, faces re-rendered at 96 px + JPEG 60 | frame | 4480 / 4480 | 0.824 | 0.878 | 0.753 | 0.811 | 0.907 | 0.104 | 0.247 |
| FF++ c23 test, faces re-rendered at 96 px + JPEG 60 | video | 140 / 560 | 0.746 | 0.995 | 0.686 | 0.812 | 0.939 | 0.014 | 0.314 |
| FF++ c23 test, faces re-rendered at 64 px + JPEG 60 | frame | 4480 / 4480 | 0.778 | 0.891 | 0.634 | 0.741 | 0.872 | 0.078 | 0.366 |
| FF++ c23 test, faces re-rendered at 64 px + JPEG 60 | video | 140 / 560 | 0.630 | 1.000 | 0.537 | 0.699 | 0.914 | 0.000 | 0.463 |
| FF++ c23 test, faces re-rendered at 48 px + JPEG 60 | frame | 4480 / 4480 | 0.748 | 0.894 | 0.563 | 0.691 | 0.839 | 0.067 | 0.437 |
| FF++ c23 test, faces re-rendered at 48 px + JPEG 60 | video | 140 / 560 | 0.587 | 0.993 | 0.487 | 0.654 | 0.885 | 0.014 | 0.512 |
| FaceShifter (unseen method) | frame | 4480 / 1120 | 0.773 | 0.365 | 0.184 | 0.245 | 0.686 | 0.080 | 0.816 |
| FaceShifter (unseen method) | video | 140 / 140 | 0.529 | 0.833 | 0.071 | 0.132 | 0.708 | 0.014 | 0.929 |
| DeepFakeDetection (cross-dataset) | frame | 4460 / 4797 | 0.688 | 0.741 | 0.613 | 0.671 | 0.767 | 0.231 | 0.387 |
| DeepFakeDetection (cross-dataset) | video | 300 / 300 | 0.672 | 0.828 | 0.433 | 0.569 | 0.792 | 0.090 | 0.567 |

## FF++ test split, per manipulation method (real test videos vs. that method)

| Method | Videos (fake) | Frame AUC | Video AUC | Video recall |
|---|---|---|---|---|
| Deepfakes | 140 | 0.982 | 0.993 | 0.914 |
| Face2Face | 140 | 0.977 | 0.989 | 0.886 |
| FaceSwap | 140 | 0.981 | 0.989 | 0.929 |
| NeuralTextures | 140 | 0.913 | 0.945 | 0.600 |

## Detected face sizes (px, longer side of the face box)

| Set | Faces | 5% | 25% | Median | 75% |
|---|---|---|---|---|---|
| ffpp_test_c23 | 8960 | 98 | 136 | 167 | 276 |
| dfd | 9257 | 104 | 187 | 225 | 293 |

## Training vs. validation (not test)

Best epoch 6 of 9. Training accuracy at that epoch 0.897 (augmented training frames, threshold 0.5); validation frame accuracy 0.844, validation video AUC 0.964.

![Confusion matrices](confusion_matrix.png)

![ROC curves](roc_curve.png)
