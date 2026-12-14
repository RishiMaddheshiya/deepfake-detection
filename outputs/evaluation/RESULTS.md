# Evaluation results

Generated 2026-12-14T17:12:40+00:00 by `training/evaluate.py`. All numbers come from held-out data.

Model: `efficientnet_b0.ra_in1k` (4.0 M parameters), decision threshold **0.652** (Youden's J on the FF++ validation split (frame level)).

| Evaluation set | Level | Real / Fake | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR | FNR |
|---|---|---|---|---|---|---|---|---|---|
| FF++ c23 test (4 seen methods) | frame | 4480 / 4480 | 0.929 | 0.950 | 0.906 | 0.927 | 0.978 | 0.048 | 0.094 |
| FF++ c23 test (4 seen methods) | video | 140 / 560 | 0.929 | 0.994 | 0.916 | 0.954 | 0.988 | 0.021 | 0.084 |
| FaceShifter (unseen method) | frame | 4480 / 1120 | 0.783 | 0.360 | 0.107 | 0.165 | 0.701 | 0.048 | 0.893 |
| FaceShifter (unseen method) | video | 140 / 140 | 0.507 | 0.625 | 0.036 | 0.068 | 0.697 | 0.021 | 0.964 |
| DeepFakeDetection (cross-dataset) | frame | 4460 / 4797 | 0.731 | 0.794 | 0.650 | 0.715 | 0.829 | 0.181 | 0.350 |
| DeepFakeDetection (cross-dataset) | video | 300 / 300 | 0.770 | 0.865 | 0.640 | 0.736 | 0.857 | 0.100 | 0.360 |

## FF++ test split, per manipulation method (real test videos vs. that method)

| Method | Videos (fake) | Frame AUC | Video AUC | Video recall |
|---|---|---|---|---|
| Deepfakes | 140 | 0.987 | 0.995 | 0.943 |
| Face2Face | 140 | 0.985 | 0.995 | 0.957 |
| FaceSwap | 140 | 0.987 | 0.992 | 0.971 |
| NeuralTextures | 140 | 0.953 | 0.969 | 0.793 |

## Training vs. validation (not test)

Best epoch 6 of 9. Training accuracy at that epoch 0.944 (augmented training frames, threshold 0.5); validation frame accuracy 0.942, validation video AUC 0.989.

![Confusion matrices](confusion_matrix.png)

![ROC curves](roc_curve.png)
