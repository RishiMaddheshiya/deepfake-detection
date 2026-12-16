# Face-swap model: before / after

- **Old** (current app model): threshold 0.652, augment `v1`, trained on c23
- **New** (retrained (small faces + c40)): threshold 0.900, augment `small-faces`, trained on c23/c40

Video level. FPR = share of real videos called fake; recall = share of fake videos caught.

| Evaluation set | AUC old | AUC new | FPR old | FPR new | Recall old | Recall new | Bal. acc old | Bal. acc new |
|---|---|---|---|---|---|---|---|---|
| FF++ c23 test (4 seen methods) | 0.988 | 0.979 | 0.021 | 0.014 | 0.916 | 0.832 | 0.947 | 0.909 |
| FF++ c40 test (heavy compression) | 0.853 | 0.955 | 0.100 | 0.043 | 0.643 | 0.711 | 0.771 | 0.834 |
| FF++ c23 test, faces re-rendered at 96 px + JPEG 60 | 0.898 | 0.939 | 0.093 | 0.014 | 0.725 | 0.686 | 0.816 | 0.836 |
| FF++ c23 test, faces re-rendered at 64 px + JPEG 60 | 0.829 | 0.914 | 0.107 | 0.000 | 0.611 | 0.537 | 0.752 | 0.769 |
| FF++ c23 test, faces re-rendered at 48 px + JPEG 60 | 0.793 | 0.885 | 0.393 | 0.014 | 0.796 | 0.487 | 0.702 | 0.737 |
| FaceShifter (unseen method) | 0.697 | 0.708 | 0.021 | 0.014 | 0.036 | 0.071 | 0.507 | 0.529 |
| DeepFakeDetection (cross-dataset) | 0.857 | 0.792 | 0.100 | 0.090 | 0.640 | 0.433 | 0.770 | 0.672 |
