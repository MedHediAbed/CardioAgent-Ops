# Validation of the production model

Generated on 2026-12-02 22:23 by `validate.py`. Model: `heart-sound-classifier@production` = version 1 (**xgboost**), run `14b17cc88d19440a8cd4c68e6e6b5592`.

**Result: SOME CHECKS FAILED**

| Check | Result | Detail |
|---|---|---|
| every recording scored out-of-fold | PASS | 3784 / 3784 recordings |
| no patient in two folds | PASS | 3490 patients |
| macc_balanced >= 0.7 | FAIL | 0.629 |
| sensitivity_balanced >= 0.6 | PASS | 0.809 |
| specificity_balanced >= 0.6 | FAIL | 0.449 |
| roc_auc >= 0.8 | PASS | 0.917 |
| registry model loads and predicts | PASS | 80 recordings, 8 sources |
| predictions are deterministic | PASS | same probability twice |
| probabilities in [0, 1] | PASS | min 0.003, max 0.977 |
| API = model (same probability) | PASS | max difference 0.00005 over 80 uploads |
| API label = probability >= threshold | PASS | threshold 0.5 |
| invalid file rejected | PASS | HTTP 422 |

## Honest performance (out-of-fold, threshold 0.5)

Each recording is scored by the cross-validation model that never saw it nor its patient. "Balanced" = every recording source counts the same.

| Balanced MAcc | Balanced sensitivity | Balanced specificity | ROC-AUC | MAcc (not balanced) |
|---|---|---|---|---|
| 0.629 | 0.809 | 0.449 | 0.917 | 0.828 |

| Source | Normal | Abnormal | Specificity | Sensitivity |
|---|---|---|---|---|
| a | 117 | 292 | 0.16 | 0.92 |
| b | 386 | 104 | 0.46 | 0.71 |
| c | 7 | 24 | 0.29 | 0.88 |
| d | 27 | 28 | 0.22 | 0.96 |
| dated | 31 | 52 | 0.29 | 0.73 |
| e | 1958 | 183 | 0.99 | 0.99 |
| f | 80 | 34 | 0.70 | 0.59 |
| patient-site | 320 | 141 | 0.48 | 0.69 |

## Labeled recordings through the served model

80 recordings (5 per source and label when available). These recordings were in the training data of the final model, so this table checks the serving path, not the generalization (that is the out-of-fold table above).

| File | Source | True label | Probability abnormal | Predicted | API probability | OK |
|---|---|---|---|---|---|---|
| normal/a0007.wav | a | normal | 0.673 | abnormal | 0.673 | no |
| normal/a0085.wav | a | normal | 0.518 | abnormal | 0.518 | no |
| normal/a0165.wav | a | normal | 0.431 | normal | 0.431 | yes |
| normal/a0243.wav | a | normal | 0.772 | abnormal | 0.771 | no |
| normal/a0323.wav | a | normal | 0.795 | abnormal | 0.795 | no |
| normal/b0001.wav | b | normal | 0.660 | abnormal | 0.660 | no |
| normal/b0101.wav | b | normal | 0.592 | abnormal | 0.592 | no |
| normal/b0192.wav | b | normal | 0.076 | normal | 0.076 | yes |
| normal/b0296.wav | b | normal | 0.724 | abnormal | 0.724 | no |
| normal/b0391.wav | b | normal | 0.897 | abnormal | 0.897 | no |
| normal/c0003.wav | c | normal | 0.324 | normal | 0.324 | yes |
| normal/c0006.wav | c | normal | 0.460 | normal | 0.460 | yes |
| normal/c0007.wav | c | normal | 0.895 | abnormal | 0.895 | no |
| normal/c0011.wav | c | normal | 0.372 | normal | 0.372 | yes |
| normal/c0016.wav | c | normal | 0.304 | normal | 0.304 | yes |
| normal/d0001.wav | d | normal | 0.299 | normal | 0.298 | yes |
| normal/d0015.wav | d | normal | 0.905 | abnormal | 0.905 | no |
| normal/d0025.wav | d | normal | 0.121 | normal | 0.121 | yes |
| normal/d0037.wav | d | normal | 0.856 | abnormal | 0.856 | no |
| normal/d0047.wav | d | normal | 0.932 | abnormal | 0.932 | no |
| normal/201101070538.wav | dated | normal | 0.412 | normal | 0.412 | yes |
| normal/201102270940.wav | dated | normal | 0.509 | abnormal | 0.509 | no |
| normal/201103151912.wav | dated | normal | 0.769 | abnormal | 0.769 | no |
| normal/201105021654.wav | dated | normal | 0.075 | normal | 0.075 | yes |
| normal/201106210943.wav | dated | normal | 0.781 | abnormal | 0.781 | no |
| normal/e00001.wav | e | normal | 0.045 | normal | 0.045 | yes |
| normal/e00421.wav | e | normal | 0.473 | normal | 0.473 | yes |
| normal/e00849.wav | e | normal | 0.011 | normal | 0.011 | yes |
| normal/e01269.wav | e | normal | 0.003 | normal | 0.003 | yes |
| normal/e01705.wav | e | normal | 0.149 | normal | 0.149 | yes |
| normal/f0001.wav | f | normal | 0.157 | normal | 0.157 | yes |
| normal/f0023.wav | f | normal | 0.121 | normal | 0.121 | yes |
| normal/f0043.wav | f | normal | 0.672 | abnormal | 0.672 | no |
| normal/f0073.wav | f | normal | 0.288 | normal | 0.288 | yes |
| normal/f0097.wav | f | normal | 0.316 | normal | 0.316 | yes |
| normal/101_1305030823364_B.wav | patient-site | normal | 0.494 | normal | 0.494 | yes |
| normal/129_1306344506305_D.wav | patient-site | normal | 0.357 | normal | 0.357 | yes |
| normal/149_1306776016110_B.wav | patient-site | normal | 0.481 | normal | 0.481 | yes |
| normal/177_1307989650056_A1.wav | patient-site | normal | 0.390 | normal | 0.390 | yes |
| normal/230_1308595300880_B.wav | patient-site | normal | 0.485 | normal | 0.485 | yes |
| abnormal/a0001.wav | a | abnormal | 0.810 | abnormal | 0.810 | yes |
| abnormal/a0082.wav | a | abnormal | 0.763 | abnormal | 0.763 | yes |
| abnormal/a0163.wav | a | abnormal | 0.387 | normal | 0.387 | no |
| abnormal/a0245.wav | a | abnormal | 0.904 | abnormal | 0.904 | yes |
| abnormal/a0327.wav | a | abnormal | 0.937 | abnormal | 0.937 | yes |
| abnormal/b0008.wav | b | abnormal | 0.813 | abnormal | 0.813 | yes |
| abnormal/b0081.wav | b | abnormal | 0.848 | abnormal | 0.848 | yes |
| abnormal/b0224.wav | b | abnormal | 0.667 | abnormal | 0.667 | yes |
| abnormal/b0280.wav | b | abnormal | 0.770 | abnormal | 0.770 | yes |
| abnormal/b0385.wav | b | abnormal | 0.774 | abnormal | 0.774 | yes |
| abnormal/c0001.wav | c | abnormal | 0.897 | abnormal | 0.897 | yes |
| abnormal/c0008.wav | c | abnormal | 0.977 | abnormal | 0.977 | yes |
| abnormal/c0013.wav | c | abnormal | 0.677 | abnormal | 0.677 | yes |
| abnormal/c0018.wav | c | abnormal | 0.963 | abnormal | 0.963 | yes |
| abnormal/c0023.wav | c | abnormal | 0.933 | abnormal | 0.933 | yes |
| abnormal/d0002.wav | d | abnormal | 0.710 | abnormal | 0.710 | yes |
| abnormal/d0010.wav | d | abnormal | 0.741 | abnormal | 0.741 | yes |
| abnormal/d0018.wav | d | abnormal | 0.884 | abnormal | 0.884 | yes |
| abnormal/d0028.wav | d | abnormal | 0.750 | abnormal | 0.750 | yes |
| abnormal/d0035.wav | d | abnormal | 0.927 | abnormal | 0.926 | yes |
| abnormal/201101051104.wav | dated | abnormal | 0.435 | normal | 0.435 | no |
| abnormal/201101241423.wav | dated | abnormal | 0.755 | abnormal | 0.755 | yes |
| abnormal/201103200218.wav | dated | abnormal | 0.929 | abnormal | 0.929 | yes |
| abnormal/201108222223.wav | dated | abnormal | 0.954 | abnormal | 0.954 | yes |
| abnormal/201108222238.wav | dated | abnormal | 0.965 | abnormal | 0.965 | yes |
| abnormal/e00020.wav | e | abnormal | 0.977 | abnormal | 0.977 | yes |
| abnormal/e00526.wav | e | abnormal | 0.969 | abnormal | 0.969 | yes |
| abnormal/e00929.wav | e | abnormal | 0.945 | abnormal | 0.945 | yes |
| abnormal/e01376.wav | e | abnormal | 0.948 | abnormal | 0.949 | yes |
| abnormal/e01766.wav | e | abnormal | 0.968 | abnormal | 0.968 | yes |
| abnormal/f0003.wav | f | abnormal | 0.607 | abnormal | 0.607 | yes |
| abnormal/f0029.wav | f | abnormal | 0.874 | abnormal | 0.874 | yes |
| abnormal/f0050.wav | f | abnormal | 0.686 | abnormal | 0.686 | yes |
| abnormal/f0064.wav | f | abnormal | 0.645 | abnormal | 0.644 | yes |
| abnormal/f0079.wav | f | abnormal | 0.765 | abnormal | 0.765 | yes |
| abnormal/112_1306243000964_A.wav | patient-site | abnormal | 0.761 | abnormal | 0.761 | yes |
| abnormal/160_1307100683334_D.wav | patient-site | abnormal | 0.838 | abnormal | 0.838 | yes |
| abnormal/191_1308077299430_A.wav | patient-site | abnormal | 0.669 | abnormal | 0.669 | yes |
| abnormal/211_1308163238707_C.wav | patient-site | abnormal | 0.647 | abnormal | 0.647 | yes |
| abnormal/248_1309201683806_C.wav | patient-site | abnormal | 0.823 | abnormal | 0.823 | yes |
