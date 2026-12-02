# Validation of the production model

Generated on 2026-12-02 22:29 by `validate.py`. Model: `heart-sound-classifier@production` = version 2 (**xgboost**), run `038be645421e44748fbdffc53cdf5d42`.

**Result: ALL CHECKS PASSED**

| Check | Result | Detail |
|---|---|---|
| every recording scored out-of-fold | PASS | 3784 / 3784 recordings |
| no patient in two folds | PASS | 3490 patients |
| macc_balanced >= 0.7 | PASS | 0.701 |
| sensitivity_balanced >= 0.6 | PASS | 0.669 |
| specificity_balanced >= 0.6 | PASS | 0.734 |
| roc_auc >= 0.8 | PASS | 0.889 |
| registry model loads and predicts | PASS | 80 recordings, 8 sources |
| predictions are deterministic | PASS | same probability twice |
| probabilities in [0, 1] | PASS | min 0.031, max 0.987 |
| API = model (same probability) | PASS | max difference 0.00005 over 80 uploads |
| API label = probability >= threshold | PASS | threshold 0.5 |
| invalid file rejected | PASS | HTTP 422 |

## Honest performance (out-of-fold, threshold 0.5)

Each recording is scored by the cross-validation model that never saw it nor its patient. "Balanced" = every recording source counts the same.

| Balanced MAcc | Balanced sensitivity | Balanced specificity | ROC-AUC | MAcc (not balanced) |
|---|---|---|---|---|
| 0.701 | 0.669 | 0.734 | 0.889 | 0.771 |

| Source | Normal | Abnormal | Specificity | Sensitivity |
|---|---|---|---|---|
| a | 117 | 292 | 0.69 | 0.52 |
| b | 386 | 104 | 0.74 | 0.63 |
| c | 7 | 24 | 0.86 | 0.88 |
| d | 27 | 28 | 0.59 | 0.82 |
| dated | 31 | 52 | 0.48 | 0.60 |
| e | 1958 | 183 | 0.98 | 0.98 |
| f | 80 | 34 | 0.80 | 0.44 |
| patient-site | 320 | 141 | 0.73 | 0.48 |

## Labeled recordings through the served model

80 recordings (5 per source and label when available). These recordings were in the training data of the final model, so this table checks the serving path, not the generalization (that is the out-of-fold table above).

| File | Source | True label | Probability abnormal | Predicted | API probability | OK |
|---|---|---|---|---|---|---|
| normal/a0007.wav | a | normal | 0.327 | normal | 0.327 | yes |
| normal/a0085.wav | a | normal | 0.275 | normal | 0.275 | yes |
| normal/a0165.wav | a | normal | 0.276 | normal | 0.276 | yes |
| normal/a0243.wav | a | normal | 0.374 | normal | 0.374 | yes |
| normal/a0323.wav | a | normal | 0.518 | abnormal | 0.518 | no |
| normal/b0001.wav | b | normal | 0.302 | normal | 0.302 | yes |
| normal/b0101.wav | b | normal | 0.479 | normal | 0.479 | yes |
| normal/b0192.wav | b | normal | 0.241 | normal | 0.241 | yes |
| normal/b0296.wav | b | normal | 0.509 | abnormal | 0.509 | no |
| normal/b0391.wav | b | normal | 0.543 | abnormal | 0.543 | no |
| normal/c0003.wav | c | normal | 0.048 | normal | 0.048 | yes |
| normal/c0006.wav | c | normal | 0.067 | normal | 0.067 | yes |
| normal/c0007.wav | c | normal | 0.179 | normal | 0.179 | yes |
| normal/c0011.wav | c | normal | 0.171 | normal | 0.171 | yes |
| normal/c0016.wav | c | normal | 0.034 | normal | 0.034 | yes |
| normal/d0001.wav | d | normal | 0.031 | normal | 0.031 | yes |
| normal/d0015.wav | d | normal | 0.182 | normal | 0.182 | yes |
| normal/d0025.wav | d | normal | 0.063 | normal | 0.063 | yes |
| normal/d0037.wav | d | normal | 0.142 | normal | 0.142 | yes |
| normal/d0047.wav | d | normal | 0.518 | abnormal | 0.518 | no |
| normal/201101070538.wav | dated | normal | 0.113 | normal | 0.113 | yes |
| normal/201102270940.wav | dated | normal | 0.139 | normal | 0.139 | yes |
| normal/201103151912.wav | dated | normal | 0.240 | normal | 0.240 | yes |
| normal/201105021654.wav | dated | normal | 0.122 | normal | 0.122 | yes |
| normal/201106210943.wav | dated | normal | 0.213 | normal | 0.213 | yes |
| normal/e00001.wav | e | normal | 0.151 | normal | 0.151 | yes |
| normal/e00421.wav | e | normal | 0.420 | normal | 0.420 | yes |
| normal/e00849.wav | e | normal | 0.192 | normal | 0.193 | yes |
| normal/e01269.wav | e | normal | 0.033 | normal | 0.033 | yes |
| normal/e01705.wav | e | normal | 0.234 | normal | 0.234 | yes |
| normal/f0001.wav | f | normal | 0.144 | normal | 0.144 | yes |
| normal/f0023.wav | f | normal | 0.076 | normal | 0.076 | yes |
| normal/f0043.wav | f | normal | 0.591 | abnormal | 0.591 | no |
| normal/f0073.wav | f | normal | 0.294 | normal | 0.294 | yes |
| normal/f0097.wav | f | normal | 0.274 | normal | 0.274 | yes |
| normal/101_1305030823364_B.wav | patient-site | normal | 0.330 | normal | 0.331 | yes |
| normal/129_1306344506305_D.wav | patient-site | normal | 0.401 | normal | 0.401 | yes |
| normal/149_1306776016110_B.wav | patient-site | normal | 0.334 | normal | 0.334 | yes |
| normal/177_1307989650056_A1.wav | patient-site | normal | 0.609 | abnormal | 0.609 | no |
| normal/230_1308595300880_B.wav | patient-site | normal | 0.271 | normal | 0.271 | yes |
| abnormal/a0001.wav | a | abnormal | 0.549 | abnormal | 0.549 | yes |
| abnormal/a0082.wav | a | abnormal | 0.515 | abnormal | 0.515 | yes |
| abnormal/a0163.wav | a | abnormal | 0.378 | normal | 0.378 | no |
| abnormal/a0245.wav | a | abnormal | 0.527 | abnormal | 0.527 | yes |
| abnormal/a0327.wav | a | abnormal | 0.554 | abnormal | 0.554 | yes |
| abnormal/b0008.wav | b | abnormal | 0.791 | abnormal | 0.791 | yes |
| abnormal/b0081.wav | b | abnormal | 0.906 | abnormal | 0.906 | yes |
| abnormal/b0224.wav | b | abnormal | 0.644 | abnormal | 0.644 | yes |
| abnormal/b0280.wav | b | abnormal | 0.592 | abnormal | 0.592 | yes |
| abnormal/b0385.wav | b | abnormal | 0.609 | abnormal | 0.609 | yes |
| abnormal/c0001.wav | c | abnormal | 0.902 | abnormal | 0.902 | yes |
| abnormal/c0008.wav | c | abnormal | 0.987 | abnormal | 0.987 | yes |
| abnormal/c0013.wav | c | abnormal | 0.519 | abnormal | 0.519 | yes |
| abnormal/c0018.wav | c | abnormal | 0.965 | abnormal | 0.965 | yes |
| abnormal/c0023.wav | c | abnormal | 0.888 | abnormal | 0.888 | yes |
| abnormal/d0002.wav | d | abnormal | 0.885 | abnormal | 0.885 | yes |
| abnormal/d0010.wav | d | abnormal | 0.503 | abnormal | 0.503 | yes |
| abnormal/d0018.wav | d | abnormal | 0.843 | abnormal | 0.844 | yes |
| abnormal/d0028.wav | d | abnormal | 0.735 | abnormal | 0.735 | yes |
| abnormal/d0035.wav | d | abnormal | 0.931 | abnormal | 0.931 | yes |
| abnormal/201101051104.wav | dated | abnormal | 0.598 | abnormal | 0.598 | yes |
| abnormal/201101241423.wav | dated | abnormal | 0.886 | abnormal | 0.886 | yes |
| abnormal/201103200218.wav | dated | abnormal | 0.916 | abnormal | 0.915 | yes |
| abnormal/201108222223.wav | dated | abnormal | 0.968 | abnormal | 0.969 | yes |
| abnormal/201108222238.wav | dated | abnormal | 0.972 | abnormal | 0.972 | yes |
| abnormal/e00020.wav | e | abnormal | 0.967 | abnormal | 0.967 | yes |
| abnormal/e00526.wav | e | abnormal | 0.836 | abnormal | 0.836 | yes |
| abnormal/e00929.wav | e | abnormal | 0.583 | abnormal | 0.583 | yes |
| abnormal/e01376.wav | e | abnormal | 0.939 | abnormal | 0.939 | yes |
| abnormal/e01766.wav | e | abnormal | 0.935 | abnormal | 0.935 | yes |
| abnormal/f0003.wav | f | abnormal | 0.526 | abnormal | 0.526 | yes |
| abnormal/f0029.wav | f | abnormal | 0.854 | abnormal | 0.854 | yes |
| abnormal/f0050.wav | f | abnormal | 0.754 | abnormal | 0.754 | yes |
| abnormal/f0064.wav | f | abnormal | 0.608 | abnormal | 0.608 | yes |
| abnormal/f0079.wav | f | abnormal | 0.692 | abnormal | 0.692 | yes |
| abnormal/112_1306243000964_A.wav | patient-site | abnormal | 0.674 | abnormal | 0.674 | yes |
| abnormal/160_1307100683334_D.wav | patient-site | abnormal | 0.874 | abnormal | 0.875 | yes |
| abnormal/191_1308077299430_A.wav | patient-site | abnormal | 0.675 | abnormal | 0.675 | yes |
| abnormal/211_1308163238707_C.wav | patient-site | abnormal | 0.789 | abnormal | 0.789 | yes |
| abnormal/248_1309201683806_C.wav | patient-site | abnormal | 0.845 | abnormal | 0.845 | yes |
