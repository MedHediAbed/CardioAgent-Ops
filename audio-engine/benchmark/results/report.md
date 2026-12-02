# Heart-sound classification - model benchmark

Generated on 2026-12-02 17:45 from MLflow run `a2acf51ee4694eaf92e900dda62295fd` (experiment `heart-sound-classification`) by `benchmark/generate_report.py`.

## Summary

- 5 classifiers (3 ML, 2 DL) were compared on the **whole dataset**: 3784 recordings (21.22 h of audio), with the same patient-grouped 3-fold cross-validation, the same preprocessing and the same metric.
- **XGBoost wins** with MAcc 0.828 ± 0.008 (sensitivity 0.848, specificity 0.807), ahead of SVM (0.805).
- After cross-validation, every model was retrained on **100% of the data**; the final XGBoost is served by the audio-engine from the MLflow registry: `heart-sound-classifier@production` = version 1 (XGBoost).
- Total compute: 44 min of cross-validation + 24 min of final training (ML models on CPU, CNNs on GPU).

## Protocol

- **Data:** 3784 PCG recordings, 3490 patients, 858 abnormal (23%).
- **Audio used:** 21.22 h, every recording in full: 28960 windows of 5 s (hop 2.5 s, last window aligned on the end of the recording, recordings shorter than 5 s zero-padded).
- **Preprocessing:** resampled to 2000 Hz, band-pass 25-400 Hz, each window standardized; 13 MFCCs on 50 ms frames every 20 ms.
- **Evaluation:** 3-fold cross-validation grouped by patient (each fold: ~66% train / ~34% test, a patient is never in both). The models learn on windows and are scored per recording (mean probability of its windows, threshold 0.5), like the audio-engine.
- **Selection metric:** MAcc = (sensitivity + specificity) / 2, the PhysioNet/CinC 2016 score. Accuracy is misleading here: always answering "normal" already scores ~77%.

| Model | Family | Input |
|---|---|---|
| Random Forest, SVM, XGBoost | ML | 62 features per window: mean + std of 13 MFCCs, their 13 deltas and 5 spectral descriptors |
| 1D-CNN | DL | filtered window (10 000 samples) |
| 2D-CNN | DL | MFCC matrix (13 × 251) |

## Results

| Rank | Model | Family | MAcc | Sensitivity | Specificity | Accuracy | F1 | ROC-AUC | CV time (min) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **XGBoost** | ML | 0.828 ± 0.008 | 0.848 ± 0.024 | 0.807 ± 0.012 | 0.816 ± 0.006 | 0.677 ± 0.007 | 0.917 ± 0.001 | 0.6 |
| 2 | SVM | ML | 0.805 ± 0.016 | 0.690 ± 0.040 | 0.920 ± 0.010 | 0.868 ± 0.004 | 0.703 ± 0.017 | 0.924 ± 0.002 | 13.3 |
| 3 | Random Forest | ML | 0.804 ± 0.019 | 0.738 ± 0.041 | 0.870 ± 0.004 | 0.840 ± 0.006 | 0.676 ± 0.021 | 0.916 ± 0.005 | 1.3 |
| 4 | 1D-CNN | DL | 0.762 ± 0.051 | 0.628 ± 0.190 | 0.895 ± 0.087 | 0.835 ± 0.024 | 0.625 ± 0.033 | 0.921 ± 0.012 | 15.9 |
| 5 | 2D-CNN | DL | 0.748 ± 0.062 | 0.600 ± 0.219 | 0.896 ± 0.096 | 0.829 ± 0.026 | 0.600 ± 0.057 | 0.916 ± 0.001 | 13.0 |

**Best model: XGBoost** (MAcc 0.828 ± 0.008). Registry `heart-sound-classifier@production`: version 1 (XGBoost).

![Table](benchmark_table.png)

![Metrics](metrics_comparison.png)

![Sensitivity / specificity](sensitivity_specificity.png)

### MAcc per fold

| Model | Fold 1 | Fold 2 | Fold 3 | Mean ± std |
|---|---|---|---|---|
| XGBoost | 0.837 | 0.818 | 0.828 | 0.828 ± 0.008 |
| SVM | 0.824 | 0.785 | 0.806 | 0.805 ± 0.016 |
| Random Forest | 0.823 | 0.778 | 0.810 | 0.804 ± 0.019 |
| 1D-CNN | 0.722 | 0.729 | 0.834 | 0.762 ± 0.051 |
| 2D-CNN | 0.680 | 0.734 | 0.830 | 0.748 ± 0.062 |

![Stability across folds](folds_macc.png)

## Errors (out-of-fold, threshold 0.5)

Every recording counted once, scored by the fold model that never saw its patient.

| Model | Abnormal detected (TP) | Abnormal missed (FN) | False alarms (FP) | Normal correct (TN) |
|---|---|---|---|---|
| XGBoost | 728 | 130 | 565 | 2361 |
| SVM | 592 | 266 | 233 | 2693 |
| Random Forest | 633 | 225 | 381 | 2545 |
| 1D-CNN | 539 | 319 | 307 | 2619 |
| 2D-CNN | 515 | 343 | 305 | 2621 |

![Confusion matrices](confusion_matrices.png)

## ROC curves (out-of-fold)

![ROC curves](roc_curves.png)

## Decision threshold

All models are compared at the same threshold (0.5). The ROC-AUC measures the ranking quality independently of the threshold: the 5 models are close (0.92), so the differences in MAcc come largely from how well 0.5 suits each model. The best out-of-fold threshold below is **for information only**: it is chosen on the test predictions, so its MAcc is optimistic and was not used for the selection.

| Model | MAcc @ 0.5 | ROC-AUC | Best OOF threshold | MAcc @ best threshold (optimistic) |
|---|---|---|---|---|
| XGBoost | 0.828 | 0.917 | 0.43 | 0.832 |
| SVM | 0.805 | 0.924 | 0.21 | 0.842 |
| Random Forest | 0.804 | 0.916 | 0.40 | 0.830 |
| 1D-CNN | 0.762 | 0.921 | 0.06 | 0.823 |
| 2D-CNN | 0.748 | 0.916 | 0.05 | 0.826 |

## CNN training

![Training loss](training_loss.png)

## Training cost

| Model | Device | Cross-validation (3 fits) | Final training (all data) |
|---|---|---|---|
| XGBoost | CPU | 0.6 min | 0.3 min |
| SVM | CPU | 13.3 min | 10.0 min |
| Random Forest | CPU | 1.3 min | 0.6 min |
| 1D-CNN | GPU (CUDA) | 15.9 min | 7.6 min |
| 2D-CNN | GPU (CUDA) | 13.0 min | 5.7 min |

## Hyper-parameters

| Model | Parameters | MLflow run |
|---|---|---|
| XGBoost | learning_rate=0.05, max_depth=4, n_estimators=300 | `14b17cc88d19440a8cd4c68e6e6b5592` |
| SVM | C=10.0, gamma=scale | `4084bbf4bb3740af9c88cbc8bdd563d4` |
| Random Forest | max_depth=None, n_estimators=300 | `c50a09c26b3a4d4cac24fa68cd48a2b1` |
| 1D-CNN | batch_size=32, epochs=20, learning_rate=0.001 | `bbc73106a13e45dba645473a7a6d3005` |
| 2D-CNN | batch_size=32, epochs=30, learning_rate=0.001 | `cd8413ec62ed46e2af6cf86c6419432c` |

## Production model

- **Registry:** `heart-sound-classifier@production` = version 1 (XGBoost).
- **Trained on:** all 3784 recordings (28960 windows), after the cross-validation, with the hyper-parameters above.
- **Inference:** the audio-engine applies the same preprocessing (`audio_processing.py`), scores each 5 s window and averages them; the recording is "abnormal" when the mean probability is ≥ 0.5.
- **Fingerprints** (identical for the 5 runs, so they are comparable): data `9766c7eaebc2ca59`, folds `c73d8263f164b9ad`, preprocessing `cc3f02bde7508c63`.
- **Software:** Python 3.11.3, numpy 2.3.5, scipy 1.17.1, librosa 0.11.0, scikit-learn 1.9.0, xgboost 3.2.0, torch 2.5.1+cu121, mlflow 3.17.2.

## Limitations

- One dataset, no external test set: the scores are cross-validation estimates; the models were not validated on recordings from another hospital or stethoscope.
- The decision threshold (0.5) and the hyper-parameters were not tuned; the CNNs in particular have a high ROC-AUC but an unstable sensitivity across folds at 0.5.
- Labels are per recording (normal / abnormal); the models do not identify the type of pathology.
- This is a screening aid, not a diagnosis.

## Reproduce

```bash
cd audio-engine
python train.py ../ourdataset/ourdataset/train   # or ML / DL in 2 processes with --models
python select_model.py --promote                  # registers the best model
python benchmark/generate_report.py               # this report
```
