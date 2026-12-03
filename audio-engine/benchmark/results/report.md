# Heart-sound classification - model benchmark

Generated on 2026-12-03 00:40 from MLflow run `87a74c22d2744def9d73a15cc5bd3ca3` (experiment `heart-sound-classification`) by `benchmark/generate_report.py`.

## Summary

- 5 classifiers (3 ML, 2 DL) were compared on the **whole dataset**: 3784 recordings (21.22 h of audio), with the same patient-grouped 3-fold cross-validation, the same preprocessing and the same metric.
- **2D-CNN wins** with a source-balanced MAcc of 0.771 ± 0.019 (MAcc 0.802, sensitivity 0.692, specificity 0.911), ahead of XGBoost (0.706).
- The dataset mixes 8 recording sources (hospitals / stethoscopes) and one of them holds 2/3 of the normal recordings. A first benchmark showed that the models were partly recognizing that source instead of the heart sounds (see *Recording sources*). The models are therefore trained with every (source, label) group weighted equally, and ranked on the **source-balanced MAcc**.
- The model served by the audio-engine (retrained on **100% of the data** after cross-validation) comes from the MLflow registry: `heart-sound-classifier@production` = version 2 (XGBoost).
- Total compute: 93 min of cross-validation + 15 min of final training (ML models on CPU, CNNs on GPU).

## Protocol

- **Data:** 3784 PCG recordings, 3490 patients, 858 abnormal (23%).
- **Audio used:** 21.22 h, every recording in full: 28960 windows of 5 s (hop 2.5 s, last window aligned on the end of the recording, recordings shorter than 5 s zero-padded).
- **Preprocessing:** resampled to 2000 Hz, band-pass 25-400 Hz, each window standardized; 13 MFCCs on 50 ms frames every 20 ms.
- **Evaluation:** 3-fold cross-validation grouped by patient (each fold: ~66% train / ~34% test, a patient is never in both). The models learn on windows and are scored per recording (mean probability of its windows, threshold 0.5), like the audio-engine.
- **Selection metric:** source-balanced MAcc = (sensitivity + specificity) / 2, the PhysioNet/CinC 2016 score, where sensitivity and specificity give the same weight to every recording source. Accuracy is misleading here: always answering "normal" already scores ~77%.
- **Training:** every (source, label) group has the same total weight (sample weights for the ML models, weighted loss for the CNNs); the windows of a recording share its weight.

| Model | Family | Input |
|---|---|---|
| Random Forest, SVM, XGBoost | ML | 62 features per window: mean + std of 13 MFCCs, their 13 deltas and 5 spectral descriptors |
| 1D-CNN | DL | filtered window (10 000 samples) |
| 2D-CNN | DL | log-mel spectrogram (32 mel bands × 251 frames), 3 double-conv blocks |

## Results

| Rank | Model | Family | MAcc (balanced) | MAcc | Sensitivity | Specificity | Accuracy | F1 | ROC-AUC | CV time (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **2D-CNN** | DL | 0.771 ± 0.019 | 0.802 ± 0.005 | 0.692 ± 0.012 | 0.911 ± 0.017 | 0.861 ± 0.011 | 0.694 ± 0.015 | 0.912 ± 0.007 | 69.0 |
| 2 | XGBoost | ML | 0.706 ± 0.018 | 0.771 ± 0.007 | 0.648 ± 0.023 | 0.893 ± 0.010 | 0.837 ± 0.003 | 0.644 ± 0.005 | 0.890 ± 0.003 | 0.3 |
| 3 | SVM | ML | 0.689 ± 0.016 | 0.787 ± 0.010 | 0.647 ± 0.028 | 0.926 ± 0.009 | 0.863 ± 0.004 | 0.681 ± 0.011 | 0.919 ± 0.003 | 12.3 |
| 4 | Random Forest | ML | 0.677 ± 0.025 | 0.765 ± 0.011 | 0.582 ± 0.029 | 0.948 ± 0.008 | 0.865 ± 0.002 | 0.661 ± 0.013 | 0.913 ± 0.007 | 0.7 |
| 5 | 1D-CNN | DL | 0.652 ± 0.014 | 0.774 ± 0.011 | 0.711 ± 0.016 | 0.837 ± 0.013 | 0.809 ± 0.011 | 0.628 ± 0.017 | 0.853 ± 0.020 | 11.0 |

**Best model: 2D-CNN** (balanced MAcc 0.771 ± 0.019). Registry `heart-sound-classifier@production`: version 2 (XGBoost).

![Table](benchmark_table.png)

![Metrics](metrics_comparison.png)

![Sensitivity / specificity](sensitivity_specificity.png)

### Balanced MAcc per fold

| Model | Fold 1 | Fold 2 | Fold 3 | Mean ± std |
|---|---|---|---|---|
| 2D-CNN | 0.782 | 0.787 | 0.744 | 0.771 ± 0.019 |
| XGBoost | 0.692 | 0.694 | 0.731 | 0.706 ± 0.018 |
| SVM | 0.675 | 0.681 | 0.712 | 0.689 ± 0.016 |
| Random Forest | 0.664 | 0.656 | 0.711 | 0.677 ± 0.025 |
| 1D-CNN | 0.661 | 0.662 | 0.632 | 0.652 ± 0.014 |

![Stability across folds](folds_macc.png)

## Recording sources

The recordings come from 8 sources (file name prefix). A model that only recognizes the largest source (`e`, 2/3 of the normal recordings) can reach a good overall MAcc while flagging most normal hearts of the other sources as abnormal. Out-of-fold results per source:

**Specificity (normal recordings classified normal)**

| Source | n | XGBoost | SVM | Random Forest | 1D-CNN |
|---|---|---|---|---|---|
| a | 117 | 0.69 | 0.68 | 0.62 | 0.50 |
| b | 386 | 0.74 | 0.81 | 0.87 | 0.60 |
| c | 7 | 0.86 | 0.86 | 0.71 | 0.14 |
| d | 27 | 0.59 | 0.48 | 0.56 | 0.56 |
| dated | 31 | 0.48 | 0.58 | 0.68 | 0.48 |
| e | 1958 | 0.98 | 0.99 | 0.99 | 0.93 |
| f | 80 | 0.80 | 0.95 | 0.96 | 0.72 |
| patient-site | 320 | 0.73 | 0.81 | 0.95 | 0.76 |

**Sensitivity (abnormal recordings classified abnormal)**

| Source | n | XGBoost | SVM | Random Forest | 1D-CNN |
|---|---|---|---|---|---|
| a | 292 | 0.52 | 0.66 | 0.57 | 0.71 |
| b | 104 | 0.63 | 0.41 | 0.46 | 0.78 |
| c | 24 | 0.88 | 0.79 | 0.88 | 0.96 |
| d | 28 | 0.82 | 0.71 | 0.64 | 0.75 |
| dated | 52 | 0.60 | 0.67 | 0.52 | 0.69 |
| e | 183 | 0.98 | 0.95 | 0.98 | 0.90 |
| f | 34 | 0.44 | 0.15 | 0.18 | 0.41 |
| patient-site | 141 | 0.48 | 0.46 | 0.24 | 0.45 |

## Errors (out-of-fold, threshold 0.5)

Every recording counted once, scored by the fold model that never saw its patient.

| Model | Abnormal detected (TP) | Abnormal missed (FN) | False alarms (FP) | Normal correct (TN) |
|---|---|---|---|---|
| XGBoost | 556 | 302 | 313 | 2613 |
| SVM | 555 | 303 | 216 | 2710 |
| Random Forest | 499 | 359 | 153 | 2773 |
| 1D-CNN | 610 | 248 | 476 | 2450 |

![Confusion matrices](confusion_matrices.png)

## ROC curves (out-of-fold)

![ROC curves](roc_curves.png)

## Decision threshold

All models are compared at the same threshold (0.5). The ROC-AUC measures the ranking quality independently of the threshold. The best out-of-fold threshold below is **for information only**: it is chosen on the test predictions, so its MAcc is optimistic and was not used for the selection.

| Model | MAcc @ 0.5 | ROC-AUC | Best OOF threshold | MAcc @ best threshold (optimistic) |
|---|---|---|---|---|
| XGBoost | 0.771 | 0.890 | 0.38 | 0.805 |
| SVM | 0.787 | 0.919 | 0.22 | 0.840 |
| Random Forest | 0.765 | 0.913 | 0.35 | 0.826 |
| 1D-CNN | 0.774 | 0.853 | 0.42 | 0.776 |

## CNN training

![Training loss](training_loss.png)

## Training cost

| Model | Device | Cross-validation (3 fits) | Final training (all data) |
|---|---|---|---|
| 2D-CNN | GPU (CUDA) | 69.0 min | - |
| XGBoost | CPU | 0.3 min | 0.2 min |
| SVM | CPU | 12.3 min | 8.4 min |
| Random Forest | CPU | 0.7 min | 0.3 min |
| 1D-CNN | GPU (CUDA) | 11.0 min | 6.2 min |

## Hyper-parameters

| Model | Parameters | MLflow run |
|---|---|---|
| 2D-CNN | batch_size=64, epochs=25, learning_rate=0.001, weight_decay=0.0001 | `6af5c98d626d4cd381435c5a0f1f485e` |
| XGBoost | learning_rate=0.05, max_depth=4, n_estimators=300 | `038be645421e44748fbdffc53cdf5d42` |
| SVM | C=10.0, gamma=scale | `21ae9d47e1c04e02923ffb0ae108dc21` |
| Random Forest | max_depth=None, n_estimators=300 | `a5527555a8714808b0bacd5fcdb7326b` |
| 1D-CNN | batch_size=64, epochs=20, learning_rate=0.001, weight_decay=0.0001 | `63cf7393d3c44912b5d350a5b1e82777` |

## Production model

- **Registry:** `heart-sound-classifier@production` = version 2 (XGBoost).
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
