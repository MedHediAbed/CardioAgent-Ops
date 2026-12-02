"""
Benchmark the heart-sound classifiers with 3-fold cross-validation and track
everything in MLflow. Uses EVERY recording of the dataset, in full:

    python train.py ../ourdataset/ourdataset/train                         # the 5 models
    python train.py ../ourdataset/ourdataset/train --models random_forest svm xgboost
    python train.py ../ourdataset/ourdataset/train --models cnn_1d cnn_2d   # GPU if available
    python select_model.py --promote                                        # pick the best of the 5

The ML and DL models can be trained in two separate processes (in parallel, or
on two machines logging to the same MLflow server): the folds are deterministic
and fingerprinted, and select_model.py only compares runs made on the same
data, folds and preprocessing.

`data_dir` contains one folder per class: normal/ and abnormal/ (.wav files).

Split: each fold trains on 2/3 of the patients (~66%) and tests on the other
1/3 (~34%). All recordings of one patient (112_..._A.wav, 112_..._B.wav, ...)
stay in the same fold, otherwise the model is tested on patients it has
already heard. Each recording is cut into 5 s windows (see audio_processing.py):
the models learn on windows, and are evaluated per recording (mean probability
of its windows), which is what the audio-engine returns.

MLflow (MLFLOW_TRACKING_URI, default: http://localhost:5000):
    experiment "heart-sound-classification"
      run "comparison"
        ├─ folds.csv: fold of every recording
        └─ 1 child run per model: params, metrics of every fold + mean/std,
           out-of-fold predictions, final model trained on the whole dataset
"""
import argparse
import hashlib
import re
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import mlflow
import numpy as np
from mlflow.models import infer_signature
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from benchmark_audio_processing import preprocess_audio, preprocessing_config
from heart_models import ALL_MODELS, DEFAULT_PARAMS, DL_MODELS, INPUT_KIND, ML_MODELS, prepare_inputs, torch_device, train_model


EXPERIMENT_NAME = "heart-sound-classification"
N_FOLDS = 3
CLASSES = {"normal": 0, "abnormal": 1}
THRESHOLD = 0.5

# PhysioNet/CinC 2016 score: mean of sensitivity and specificity.
# Accuracy alone is misleading here: predicting "normal" for everyone already gives 77%.
# "Balanced" = sensitivity and specificity averaged over the recording sources, so a
# model cannot score well by only getting the largest (and easiest) source right.
SELECTION_METRIC = "macc_balanced"

# Bump when the training recipe changes: select_model.py never compares runs of different recipes
RECIPE = "v2-source-balanced"

# Files shipped with the logged model, so MLflow can unpickle HeartSoundModel anywhere
CODE_PATHS = [
    str(Path(__file__).parent / "heart_models.py"),
    str(Path(__file__).parent / "benchmark_audio_processing.py")
]


def patient_id(wav_path: Path):
    """
    "112_1306243000964_A.wav" -> "112_1306243000964" (A, B, C, D = auscultation sites).
    """

    return wav_path.stem.rsplit("_", 1)[0]


def recording_source(wav_path: Path):
    """
    Hospital / stethoscope the recording comes from, read from its file name:
    a0001.wav ... f0001.wav -> "a" ... "f" (PhysioNet 2016 training sets),
    201101151127.wav -> "dated", 112_1306243000964_A.wav -> "patient-site".
    """

    name = wav_path.name

    if re.fullmatch(r"[a-z]\d{4,5}\.wav", name):
        return name[0]

    if re.fullmatch(r"\d{12}\.wav", name):
        return "dated"

    return "patient-site"


def balance_weights(groups: np.ndarray):
    """
    One weight per sample so that every group (source x label) has the same total
    weight; mean weight = 1.
    """

    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]

    return weights / weights.mean()


def fingerprint(lines: list[str]):
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


def load_dataset(data_dir: str):
    """
    Read every .wav of normal/ and abnormal/ and preprocess it exactly like
    the audio-engine does at inference time. Nothing is skipped or truncated:
    a file that cannot be read stops the training.

    Returns the windows of all recordings, the recording of each window,
    and one entry per recording (file, label, patient, duration).
    """

    windows, window_recording = [], []
    recordings = {"file": [], "label": [], "patient": [], "source": [], "duration_s": []}
    data_lines = []

    for class_name, label in CLASSES.items():
        class_dir = Path(data_dir) / class_name

        if not class_dir.is_dir():
            raise SystemExit(f"Missing folder: {class_dir}")

        files = sorted(class_dir.glob("*.wav"))

        if not files:
            raise SystemExit(f"No .wav file in {class_dir}")

        print(f"Loading {len(files)} {class_name} recordings...", flush=True)

        for wav_path in files:
            try:
                result = preprocess_audio(str(wav_path))
            except Exception as error:
                raise SystemExit(f"Cannot read {wav_path}: {error}")

            index = len(recordings["file"])

            windows.append(result["windows"])
            window_recording.append(np.full(len(result["windows"]), index))

            recordings["file"].append(f"{class_name}/{wav_path.name}")
            recordings["label"].append(label)
            recordings["patient"].append(patient_id(wav_path))
            recordings["source"].append(recording_source(wav_path))
            recordings["duration_s"].append(result["duration_s"])
            data_lines.append(f"{class_name}/{wav_path.name},{wav_path.stat().st_size}")

    recordings = {key: np.array(values) for key, values in recordings.items()}
    recordings["data_sha"] = fingerprint(data_lines)

    return np.concatenate(windows), np.concatenate(window_recording), recordings


def make_folds(recordings: dict):
    """
    Same 3 folds for every model (and every machine): grouped by patient,
    stratified by label, fixed seed. Returns [(train recordings, test recordings)].
    """

    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    folds = list(splitter.split(recordings["file"], recordings["label"], recordings["patient"]))

    fold_of = np.zeros(len(recordings["file"]), dtype=int)

    for fold, (_, test_index) in enumerate(folds, start=1):
        fold_of[test_index] = fold

    return folds, fold_of


def evaluate(labels: np.ndarray, probabilities: np.ndarray, sources: np.ndarray):
    """
    Recording-level screening metrics: missing an abnormal heart (sensitivity)
    is worse than a false alarm (specificity).
    The "_balanced" metrics weight every source equally within each class.
    """

    predictions = (probabilities >= THRESHOLD).astype(int)

    sensitivity = recall_score(labels, predictions, pos_label=1, zero_division=0)
    specificity = recall_score(labels, predictions, pos_label=0, zero_division=0)

    weights = balance_weights(np.char.add(sources.astype(str), labels.astype(str)))
    sensitivity_balanced = recall_score(labels, predictions, pos_label=1, sample_weight=weights, zero_division=0)
    specificity_balanced = recall_score(labels, predictions, pos_label=0, sample_weight=weights, zero_division=0)

    return {
        "macc_balanced": (sensitivity_balanced + specificity_balanced) / 2,
        "sensitivity_balanced": sensitivity_balanced,
        "specificity_balanced": specificity_balanced,
        "roc_auc_balanced": roc_auc_score(labels, probabilities, sample_weight=weights),
        "macc": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "accuracy": float((predictions == labels).mean()),
        "f1": f1_score(labels, predictions, zero_division=0),
        "roc_auc": roc_auc_score(labels, probabilities)
    }


def recording_probabilities(window_probabilities: np.ndarray, window_recording: np.ndarray, n_recordings: int):
    """
    Mean probability of the windows of each recording (= heart_models.recording_probability).
    """

    sums = np.bincount(window_recording, weights=window_probabilities, minlength=n_recordings)
    counts = np.bincount(window_recording, minlength=n_recordings)

    return np.divide(sums, counts, out=np.full(n_recordings, np.nan), where=counts > 0)


def model_requirements():
    """
    Pin the libraries the logged model needs to the versions it was trained with
    (a pickled scikit-learn model must be loaded with the same version).
    """

    requirements = []

    for package in ("numpy", "scipy", "librosa", "soundfile", "scikit-learn", "xgboost", "torch"):
        try:
            requirements.append(f"{package}=={version(package).split('+')[0]}")
        except PackageNotFoundError:
            pass

    return requirements


def run_model(name: str, params: dict, inputs: np.ndarray, windows: np.ndarray,
              window_recording: np.ndarray, recordings: dict, folds: list, fold_of: np.ndarray, tags: dict):
    """
    One MLflow child run: cross-validation, then the final model trained on all the data.
    """

    labels = recordings["label"]
    window_labels = labels[window_recording]
    n_recordings = len(labels)

    # Every (source, label) group weighs the same in training, at the recording level:
    # the windows of a recording share its weight
    recording_groups = np.char.add(recordings["source"].astype(str), labels.astype(str))
    window_counts = np.bincount(window_recording, minlength=n_recordings)

    def window_weights(recording_index: np.ndarray, selected_windows: np.ndarray):
        recording_weights = np.zeros(n_recordings)
        recording_weights[recording_index] = balance_weights(recording_groups[recording_index])
        weights = (recording_weights[window_recording] / window_counts[window_recording])[selected_windows]
        return weights / weights.mean()

    with mlflow.start_run(run_name=name, nested=True) as run:
        mlflow.set_tags({**tags, "model_family": "ml" if name in ML_MODELS else "dl"})
        mlflow.log_params(params)

        if name in DL_MODELS:
            mlflow.set_tag("device", str(torch_device()))

        fold_metrics = []
        oof_probabilities = np.full(n_recordings, np.nan)
        start_time = time.perf_counter()

        for fold, (train_recordings, test_recordings) in enumerate(folds, start=1):
            train_windows = np.isin(window_recording, train_recordings)
            test_windows = ~train_windows

            model = train_model(name, params, inputs[train_windows], window_labels[train_windows],
                                window_weights(train_recordings, train_windows), log_prefix=f"fold{fold}_")

            probabilities = recording_probabilities(
                model.predict_inputs(inputs[test_windows]), window_recording[test_windows], n_recordings
            )[test_recordings]

            metrics = evaluate(labels[test_recordings], probabilities, recordings["source"][test_recordings])
            oof_probabilities[test_recordings] = probabilities

            # step = fold number -> one curve per metric in the MLflow UI
            for metric, value in metrics.items():
                mlflow.log_metric(f"fold_{metric}", value, step=fold)

            fold_metrics.append(metrics)
            print(f"  {name} fold {fold}: macc_balanced={metrics['macc_balanced']:.3f} "
                  f"macc={metrics['macc']:.3f} auc={metrics['roc_auc']:.3f} "
                  f"({train_windows.sum()} train / {test_windows.sum()} test windows)", flush=True)

        if np.isnan(oof_probabilities).any():
            raise RuntimeError("Some recordings were never scored: the folds do not cover the dataset")

        summary = {}

        for metric in fold_metrics[0]:
            values = [metrics[metric] for metrics in fold_metrics]
            summary[metric] = float(np.mean(values))
            summary[f"{metric}_std"] = float(np.std(values))

        summary["cv_time_s"] = time.perf_counter() - start_time
        mlflow.log_metrics(summary)

        # Out-of-fold predictions: every recording scored by the model that never saw it (nor its patient).
        # Used by benchmark/ for the confusion matrices and ROC curves.
        rows = ["file,patient,source,fold,label,probability_abnormal"] + [
            f"{file},{patient},{source},{fold},{label},{probability:.6f}"
            for file, patient, source, fold, label, probability
            in zip(recordings["file"], recordings["patient"], recordings["source"], fold_of, labels, oof_probabilities)
        ]
        mlflow.log_text("\n".join(rows), "oof_predictions.csv")

        # Model to deploy: same recipe, trained on every window of every recording
        start_time = time.perf_counter()
        all_windows = np.ones(len(window_recording), dtype=bool)
        final_model = train_model(name, params, inputs, window_labels,
                                  window_weights(np.arange(n_recordings), all_windows), log_prefix="final_")
        mlflow.log_metric("final_train_time_s", time.perf_counter() - start_time)

        example = windows[:2]

        model_info = mlflow.pyfunc.log_model(
            name="model",
            python_model=final_model,
            code_paths=CODE_PATHS,
            signature=infer_signature(example, final_model.predict_proba(example)),
            pip_requirements=model_requirements()
        )
        mlflow.set_tag("model_uri", model_info.model_uri)

    return {"name": name, "run_id": run.info.run_id, "model_uri": model_info.model_uri, **summary}


def print_comparison(results: list[dict]):
    """
    Markdown table, printed and saved in the parent run.
    """

    columns = ["macc_balanced", "macc", "sensitivity", "specificity", "accuracy", "f1", "roc_auc"]
    lines = [
        "| model | " + " | ".join(columns) + " |",
        "|---|" + "---|" * len(columns)
    ]

    for result in sorted(results, key=lambda r: r[SELECTION_METRIC], reverse=True):
        cells = [f"{result[c]:.3f} ± {result[c + '_std']:.3f}" for c in columns]
        lines.append(f"| {result['name']} | " + " | ".join(cells) + " |")

    table = "\n".join(lines)
    print(table)

    return table


def set_experiment():
    """
    Two train.py processes started together (ML + DL) both try to create the
    experiment: the loser must use the winner's, never fall back to "Default".
    """

    for _ in range(10):
        experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)

        if experiment is not None:
            return mlflow.set_experiment(experiment_id=experiment.experiment_id)

        try:
            return mlflow.set_experiment(experiment_id=mlflow.create_experiment(EXPERIMENT_NAME))
        except Exception:
            time.sleep(1)   # created meanwhile by the other process

    raise RuntimeError(f"Cannot create or find the MLflow experiment '{EXPERIMENT_NAME}'")


def compare(data_dir: str, models: list[str], epochs: int | None):
    start_time = time.perf_counter()
    windows, window_recording, recordings = load_dataset(data_dir)
    print(f"Loaded in {time.perf_counter() - start_time:.0f} s", flush=True)

    labels, patients = recordings["label"], recordings["patient"]
    folds, fold_of = make_folds(recordings)
    folds_sha = fingerprint([f"{file},{fold}" for file, fold in zip(recordings["file"], fold_of)])

    sources, counts = np.unique(recordings["source"], return_counts=True)
    print("Sources: " + ", ".join(f"{source}={count}" for source, count in zip(sources, counts)))
    print(f"{len(labels)} recordings ({recordings['duration_s'].sum() / 3600:.1f} h of audio), "
          f"{len(set(patients))} patients, {labels.sum()} abnormal -> {len(windows)} windows of 5 s")

    for fold, (train_recordings, test_recordings) in enumerate(folds, start=1):
        print(f"  fold {fold}: train {len(set(patients[train_recordings]))} patients "
              f"({len(train_recordings) / len(labels):.0%} of recordings), "
              f"test {len(set(patients[test_recordings]))} patients, "
              f"{labels[test_recordings].mean():.0%} abnormal in test")

    # Tags shared by every run: select_model.py only compares runs with the same ones
    tags = {
        "recipe": RECIPE,
        "data_sha": recordings["data_sha"],
        "folds_sha": folds_sha,
        "preprocessing_sha": fingerprint([f"{k}={v}" for k, v in sorted(preprocessing_config().items())])
    }

    set_experiment()

    with mlflow.start_run(run_name="comparison"):
        mlflow.set_tags({**tags, "models": ",".join(models)})
        mlflow.log_params({
            "data_dir": Path(data_dir).name,
            "n_recordings": len(labels),
            "n_patients": len(set(patients)),
            "n_abnormal": int(labels.sum()),
            "n_windows": len(windows),
            "audio_hours": round(float(recordings["duration_s"].sum()) / 3600, 2),
            "n_folds": N_FOLDS,
            "threshold": THRESHOLD,
            "selection_metric": SELECTION_METRIC,
            **preprocessing_config()
        })

        rows = ["file,patient,label,duration_s,n_windows,fold"] + [
            f"{file},{patient},{label},{duration:.2f},{count},{fold}"
            for file, patient, label, duration, count, fold in zip(
                recordings["file"], patients, labels, recordings["duration_s"],
                np.bincount(window_recording, minlength=len(labels)), fold_of
            )
        ]
        mlflow.log_text("\n".join(rows), "folds.csv")

        results = []
        prepared = {}

        for name in models:
            kind = INPUT_KIND[name]

            # Each representation is computed once and shared (e.g. the 3 ML models)
            if kind not in prepared:
                print(f"Computing '{kind}' inputs for {len(windows)} windows...", flush=True)
                prepared = {kind: prepare_inputs(kind, windows)}

            params = dict(DEFAULT_PARAMS[name])

            if epochs and name in DL_MODELS:
                params["epochs"] = epochs

            print(f"Training {name}...", flush=True)
            results.append(run_model(name, params, prepared[kind], windows, window_recording,
                                     recordings, folds, fold_of, tags))

        table = print_comparison(results)
        mlflow.log_text(table, "comparison.md")

    print(f"Done in {(time.perf_counter() - start_time) / 60:.1f} min. "
          "Run `python select_model.py --promote` once the 5 models are trained.")


if __name__ == "__main__":
    # MLflow prints emojis ("🏃 View run ..."): crashes a Windows cp1252 console otherwise
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Benchmark the heart-sound classifiers")
    parser.add_argument("data_dir", help="Folder with normal/ and abnormal/ sub-folders of .wav files")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=list(ALL_MODELS))
    parser.add_argument("--epochs", type=int, default=None, help="Override the number of epochs of the CNNs")
    args = parser.parse_args()

    compare(args.data_dir, args.models, args.epochs)
