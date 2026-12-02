"""Offline RBF SVM training. Run from audio-engine: python -m training.train_svm."""
import argparse
import csv
import hashlib
import json
import logging
import os
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     StratifiedGroupKFold, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from audio_processing import extract_feature_vector

LOG = logging.getLogger(__name__)
DEFAULT_MODELS = Path(__file__).resolve().parents[1] / "models"


def load_dataset(dataset, patient_csv=None):
    root = Path(dataset).resolve()
    train = root / "train" if (root / "train").is_dir() else root
    patients = {}
    if patient_csv:
        with open(patient_csv, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not {"path", "patient_id"}.issubset(reader.fieldnames or []):
                raise ValueError("Patient CSV requires path,patient_id columns")
            for row in reader:
                key = row["path"].replace("\\", "/")
                patient = row["patient_id"].strip()
                if key in patients or not patient:
                    raise ValueError("Patient CSV contains duplicate paths or empty IDs")
                patients[key] = patient
    features, labels, groups, records = [], [], [], []
    seen_audio = {}
    for label, name in enumerate(("normal", "abnormal")):
        folder = train / name
        files = sorted(p for p in folder.rglob("*") if p.suffix.lower() == ".wav")
        if not files:
            raise ValueError(f"No WAV files in {folder}")
        for path in files:
            relative = path.relative_to(train).as_posix()
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen_audio:
                raise ValueError(f"Duplicate audio: {relative} and {seen_audio[digest]}; deduplicate before splitting")
            seen_audio[digest] = relative
            if patient_csv and relative not in patients:
                raise ValueError(f"Missing patient ID for {relative}")
            try:
                features.append(extract_feature_vector(str(path)))
            except Exception as exc:
                raise ValueError(f"Invalid audio file: {path}: {exc}") from exc
            labels.append(label)
            groups.append(patients.get(relative, relative))
            records.append({"path": relative, "label": label, "sha256": digest,
                            "patient_id": patients.get(relative)})
            if len(records) % 250 == 0:
                LOG.info("Extracted features from %d recordings", len(records))
    if not patient_csv:
        LOG.warning("No patient metadata supplied: recording-level split; patient leakage cannot be ruled out.")
    return np.asarray(features), np.asarray(labels), (np.asarray(groups) if patient_csv else None), records


def make_splits(y, groups=None, seed=42, cv_folds=5):
    if cv_folds < 2:
        raise ValueError("cv-folds must be at least 2")
    indices = np.arange(len(y))
    if groups is None:
        train, test = train_test_split(indices, test_size=0.2, stratify=y, random_state=seed)
    else:
        if len(np.unique(groups)) < 5:
            raise ValueError("At least five patients required for a grouped 80/20 holdout")
        # First fold is fixed before fitting; sizes are approximate for unequal patient groups.
        outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        train, test = next(outer.split(indices, y, groups))
    if any(len(np.unique(y[i])) != 2 for i in (train, test)):
        raise ValueError("Both classes must be represented in train and holdout; provide more patients/recordings")
    counts = np.bincount(y[train], minlength=2)
    folds = min(cv_folds, int(counts.min()))
    if groups is not None:
        folds = min(folds, *(len(np.unique(groups[train][y[train] == c])) for c in (0, 1)))
    if folds < 2:
        raise ValueError("Insufficient training samples/patients per class for cross-validation")
    splitter = (StratifiedKFold(folds, shuffle=True, random_state=seed) if groups is None
                else StratifiedGroupKFold(folds, shuffle=True, random_state=seed))
    cv = list(splitter.split(train, y[train], None if groups is None else groups[train]))
    for fit, valid in cv:
        if any(len(np.unique(y[train][part])) != 2 for part in (fit, valid)):
            raise ValueError("A CV fold lacks a class; reduce cv-folds or provide more patient groups")
    return train, test, cv


def export_onnx(model, validation, output):
    """Only publish ONNX after structural and runtime label parity checks."""
    try:
        import onnx
        import onnxruntime as ort
        from skl2onnx import to_onnx
        converted = to_onnx(model, validation[:1].astype(np.float32),
                            options={id(model.named_steps["svc"]): {"zipmap": False}}, target_opset=17)
        onnx.helper.set_model_props(converted, {"features": "mfcc_mean_std_v1",
            "labels": json.dumps({"normal": 0, "abnormal": 1}), "model_name": "SVM_RBF"})
        onnx.checker.check_model(converted)
        data = converted.SerializeToString()
        session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
        predicted = session.run(None, {session.get_inputs()[0].name: validation.astype(np.float32)})[0]
        if not np.array_equal(np.asarray(predicted).ravel(), model.predict(validation)):
            raise ValueError("ONNX labels differ from sklearn on validation samples")
        temporary = output.with_suffix(".onnx.tmp")
        temporary.write_bytes(data)
        temporary.replace(output)
        return {"status": "validated", "validation_samples": len(validation)}
    except Exception as exc:
        LOG.warning("ONNX export skipped: %s", exc)
        return {"status": "failed", "reason": str(exc)}


def track_run(model, report, output, uri=None, registered_model_name=None):
    # Bound failures so an unreachable remote server cannot prevent local artifacts.
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    try:
        import mlflow
        import mlflow.sklearn
        mlflow.set_tracking_uri(uri or os.environ.get("MLFLOW_TRACKING_URI") or "sqlite:///mlflow.db")
        mlflow.set_experiment("CardioAgent-Ops-SVM")
        with mlflow.start_run(run_name="SVM_RBF") as run:
            mlflow.log_params({"model_name": "SVM_RBF", "kernel": "rbf", "class_weight": "balanced",
                               "features": "mfcc_mean_std_v1", **report["best_params"],
                               "seed": report["seed"], "split": report["split"],
                               "dataset_sha256": report["dataset_sha256"],
                               "train_count": report["train_count"], "test_count": report["test_count"]})
            mlflow.log_metrics(report["metrics"])
            mlflow.log_dict(report, "evaluation.json")
            mlflow.log_artifact(str(output / "svm_model.joblib"))
            if report["onnx"]["status"] == "validated":
                mlflow.log_artifact(str(output / "svm_model.onnx"))
            sample = np.zeros((1, 26), dtype=np.float32)
            from mlflow.models import infer_signature
            mlflow.sklearn.log_model(model, artifact_path="sklearn_pipeline",
                signature=infer_signature(sample, model.predict(sample)), input_example=sample,
                registered_model_name=registered_model_name)
            return {"status": "logged", "run_id": run.info.run_id,
                    "registered_model_name": registered_model_name}
    except Exception as exc:
        LOG.warning("MLflow tracking skipped/unfinished (remote tracking unavailable if configured): %s. Local training artifacts are saved.", exc)
        return {"status": "skipped_or_incomplete", "reason": str(exc)}

# svm creation
def train_svm(dataset, output=DEFAULT_MODELS, patient_csv=None, seed=42, cv_folds=5,
              c_values=(0.1, 1.0, 10.0, 100.0), gamma_values=("scale", 0.001, 0.01, 0.1),
              tracking=True, tracking_uri=None, registered_model_name=None):
    output = Path(output)
    # Refuse accidental replacement, including leaving a stale ONNX beside a new Joblib.
    if any((output / name).exists() for name in ("svm_model.joblib", "svm_model.onnx", "metrics.json")):
        raise ValueError("Output already contains a trained model/report; choose a new --output-dir")
    X, y, groups, records = load_dataset(dataset, patient_csv)
    train, test, cv = make_splits(y, groups, seed, cv_folds)
    LOG.info("Dataset ready: %d training / %d holdout recordings, %d CV folds", len(train), len(test), len(cv))
    # Classifier
    pipeline = Pipeline([("scaler", StandardScaler()),
                         ("svc", SVC(kernel="rbf", class_weight="balanced"))])
    search = GridSearchCV(pipeline, {"svc__C": list(c_values), "svc__gamma": list(gamma_values)},
                          scoring={"recall": "recall", "precision": "precision", "f1": "f1", "accuracy": "accuracy"},
                          refit="recall", cv=cv, n_jobs=1, error_score="raise")
    search.fit(X[train], y[train])
    LOG.info("Cross-validation complete; selected parameters: %s", search.best_params_)
    model = search.best_estimator_
    predicted = model.predict(X[test])
    metrics = {"accuracy": accuracy_score(y[test], predicted),
               "precision": precision_score(y[test], predicted, zero_division=0),
               "recall": recall_score(y[test], predicted, zero_division=0),
               "f1": f1_score(y[test], predicted, zero_division=0),
               "cv_abnormal_recall": float(search.best_score_)}
    report = {"model_name": "SVM_RBF", "features": "mfcc_mean_std_v1", "feature_count": X.shape[1],
              "package_versions": {name: version(name) for name in ("numpy", "librosa", "scikit-learn", "joblib")},
              "labels": {"normal": 0, "abnormal": 1}, "seed": seed,
              "split": "patient" if groups is not None else "recording", "cv_folds": len(cv),
              "train_count": len(train), "test_count": len(test), "test_fraction": len(test)/len(y),
              "class_counts": np.bincount(y).tolist(), "best_params": search.best_params_, "metrics": metrics,
              "confusion_matrix": confusion_matrix(y[test], predicted, labels=[0, 1]).tolist(),
              "classification_report": classification_report(y[test], predicted, labels=[0, 1],
                    target_names=["normal", "abnormal"], output_dict=True, zero_division=0),
              "dataset_sha256": hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
              "dataset_path": str(Path(dataset).resolve()),
              "train_files": [records[i]["path"] for i in train], "test_files": [records[i]["path"] for i in test],
              "cv_results": [{"params": p, **{metric: float(search.cv_results_[f"mean_test_{metric}"][i])
                              for metric in ("recall", "precision", "f1", "accuracy")}}
                             for i, p in enumerate(search.cv_results_["params"])]}
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / "svm_model.joblib")
    report["onnx"] = export_onnx(model, X, output / "svm_model.onnx")
    report_path = output / "metrics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["tracking"] = track_run(model, report, output, tracking_uri, registered_model_name) if tracking else {"status": "disabled"}
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return model, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default=os.environ.get("CARDIO_DATASET_DIR"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--patient-csv", help="CSV path,patient_id; paths relative to train/, e.g. normal/a.wav")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--tracking-uri", help="MLflow tracking URI; local SQLite is the default")
    parser.add_argument("--registered-model-name", help="Optionally register/version the model in MLflow")
    parser.add_argument("--require-onnx", action="store_true", help="Exit nonzero if ONNX validation fails")
    parser.add_argument("--require-mlflow", action="store_true", help="Exit nonzero if tracking is incomplete")
    args = parser.parse_args()
    if not args.dataset_dir:
        parser.error("Provide --dataset-dir or CARDIO_DATASET_DIR")
    if args.no_mlflow and (args.require_mlflow or args.registered_model_name):
        parser.error("--no-mlflow cannot be combined with required tracking or registration")
    logging.basicConfig(level=logging.INFO)
    try:
        _, report = train_svm(args.dataset_dir, args.output_dir, args.patient_csv, args.seed,
                              args.cv_folds, tracking=not args.no_mlflow, tracking_uri=args.tracking_uri,
                              registered_model_name=args.registered_model_name)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Training failed: {exc}\n")
    print(json.dumps(report, indent=2))
    if args.require_onnx and report["onnx"]["status"] != "validated":
        parser.exit(2, "Training saved, but required ONNX validation failed; inspect metrics.json\n")
    if args.require_mlflow and report["tracking"]["status"] != "logged":
        parser.exit(2, "Training saved, but required MLflow tracking failed; inspect metrics.json\n")


if __name__ == "__main__":
    main()
