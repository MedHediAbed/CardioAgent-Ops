"""
Validation of the production heart-sound model, before it is shown or deployed:

    python validate.py ../ourdataset/ourdataset/train                              # model checks
    python validate.py ../ourdataset/ourdataset/train --api http://localhost:8002  # + audio-engine HTTP checks

1. Honest performance (no recording is scored by a model that saw it, or its patient):
   the out-of-fold predictions of the production run's cross-validation, overall and
   per recording source, against minimum gates.
2. Serving integrity: the production model loaded from the MLflow registry, run on
   labeled recordings of every source, gives the expected labels for its probabilities,
   deterministically.
3. HTTP serving (--api): the same recordings uploaded to the audio engine (the path used
   by the gateway) give the same probabilities as the model itself; an invalid file is
   rejected with a 400.

Writes benchmark/results/validation.md and exits with code 1 if a check fails.
MLflow server: MLFLOW_TRACKING_URI (default: http://localhost:5000).
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import roc_auc_score

from benchmark_audio_processing import preprocess_audio
from model_registry import MODEL_ALIAS, MODEL_NAME
from train import THRESHOLD, balance_weights, recording_source

# Minimum out-of-fold performance to accept a model (source-balanced, threshold 0.5)
GATES = {
    "macc_balanced": 0.70,
    "sensitivity_balanced": 0.60,
    "specificity_balanced": 0.60,
    "roc_auc": 0.80
}
API_TOLERANCE = 1e-3
REPORT = Path(__file__).parent / "benchmark" / "results" / "validation.md"


def balanced_metrics(oof: pd.DataFrame):
    labels = oof["label"].to_numpy()
    predictions = (oof["probability_abnormal"].to_numpy() >= THRESHOLD).astype(int)
    weights = balance_weights(np.char.add(oof["source"].to_numpy().astype(str), labels.astype(str)))

    def recall(label):
        mask = labels == label
        return float(np.sum(weights[mask] * (predictions[mask] == label)) / np.sum(weights[mask]))

    sensitivity, specificity = recall(1), recall(0)

    return {
        "macc_balanced": (sensitivity + specificity) / 2,
        "sensitivity_balanced": sensitivity,
        "specificity_balanced": specificity,
        "roc_auc": float(roc_auc_score(labels, oof["probability_abnormal"])),
        "macc": float(((predictions[labels == 1] == 1).mean() + (predictions[labels == 0] == 0).mean()) / 2)
    }


def per_source(oof: pd.DataFrame):
    rows = []

    for source, group in oof.groupby("source"):
        predicted = group["probability_abnormal"] >= THRESHOLD
        normal, abnormal = group["label"] == 0, group["label"] == 1
        rows.append({
            "source": source,
            "n_normal": int(normal.sum()),
            "n_abnormal": int(abnormal.sum()),
            "specificity": float((~predicted[normal]).mean()) if normal.any() else float("nan"),
            "sensitivity": float(predicted[abnormal].mean()) if abnormal.any() else float("nan")
        })

    return pd.DataFrame(rows)


def sample_recordings(data_dir: Path, per_group: int):
    """
    Up to per_group recordings of every (source, label), spread over the sorted file list.
    """

    samples = []

    for label_name, label in (("normal", 0), ("abnormal", 1)):
        files = sorted((data_dir / label_name).glob("*.wav"))
        by_source = {}

        for path in files:
            by_source.setdefault(recording_source(path), []).append(path)

        for source, paths in sorted(by_source.items()):
            step = max(len(paths) // per_group, 1)
            samples += [(path, label, source) for path in paths[::step][:per_group]]

    return samples


def call_api(api: str, path: Path):
    import httpx

    with open(path, "rb") as audio:
        response = httpx.post(f"{api}/registry/predict", files={"file": (path.name, audio, "audio/wav")},
                              timeout=300)

    return response


def main():
    parser = argparse.ArgumentParser(description="Validate the production heart-sound model")
    parser.add_argument("data_dir", help="Folder with normal/ and abnormal/ sub-folders of .wav files")
    parser.add_argument("--api", help="Audio-engine URL, e.g. http://localhost:8002 (serving checks)")
    parser.add_argument("--per-group", type=int, default=5, help="Recordings per (source, label) for the serving checks")
    args = parser.parse_args()

    client = MlflowClient()
    version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    run = client.get_run(version.run_id)
    model_type = version.tags.get("model_type", run.data.tags.get("mlflow.runName"))

    checks = []

    def check(name, passed, detail):
        checks.append((name, bool(passed), detail))
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}", flush=True)

    # ------------------------------------------------ 1. honest performance (out-of-fold)
    oof = pd.read_csv(mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path="oof_predictions.csv"))
    n_files = sum(1 for _ in Path(args.data_dir).glob("*/*.wav"))

    if "source" not in oof.columns:
        oof["source"] = [recording_source(Path(file)) for file in oof["file"]]

    check("every recording scored out-of-fold", len(oof) == n_files and oof["probability_abnormal"].notna().all(),
          f"{len(oof)} / {n_files} recordings")
    check("no patient in two folds", oof.groupby("patient")["fold"].nunique().max() == 1,
          f"{oof['patient'].nunique()} patients")

    metrics = balanced_metrics(oof)

    for metric, minimum in GATES.items():
        check(f"{metric} >= {minimum}", metrics[metric] >= minimum, f"{metrics[metric]:.3f}")

    sources = per_source(oof)

    # ------------------------------------------------ 2. serving integrity (registry model, in process)
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}").unwrap_python_model()
    samples = sample_recordings(Path(args.data_dir), args.per_group)
    rows = []

    for path, label, source in samples:
        windows = preprocess_audio(str(path))["windows"]
        first = float(np.mean(model.predict_proba(windows)))
        second = float(np.mean(model.predict_proba(windows)))
        rows.append({"file": f"{path.parent.name}/{path.name}", "source": source, "label": label,
                     "probability": first, "deterministic": abs(first - second) < 1e-6})

    served = pd.DataFrame(rows)
    check("registry model loads and predicts", len(served) == len(samples), f"{len(served)} recordings, "
          f"{served['source'].nunique()} sources")
    check("predictions are deterministic", served["deterministic"].all(), "same probability twice")
    check("probabilities in [0, 1]", served["probability"].between(0, 1).all(),
          f"min {served['probability'].min():.3f}, max {served['probability'].max():.3f}")

    # ------------------------------------------------ 3. end-to-end through the API gateway
    if args.api:
        differences, labels_ok = [], []

        for row in rows:
            response = call_api(args.api, Path(args.data_dir) / row["file"])
            response.raise_for_status()
            prediction = response.json()
            row["api_probability"] = prediction["probability_abnormal"]
            row["api_label"] = prediction["label"]
            differences.append(abs(prediction["probability_abnormal"] - row["probability"]))
            labels_ok.append(prediction["label"] == ("abnormal" if row["probability"] >= THRESHOLD else "normal"))

        served = pd.DataFrame(rows)
        check("API = model (same probability)", max(differences) <= API_TOLERANCE,
              f"max difference {max(differences):.5f} over {len(rows)} uploads")
        check("API label = probability >= threshold", all(labels_ok), f"threshold {THRESHOLD}")

        bad = Path(REPORT.parent / "_invalid.wav")
        bad.write_bytes(b"this is not audio")
        status = call_api(args.api, bad).status_code
        bad.unlink()
        check("invalid file rejected", status == 400, f"HTTP {status}")

    served["correct"] = (served["probability"] >= THRESHOLD).astype(int) == served["label"]

    # ------------------------------------------------ report
    passed = all(ok for _, ok, _ in checks)
    lines = [
        "# Validation of the production model",
        "",
        f"Generated on {datetime.now():%Y-%m-%d %H:%M} by `validate.py`. "
        f"Model: `{MODEL_NAME}@{MODEL_ALIAS}` = version {version.version} (**{model_type}**), run `{run.info.run_id}`.",
        "",
        f"**Result: {'ALL CHECKS PASSED' if passed else 'SOME CHECKS FAILED'}**",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|"
    ] + [f"| {name} | {'PASS' if ok else 'FAIL'} | {detail} |" for name, ok, detail in checks] + [
        "",
        "## Honest performance (out-of-fold, threshold 0.5)",
        "",
        "Each recording is scored by the cross-validation model that never saw it nor its patient. "
        "\"Balanced\" = every recording source counts the same.",
        "",
        "| Balanced MAcc | Balanced sensitivity | Balanced specificity | ROC-AUC | MAcc (not balanced) |",
        "|---|---|---|---|---|",
        f"| {metrics['macc_balanced']:.3f} | {metrics['sensitivity_balanced']:.3f} | {metrics['specificity_balanced']:.3f} "
        f"| {metrics['roc_auc']:.3f} | {metrics['macc']:.3f} |",
        "",
        "| Source | Normal | Abnormal | Specificity | Sensitivity |",
        "|---|---|---|---|---|"
    ] + [f"| {r.source} | {r.n_normal} | {r.n_abnormal} | {r.specificity:.2f} | {r.sensitivity:.2f} |"
         for r in sources.itertuples()] + [
        "",
        "## Labeled recordings through the served model",
        "",
        f"{len(served)} recordings ({args.per_group} per source and label when available). These recordings were in "
        "the training data of the final model, so this table checks the serving path, not the generalization "
        "(that is the out-of-fold table above).",
        "",
        "| File | Source | True label | Probability abnormal | Predicted | " + ("API probability | " if args.api else "") + "OK |",
        "|---|---|---|---|---|" + ("---|" if args.api else "") + "---|"
    ] + [
        f"| {r['file']} | {r['source']} | {'abnormal' if r['label'] else 'normal'} | {r['probability']:.3f} | "
        f"{'abnormal' if r['probability'] >= THRESHOLD else 'normal'} | "
        + (f"{r['api_probability']:.3f} | " if args.api else "") + f"{'yes' if r['correct'] else 'no'} |"
        for r in served.to_dict("records")
    ] + [""]

    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{'ALL CHECKS PASSED' if passed else 'SOME CHECKS FAILED'} - report: {REPORT}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
