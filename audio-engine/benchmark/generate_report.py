"""
Benchmark report of the 5 heart-sound models, generated from MLflow:

    python generate_report.py

Reads the same runs as ../select_model.py (the latest run of each of the 5
models, all on the same data, folds and preprocessing) and writes into results/:

    benchmark_table.csv / .md / .png   mean ± std over the 3 folds
    metrics_comparison.png             MAcc, sensitivity, specificity, ROC-AUC
    confusion_matrices.png             out-of-fold predictions
    roc_curves.png                     out-of-fold predictions
    folds_macc.png                     stability across the 3 folds
    training_loss.png                  training curves of the 2 CNNs
    report.md                          everything above on one page

"Out-of-fold": every recording is scored by the model of the fold where it was
in the test set, i.e. by a model that never saw it (nor its patient).

The results folder is also logged to MLflow, in a "benchmark-report" run.
MLflow server: MLFLOW_TRACKING_URI (default: http://localhost:5000).
"""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from mlflow.tracking import MlflowClient
from sklearn.metrics import confusion_matrix, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from select_model import latest_comparable_runs  # noqa: E402


EXPERIMENT_NAME = "heart-sound-classification"
MODEL_NAME = os.getenv("MODEL_NAME", "heart-sound-classifier")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "production")
RESULTS_DIR = Path(__file__).parent / "results"

MODELS = {
    # run name: (display name, family, color) - one fixed color per model in every figure
    "random_forest": ("Random Forest", "ML", "#2a78d6"),
    "svm": ("SVM", "ML", "#eb6834"),
    "xgboost": ("XGBoost", "ML", "#1baf7a"),
    "cnn_1d": ("1D-CNN", "DL", "#eda100"),
    "cnn_2d": ("2D-CNN", "DL", "#e87ba4")
}

METRICS = {
    "macc_balanced": "MAcc (balanced)",
    "macc": "MAcc",
    "sensitivity": "Sensitivity",
    "specificity": "Specificity",
    "accuracy": "Accuracy",
    "f1": "F1",
    "roc_auc": "ROC-AUC"
}

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#6da7ec", "#256abf", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.titlecolor": TEXT,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "text.color": TEXT,
    "font.size": 10,
    "savefig.dpi": 160,
    "savefig.bbox": "tight"
})


# ---------------------------------------------------------------- read MLflow

def load_model_runs(client: MlflowClient, runs: dict):
    """
    One entry per model run: metrics, params, per-fold values,
    out-of-fold predictions and training loss.
    """

    results = []

    for name, run in runs.items():
        def history(metric):
            points = sorted(client.get_metric_history(run.info.run_id, metric), key=lambda m: m.step)
            return [point.value for point in points]

        oof_path = mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path="oof_predictions.csv")

        results.append({
            "name": name,
            "run_id": run.info.run_id,
            "parent_id": run.data.tags["mlflow.parentRunId"],
            "metrics": run.data.metrics,
            "params": run.data.params,
            "fingerprints": {tag: run.data.tags[tag] for tag in ("data_sha", "folds_sha", "preprocessing_sha")},
            "fold_macc": history("fold_macc_balanced"),
            "train_loss": history("final_train_loss"),
            "oof": pd.read_csv(oof_path)
        })

    # Best first (selection metric of train.py)
    return sorted(results, key=lambda r: r["metrics"]["macc_balanced"], reverse=True)


def cv_results_from_folds(client: MlflowClient, name: str, reference: dict, n_folds: int = 3):
    """
    Latest run of a model on the same data / folds / preprocessing whose cross-validation
    finished (every fold scored), even if the final training on the whole dataset did not:
    mean and std of the per-fold metrics, computed like train.py (np.mean / np.std).
    """

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    same_setup = " and ".join(f"tags.{tag} = '{value}'" for tag, value in reference.items())
    candidates = client.search_runs(
        [experiment.experiment_id],
        f"attributes.run_name = '{name}' and {same_setup}",
        order_by=["attributes.start_time DESC"],
        max_results=20
    )

    for run in candidates:
        def history(metric):
            points = sorted(client.get_metric_history(run.info.run_id, metric), key=lambda m: m.step)
            return points

        folds = {metric: history(f"fold_{metric}") for metric in METRICS}

        if any(len(points) != n_folds for points in folds.values()):
            continue

        metrics = {}

        for metric, points in folds.items():
            values = [point.value for point in points]
            metrics[metric] = float(np.mean(values))
            metrics[f"{metric}_std"] = float(np.std(values))

        metrics["cv_time_s"] = (folds["macc_balanced"][-1].timestamp - run.info.start_time) / 1000

        return {
            "name": name,
            "run_id": run.info.run_id,
            "parent_id": run.data.tags.get("mlflow.parentRunId"),
            "metrics": metrics,
            "params": run.data.params,
            "fingerprints": {tag: run.data.tags[tag] for tag in ("data_sha", "folds_sha", "preprocessing_sha")},
            "fold_macc": [point.value for point in folds["macc_balanced"]],
            "train_loss": [],
            "oof": None
        }

    return None


# ---------------------------------------------------------------- table

def build_table(results: list[dict]):
    rows = []

    for result in results:
        display, family, _ = MODELS[result["name"]]
        row = {"model": display, "family": family}

        for metric in METRICS:
            row[metric] = result["metrics"][metric]
            row[f"{metric}_std"] = result["metrics"].get(f"{metric}_std", 0.0)

        row["cv_time_min"] = result["metrics"].get("cv_time_s", float("nan")) / 60
        rows.append(row)

    return pd.DataFrame(rows)


def table_markdown(table: pd.DataFrame):
    header = "| Rank | Model | Family | " + " | ".join(METRICS.values()) + " | CV time (min) |"
    lines = [header, "|---" * (len(METRICS) + 4) + "|"]

    for rank, row in enumerate(table.itertuples(), start=1):
        cells = [f"{getattr(row, m):.3f} ± {getattr(row, m + '_std'):.3f}" for m in METRICS]
        model = f"**{row.model}**" if rank == 1 else row.model
        lines.append(f"| {rank} | {model} | {row.family} | " + " | ".join(cells) + f" | {row.cv_time_min:.1f} |")

    return "\n".join(lines)


def plot_table(table: pd.DataFrame, path: Path):
    columns = ["Rank", "Model", "Family"] + [label.replace(" (", chr(10) + "(") for label in METRICS.values()]
    cells = [
        [str(rank), row.model, row.family] + [f"{getattr(row, m):.3f} ± {getattr(row, m + '_std'):.3f}" for m in METRICS]
        for rank, row in enumerate(table.itertuples(), start=1)
    ]

    figure, axes = plt.subplots(figsize=(17, 1.2 + 0.5 * len(cells)))
    axes.axis("off")

    chart = axes.table(cellText=cells, colLabels=columns, loc="center", cellLoc="center")
    chart.auto_set_font_size(False)
    chart.set_fontsize(10)
    chart.scale(1, 1.8)
    chart.auto_set_column_width(list(range(len(columns))))

    for (row, _), cell in chart.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_facecolor(SURFACE)

        if row == 0:
            cell.set_text_props(weight="bold", color=TEXT)
            cell.set_height(cell.get_height() * 1.6)
            cell.set_facecolor("#f1f0ec")
        elif row == 1:
            cell.set_text_props(weight="bold")   # best model

    axes.set_title("Heart-sound classification - 3-fold cross-validation (mean ± std)", pad=12)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


# ---------------------------------------------------------------- figures

def plot_metrics(results: list[dict], path: Path):
    """
    One panel per metric, same model order and colors in every panel.
    """

    shown = ["macc_balanced", "macc", "sensitivity", "specificity", "roc_auc"]
    names = [MODELS[r["name"]][0] for r in results][::-1]
    colors = [MODELS[r["name"]][2] for r in results][::-1]

    figure, axes = plt.subplots(1, len(shown), figsize=(18, 3.6), sharey=True)

    for ax, metric in zip(axes, shown):
        values = [r["metrics"][metric] for r in results][::-1]
        errors = [r["metrics"].get(f"{metric}_std", 0) for r in results][::-1]

        ax.barh(names, values, xerr=errors, color=colors, height=0.6,
                error_kw={"ecolor": TEXT_SECONDARY, "capsize": 3, "elinewidth": 1})

        # Label after the whisker so they never overlap
        for y, (value, error) in enumerate(zip(values, errors)):
            ax.text(value + error + 0.02, y, f"{value:.3f}", va="center", fontsize=9, color=TEXT)

        ax.set_xlim(0, 1.25)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_title(METRICS[metric])
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)

    figure.suptitle("Mean over the 3 folds (whiskers: std)", color=TEXT_SECONDARY, fontsize=10, y=0.02)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_confusion_matrices(results: list[dict], path: Path):
    with_oof = [r for r in results if r["oof"] is not None]

    if not with_oof:
        return False

    figure, axes = plt.subplots(1, len(with_oof), figsize=(3.4 * len(with_oof), 3.6))
    axes = np.atleast_1d(axes)

    for ax, result in zip(axes, with_oof):
        oof = result["oof"]
        predictions = (oof["probability_abnormal"] >= 0.5).astype(int)
        matrix = confusion_matrix(oof["label"], predictions, labels=[0, 1])
        rates = matrix / matrix.sum(axis=1, keepdims=True)

        ax.imshow(rates, cmap=SEQUENTIAL, vmin=0, vmax=1)

        for i in range(2):
            for j in range(2):
                color = "white" if rates[i, j] > 0.55 else TEXT
                ax.text(j, i, f"{matrix[i, j]}\n{rates[i, j]:.0%}", ha="center", va="center", color=color, fontsize=10)

        ax.set_xticks([0, 1], ["normal", "abnormal"])
        ax.set_yticks([0, 1], ["normal", "abnormal"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{MODELS[result['name']][0]}\nbalanced MAcc {result['metrics']['macc_balanced']:.3f}", fontsize=10)

        for spine in ax.spines.values():
            spine.set_visible(False)

    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)

    return True


def plot_roc(results: list[dict], path: Path):
    with_oof = [r for r in results if r["oof"] is not None]

    if not with_oof:
        return False

    figure, ax = plt.subplots(figsize=(6, 5.4))
    ax.plot([0, 1], [0, 1], linestyle="--", color=TEXT_SECONDARY, linewidth=1, label="Chance")

    for result in with_oof:
        display, _, color = MODELS[result["name"]]
        fpr, tpr, _ = roc_curve(result["oof"]["label"], result["oof"]["probability_abnormal"])

        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{display} (AUC {result['metrics']['roc_auc']:.3f})")

    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title("ROC curves - out-of-fold predictions")
    ax.grid(color=GRID, linewidth=0.8)
    ax.legend(loc="lower right", frameon=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)

    figure.savefig(path)
    plt.close(figure)

    return True


def plot_folds(results: list[dict], path: Path):
    figure, ax = plt.subplots(figsize=(7.5, 4))

    for x, result in enumerate(results):
        display, _, color = MODELS[result["name"]]
        values = result["fold_macc"]

        ax.scatter([x] * len(values), values, s=70, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.hlines(np.mean(values), x - 0.25, x + 0.25, color=TEXT, linewidth=2, zorder=4)

    ax.set_xticks(range(len(results)), [MODELS[r["name"]][0] for r in results])
    ax.set_ylabel("Balanced MAcc")
    ax.set_title("Balanced MAcc of each fold (dots) and mean (bar)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    figure.savefig(path)
    plt.close(figure)


def plot_sensitivity_specificity(results: list[dict], path: Path):
    """
    Screening trade-off: the ideal model is in the top-right corner.
    """

    figure, ax = plt.subplots(figsize=(6.5, 5.5))

    for result in results:
        display, _, color = MODELS[result["name"]]
        metrics = result["metrics"]

        ax.errorbar(metrics["specificity"], metrics["sensitivity"],
                    xerr=metrics.get("specificity_std", 0), yerr=metrics.get("sensitivity_std", 0),
                    fmt="o", color=color, markersize=10, markeredgecolor=SURFACE, markeredgewidth=2,
                    ecolor=color, elinewidth=1, capsize=3)
        # SVM sits next to XGBoost: its label goes below the point
        offset = (8, -14) if result["name"] == "svm" else (8, 8)
        ax.annotate(display, (metrics["specificity"], metrics["sensitivity"]),
                    xytext=offset, textcoords="offset points", fontsize=9)

    ax.set_xlim(0.4, 1)
    ax.set_ylim(0.4, 1)
    ax.set_xlabel("Specificity (normal hearts recognized)")
    ax.set_ylabel("Sensitivity (abnormal hearts detected)")
    ax.set_title("Sensitivity / specificity trade-off (mean ± std)")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    figure.savefig(path)
    plt.close(figure)


def plot_training_loss(results: list[dict], path: Path):
    with_loss = [r for r in results if r["train_loss"]]

    if not with_loss:
        return False

    figure, ax = plt.subplots(figsize=(7, 4))

    for result in with_loss:
        display, _, color = MODELS[result["name"]]
        epochs = range(1, len(result["train_loss"]) + 1)

        ax.plot(epochs, result["train_loss"], color=color, linewidth=2, marker="o", markersize=4, label=display)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted BCE loss")
    ax.set_title("CNN training loss (final model, whole dataset)")
    ax.grid(color=GRID, linewidth=0.8)
    ax.legend(frameon=False)

    figure.savefig(path)
    plt.close(figure)

    return True


# ---------------------------------------------------------------- report

def production_version(client: MlflowClient):
    try:
        return client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    except Exception:
        return None


def oof_counts(oof: pd.DataFrame, threshold: float = 0.5):
    predicted = (oof["probability_abnormal"] >= threshold).astype(int)
    labels = oof["label"]

    return {
        "tp": int(((predicted == 1) & (labels == 1)).sum()),
        "fn": int(((predicted == 0) & (labels == 1)).sum()),
        "fp": int(((predicted == 1) & (labels == 0)).sum()),
        "tn": int(((predicted == 0) & (labels == 0)).sum())
    }


def best_oof_threshold(oof: pd.DataFrame):
    """
    Threshold that maximizes the out-of-fold MAcc (for information only: chosen on the test predictions).
    """

    best = (0.5, 0.0)

    for threshold in np.arange(0.05, 0.96, 0.01):
        counts = oof_counts(oof, threshold)
        macc = (counts["tp"] / max(counts["tp"] + counts["fn"], 1) + counts["tn"] / max(counts["tn"] + counts["fp"], 1)) / 2

        if macc > best[1]:
            best = (float(threshold), macc)

    return best


def library_versions():
    import importlib.metadata as metadata

    versions = [f"Python {sys.version.split()[0]}"]

    for package in ("numpy", "scipy", "librosa", "scikit-learn", "xgboost", "torch", "mlflow"):
        try:
            versions.append(f"{package} {metadata.version(package)}")
        except metadata.PackageNotFoundError:
            pass

    return ", ".join(versions)


def source_section(results: list[dict]):
    """
    Specificity / sensitivity of every model in every recording source (out-of-fold).
    """

    results = [r for r in results if r["oof"] is not None]

    if not results or "source" not in results[0]["oof"].columns:
        return []

    sources = sorted(results[0]["oof"]["source"].unique())
    lines = [
        "## Recording sources",
        "",
        "The recordings come from 8 sources (file name prefix). A model that only recognizes the largest source "
        "(`e`, 2/3 of the normal recordings) can reach a good overall MAcc while flagging most normal hearts of "
        "the other sources as abnormal. Out-of-fold results per source:",
        ""
    ]

    for label, title in ((0, "Specificity (normal recordings classified normal)"),
                         (1, "Sensitivity (abnormal recordings classified abnormal)")):
        lines += [f"**{title}**", "",
                  "| Source | n | " + " | ".join(MODELS[r["name"]][0] for r in results) + " |",
                  "|---|---|" + "---|" * len(results)]

        for source in sources:
            cells = []
            for result in results:
                oof = result["oof"]
                subset = oof[(oof["source"] == source) & (oof["label"] == label)]
                correct = (subset["probability_abnormal"] >= 0.5) == bool(label)
                cells.append(f"{correct.mean():.2f}" if len(subset) else "-")
            n = int(((results[0]["oof"]["source"] == source) & (results[0]["oof"]["label"] == label)).sum())
            lines.append(f"| {source} | {n} | " + " | ".join(cells) + " |")

        lines.append("")

    return lines


def write_report(parent, results: list[dict], table: pd.DataFrame, figures: dict, production, pending=()):
    params = parent.data.params
    best = results[0]
    best_name = MODELS[best["name"]][0]

    if production is not None:
        production_text = f"version {production.version} ({MODELS.get(production.tags.get('model_type'), ('?',))[0]})"
    else:
        production_text = "none (run `python select_model.py --promote`)"

    total_cv_min = sum(r["metrics"].get("cv_time_s", 0) for r in results) / 60
    total_final_min = sum(r["metrics"].get("final_train_time_s", 0) for r in results) / 60
    runner_up = results[1]

    lines = [
        "# Heart-sound classification - model benchmark",
        "",
        f"Generated on {datetime.now():%Y-%m-%d %H:%M} from MLflow run `{parent.info.run_id}` "
        f"(experiment `{EXPERIMENT_NAME}`) by `benchmark/generate_report.py`.",
        "",
        "## Summary",
        "",
    ] + ([
        f"> **Partial report:** {', '.join(MODELS[name][0] for name in pending)} still training on the same folds, "
        "not included below. The report is regenerated with every model once the training ends.",
        ""
    ] if pending else []) + [
        f"- {len(results)} classifiers ({sum(MODELS[r['name']][1] == 'ML' for r in results)} ML, {sum(MODELS[r['name']][1] == 'DL' for r in results)} DL) were compared on the **whole dataset**: {params.get('n_recordings')} recordings "
        f"({params.get('audio_hours')} h of audio), with the same patient-grouped {params.get('n_folds')}-fold "
        "cross-validation, the same preprocessing and the same metric.",
        f"- **{best_name} wins** with a source-balanced MAcc of {best['metrics']['macc_balanced']:.3f} "
        f"± {best['metrics'].get('macc_balanced_std', 0):.3f} (MAcc {best['metrics']['macc']:.3f}, sensitivity "
        f"{best['metrics']['sensitivity']:.3f}, specificity {best['metrics']['specificity']:.3f}), "
        f"ahead of {MODELS[runner_up['name']][0]} ({runner_up['metrics']['macc_balanced']:.3f}).",
        "- The dataset mixes 8 recording sources (hospitals / stethoscopes) and one of them holds 2/3 of the normal "
        "recordings. A first benchmark showed that the models were partly recognizing that source instead of the "
        "heart sounds (see *Recording sources*). The models are therefore trained with every (source, label) group "
        "weighted equally, and ranked on the **source-balanced MAcc**.",
        f"- The model served by the audio-engine (retrained on **100% of the data** after cross-validation) comes from "
        f"the MLflow registry: `{MODEL_NAME}@{MODEL_ALIAS}` = {production_text}.",
        f"- Total compute: {total_cv_min:.0f} min of cross-validation + {total_final_min:.0f} min of final training "
        "(ML models on CPU, CNNs on GPU).",
        "",
        "## Protocol",
        "",
        f"- **Data:** {params.get('n_recordings')} PCG recordings, {params.get('n_patients')} patients, "
        f"{params.get('n_abnormal')} abnormal ({int(params.get('n_abnormal', 0)) / max(int(params.get('n_recordings', 1)), 1):.0%}).",
        f"- **Audio used:** {params.get('audio_hours')} h, every recording in full: "
        f"{params.get('n_windows')} windows of {params.get('window_s')} s (hop {params.get('window_hop_s')} s, "
        "last window aligned on the end of the recording, recordings shorter than 5 s zero-padded).",
        f"- **Preprocessing:** resampled to {params.get('sample_rate')} Hz, band-pass {params.get('bandpass_hz')} Hz, "
        f"each window standardized; {params.get('n_mfcc')} MFCCs on "
        f"{1000 * int(params.get('mfcc_win_length', 0)) // int(params.get('sample_rate', 1))} ms frames every "
        f"{1000 * int(params.get('mfcc_hop_length', 0)) // int(params.get('sample_rate', 1))} ms.",
        f"- **Evaluation:** {params.get('n_folds')}-fold cross-validation grouped by patient "
        "(each fold: ~66% train / ~34% test, a patient is never in both). The models learn on windows and "
        "are scored per recording (mean probability of its windows, threshold 0.5), like the audio-engine.",
        "- **Selection metric:** source-balanced MAcc = (sensitivity + specificity) / 2, the PhysioNet/CinC 2016 "
        "score, where sensitivity and specificity give the same weight to every recording source. Accuracy is "
        "misleading here: always answering \"normal\" already scores ~77%.",
        "- **Training:** every (source, label) group has the same total weight (sample weights for the ML models, "
        "weighted loss for the CNNs); the windows of a recording share its weight.",
        "",
        "| Model | Family | Input |",
        "|---|---|---|",
        "| Random Forest, SVM, XGBoost | ML | 62 features per window: mean + std of 13 MFCCs, their 13 deltas "
        "and 5 spectral descriptors |",
        "| 1D-CNN | DL | filtered window (10 000 samples) |",
        "| 2D-CNN | DL | log-mel spectrogram (32 mel bands × 251 frames), 3 double-conv blocks |",
        "",
        "## Results",
        "",
        table_markdown(table),
        "",
        f"**Best model: {best_name}** (balanced MAcc {best['metrics']['macc_balanced']:.3f} "
        f"± {best['metrics'].get('macc_balanced_std', 0):.3f}). "
        f"Registry `{MODEL_NAME}@{MODEL_ALIAS}`: {production_text}.",
        "",
        "![Table](benchmark_table.png)",
        "",
        "![Metrics](metrics_comparison.png)",
        "",
        "![Sensitivity / specificity](sensitivity_specificity.png)",
        "",
        "### Balanced MAcc per fold",
        "",
        "| Model | " + " | ".join(f"Fold {i + 1}" for i in range(len(best["fold_macc"]))) + " | Mean ± std |",
        "|---|" + "---|" * (len(best["fold_macc"]) + 1)
    ]

    for result in results:
        lines.append(f"| {MODELS[result['name']][0]} | " + " | ".join(f"{v:.3f}" for v in result["fold_macc"])
                     + f" | {result['metrics']['macc_balanced']:.3f} ± {result['metrics'].get('macc_balanced_std', 0):.3f} |")

    lines += ["", "![Stability across folds](folds_macc.png)", ""]
    lines += source_section(results)

    lines += [
        "## Errors (out-of-fold, threshold 0.5)",
        "",
        "Every recording counted once, scored by the fold model that never saw its patient.",
        "",
        "| Model | Abnormal detected (TP) | Abnormal missed (FN) | False alarms (FP) | Normal correct (TN) |",
        "|---|---|---|---|---|"
    ]

    for result in (r for r in results if r["oof"] is not None):
        counts = oof_counts(result["oof"])
        lines.append(f"| {MODELS[result['name']][0]} | {counts['tp']} | {counts['fn']} | {counts['fp']} | {counts['tn']} |")

    lines.append("")

    if figures.get("confusion"):
        lines += ["![Confusion matrices](confusion_matrices.png)", ""]

    if figures.get("roc"):
        lines += ["## ROC curves (out-of-fold)", "", "![ROC curves](roc_curves.png)", ""]

    lines += [
        "## Decision threshold",
        "",
        "All models are compared at the same threshold (0.5). The ROC-AUC measures the ranking quality "
        "independently of the threshold. The best out-of-fold threshold below is **for information only**: "
        "it is chosen on the test predictions, so its MAcc is optimistic and was not used for the selection.",
        "",
        "| Model | MAcc @ 0.5 | ROC-AUC | Best OOF threshold | MAcc @ best threshold (optimistic) |",
        "|---|---|---|---|---|"
    ]

    for result in (r for r in results if r["oof"] is not None):
        threshold, macc = best_oof_threshold(result["oof"])
        lines.append(f"| {MODELS[result['name']][0]} | {result['metrics']['macc']:.3f} | {result['metrics']['roc_auc']:.3f} "
                     f"| {threshold:.2f} | {macc:.3f} |")

    lines.append("")

    if figures.get("loss"):
        lines += ["## CNN training", "", "![Training loss](training_loss.png)", ""]

    lines += [
        "## Training cost",
        "",
        "| Model | Device | Cross-validation (3 fits) | Final training (all data) |",
        "|---|---|---|---|"
    ]

    for result in results:
        device = "CPU" if MODELS[result["name"]][1] == "ML" else "GPU (CUDA)"
        final_s = result["metrics"].get("final_train_time_s")
        lines.append(f"| {MODELS[result['name']][0]} | {device} | {result['metrics'].get('cv_time_s', 0) / 60:.1f} min "
                     f"| {f'{final_s / 60:.1f} min' if final_s is not None else '-'} |")

    lines += ["", "## Hyper-parameters", "", "| Model | Parameters | MLflow run |", "|---|---|---|"]

    for result in results:
        parameters = ", ".join(f"{k}={v}" for k, v in sorted(result["params"].items()))
        lines.append(f"| {MODELS[result['name']][0]} | {parameters} | `{result['run_id']}` |")

    lines += [
        "",
        "## Production model",
        "",
        f"- **Registry:** `{MODEL_NAME}@{MODEL_ALIAS}` = {production_text}.",
        f"- **Trained on:** all {params.get('n_recordings')} recordings ({params.get('n_windows')} windows), "
        f"after the cross-validation, with the hyper-parameters above.",
        "- **Inference:** the audio-engine applies the same preprocessing (`audio_processing.py`), scores each 5 s "
        "window and averages them; the recording is \"abnormal\" when the mean probability is ≥ 0.5.",
        f"- **Fingerprints** (identical for the 5 runs, so they are comparable): data `{best['fingerprints']['data_sha']}`, "
        f"folds `{best['fingerprints']['folds_sha']}`, preprocessing `{best['fingerprints']['preprocessing_sha']}`.",
        f"- **Software:** {library_versions()}.",
        "",
        "## Limitations",
        "",
        "- One dataset, no external test set: the scores are cross-validation estimates; the models were not "
        "validated on recordings from another hospital or stethoscope.",
        "- The decision threshold (0.5) and the hyper-parameters were not tuned; the CNNs in particular have a high "
        "ROC-AUC but an unstable sensitivity across folds at 0.5.",
        "- Labels are per recording (normal / abnormal); the models do not identify the type of pathology.",
        "- This is a screening aid, not a diagnosis.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "cd audio-engine",
        "python train.py ../ourdataset/ourdataset/train   # or ML / DL in 2 processes with --models",
        "python select_model.py --promote                  # registers the best model",
        "python benchmark/generate_report.py               # this report",
        "```",
        ""
    ]

    (RESULTS_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    client = MlflowClient()
    runs, reference = latest_comparable_runs(client)

    missing = [name for name in MODELS if name not in runs]

    parser = argparse.ArgumentParser(description="Benchmark report of the heart-sound models")
    parser.add_argument("--allow-missing", action="store_true", help="Report the models already trained")
    args = parser.parse_args()

    results = load_model_runs(client, runs)

    for name in list(missing):
        result = cv_results_from_folds(client, name, reference)

        if result is not None:
            results.append(result)
            missing.remove(name)

    if missing and not args.allow_missing:
        raise SystemExit(f"Not trained yet on the same data/folds/preprocessing: {', '.join(missing)}")

    results.sort(key=lambda r: r["metrics"]["macc_balanced"], reverse=True)

    # The protocol parameters are on the "comparison" parent run (same for every model)
    completed = next((r for r in results if r["oof"] is not None), None)
    if completed is None:
        raise SystemExit("No completed run with out-of-fold predictions is available")
    parent = client.get_run(completed["parent_id"])

    RESULTS_DIR.mkdir(exist_ok=True)

    table = build_table(results)
    table.round(4).to_csv(RESULTS_DIR / "benchmark_table.csv", index=False)
    (RESULTS_DIR / "benchmark_table.md").write_text(table_markdown(table) + "\n", encoding="utf-8")
    plot_table(table, RESULTS_DIR / "benchmark_table.png")

    plot_metrics(results, RESULTS_DIR / "metrics_comparison.png")
    plot_folds(results, RESULTS_DIR / "folds_macc.png")
    plot_sensitivity_specificity(results, RESULTS_DIR / "sensitivity_specificity.png")

    figures = {
        "confusion": plot_confusion_matrices(results, RESULTS_DIR / "confusion_matrices.png"),
        "roc": plot_roc(results, RESULTS_DIR / "roc_curves.png"),
        "loss": plot_training_loss(results, RESULTS_DIR / "training_loss.png")
    }

    write_report(parent, results, table, figures, production_version(client), missing)

    # Keep the report in MLflow, tagged with the runs it describes
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="benchmark-report"):
        mlflow.set_tags({**reference, **{f"run_{r['name']}": r["run_id"] for r in results}})
        mlflow.log_artifacts(str(RESULTS_DIR), "benchmark")

    print(table_markdown(table))
    print(f"\nReport: {RESULTS_DIR / 'report.md'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
