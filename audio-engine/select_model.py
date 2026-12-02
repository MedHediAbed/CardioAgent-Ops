"""
Select the best heart-sound model and register it in the MLflow model registry:

    python select_model.py              # compare + register the best
    python select_model.py --promote    # ... and point the "production" alias to it

Compares the latest finished run of each of the 5 models (train.py child runs)
that share the same data, folds and preprocessing as the most recent run, so
models trained in different processes or on different machines are compared on
exactly the same recordings. All 5 models must be there.

The best mean MAcc over the 3 folds wins. --promote refuses to replace a
production model that scored better on the same folds (use --force to override).
"""
import argparse
import sys

import mlflow
from mlflow.tracking import MlflowClient

from heart_models import ALL_MODELS
from model_registry import MODEL_ALIAS, MODEL_NAME
from train import EXPERIMENT_NAME, SELECTION_METRIC, THRESHOLD


COMPARABILITY_TAGS = ("recipe", "data_sha", "folds_sha", "preprocessing_sha")


def latest_comparable_runs(client: MlflowClient):
    """
    {model name: run} - the latest run of each model on the same data / folds / preprocessing.
    """

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        raise SystemExit(f"No experiment '{EXPERIMENT_NAME}': run train.py first")

    # Most recent finished model run logged by the current train.py (older runs have no fingerprints)
    candidates = []

    for name in ALL_MODELS:
        candidates += client.search_runs(
            [experiment.experiment_id],
            f"attributes.status = 'FINISHED' and attributes.run_name = '{name}'",
            order_by=["attributes.start_time DESC"],
            max_results=20
        )

    candidates = [run for run in candidates if all(tag in run.data.tags for tag in COMPARABILITY_TAGS)]

    if not candidates:
        raise SystemExit("No finished model run with data/fold fingerprints: run train.py first")

    latest = max(candidates, key=lambda run: run.info.start_time)
    reference = {tag: latest.data.tags[tag] for tag in COMPARABILITY_TAGS}
    same_setup = " and ".join(f"tags.{tag} = '{value}'" for tag, value in reference.items())

    runs = {}

    for name in ALL_MODELS:
        found = client.search_runs(
            [experiment.experiment_id],
            f"attributes.status = 'FINISHED' and attributes.run_name = '{name}' and {same_setup}",
            order_by=["attributes.start_time DESC"],
            max_results=1
        )

        if found:
            runs[name] = found[0]

    return runs, reference


def select(promote: bool, force: bool, allow_missing: bool = False):
    client = MlflowClient()
    runs, reference = latest_comparable_runs(client)

    missing = [name for name in ALL_MODELS if name not in runs]

    if missing and allow_missing:
        print(f"Not trained yet, left out of the selection: {', '.join(missing)}")
    elif missing:
        raise SystemExit(f"Not trained yet on this data/folds/preprocessing ({reference['folds_sha']}): "
                         f"{', '.join(missing)}. Run train.py --models {' '.join(missing)}")

    ranking = sorted(runs.items(), key=lambda item: item[1].data.metrics[SELECTION_METRIC], reverse=True)

    for name, run in ranking:
        metrics = run.data.metrics
        print(f"  {name:14s} {SELECTION_METRIC}={metrics[SELECTION_METRIC]:.4f} ± {metrics[SELECTION_METRIC + '_std']:.4f}"
              f"  auc={metrics['roc_auc']:.4f}  run {run.info.run_id}")

    best_name, best_run = ranking[0]
    best_score = best_run.data.metrics[SELECTION_METRIC]

    # Register once per run
    existing = client.search_model_versions(f"name = '{MODEL_NAME}' and run_id = '{best_run.info.run_id}'")

    if existing:
        model_version = existing[0]
        print(f"Best: {best_name} - already registered as version {model_version.version}")
    else:
        model_version = mlflow.register_model(
            best_run.data.tags["model_uri"],
            MODEL_NAME,
            tags={
                "model_type": best_name,
                SELECTION_METRIC: f"{best_score:.4f}",
                "threshold": str(THRESHOLD),
                **reference
            }
        )
        print(f"Best: {best_name} - registered '{MODEL_NAME}' version {model_version.version}")

    if not promote:
        return

    try:
        current = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    except Exception:
        current = None

    if current is not None and current.version != model_version.version and not force:
        same_folds = current.tags.get("folds_sha") == reference["folds_sha"]
        current_score = float(current.tags.get(SELECTION_METRIC, "nan"))

        if same_folds and current_score >= best_score:
            raise SystemExit(f"'{MODEL_ALIAS}' (version {current.version}, {SELECTION_METRIC}={current_score:.4f}) "
                             f"is at least as good on the same folds: not replaced (--force to override)")

    client.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, model_version.version)
    print(f"Alias '{MODEL_ALIAS}' -> version {model_version.version}. "
          "Reload the audio-engine: curl -X POST http://localhost:8002/model/reload")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Register the best heart-sound model")
    parser.add_argument("--promote", action="store_true", help=f"Point the '{MODEL_ALIAS}' alias to the best model")
    parser.add_argument("--force", action="store_true", help="Promote even if the current production model scored better")
    parser.add_argument("--allow-missing", action="store_true",
                        help="Select among the models already trained (e.g. while a CNN is still training)")
    args = parser.parse_args()

    select(args.promote, args.force, args.allow_missing)
