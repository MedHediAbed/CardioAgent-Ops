# Audio engine: standalone SVM service

Use the nested CardioAgent-Ops repository containing docker-compose.yml.
Python 3.12 is the CI target. Docker and cross-service wiring are owned by the integrator.

## Installation and testing

From the repository root, in an activated virtual environment:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest --cov=audio-engine --cov=api --cov-report=term-missing
```

Runtime dependencies are in audio-engine/requirements.txt.
Training/export/tracking dependencies are in audio-engine/requirements-training.txt.
The root development requirements include both services and all test dependencies.

When pytest is unavailable, the standard-library test runner can run the existing suites:

```powershell
python -B -m unittest discover -s audio-engine -p test_svm.py -v
python -B -m unittest discover -s api -p test_gateway.py -v
python -B audio-engine/test_audio_processing.py
```

Tests generate temporary synthetic recordings and artifacts. They do not produce a
deployment model or demonstrate performance on real heart recordings. ONNX and MLflow
tests skip if dependencies are absent locally; CI sets REQUIRE_OPTIONAL_ML=1 to make
missing dependencies fail. CI also collects coverage and requires 80%.

## Training data

Provide real labeled WAV recordings:

```text
dataset/
  train/
    normal/*.wav
    abnormal/*.wav
```

The path can also point directly to the directory containing normal/ and abnormal/.
The loader rejects byte-identical duplicate files before splitting. Invalid audio fails
with the offending file path. No dataset downloads or synthetic fallback are performed.

Supply patient metadata whenever multiple recordings can belong to one patient:

```csv
path,patient_id
normal/recording1.wav,patient001
abnormal/recording2.wav,patient002
```

Paths are relative to train/. Every recording needs an ID. Patient groups stay separate
across both holdout and cross-validation. Without this CSV, the split is by recording
and cannot establish patient-independent performance.

## Features and training

The shared preprocessing validates WAV content, converts to mono/2000 Hz, normalizes
by peak amplitude, pads/trims to five seconds, and computes 13 MFCCs. Their temporal
means and standard deviations form 26 float32 features. WAVs must be nonempty,
finite, at most 300 seconds and at most eight channels. MFCC defaults are preserved.

Training uses StandardScaler inside the CV pipeline with balanced RBF SVC.
C=[0.1,1,10,100], gamma=[scale,0.001,0.01,0.1]. Selection maximizes abnormal recall.
Normal=0 and abnormal=1. An approximately 80/20 holdout is kept out of tuning.
Metrics include accuracy, precision, recall, F1, confusion matrix and CV results.

From audio-engine:

```powershell
python -m training.train_svm --dataset-dir C:/data/heart-audio --patient-csv C:/data/patients.csv --require-onnx --require-mlflow --registered-model-name CardioAgent-SVM
```

Replace the example paths with your actual data. Options:

- --output-dir: a fresh artifact directory; existing models/reports are never overwritten.
- --tracking-uri: MLflow destination; otherwise MLFLOW_TRACKING_URI or sqlite:///mlflow.db.
- --registered-model-name: optional MLflow model registration/versioning.
- --no-mlflow: explicitly disable tracking.
- --require-onnx / --require-mlflow: return exit code 2 if a required stage fails.
  Local training artifacts remain available for inspection.

Outputs are svm_model.joblib (scaler plus classifier), svm_model.onnx when validated,
and metrics.json with split files, dataset fingerprint, package versions, evaluation
and export/tracking status. Check these statuses; a Joblib file alone does not prove
ONNX export or MLflow logging succeeded.

ONNX export checks structure and label agreement against sklearn on the extracted
dataset vectors before publishing. This is conversion parity, not an independent
assessment of prediction quality. MLflow records metrics, parameters, reports,
artifacts and an input signature; optional registration creates a model version.
The tracking server itself is outside this service.

## Run standalone

From audio-engine:

```powershell
python -m uvicorn main:app --host 127.0.0.1 --port 8002
```

Configuration:

| Variable | Default | Purpose |
|---|---|---|
| SVM_BACKEND | onnx | onnx or joblib; no silent fallback |
| SVM_MODEL_DIR | audio-engine/models | Directory containing the trained artifact |
| MAX_UPLOAD_BYTES | 10485760 | Maximum accepted WAV file bytes |
| NUMBA_CACHE_DIR | system temporary directory/cardioagent-numba | Writable compilation cache |

Load only trusted Joblib artifacts. Model objects are cached and refreshed when their
file timestamp or size changes.

## API contract

- GET /health: liveness, independent of model availability.
- GET /ready: loads/exercises configured inference; 200 when usable, otherwise 503.
  This verifies technical availability, not model accuracy.
- GET /docs and /openapi.json: Swagger and response schemas.
- POST /analyze: multipart file; returns sample_rate=2000, signal_length=10000,
  mfcc_shape=[13,20], a 26-element feature_vector, prediction=null and classification=null.
- POST /analyze?include_prediction=true: adds prediction and a typed classification
  object; returns 503 when inference is unavailable.
- POST /predict: multipart file; requires a usable trained model.

Prediction fields: status, filename, predicted_class, prediction, model_name,
backend, scores, score_type. SVM scores are uncalibrated margins, not probabilities.

```powershell
curl.exe -F file=@test.wav http://127.0.0.1:8002/analyze
curl.exe -F file=@test.wav "http://127.0.0.1:8002/analyze?include_prediction=true"
curl.exe -F file=@test.wav http://127.0.0.1:8002/predict
```

Errors: 400 invalid/empty WAV, 413 oversized upload, 422 missing required field or
invalid query parameter, 503 unavailable/incompatible model. CPU preprocessing and
inference run in a worker thread. Upload processing uses an in-memory buffer.

Compatibility changes: /analyze now returns null instead of the old prediction
placeholder, adds feature_vector/classification, and returns 400 for malformed WAVs
instead of 500. Existing preprocessing summary fields remain present.
