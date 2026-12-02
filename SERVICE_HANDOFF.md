# Standalone Service 3 and Service 5 handoff

This handoff covers audio-engine and api. Docker, deployment and additional service
connections belong to the integrator. Use this nested repository, not the older
api/audio-engine copies in its parent directory.

## Service 3

See [audio-engine/README.md](audio-engine/README.md) for dataset layout, training,
ONNX/MLflow checks, environment variables, endpoints and error codes.

Preprocessing can run without a trained model. Classification requires a genuine
trained artifact; test fixtures are temporary synthetic signals and are never
installed into audio-engine/models.

The integrator can choose /predict for classification only or
/analyze?include_prediction=true for preprocessing features plus classification.
The default /analyze remains preprocessing-only. /health checks liveness; /ready
checks inference availability. Check both where classification is required.

## Service 5

From api, run:

```powershell
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

GET /health, /docs and /openapi.json require no downstream service.
POST /analyze_pcg accepts a multipart WAV file and optional query and top_k fields.
Its existing downstream destinations are preserved for the integrator to wire:

| Variable | Default |
|---|---|
| AUDIO_ENGINE_URL | http://localhost:8002 |
| RAG_ENGINE_URL | http://localhost:8003 |
| SERVICE_TIMEOUT_SECONDS | 120 |
| MAX_UPLOAD_BYTES | 10485760 |
| SERVICE_TRUST_ENV | false |

SERVICE_TRUST_ENV=false prevents workstation HTTP/SOCKS proxy configuration from
breaking internal requests. Set it true only when your deployment needs those
environment proxy settings.

The existing gateway calls /analyze. It does not yet request classification or call
the orchestrator/LLM. Routing those requests is the integrator's task. An absent
downstream service results in 503; the gateway does not fabricate a result.

Response: status, filename, size_bytes, message, audio_engine, rag. Core audio
summary fields are validated against the service contract. RAG results retain the
existing contract; the final clinical report schema remains the integrator's task.

Upload validation checks extension, nonempty content, byte limit and WAV container
signature. Full waveform decoding happens in Service 3. Invalid upload: 400;
oversize: 413; missing field/invalid top_k: 422. Upstream HTTP/invalid response: 502;
unavailable: 503; timeout: 504. top_k must be 1..20 and query cannot be blank.

## Tests and CI

From the repository root:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest --cov=audio-engine --cov=api --cov-report=term-missing
```

The service-tests GitHub Actions workflow installs full dependencies on Python 3.12,
runs tests, enforces coverage and uploads reports. ONNX and MLflow availability are
mandatory in that workflow. It performs no Docker build or deployment. A workflow
file is not proof of a successful remote run; inspect Actions after pushing.

Gateway tests mock external responses. One existing test exercises real audio
preprocessing through in-process ASGI routes while mocking the RAG processing
boundary. The audio suite also starts a temporary Uvicorn server and exercises real
HTTP classification using a temporary synthetic SVM. None of these tests establish
real clinical accuracy or deployed cross-service networking.

## Supplied dataset and first trained model (2026-12-02)

- The supplied `ourdataset (1).zip` was extracted into `datasets/ourdataset` without
  modifying the original archive. There are 2,926 normal and 791 abnormal WAVs.
  Header checks passed for all 3,717 files; no byte-identical duplicates were found.
- The saved SVM is `audio-engine/models/svm_model.joblib`; `metrics.json` records
  the exact split, dataset fingerprint, parameters and evaluation results.
- Training used 2,973 recordings, with 744 held out. This is a recording-level
  split: no patient manifest was supplied, so patient independence is unverified.
- Held-out accuracy: 67.34%; abnormal recall: 98.73%; abnormal precision: 39.29%;
  F1: 56.22%. Confusion matrix [normal, abnormal]: [[345, 241], [2, 156]].
  The recall-focused selection produces many false positives; these are baseline
  results, not evidence of clinical readiness. No holdout-based retuning was done.
- Use `SVM_BACKEND=joblib` with this artifact. ONNX remains the code default, so
  setting the backend explicitly is necessary until a validated ONNX artifact exists.
- `verification.json` records reload/HTTP checks. `training_environment.json` and
  `requirements-joblib.txt` record the environment used for this model. Use matching
  package versions when loading a scikit-learn artifact; cross-version compatibility
  has not been validated.
- Datasets and model artifacts are Git-ignored. Transfer the models directory
  separately when handing over the service; a source checkout alone excludes it.

## Outstanding delivery evidence

- A patient-level evaluation and reduction of false positives remain outstanding.
- ONNX/MLflow execution and pytest/coverage require dependencies that could not be
  installed in the restricted development session (pypi.org was blocked).
- Algorithm scope beyond SVM is awaiting clarification from the project owner.
- Docker, deployment and new cross-service links are outside this change.
