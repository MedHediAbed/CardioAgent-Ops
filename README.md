# CardioAgent-Ops
## LLM provider configuration

The default remains local Ollama. Set `OLLAMA_MODEL` to choose its model and
use `LLM_PROVIDER=ollama`; `llm-pull` downloads that model. `run.bat` starts the
local services on Windows and `run.bat logs` / `run.bat stop` manage them.
Set `USE_HOST_MLFLOW=1` in the shell before running it to explicitly reuse an
MLflow server on the host instead of starting the Compose MLflow service.

The orchestrator can also use Anthropic or an OpenAI-compatible API. To opt in,
copy `.env.example` to `.env` and set `LLM_PROVIDER`, `LLM_API_KEY`, and
`LLM_MODEL`; set `LLM_BASE_URL` for a compatible third-party endpoint. The
`.env` file is ignored by Git. External providers receive the prompts, including
the patient context and retrieved passages, so only send data you are authorized
to share. Choosing an external API does not implement the locally fine-tuned LLM
required by the project brief. The Windows launcher keeps the local Ollama
containers available even when an external provider is selected.

## Web interface

After starting the platform with `docker compose up --build -d`, open
http://localhost:3000 (or set `FRONTEND_PORT`). The interface sends WAV files
through the gateway and can request a clinical note with optional patient
context. The model prediction is available when the note is not requested;
if report generation fails, the prediction and an error are shown separately.
The System page checks registry readiness and orchestrator liveness; the latter
does not prove that the LLM and RAG are ready. WAV uploads are limited to
10 MiB and recordings to 5 minutes by default.

The report displays the analyst, cardiology recommendations, retrieved
citations and audit verdict. The MLflow production model, indexed documents and
Ollama model described below are required for the complete report.

## Orchestrated report and MLflow

The optional report path connects the gateway, audio engine, MLflow model
registry, agent orchestrator, RAG engine, Qdrant and Ollama. The gateway first
preprocesses the WAV, then obtains a probability from the MLflow `production`
model, and sends it with the patient context to the orchestrator. The
orchestrator retrieves ESC passages through the RAG service and logs inference
metadata to MLflow. It returns its analyst, cardiologist and audit outputs.
The pre-existing local SVM provides uncalibrated margins, so it is not used as
a substitute for the probability required by this report path.

Start Docker Desktop, then run `docker compose up --build -d`. Ollama's model
download can take time; check `docker compose logs -f llm-pull`. Put ESC
documents in `rag-engine/docs/` and run `curl.exe -X POST http://localhost:8003/ingest`.
The report also requires a compatible model registered in MLflow with the
`production` alias. For example, to train using the dataset mounted by Compose:

```powershell
docker compose run --rm audio-engine python train.py data/train
docker compose run --rm audio-engine python select_model.py --promote
curl.exe -X POST http://localhost:8002/model/reload
curl.exe -X POST http://localhost:8000/analyze_pcg -F "file=@audio-engine/test.wav" -F "patient=Adult with shortness of breath"
```

Training can take substantial time. The benchmark groups files by a filename
convention; verify patient identities independently before relying on its
patient-level split. No trained model or guideline PDFs are included in Git.
The benchmark uses 5-second overlapping windows, band-pass filtering and
source-balanced training; its model artifacts are not interchangeable with the
local 26-feature SVM. The registry serving path accepts models tagged with the
`v2-source-balanced` recipe. A previously trained artifact may require its exact
training library versions; the historical validation report is not evidence
that an artifact is installed in this checkout. To validate the registry and
audio HTTP path, run `python validate.py <dataset> --api http://localhost:8002`
in an environment with the benchmark dependencies installed.
Without a registered model the report request fails; it does not fabricate a
prediction. Audio-only and explicit `query` requests remain available as
described below. The report result appears under `report`; its audit must be
reviewed. Service startup and a downloaded LLM alone do not establish clinical
validity.

MLflow is at http://localhost:5000 and the orchestrator documentation at
http://localhost:8004/docs. MLflow storage is in `mlflow-server/mlflow-data/`.
Use `REPORT_TIMEOUT_SECONDS` to configure the gateway's report timeout.

Standalone Service 3/5 setup, contracts and remaining delivery checks:
[SERVICE_HANDOFF.md](SERVICE_HANDOFF.md).

An end-to-end containerized medical decision platform powered by microservices. Features audio signal processing (MLOps), a fine-tuned LLM, a RAG system, and an autonomous AI agent network, fully automated with CI/CD/CT pipelines.

## Connexion audio et RAG

L'API Gateway relie le moteur audio et le moteur RAG via HTTP sur le reseau
Docker `cardio-net`. `POST /analyze_pcg` transmet le fichier WAV a
`audio-engine /analyze`. Si le formulaire contient une question `query`,
l'API appelle ensuite `rag-engine /search` et renvoie les deux resultats.
Le RAG communique avec Qdrant pour retrouver les passages ESC.

Le moteur audio effectue le pretraitement et l'extraction MFCC; `/predict` permet
la prediction SVM lorsqu'un modele entraine est disponible. La gateway appelle
`/analyze` sans prediction pour le parcours audio et recherche facultative. Le
parcours de rapport avec `patient` utilise le modele MLflow et l'orchestrateur,
comme indique ci-dessus. La recherche RAG directe utilise la question fournie.

### Demarrage avec Docker

```powershell
docker compose up --build
```

L'interface Swagger est disponible sur http://localhost:8000/docs.
Les adresses internes sont configurees dans `docker-compose.yml` :

| Variable API | Docker | Valeur par defaut hors Docker |
|---|---|---|
| `AUDIO_ENGINE_URL` | `http://audio-engine:8000` | `http://localhost:8002` |
| `RAG_ENGINE_URL` | `http://rag-engine:8000` | `http://localhost:8003` |
| `SERVICE_TIMEOUT_SECONDS` | `120` | `120` |

### Preparer les documents RAG

Placer les recommandations ESC dans `rag-engine/docs/`, puis lancer
l'indexation lorsque les services sont disponibles :

```powershell
curl.exe -X POST http://localhost:8003/ingest
```

### Analyser un fichier

Audio seul (le RAG n'est pas appele) :

```powershell
curl.exe -X POST http://localhost:8000/analyze_pcg -F "file=@audio-engine/test.wav"
```

Audio et recherche documentaire :

```powershell
curl.exe -X POST http://localhost:8000/analyze_pcg -F "file=@audio-engine/test.wav" -F "query=Which examinations are recommended for a systolic murmur?" -F "top_k=4"
```

La reponse contient `audio_engine` (resultat du pretraitement) et `rag`
(`query` et `results`, avec texte, source, page et score). Sans question,
`rag` vaut `null`. Si aucun passage n'est indexe, `results` est vide.
Une question composee uniquement d'espaces est rejetee (400).
`top_k` doit etre compris entre 1 et 20 (sinon 422).

Si un service est inaccessible, l'API renvoie 503 ; s'il depasse le delai,
504 ; s'il renvoie une erreur ou une reponse invalide, 502.

### Tests d'integration de la Gateway

Installer les dependances des deux composants Python necessaires aux tests :

```powershell
python -m pip install -r api/requirements.txt -r audio-engine/requirements.txt
python -B -m unittest discover -s api -p "test_gateway.py" -v
```

Les tests verifient les transferts HTTP, les erreurs et le parcours du WAV
avec le vrai moteur de pretraitement. Le stockage vectoriel est simule pour
que cette verification ne necessite ni Docker ni telechargement de modele.
