# CardioAgent-Ops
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
encore `/analyze` sans prediction. Le raccordement de la classification et la
generation d'un rapport par LLM restent a realiser par l'integrateur.
La recherche RAG utilise donc la question fournie par l'utilisateur.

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
