@echo off
REM ======================================================================
REM  CardioAgent-Ops - run the whole platform locally with Docker
REM    run.bat          start everything (builds what changed), open the UI
REM    run.bat stop     stop the containers
REM    run.bat logs     follow the logs
REM  Needs: Docker Desktop; .env is optional for the default local Ollama.
REM ======================================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0"

if "%API_PORT%"=="" set API_PORT=8000
if "%RAG_PORT%"=="" set RAG_PORT=8003
if "%AUDIO_PORT%"=="" set AUDIO_PORT=8002
if "%FRONTEND_PORT%"=="" set FRONTEND_PORT=3000

set FILES=-f docker-compose.yml
set SERVICES=llm llm-pull vector-db rag-engine audio-engine agent-orchestrator api-gateway frontend

REM ---- 1. Docker running?
docker info >nul 2>&1
if not errorlevel 1 goto docker_ok
echo [1/6] Starting Docker Desktop...
start "" "C:\Program Files\Docker\Docker\Docker Desktop.exe"
set /a ATTEMPTS=0
:wait_docker
ping -n 4 127.0.0.1 >nul
docker info >nul 2>&1
if not errorlevel 1 goto docker_ok
set /a ATTEMPTS+=1
if !ATTEMPTS! LSS 100 goto wait_docker
echo Docker did not start. Check Docker Desktop and try again.
exit /b 1
:docker_ok
echo [1/6] Docker is running.

REM ---- 2. Use host MLflow only when explicitly requested.
set HOST_MLFLOW=0
if "%USE_HOST_MLFLOW%"=="1" set HOST_MLFLOW=1
if "%HOST_MLFLOW%"=="1" (
    curl -fs -o nul -m 3 http://127.0.0.1:5000/health
    if errorlevel 1 (
        echo Host MLflow was requested but is not responding on port 5000.
        exit /b 1
    )
    echo [2/6] MLflow: using the server already running on this PC, http://localhost:5000
    set FILES=!FILES! -f local-run\docker-compose.host-mlflow.yml
) else (
    echo [2/6] MLflow: mlflow container.
    set SERVICES=mlflow !SERVICES!
)

if /i "%1"=="stop" (
    docker compose %FILES% stop
    exit /b
)
if /i "%1"=="logs" (
    docker compose %FILES% logs -f --tail 50
    exit /b
)

REM ---- 3. LLM key
findstr /r /c:"^LLM_API_KEY=..*" .env >nul 2>&1
if errorlevel 1 (
    echo [3/6] No LLM_API_KEY in .env. This is normal for local Ollama.
) else (
    echo [3/6] LLM settings found in .env.
)

REM ---- 4. Build what changed and start (no dependency on the mlflow container when reusing the PC one)
echo [4/6] Building and starting: %SERVICES%
docker compose %FILES% up -d --build --no-deps %SERVICES%
if errorlevel 1 (
    echo Docker compose failed - see the messages above.
    exit /b 1
)

REM ---- 5. Wait for the services
echo [5/6] Waiting for the services...
set /a ATTEMPTS=0
:wait_gateway
ping -n 4 127.0.0.1 >nul
curl -s -o nul -m 3 http://127.0.0.1:%API_PORT%/health
if not errorlevel 1 goto gateway_ready
set /a ATTEMPTS+=1
if !ATTEMPTS! LSS 100 goto wait_gateway
echo Gateway did not become ready. Run run.bat logs for details.
exit /b 1

:gateway_ready
set /a ATTEMPTS=0
:wait_rag
curl -s -m 5 http://127.0.0.1:%RAG_PORT%/health > "%TEMP%\cardio_rag.json" 2>nul
findstr /c:"indexed_chunks" "%TEMP%\cardio_rag.json" >nul
if errorlevel 1 (
    ping -n 4 127.0.0.1 >nul
    set /a ATTEMPTS+=1
    if !ATTEMPTS! LSS 100 goto wait_rag
    echo RAG did not become ready. Run run.bat logs for details.
    exit /b 1
)

REM First start: index the ESC guidelines (a few minutes, once - kept in the qdrant volume)
findstr /c:"\"indexed_chunks\":0" "%TEMP%\cardio_rag.json" >nul
if not errorlevel 1 (
    echo        Indexing the ESC guidelines, first start only...
    curl -s -m 1800 -X POST http://127.0.0.1:%RAG_PORT%/ingest >nul
)

REM The audio-engine loads the production model from MLflow
curl -s -m 300 -X POST http://127.0.0.1:%AUDIO_PORT%/model/reload >nul

REM ---- 6. Ready
echo [6/6] Services started. A compatible model and indexed ESC documents are required for reports.
echo.
echo    Web UI          http://localhost:%FRONTEND_PORT%
echo    API gateway     http://localhost:%API_PORT%/docs
echo    MLflow          http://localhost:5000
echo    Stop            run.bat stop
echo.
start "" http://localhost:%FRONTEND_PORT%
endlocal
