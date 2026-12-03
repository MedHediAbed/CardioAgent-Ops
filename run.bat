@echo off
REM ======================================================================
REM  CardioAgent-Ops - run the whole platform locally with Docker
REM    run.bat          start everything (builds what changed), open the UI
REM    run.bat stop     stop the containers
REM    run.bat logs     follow the logs
REM  Needs: Docker Desktop, .env with the LLM settings (LLM_API_KEY...)
REM ======================================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0"

REM Port 8000 is taken by Splunk on this PC: gateway on 8010
if "%API_PORT%"=="" set API_PORT=8010

set FILES=-f docker-compose.yml
set SERVICES=vector-db rag-engine audio-engine agent-orchestrator api-gateway frontend

REM ---- 1. Docker running?
docker info >nul 2>&1
if not errorlevel 1 goto docker_ok
echo [1/6] Starting Docker Desktop...
start "" "C:\Program Files\Docker\Docker\Docker Desktop.exe"
:wait_docker
ping -n 4 127.0.0.1 >nul
docker info >nul 2>&1
if errorlevel 1 goto wait_docker
:docker_ok
echo [1/6] Docker is running.

REM ---- 2. MLflow: the mlflow container, unless an MLflow server already runs on the PC itself
REM      (e.g. started for a training) - then the containers use that one
set HOST_MLFLOW=0
docker ps -q --filter "name=cardioagent-ops-team-mlflow-1" --filter "status=running" | findstr . >nul
if not errorlevel 1 goto mlflow_container
curl -s -o nul -m 3 http://127.0.0.1:5000/health
if not errorlevel 1 set HOST_MLFLOW=1
:mlflow_container
if "%HOST_MLFLOW%"=="1" (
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
    echo [3/6] WARNING: no LLM_API_KEY in .env - the prediction works, the clinical note will not.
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
:wait_gateway
ping -n 4 127.0.0.1 >nul
curl -s -o nul -m 3 http://127.0.0.1:%API_PORT%/health
if errorlevel 1 goto wait_gateway

:wait_rag
curl -s -m 5 http://127.0.0.1:8003/health > "%TEMP%\cardio_rag.json" 2>nul
findstr /c:"indexed_chunks" "%TEMP%\cardio_rag.json" >nul
if errorlevel 1 (
    ping -n 4 127.0.0.1 >nul
    goto wait_rag
)

REM First start: index the ESC guidelines (a few minutes, once - kept in the qdrant volume)
findstr /c:"\"indexed_chunks\":0" "%TEMP%\cardio_rag.json" >nul
if not errorlevel 1 (
    echo        Indexing the ESC guidelines, first start only...
    curl -s -m 1800 -X POST http://127.0.0.1:8003/ingest >nul
)

REM The audio-engine loads the production model from MLflow
curl -s -m 300 -X POST http://127.0.0.1:8002/model/reload >nul

REM ---- 6. Ready
echo [6/6] Ready.
echo.
echo    Web UI          http://localhost:3000
echo    API gateway     http://localhost:%API_PORT%/docs
echo    MLflow          http://localhost:5000
echo    Stop            run.bat stop
echo.
start "" http://localhost:3000
endlocal
