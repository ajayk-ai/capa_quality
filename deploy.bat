@echo off
setlocal enabledelayedexpansion
REM Deploy/run CAPA Quality on this machine.
REM Copy this whole project folder to the target machine and run this script.
REM Usage:
REM   deploy.bat            -> start the web UI  (host/port from .env: APP_HOST / APP_PORT)
REM   deploy.bat cli        -> run the offline Stage-1 report (no LLM, no network)
REM Host/IP and port are read from .env (APP_HOST / APP_PORT) - edit .env
REM per machine, this script never needs to change.

cd /d "%~dp0"

REM --- 0. Which mode? -------------------------------------------------------
set "MODE=%~1"

REM --- 1. Make sure uv is installed -------------------------------------
where uv >nul 2>nul
if errorlevel 1 (
    echo [ERROR] "uv" was not found on PATH.
    echo Install it first: https://docs.astral.sh/uv/getting-started/installation/
    echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    pause
    exit /b 1
)

REM --- 2. Make sure .env exists -------------------------------------------
if not exist ".env" (
    if exist ".env.example" (
        copy /y ".env.example" ".env" >nul
        echo [INFO] Created .env from .env.example - edit it and set GEMINI_API_KEY,
        echo        then re-run this script.
        pause
        exit /b 1
    ) else (
        echo [ERROR] No .env or .env.example found.
        pause
        exit /b 1
    )
)

REM --- 3. Install dependencies ---------------------------------------------
echo [INFO] Syncing dependencies...
uv sync
if errorlevel 1 (
    echo [ERROR] "uv sync" failed.
    pause
    exit /b 1
)

REM --- 4. CLI mode: offline Stage-1 duplicate report ------------------------
if /i "%MODE%"=="cli" (
    echo [INFO] Running offline Stage-1 duplicate report...
    uv run capa-quality-cli
    exit /b %errorlevel%
)

REM --- 5. App mode: read APP_HOST / APP_PORT / GEMINI_API_KEY from .env ----
set "APP_HOST="
set "APP_PORT="
set "GEMINI_API_KEY="
for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
    set "_key=%%A"
    if not "!_key:~0,1!"=="#" (
        if "%%A"=="APP_HOST" set "APP_HOST=%%B"
        if "%%A"=="APP_PORT" set "APP_PORT=%%B"
        if "%%A"=="GEMINI_API_KEY" set "GEMINI_API_KEY=%%B"
    )
)

if "%APP_HOST%"=="" set "APP_HOST=0.0.0.0"
if "%APP_PORT%"=="" set "APP_PORT=8501"

if "%GEMINI_API_KEY%"=="" (
    echo [WARN] GEMINI_API_KEY is empty in .env - the app will run but
    echo        standardization calls to Gemini will fail until it is set.
)

REM --- 6. Launch Streamlit bound to the configured host/port ---------------
echo [INFO] Starting app on %APP_HOST%:%APP_PORT% ...
uv run streamlit run ui/app.py --server.address=%APP_HOST% --server.port=%APP_PORT% --server.headless true

endlocal