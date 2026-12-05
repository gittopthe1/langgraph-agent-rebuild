@echo off
chcp 65001 >nul
setlocal
set "ROOT=%~dp0.."
if not defined OLLAMA_DIR set "OLLAMA_DIR=%LOCALAPPDATA%\Programs\Ollama"
if not defined OLLAMA_MODELS set "OLLAMA_MODELS=%OLLAMA_DIR%\models"
set "OLLAMA_BASE_URL=http://127.0.0.1:11434"
set "AGENT_LLM_BACKEND=ollama"
set "AGENT_LLM_MODEL=qwen2.5:3b"
if not "%~1"=="" set "AGENT_LLM_MODEL=%~1"

netstat -ano | findstr ":8000" | findstr "LISTENING" >nul
if not errorlevel 1 (
  echo [ERROR] Port 8000 is already in use. Stop the other console first.
  pause
  exit /b 1
)

netstat -ano | findstr ":11434" | findstr "LISTENING" >nul
if errorlevel 1 (
  if not exist "%OLLAMA_DIR%\ollama.exe" (
    echo [ERROR] Ollama not found at %OLLAMA_DIR%\ollama.exe
    echo Set OLLAMA_DIR to your Ollama install directory and retry.
    pause
    exit /b 1
  )
  echo Starting Ollama server...
  start "Ollama Server" cmd /c "set OLLAMA_MODELS=%OLLAMA_MODELS% && cd /d %OLLAMA_DIR% && ollama.exe serve"
  timeout /t 4 >nul
) else (
  echo Ollama is already running on 11434.
)

cd /d "%ROOT%"
echo Starting Agent Console with model %AGENT_LLM_MODEL% ...
start "" /min cmd /c "timeout /t 3 >nul & start http://127.0.0.1:8000/"
python -m uvicorn agent_system.api:app --host 127.0.0.1 --port 8000
pause
