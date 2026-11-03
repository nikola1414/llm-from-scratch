@echo off
REM Portable coding model launcher (Windows). Runs from the USB stick, no install, no admin.
REM   code.bat            interactive terminal chat
REM   code.bat server     local web UI at http://127.0.0.1:%PORT%
REM   code.bat "prompt"   one-shot: answer the prompt and exit
setlocal enabledelayedexpansion
cd /d "%~dp0"

REM --- load config.env (KEY=VALUE lines, ignore comments) ---
for /f "usebackq tokens=1,* delims==" %%A in ("config.env") do (
  set "line=%%A"
  if not "!line:~0,1!"=="#" if not "%%A"=="" set "%%A=%%B"
)

set "BIN=%~dp0bin"
set "CLI=%BIN%\llama-cli.exe"
set "SRV=%BIN%\llama-server.exe"
set "MODEL_PATH=%~dp0models\%MODEL%"

if not exist "%CLI%" ( echo error: %CLI% not found. See portable\README.md step 1 ^(unzip llama.cpp into portable\bin\^). & exit /b 1 )
if not exist "%MODEL_PATH%" ( echo error: model not found: %MODEL_PATH%. See portable\models.txt for the download command. & exit /b 1 )

set "THREAD_ARG="
if not "%THREADS%"=="0" set "THREAD_ARG=--threads %THREADS%"
set "COMMON=--model "%MODEL_PATH%" --gpu-layers %GPU_LAYERS% --ctx-size %CONTEXT% --temp %TEMPERATURE% --top-p %TOP_P% %THREAD_ARG%"

if /i "%~1"=="server" (
  echo Serving %MODEL% on http://127.0.0.1:%PORT%  ^(Ctrl-C to stop^)
  "%SRV%" %COMMON% --host 127.0.0.1 --port %PORT%
) else if not "%~1"=="" (
  "%CLI%" %COMMON% --no-display-prompt -no-cnv --prompt "%*"
) else (
  echo Qwen2.5-Coder ^(%MODEL%^) - type your question, Ctrl-C to quit.
  "%CLI%" %COMMON% --conversation --system-prompt "You are a concise, expert coding assistant. Give correct, runnable code and explain only what matters."
)
endlocal
