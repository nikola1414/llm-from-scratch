#!/usr/bin/env bash
# Portable coding model launcher (Linux / macOS). Runs from wherever the USB stick is
# mounted, no installation and no admin rights needed.
#
#   ./code.sh            interactive terminal chat
#   ./code.sh server     local web UI at http://127.0.0.1:$PORT
#   ./code.sh "prompt"   one-shot: answer the prompt and exit
#
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
set -a; . ./config.env; set +a

# Find the llama.cpp binaries next to this script (bin/ holds the ones you unzipped).
BIN="$HERE/bin"
case "$(uname -s)" in
  Darwin) EXT="" ;;
  *)      EXT="" ;;
esac
CLI="$BIN/llama-cli${EXT}"
SRV="$BIN/llama-server${EXT}"
MODEL_PATH="$HERE/models/$MODEL"

[ -x "$CLI" ] || { echo "error: $CLI not found. See portable/README.md step 1 (unzip llama.cpp into portable/bin/)."; exit 1; }
[ -f "$MODEL_PATH" ] || { echo "error: model not found: $MODEL_PATH. See portable/models.txt for the download command."; exit 1; }

THREAD_ARG=(); [ "${THREADS:-0}" != "0" ] && THREAD_ARG=(--threads "$THREADS")

common=(--model "$MODEL_PATH" --gpu-layers "$GPU_LAYERS" --ctx-size "$CONTEXT"
        --temp "$TEMPERATURE" --top-p "$TOP_P" "${THREAD_ARG[@]}")

if [ "${1:-}" = "server" ]; then
  echo "Serving $MODEL on http://127.0.0.1:$PORT  (Ctrl-C to stop)"
  exec "$SRV" "${common[@]}" --host 127.0.0.1 --port "$PORT"
elif [ "$#" -gt 0 ]; then
  exec "$CLI" "${common[@]}" --no-display-prompt -no-cnv --prompt "$*"
else
  echo "Qwen2.5-Coder ($MODEL) — type your question, Ctrl-C to quit."
  exec "$CLI" "${common[@]}" --conversation \
       --system-prompt "You are a concise, expert coding assistant. Give correct, runnable code and explain only what matters."
fi
