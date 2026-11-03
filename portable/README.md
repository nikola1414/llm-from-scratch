# Portable coding model (USB stick)

A local, offline coding assistant you run from a USB stick in a terminal — no installation,
no admin rights. It uses [llama.cpp](https://github.com/ggml-org/llama.cpp) (a single
self-contained binary) to run **Qwen2.5-Coder-Instruct**, one of the strongest small open
coding models.

Tuned for: Ryzen 5 (7th-gen mobile), 16 GB RAM, RTX 4050 Laptop (6 GB VRAM).

## What's here

```
portable/
├── bin/            llama.cpp binaries (you add these — step 1)
├── models/         the .gguf model file (you add this — step 2)
├── config.env      settings (model, GPU layers, context, sampling)
├── models.txt      which model to download and the exact command
├── code.sh         launcher for Linux / macOS
└── code.bat        launcher for Windows
```

`bin/` and `models/` are gitignored because the binaries and weights are large; you put
them on the stick once and then it works offline forever.

## Setup (once, needs internet)

**1. Get the llama.cpp binaries into `bin/`.**

Download a prebuilt release from <https://github.com/ggml-org/llama.cpp/releases> and
unzip it into `portable/bin/` so that `bin/llama-cli` (and `bin/llama-server`) sit directly
inside `bin/`.

* **Windows + RTX 4050:** take the CUDA build, `llama-<version>-bin-win-cuda-x64.zip`.
  Unzip the CUDA runtime DLLs from the matching `cudart-*.zip` into `bin/` too. No admin
  needed — it all runs from the folder.
* **Linux + NVIDIA:** `llama-<version>-bin-ubuntu-x64.zip` (CUDA), or build with
  `cmake -B build -DGGML_CUDA=ON`.
* **CPU-only / any machine:** take the plain CPU zip and set `GPU_LAYERS=0` in `config.env`.

**2. Download a model into `models/`** — see `models.txt`. The default is the 7B:

```bash
pip install -U "huggingface_hub[cli]"
hf download Qwen/Qwen2.5-Coder-7B-Instruct-GGUF qwen2.5-coder-7b-instruct-q4_k_m.gguf \
    --local-dir portable/models
```

That's it. From here on it runs fully offline.

## Use it

```bash
./code.sh                      # interactive chat in the terminal
./code.sh "write a Python LRU cache with a size limit and tests"   # one-shot
./code.sh server               # web UI at http://127.0.0.1:8080
```

On Windows use `code.bat` the same way (`code.bat`, `code.bat "..."`, `code.bat server`).

## Picking the right model for your 6 GB GPU

Edit `MODEL` and `GPU_LAYERS` in `config.env`:

| Model | `MODEL` | `GPU_LAYERS` | Notes |
|---|---|---|---|
| 7B (default, best quality) | `...7b...q4_k_m.gguf` | `28` | most layers on the 4050, rest on CPU; ~8–15 tok/s |
| 3B (fast) | `...3b...q4_k_m.gguf` | `99` | fully on GPU; ~40+ tok/s |
| 1.5B (tiny) | `...1.5b...q4_k_m.gguf` | `99` | lowest RAM; good for quick edits |

If the 7B runs out of VRAM (you'll see a CUDA out-of-memory error), lower `GPU_LAYERS`
(try 20, then 16) or `CONTEXT`, or switch to the 3B. To run with no GPU at all, set
`GPU_LAYERS=0` — it's slower but works on any machine.

## Notes on security scanners

Unsigned binaries like llama.cpp's are sometimes false-flagged by antivirus. This is a
plain, open-source inference engine; nothing here hides from or interferes with security
software. If your scanner quarantines `bin/`, verify the download against the checksums on
the llama.cpp release page, then add a folder exclusion yourself if you trust it — that's
the correct, honest fix, and it's your decision to make on your own machine.

## How this relates to the rest of the repo

The models in `../models/` (the ones trained from scratch in this project) are tiny
teaching models. This folder is the practical path to a genuinely useful local coding
assistant: a production open-weights model in the same GGUF format this project's
`llm/export.py` produces, run with the same llama.cpp engine.
