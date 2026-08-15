#!/usr/bin/env bash
# Download a sharded GGUF from Hugging Face, merge it, and import into Ollama.
# Defaults target DeepSeek-V4-Flash-0731 IQ2_M; override via env vars:
#   REPO=<hf-repo> QUANT=<subdir> MODEL_NAME=<ollama-tag> WORKDIR=<dir> ./setup.sh
set -euo pipefail

REPO="${REPO:-AtomicChat/DeepSeek-V4-Flash-0731-GGUF}"
QUANT="${QUANT:-AD-IQ2_M}"
MODEL_NAME="${MODEL_NAME:-deepseek-v4-flash:iq2_m}"
WORKDIR="${WORKDIR:-$HOME/models/ollama-import}"

need() { command -v "$1" >/dev/null 2>&1 || { echo "Missing '$1' — $2" >&2; exit 1; }; }
need ollama "install from https://ollama.com"
need hf "install with: pip install -U 'huggingface_hub[cli]'"

if ! command -v llama-gguf-split >/dev/null 2>&1; then
  need brew "llama-gguf-split not found and Homebrew unavailable to install llama.cpp"
  echo "==> Installing llama.cpp (provides llama-gguf-split)"
  brew install llama.cpp
fi

mem_gb=$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))
[ "$mem_gb" -lt 96 ] && echo "WARNING: ${mem_gb} GB RAM — a ~100 GB model will likely not fit." >&2

mkdir -p "$WORKDIR"
cd "$WORKDIR"

echo "==> Downloading $REPO :: $QUANT (this is large; resumes if interrupted)"
hf download "$REPO" --include "$QUANT/*" --local-dir .

first_shard=$(ls "$QUANT"/*-00001-of-*.gguf 2>/dev/null | head -1 || true)
if [ -n "$first_shard" ]; then
  merged="$(basename "$first_shard" | sed 's/-00001-of-[0-9]*\.gguf$//').gguf"
  if [ ! -f "$merged" ]; then
    echo "==> Merging shards into $merged"
    llama-gguf-split --merge "$first_shard" "$merged"
  fi
else
  merged=$(ls "$QUANT"/*.gguf 2>/dev/null | head -1 || true)
  [ -n "$merged" ] || { echo "No .gguf files found under $WORKDIR/$QUANT" >&2; exit 1; }
  echo "==> Single-file quant, no merge needed: $merged"
fi

printf 'FROM ./%s\n' "$merged" > Modelfile
echo "==> Importing into Ollama as $MODEL_NAME (copies the file into ~/.ollama)"
ollama create "$MODEL_NAME" -f Modelfile

echo "==> Smoke test"
ollama run "$MODEL_NAME" "Reply with one short sentence: what model are you?"

echo
echo "Ollama keeps its own copy; the files in $WORKDIR ($(du -sh . | cut -f1)) are no longer needed."
read -r -p "Delete $WORKDIR now? [y/N] " answer
case "$answer" in
  y|Y|yes|YES) cd /; rm -rf "$WORKDIR"; echo "Deleted." ;;
  *) echo "Kept. Delete later with: rm -rf $WORKDIR" ;;
esac

echo
echo "Done. Chat with it:  ollama run $MODEL_NAME"
