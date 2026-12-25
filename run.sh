#!/usr/bin/env bash
# Runs a script in the MAX container: no network, chat keeps running. Usage: [MEM=18g, more for large models] [CPUS=6] [MODELS=DIR, seen as /models] ./run.sh SCRIPT [args...]
# SERVE=PORT lets this PC (and nothing else) reach the script at that port; the container then has a network.
set -euo pipefail
R="$(cd "$(dirname "$0")" && pwd)"; mkdir -p "$R/.max-cache/compiler"
IN=(); if [ -t 0 ] && [ -t 1 ]; then IN=(-it); fi  # a terminal can type into the script
NET=(--network none); if [ -n "${SERVE:-}" ]; then NET=(-p "127.0.0.1:$SERVE:8000" -e ENGINE_API_KEY); fi
NEED=18  # GB of RAM the container may take: all experts of the model, and what the engine needs besides
for A in "$@"; do
  F="${MODELS:-}/${A#/models/}"
  if [ "$A" != "${A#/models/}" ] && [ -f "$F" ]; then G=$(($(stat -Lc %s "$F") / 1000000000 + 8)); NEED=$((G > NEED ? G : NEED)); fi
done
MEM="${MEM:-${NEED}g}"
exec docker run --rm --init ${IN[@]+"${IN[@]}"} --name "expert-cache-$$" "${NET[@]}" --device nvidia.com/gpu=all --user "$(id -u):$(id -g)" \
  --cpus "${CPUS:-6}" --cpu-shares 512 --memory "$MEM" --memory-swap "$MEM" --ulimit memlock=-1 \
  -e HOME=/tmp -e MODULAR_MAX_CACHE_DIR=/cache -e MAX_SERVE_DISABLE_TELEMETRY=1 -e OTEL_SDK_DISABLED=true \
  -e PYTHONDONTWRITEBYTECODE=1 -v "$R/.max-cache:/cache" -v "$R/.max-cache/compiler:/opt/venv/share/max/cache" -v "$R:/repo:ro" ${MODELS:+-v "$MODELS:/models:ro"} -w /repo \
  --entrypoint python modular/max-nvidia-full:26.8.0 -u "$@"
