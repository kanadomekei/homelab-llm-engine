#!/usr/bin/env bash
# Runs a script in the MAX container: no network, chat keeps running. Usage: [MEM=18g] [CPUS=6] [MODELS=DIR, seen as /models] ./run.sh SCRIPT [args...]
set -euo pipefail
R="$(cd "$(dirname "$0")" && pwd)"; mkdir -p "$R/.max-cache/compiler"
IN=(); if [ -t 0 ] && [ -t 1 ]; then IN=(-it); fi  # a terminal can type into the script
exec docker run --rm --init ${IN[@]+"${IN[@]}"} --name "expert-cache-$$" --network none --device nvidia.com/gpu=all --user "$(id -u):$(id -g)" \
  --cpus "${CPUS:-6}" --cpu-shares 512 --memory "${MEM:-18g}" --memory-swap "${MEM:-18g}" --ulimit memlock=-1 \
  -e HOME=/tmp -e MODULAR_MAX_CACHE_DIR=/cache -e MAX_SERVE_DISABLE_TELEMETRY=1 -e OTEL_SDK_DISABLED=true \
  -e PYTHONDONTWRITEBYTECODE=1 -v "$R/.max-cache:/cache" -v "$R/.max-cache/compiler:/opt/venv/share/max/cache" -v "$R:/repo:ro" ${MODELS:+-v "$MODELS:/models:ro"} -w /repo \
  --entrypoint python modular/max-nvidia-full:26.8.0 -u "$@"
