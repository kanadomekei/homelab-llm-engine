#!/usr/bin/env bash
# Python saves the first six layers of gpt-oss once; then a Mojo program without Python runs them and compares every number.
# Usage: MODELS=DIR research/mojo_only/try.sh OUT_DIR    (OUT_DIR gets 3.6 GB of files; MODELS as in run.sh)
set -euo pipefail
R="$(cd "$(dirname "$0")/../.." && pwd)"; mkdir -p "$1" "$R/.max-cache/compiler"; OUT="$(cd "$1" && pwd)"
box() {
  docker run --rm --init --network none --device nvidia.com/gpu=all --cpus 4 --memory 12g --ulimit memlock=-1 --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e MODULAR_MAX_CACHE_DIR=/cache -e MAX_SERVE_DISABLE_TELEMETRY=1 -e OTEL_SDK_DISABLED=true -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$R/.max-cache:/cache" -v "$R/.max-cache/compiler:/opt/venv/share/max/cache" -v "$R:/repo:ro" -v "$OUT:/out" -v "$MODELS:/models:ro" \
    -w /repo --entrypoint "$1" modular/max-nvidia-full:26.8.0 "${@:2}"
}
box python -u research/mojo_only/export.py
box mojo build research/mojo_only/run_saved.mojo -o /out/run_saved
for SLOTS in 12 24; do box /out/run_saved $SLOTS; done
