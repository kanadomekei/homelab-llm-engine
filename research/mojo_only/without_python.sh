#!/usr/bin/env bash
# After try.sh: copies the libraries that run_saved needs out of the MAX image and runs it in plain Ubuntu, which has no Python.
# Usage: research/mojo_only/without_python.sh OUT_DIR    (the same folder as for try.sh)
set -euo pipefail
OUT="$(cd "$1" && pwd)"; mkdir -p "$OUT/lib" "$OUT/share"
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$OUT:/out" --entrypoint sh modular/max-nvidia-full:26.8.0 -c '
  L=/opt/venv/lib
  # cuBLAS is opened only while the graph runs, so ldd does not show it
  for F in $L/libmax.so $L/libcublas.so.13 $(ldd $L/libmax.so $L/libcublas.so.13 /out/run_saved | grep -o "=> /opt/[^ ]*" | cut -c4- | sort -u); do cp -Lf "$F" /out/lib/; done
  cp $MODULAR_HOME/modular.cfg /out/share/'
du -shL "$OUT/lib"
docker run --rm --init --network none --device nvidia.com/gpu=all --cpus 4 --memory 12g --ulimit memlock=-1 --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e LD_LIBRARY_PATH=/opt/venv/lib -e MODULAR_HOME=/opt/venv/share/max -e MODULAR_MAX_CACHE_DIR=/tmp/cache \
  -v "$OUT:/out" -v "$OUT/lib:/opt/venv/lib:ro" -v "$OUT/share:/opt/venv/share/max:ro" --entrypoint sh ubuntu:24.04 \
  -c 'command -v python3 python || echo "no Python here"; /out/run_saved 24'
