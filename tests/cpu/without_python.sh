#!/usr/bin/env bash
# Runs the compiled engine in plain Ubuntu, which has neither Python nor MAX's tools: only the libraries it needs are copied out of the MAX image.
# Usage: tests/cpu/without_python.sh MODEL.gguf    (after ./llm say MODEL.gguf Hello, which compiles the engine and prepares the model)
set -euo pipefail
R="$(cd "$(dirname "$0")/../.." && pwd)"; FILE="$(realpath "$1")"; NAME="$(basename "$FILE" .gguf)"; OUT="$R/data/tests/alone"; rm -rf "$OUT"; mkdir -p "$OUT/lib" "$OUT/share"
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$OUT:/out" -v "$R/data/bin/llm:/llm:ro" --entrypoint sh modular/max-nvidia-full:26.8.0 -c '
  L=/opt/venv/lib
  # cuBLAS is opened only while the graph runs, so ldd does not show it
  for F in $L/libmax.so $L/libcublas.so.13 $(ldd $L/libmax.so $L/libcublas.so.13 /llm | grep -o "=> /opt/[^ ]*" | cut -c4- | sort -u); do cp -Lf "$F" /out/lib/; done
  cp $MODULAR_HOME/modular.cfg /out/share/'
echo "libraries $(du -smL "$OUT/lib" | cut -f1) MB, engine $(du -k "$R/data/bin/llm" | cut -f1) kB, model besides its GGUF $(du -sm "$R/data/prepared/$NAME" | cut -f1) MB"
MEM="$(($(stat -c %s "$FILE") / 1000000000 + 7))g"
docker run --rm --init --network none --device nvidia.com/gpu=all --cpus 6 --memory "$MEM" --memory-swap "$MEM" --ulimit memlock=-1 --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e LD_LIBRARY_PATH=/opt/venv/lib -e MODULAR_HOME=/opt/venv/share/max -e MODULAR_MAX_CACHE_DIR=/tmp/cache -e MAX_SERVE_DISABLE_TELEMETRY=1 -e OTEL_SDK_DISABLED=true \
  -v "$OUT/lib:/opt/venv/lib:ro" -v "$OUT/share:/opt/venv/share/max:ro" -v "$R/data/bin/llm:/llm:ro" -v "$R/data/prepared:/prepared:ro" -v "$(dirname "$FILE"):/models:ro" \
  --entrypoint sh ubuntu:24.04 -c "command -v python3 python mojo || echo 'no Python and no Mojo here'; /llm say /models/$NAME.gguf 'What is the capital of Japan? One sentence.'"
