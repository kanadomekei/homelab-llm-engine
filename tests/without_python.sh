#!/usr/bin/env bash
# Runs the compiled engine in plain Ubuntu, which has neither Python nor Mojo: only the libraries it needs are copied. It needs docker.
# Usage: pixi run test-alone MODEL    (the model must be prepared)
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; FILE="$("$R/data/cargo/release/llm-cli" model-find "${1:?which model?}")"; NAME="$(basename "$FILE" .gguf)"
P="$("$R/data/cargo/release/llm-cli" model-folder "$1")"
BIN="$R/data/bin/llm"; OUT="$R/data/tests/alone"; L="$CONDA_PREFIX/lib"; rm -rf "$OUT"; mkdir -p "$OUT/lib" "$OUT/share"
# cuBLAS is opened only while the graph runs, so ldd does not show it
for F in "$L/libmax.so" "$L/libcublas.so.13" $(ldd "$L/libmax.so" "$L/libcublas.so.13" "$BIN" | grep -o "=> $CONDA_PREFIX/[^ ]*" | cut -c4- | sort -u); do cp -Lf "$F" "$OUT/lib/"; done
sed "s#$CONDA_PREFIX/lib#/lib-max#g; s#$MODULAR_HOME#/share-max#g" "$MODULAR_HOME/modular.cfg" > "$OUT/share/modular.cfg"
echo "libraries $(du -smL "$OUT/lib" | cut -f1) MB, engine $(du -k "$BIN" | cut -f1) kB, model besides its GGUF $(du -sm "$P" | cut -f1) MB"
MEM="$("$R/data/cargo/release/llm-cli" model-ram "$1")g"
ASK="ask 1 $("$R/data/cargo/release/llm-cli" model-question "$NAME" "What is the capital of Japan? One sentence.")"
: > "$OUT/said"
# The engine ends when its input does, so that stays open until the answer is there, for 5 minutes at most
{ echo "$ASK"; for _ in $(seq 600); do grep -qE '^1 (end|failed) ' "$OUT/said" && break; sleep 0.5; done; } | docker run --rm --init --network none --device nvidia.com/gpu=all --cpus 6 --memory "$MEM" --memory-swap "$MEM" --ulimit memlock=-1 --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e LD_LIBRARY_PATH=/lib-max -e MODULAR_HOME=/share-max -e MODULAR_MAX_CACHE_DIR=/tmp/cache -e MAX_SERVE_DISABLE_TELEMETRY=1 -e OTEL_SDK_DISABLED=true \
  -v "$OUT/lib:/lib-max:ro" -v "$OUT/share:/share-max:ro" -v "$BIN:/llm:ro" -v "$P:/prepared:ro" -v "$(dirname "$FILE"):/models:ro" \
  -i --entrypoint sh ubuntu:24.04 -c "command -v python3 python mojo || echo 'no Python and no Mojo here'; /llm /models/$NAME.gguf --prepared /prepared --data /data --disk off" | tee "$OUT/said"
grep -q Tokyo "$OUT/said"
