#!/usr/bin/env bash
# Checks the Mojo part of the engine (engine/cpu) against the Python one, for one prepared model. Usage: tests/cpu/run.sh MODEL.gguf [NAME...]
# NAME: picking forms text (no GPU needed), numbers reuse; without any, all of them. The server: tests/server.py, as for the Python one.
set -euo pipefail
R="$(cd "$(dirname "$0")/../.." && pwd)"; FILE="$(realpath "$1")"; NAME="$(basename "$FILE" .gguf)"; OUT="$R/data/tests"; mkdir -p "$OUT"
MEM="${MEM:-$(($(stat -c %s "$FILE") / 1000000000 + 9))g}"
box() {  # CPU or GPU, then the command
  local gpu=(); [ "$1" = CPU ] || gpu=(--device nvidia.com/gpu=all)
  docker run --rm --init --name "engine-test-$$" --network none "${gpu[@]}" --cpus 6 --memory "$MEM" --memory-swap "$MEM" --ulimit memlock=-1 --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e LD_LIBRARY_PATH=/opt/venv/lib -e MODULAR_MAX_CACHE_DIR=/cache -e MAX_SERVE_DISABLE_TELEMETRY=1 -e OTEL_SDK_DISABLED=true -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$R/.max-cache:/cache" -v "$R/.max-cache/compiler:/opt/venv/share/max/cache" -v "$R:/repo:ro" -v "$OUT:/out" -v "$R/data/prepared:/prepared:ro" \
    -v "$(dirname "$FILE"):/models:ro" -w /repo --entrypoint "$2" modular/max-nvidia-full:26.8.0 "${@:3}" 2>&1 | { grep -viE 'crashpad|crashdb|recvmsg|^$' || true; }
}
py() { box "$1" python -u "tests/cpu/$2" "${@:3}"; }
mj() { box GPU mojo build -I engine/cpu "tests/cpu/test_$2.mojo" -o "/out/test_$2"; box "$1" "/out/test_$2" "${@:3}"; }
M="/models/$NAME.gguf"; P="/prepared/$NAME"
case "$NAME" in gpt-oss*) SLOTS=24 LONG=gpt_oss ;; gemma*) SLOTS=60 LONG=gemma4 ;; *) SLOTS=80 LONG=qwen36 ;; esac
if [ $# -lt 2 ]; then set -- "$1" picking forms text numbers reuse; fi
for WHAT in "${@:2}"; do
  echo "== $WHAT"
  case "$WHAT" in
    picking) mj CPU picking ;;
    forms) py CPU form_cases.py /out/forms.json; mj CPU forms /out/forms.json ;;
    text) py CPU text_cases.py "$M" "/out/$NAME.json"; mj CPU text "$P" "/out/$NAME.json" ;;
    numbers) py GPU numbers_cases.py "$M" "/out/$NAME" $SLOTS; mj GPU numbers "$P" "$M" "/out/$NAME" $SLOTS ;;
    reuse) mj GPU reuse "$P" "$M" "/repo/data/$LONG/reference_long.json" $SLOTS ;;
  esac
done
