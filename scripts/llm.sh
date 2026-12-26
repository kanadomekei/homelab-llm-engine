#!/usr/bin/env bash
# Runs the engine: compiles it if its code has changed, prepares the model if that was never done, and starts. Usage, through pixi:
#   pixi run chat    MODEL [settings]             a chat in the terminal
#   pixi run serve   [settings]                   answers OpenAI-compatible requests at 127.0.0.1:8090 (--port), and starts and stops the engine as needed
#   pixi run serve   MODEL [settings]             the same with one model that stays; with ENGINE_API_KEY set, both answer only with that key
#   pixi run say     MODEL [settings] TEXT...     answers once, and shows where the time goes
#   pixi run prepare MODEL                        done by itself the first time; again after a change in models/ or kernels/
# MODEL is a GGUF file or a part of its name (scripts/model.sh). Without one it lists the settings.
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; BIN="$R/data/bin/llm"; LIMITED="$R/scripts/limited.sh"; mkdir -p "$R/data/bin" "$R/data/prepared"
if [ ! -e "$BIN" ] || [ -n "$(find "$R/engine" "$R/kernels/experts/state.mojo" -name '*.mojo' -newer "$BIN" -print -quit)" ]; then
  echo "compiling the engine" >&2
  "$LIMITED" mojo build -I "$R/engine" -I "$R" "$R/engine/main.mojo" -o "$BIN.new" >&2 </dev/null
  mv "$BIN.new" "$BIN"
fi
DO="$1"
if [ "$DO" = serve ] && [[ "${2:---}" == --* ]]; then
  SERVER="$R/data/bin/server"
  if [ ! -e "$SERVER" ] || [ -n "$(find "$R/server" -type f -newer "$SERVER" -print -quit)" ]; then
    echo "compiling the server" >&2
    NET=1 "$LIMITED" cargo build --release --locked --manifest-path "$R/server/Cargo.toml" >&2 </dev/null
    cp "$CARGO_TARGET_DIR/release/server" "$SERVER.new"
    mv "$SERVER.new" "$SERVER"
  fi
  [ "${2:-}" != --build ] || exit 0  # for the tests
  exec "$SERVER" "$R" "${@:2}"
fi
if [ -z "${2:-}" ]; then exec "$LIMITED" "$BIN"; fi
FILE="$("$R/scripts/model.sh" find "$2")"; READY="$R/data/prepared/$(basename "$FILE" .gguf)"
if [ "$DO" = prepare ] || [ ! -e "$READY/model.json" ]; then
  if [ "${3:-}" = --fp8-kv ]; then export KV_FP8=1; fi
  echo "preparing $(basename "$FILE"), once${KV_FP8:+ (FP8 KV)}" >&2
  MEM="${MEM:-14}" "$LIMITED" python -u -m models "$FILE" "$READY" </dev/null
  [ "$DO" != prepare ] || exit 0
elif [ -n "$(find "$R/models" "$R/kernels" -type f -newer "$READY/model.json" -print -quit)" ]; then
  echo "(the model's definition has changed since it was prepared: pixi run prepare $2)" >&2
fi
RAM="$(grep -oE '"ram": ?[0-9]+' "$READY/model.json" 2>/dev/null | grep -oE '[0-9]+' || echo $(($(stat -c %s "$FILE") / 1000000000)))"
export MEM="${MEM:-$((RAM + 7))}"  # all experts of the model, and what the engine needs besides
if [ "$DO" = serve ]; then export NET=1; fi
exec "$LIMITED" "$BIN" "$DO" "$FILE" --prepared "$R/data/prepared" "${@:3}"
