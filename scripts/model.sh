#!/usr/bin/env bash
# Finds a model's GGUF file by a part of its name, or shows which there are.
# Usage: scripts/model.sh find NAME    scripts/model.sh list [FOLDER]    (FOLDER: where your models are; remembered in data/model_folder)
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; NOTE="$R/data/model_folder"; NAME="${2:-}"; mkdir -p "$R/data"
ready() { [ -e "$R/data/prepared/$(basename "$1" .gguf)/model.json" ]; }
if [ "$1" = list ] && [ -n "$NAME" ]; then
  [ -d "$NAME" ] || { echo "there is no folder $NAME" >&2; exit 1; }
  realpath "$NAME" > "$NOTE"
fi
if [ "$1" = find ] && [ -f "$NAME" ]; then realpath "$NAME"; exit; fi
[ -f "$NOTE" ] || { echo "Say once where your GGUF files are:  pixi run models FOLDER" >&2; exit 1; }
mapfile -t ALL < <(find "$(cat "$NOTE")" -maxdepth 2 -name '*.gguf' -type f | grep -vE -- '-(0000[2-9]|000[1-9][0-9]|00[1-9][0-9]{2}|0[1-9][0-9]{3}|[1-9][0-9]{4})-of-[0-9]{5}\.gguf$' | sort)
if [ "$1" = list ]; then
  for F in "${ALL[@]}"; do if ready "$F"; then echo "ready  $(basename "$F" .gguf)"; fi; done
  for F in "${ALL[@]}"; do if ! ready "$F"; then echo "       $(basename "$F" .gguf)"; fi; done
  echo "(\"ready\": prepared, starts at once. Of the others only gpt-oss, Gemma 4 26B-A4B, Qwen3.6-35B-A3B, Qwen4-35B-A3B and LFM2.5-24B-A2B can be prepared, in the forms that models/ names.)"
  exit
fi
FOUND=(); READY=()
for F in "${ALL[@]}"; do
  if [[ "$(basename "${F,,}")" == *"${NAME,,}"* ]]; then FOUND+=("$F"); if ready "$F"; then READY+=("$F"); fi; fi
done
if [ ${#READY[@]} = 1 ]; then echo "${READY[0]}"; exit; fi  # one that is prepared goes before the others
if [ ${#FOUND[@]} = 1 ]; then echo "${FOUND[0]}"; exit; fi
echo "${#FOUND[@]} models have \"$NAME\" in their names:" >&2; for F in "${FOUND[@]}"; do echo "  $(basename "$F" .gguf)" >&2; done; exit 1
