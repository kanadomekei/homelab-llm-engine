#!/usr/bin/env bash
# Checks the engine with one prepared model. Usage: pixi run test MODEL [NAME...]        without names, all of them
#   kernels    the products on the GPU, for every form of weights   against a plain calculation; and how long they take
#   picking    whether words are chosen by chance as often as they should be
#   forms      which texts fit a JSON schema            against tests/cases/forms.json
#   text       tokens, chat templates, sorted answers   against tests/cases/MODEL.json
#   answers    what the model says                      against llama.cpp's answers (pixi run reference MODEL records them)
#   reuse      whether reading only what is new in a conversation gives the same answers as reading all of it
#   numbers    whether every number is the same as before a change; the first run records them
# A running server is checked by `pixi run test-server`.
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; FILE="$("$R/scripts/model.sh" find "${1:?which model?}")"; NAME="$(basename "$FILE" .gguf)"
OUT="$R/data/tests"; CASES="$R/data/cases/$NAME"; READY="$R/data/prepared/$NAME"; mkdir -p "$OUT" "$CASES"
MEM="$(($(stat -c %s "$FILE") / 1000000000 + 9))"; export MEM WATCH=1
if [ $# -lt 2 ]; then set -- "$1" kernels picking forms text answers reuse numbers; fi
for WHAT in "${@:2}"; do
  echo "== $WHAT"
  "$R/scripts/limited.sh" mojo build -I "$R/engine" -I "$R" "$R/tests/test_$WHAT.mojo" -o "$OUT/test_$WHAT" </dev/null
  case "$WHAT" in
    kernels | picking) GIVE=() ;;
    forms) GIVE=("$R/tests/cases/forms.json") ;;
    text) GIVE=("$READY" "$R/tests/cases/$NAME.json") ;;
    answers) GIVE=("$READY" "$FILE" "$CASES/answers.json" "$CASES/answers_long.json") ;;
    reuse) GIVE=("$READY" "$FILE" "$CASES/answers_long.json") ;;
    numbers) GIVE=("$READY" "$FILE" "$CASES/numbers") ;;
  esac
  "$R/scripts/limited.sh" "$OUT/test_$WHAT" "${GIVE[@]}" </dev/null
  if [ -e "$CASES/numbers.logits.new" ]; then mv "$CASES/numbers.logits.new" "$CASES/numbers.logits"; fi
done
