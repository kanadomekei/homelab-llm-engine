#!/usr/bin/env bash
# Checks the engine with one prepared model. Usage: pixi run test MODEL [NAME...]        without names, all of them
#   kernels    the products on the GPU, for every form of weights   against a plain calculation; and how long they take
#   picking    whether words are chosen by chance as often as they should be
#   forms      which texts fit a JSON schema            against tests/cases/forms.json
#   text       tokens, chat templates, sorted answers   against tests/cases/MODEL.json
#   answers    what the model says                      against llama.cpp's answers (pixi run reference MODEL records them)
#   reuse      whether reading only what is new in a conversation gives the same answers as reading all of it
#   saved      whether conversations come back from the SSD as they were, also when files there are broken
#   drafts     whether trying several tokens at once changes nothing but the speed; and how much time it saves
#   walk       the same for conversations that go on, go back, part and are put on the SSD in no order
#   room       whether the longest pieces still fit into the VRAM after steps of all other sizes
#   numbers    whether every number is the same as before a change; the first run records them
#   working    (only when named) not a check: measures how much VRAM each token takes that is read at once, for models/
# A running server is checked by `pixi run test-server`.
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; CLI="$R/data/cargo/release/server"; FILE="$("$CLI" model-find "${1:?which model?}")"; NAME="$(basename "$FILE" .gguf)"
OUT="$R/data/tests"; CASES="$R/data/cases/$NAME"; READY="$R/data/prepared/$NAME"; mkdir -p "$OUT" "$CASES"
RAM="$(grep -oE '"ram": ?[0-9]+' "$READY/ready.json" | grep -oE '[0-9]+')"
MEM="${MEM:-$((RAM + 9))}"; export MEM WATCH=1
TEXTS="$R/tests/cases/$NAME.json"  # the same for every form of a model: the file's name may begin with the cases' name
for F in "$R"/tests/cases/*.json; do if [ ! -e "$TEXTS" ] && [[ "$NAME" == "$(basename "$F" .json)"* ]]; then TEXTS="$F"; fi; done
if [ $# -lt 2 ]; then set -- "$1" kernels picking forms text answers reuse saved drafts walk room numbers; fi
for WHAT in "${@:2}"; do
  echo "== $WHAT"
  FROM="$R/tests/test_$WHAT.mojo"; if [ "$WHAT" = working ]; then FROM="$R/benchmarks/working.mojo"; fi
  "$CLI" limit mojo build -I "$R/engine" -I "$R" "$FROM" -o "$OUT/test_$WHAT" </dev/null
  case "$WHAT" in
    kernels | picking) GIVE=() ;;
    forms) GIVE=("$R/tests/cases/forms.json") ;;
    text) GIVE=("$READY" "$TEXTS") ;;
    answers) GIVE=("$READY" "$FILE" "$CASES/answers.json" "$CASES/answers_long.json") ;;
    reuse | drafts) GIVE=("$READY" "$FILE" "$CASES/answers_long.json") ;;
    saved | walk)
      SAVED="$(mktemp -d "$OUT/saved.XXXXXX")"; trap 'rm -rf "$OUT"/saved.*' EXIT
      GIVE=("$READY" "$FILE" "$CASES/answers_long.json" "$SAVED")
      ;;
    working | room) GIVE=("$READY" "$FILE") ;;
    numbers) GIVE=("$READY" "$FILE" "$CASES/numbers") ;;
  esac
  "$CLI" limit "$OUT/test_$WHAT" "${GIVE[@]}" </dev/null
  if [ -e "$CASES/numbers.logits.new" ]; then mv "$CASES/numbers.logits.new" "$CASES/numbers.logits"; fi
done
