#!/usr/bin/env bash
# Resumes and verifies the OLMoE download. Refuses to run while another download is writing.
set -euo pipefail
D="$(cd "$(dirname "$0")/../.." && pwd)/data/models/olmoe"; mkdir -p "$D"; cd "$D"
if pgrep -f 'curl.*OLMoE-1B-7B-0924-Instruct' >/dev/null; then echo "already downloading"; exit 1; fi
B=https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct/resolve/7f1c97f440f06ce36705e4f2b843edb5925f4498
sizes=(4997744872 4997235176 3843741912)
pids=()
for i in 1 2 3; do
  f=model-0000$i-of-00003.safetensors
  [ "$(stat -c %s "$f" 2>/dev/null || echo 0)" = "${sizes[i-1]}" ] && continue
  curl -sSfL --retry 5 -C - -o "$f" "$B/$f" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
ok=1; i=0
for want in 6c79ac0487c3f23e b58ca7a9f28f35d7 e93653ed509223e6; do
  i=$((i+1)); got=$(sha256sum "model-0000$i-of-00003.safetensors" | cut -c1-16)
  [ "$got" = "$want" ] && echo "file $i OK" || { echo "file $i BAD ($got)"; ok=0; }
done
[ $ok = 1 ]
