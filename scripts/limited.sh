#!/usr/bin/env bash
# Runs a command so that it cannot take the PC over: a limit for RAM and for the CPU, and no internet. The tasks in pixi.toml use it.
# Usage, inside `pixi run`: [MEM=GB] [CPUS=6] [NET=1] [WATCH=1] scripts/limited.sh COMMAND [ARGS...]
#   NET    lets it open connections (the server)
#   WATCH  stops it when the PC itself runs short of RAM, for tests
# systemd does the limiting. `systemctl --user stop 'llm-*'` stops everything that was started this way.
set -euo pipefail
[ -n "${MODULAR_HOME:-}" ] || { echo "start this with pixi run" >&2; exit 1; }
KEEP=()
for V in PATH CONDA_PREFIX MODULAR_HOME MODULAR_MAX_CACHE_DIR MAX_SERVE_DISABLE_TELEMETRY OTEL_SDK_DISABLED PYTHONPATH PYTHONSAFEPATH PYTHONDONTWRITEBYTECODE CARGO_TARGET_DIR ENGINE_API_KEY; do
  if [ -n "${!V:-}" ]; then KEEP+=(--setenv="$V"); fi
done
ASK=(--user --wait --collect --quiet --unit="llm-$$" --working-directory="$PWD" "${KEEP[@]}"
  -p "MemoryMax=${MEM:-8}G" -p MemorySwapMax=0 -p "CPUQuota=$((${CPUS:-6} * 100))%" -p CPUWeight=50 -p LimitMEMLOCK=infinity -p NoNewPrivileges=yes)
if [ -z "${NET:-}" ]; then ASK+=(-p "RestrictAddressFamilies=AF_UNIX AF_NETLINK"); fi
if [ -t 0 ] && [ -t 1 ]; then ASK+=(--pty); else ASK+=(--pipe); fi
stop() { systemctl --user stop "llm-$$" 2>/dev/null || true; }
trap 'stop; exit 130' INT TERM HUP
systemd-run "${ASK[@]}" "$@" <&0 & RUN=$!
while [ -n "${WATCH:-}" ] && kill -0 $RUN 2>/dev/null; do
  FREE=$(awk '/MemAvailable/ { print int($2 / 1024) }' /proc/meminfo); FULL=$(awk -F'[= .]' '/some/ { print $3 }' /proc/pressure/memory)
  if [ "$FREE" -lt 4000 ] || [ "$FULL" -gt 35 ]; then echo "stopped: the PC has only $FREE MiB of RAM left (pressure $FULL)" >&2; stop; wait $RUN || true; exit 1; fi
  sleep 1 & wait $! || true
done
wait $RUN
