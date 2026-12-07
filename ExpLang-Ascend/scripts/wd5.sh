#!/bin/bash
source "$(dirname "$0")/_env.sh"
# Watchdog v5: dump stacks after 8 minutes without a new step.
#   $1 log file, $2 overall timeout in minutes, $3 pattern that identifies the trainer
LOG=${1:-$L/grpo_200.log}
MAXMIN=${2:-700}
PS=${PS:-$(command -v py-spy 2>/dev/null || echo "$V/bin/py-spy")}
PATTERN=${3:-run_grpo_l4c.sh}
last=0; stall=0; waited=0; started=0

# The pattern also appears in this script's own command line (it is $3), so
# pgrep would always find ourselves. Filter out this pid and any wd5.sh process.
trainer_alive() {
  local p
  for p in $(pgrep -f "$PATTERN" 2>/dev/null); do
    [ "$p" = "$$" ] && continue
    case "$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null)" in
      *wd5.sh*) continue ;;
    esac
    return 0
  done
  return 1
}

dump_stack() {
  local pid=$1 lines=$2
  if [ -x "$PS" ]; then
    timeout 25 "$PS" dump --pid "$pid" 2>&1 | head -"$lines"
  else
    echo "(py-spy not found at $PS; set PS=/path/to/py-spy to enable dumps)"
  fi
}

while true; do
  sleep 60; waited=$((waited+1))
  if ! trainer_alive; then exit 0; fi
  step=$(tr "\r" "\n" < "$LOG" 2>/dev/null | grep -a -o -E "[0-9]+/[0-9]+ \[" | tail -1 | cut -d/ -f1)
  step=${step:-0}
  if [ "$step" -gt 0 ] 2>/dev/null; then started=1; fi
  if [ "$started" = "1" ]; then
    if [ "$step" = "$last" ]; then stall=$((stall+1)); else stall=0; last=$step; fi
    if [ "$stall" -ge 8 ]; then
      TS=$(date -u +%FT%TZ); OUT=$L/wd5_stall_$TS.txt
      {
        echo "=== stall at step $step for ${stall}min, $TS ==="
        TR=$(grep -a -o "TaskRunner pid=[0-9]*" "$LOG" | tail -1 | cut -d= -f2)
        echo "--- TaskRunner $TR ---"; [ -n "$TR" ] && dump_stack "$TR" 35
        for pid in $(npu-smi info | sed -n "/Process id/,\$p" | grep EngineCore | awk -F"|" "{gsub(/ /,\"\",\$3); print \$3}" | head -1); do
          echo "--- EngineCore $pid ---"; dump_stack "$pid" 40
        done
        for pid in $(npu-smi info | sed -n "/Process id/,\$p" | grep VLLMWorker | awk -F"|" "{gsub(/ /,\"\",\$3); print \$3}" | head -1); do
          echo "--- VLLMWorker $pid ---"; dump_stack "$pid" 30
        done
      } > "$OUT" 2>&1
      echo "[wd5] STALL at step $step, dump=$OUT" >> "$LOG"
      kill_own "verl.trainer.main_ppo" "$EXP"
      exit 2
    fi
  fi
  if [ "$waited" -ge "$MAXMIN" ]; then echo "[wd5] overall timeout" >> "$LOG"; kill_own "verl.trainer.main_ppo" "$EXP"; exit 4; fi
done
