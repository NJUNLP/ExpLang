#!/bin/bash
source "$(dirname "$0")/_env.sh"
# 200 步分块监督器 v3：排除僵尸的存活检测；resume 前删 data.pt + 换数据 seed；每块 10 步
LOG=$L/grpo_200.log
WD=$L/wd200.log
CKPT=$EXP/checkpoints/grpo_200
CHUNK=${CHUNK:-10}
cd "$CODE" || exit 1
# The trainer pattern also appears in wd5.sh's own command line ($3 of the
# watchdog), so ignore wd5.sh processes and this shell itself.
alive() { ps -eo pid=,stat=,cmd= | awk -v me="$$" '$1 == me {next} $2 ~ /^Z/ {next} /run_grpo_l4c\.sh/ && !/wd5\.sh/ {f=1} END{exit !f}'; }
start_step() { if [ -f "$CKPT/latest_checkpointed_iteration.txt" ]; then cat "$CKPT/latest_checkpointed_iteration.txt"; else echo 0; fi; }
for attempt in $(seq 1 40); do
  start=$(start_step)
  target=$((start + CHUNK)); [ "$target" -gt 200 ] && target=200
  dseed=$(( (RANDOM * 32768 + RANDOM) % 90000 + 1000 ))
  echo "[sup3] attempt $attempt start=$(date -u +%FT%TZ) from=$start target=$target dseed=$dseed" >> $LOG
  kill_own "verl.trainer.main_ppo" "$EXP"
  kill_own "VLLMWorker"
  sleep 6
  if [ "$start" -gt 0 ] && [ -f "$CKPT/global_step_$start/data.pt" ]; then
    rm -f "$CKPT/global_step_$start/data.pt" && echo "[sup3] removed data.pt of ckpt $start (dataloader will restart)" >> $LOG
  fi
  setsid nohup env STEPS=200 SAVE_FREQ=$CHUNK SWITCH_STEP=51 DSEED=$dseed OUT=$CKPT RESUME_MODE=auto EXP_NAME=grpo_200 DIAG=$L/exp_lang_reward_200.log bash $ROOT/scripts/run_grpo_l4c.sh >> $LOG 2>&1 < /dev/null &
  setsid nohup bash $ROOT/scripts/wd5.sh $LOG 40 run_grpo_l4c.sh > $WD 2>&1 < /dev/null &
  sleep 25
  while alive; do
    sleep 30
    cur=$(tr "\r" "\n" < $LOG 2>/dev/null | grep -a -o -E "[0-9]+/200 \[" | tail -1 | cut -d/ -f1)
    cur=${cur:-0}
    if [ "$cur" -ge "$target" ] && [ -d "$CKPT/global_step_$cur" ]; then
      echo "[sup3] chunk reached step $cur, restarting $(date -u +%FT%TZ)" >> $LOG
      kill_own "verl.trainer.main_ppo" "$EXP"
      sleep 20
      break
    fi
  done
  kill_own "wd5.sh" "$ROOT"
  done_step=$(start_step)
  echo "[sup3] attempt $attempt end=$(date -u +%FT%TZ) ckpt=$done_step" >> $LOG
  if [ "$done_step" -ge 200 ]; then echo "[sup3] SUCCESS ckpt=$done_step $(date -u +%FT%TZ)" >> $LOG; exit 0; fi
  sleep 5
done
echo "[sup3] EXHAUSTED" >> $LOG
exit 1
