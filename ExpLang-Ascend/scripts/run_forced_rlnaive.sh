#!/bin/bash
source "$(dirname "$0")/_env.sh"
# RL-Naive 模型 forced（prefix 模式，模型无标签）：12 语言单波，dev 0-11
# 合并由 score_rlnaive.sh 负责（merge_select.py）。
set -u
M=$EXP/models/qwen3_4b_rl_naive
OUT=$OUTROOT/qwen3_4b_rl_naive
LANGS="zh es fr de ja ru it pt ko ar th vi"
cd "$CODE" || exit 1
need_devs 12 || exit 1
mkdir -p $OUT/results $L
echo "[rlnaive-forced] start $(date -u +%FT%TZ)"
rc=0
for ds in math-500 aime25 olymmath-easy; do
  i=0
  pids=()
  for lang in $LANGS; do
    d=$(dev $i)
    ASCEND_RT_VISIBLE_DEVICES=$d $V/bin/python -u $CODE/multi_lang.py --dataset $ds \
      --langs $lang --model_path $M --output_dir $OUT --tp 1 --seed 0 \
      > $L/rlnaive_forced_${ds}_$lang.log 2>&1 &
    pids+=($!)
    i=$((i+1))
  done
  wait_all "${pids[@]}" || rc=1
  echo "[rlnaive-forced] ${ds} done $(date -u +%FT%TZ)"
done
if [ "$rc" -ne 0 ]; then
  echo "[rlnaive-forced] FAILED" >&2
  exit 1
fi
echo "[rlnaive-forced] ALLDONE"
