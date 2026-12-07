#!/bin/bash
source "$(dirname "$0")/_env.sh"
# RL-Naive 模型 self 评测：math 8 分片 + aime 2 + olym 2 = 12 chip
set -u
M=$EXP/models/qwen3_4b_rl_naive
OUT=$OUTROOT/qwen3_4b_rl_naive
cd "$CODE" || exit 1
need_devs 12 || exit 1
mkdir -p $OUT/results $L
echo "[rlnaive-self] start $(date -u +%FT%TZ)"
rc=0
pids=()
for j in 0 1 2 3 4 5 6 7; do
  ASCEND_RT_VISIBLE_DEVICES=$(dev $j) $V/bin/python -u $CODE/infer_eval_data_self.py --dataset math-500 \
    --model_path $M --output_dir $OUT --tp 1 --shard_index $j --num_shards 8 --seed 0 \
    > $L/rlnaive_self_math_shard$j.log 2>&1 &
  pids+=($!)
done
for j in 0 1; do
  ASCEND_RT_VISIBLE_DEVICES=$(dev $((8+j))) $V/bin/python -u $CODE/infer_eval_data_self.py --dataset aime25 \
    --model_path $M --output_dir $OUT --tp 1 --shard_index $j --num_shards 2 --seed 0 \
    > $L/rlnaive_self_aime_s$j.log 2>&1 &
  pids+=($!)
done
for j in 0 1; do
  ASCEND_RT_VISIBLE_DEVICES=$(dev $((10+j))) $V/bin/python -u $CODE/infer_eval_data_self.py --dataset olymmath-easy \
    --model_path $M --output_dir $OUT --tp 1 --shard_index $j --num_shards 2 --seed 0 \
    > $L/rlnaive_self_olym_s$j.log 2>&1 &
  pids+=($!)
done
wait_all "${pids[@]}" || rc=1
echo "[rlnaive-self] gen done $(date -u +%FT%TZ)"

for spec in "math-500_self_shard 8" "aime25_self_shard 2" "olymmath-easy_self_shard 2"; do
  set -- $spec
  if need_shards "$OUT/results" "$1" "$2"; then
    cat $OUT/results/$1*of$2.jsonl > $OUT/results/${1%_shard}.jsonl
  else
    rc=1
  fi
done
wc -l $OUT/results/*_self.jsonl 2>/dev/null || true

if [ "$rc" -ne 0 ]; then
  echo "[rlnaive-self] FAILED" >&2
  exit 1
fi
echo "[rlnaive-self] ALLDONE"
