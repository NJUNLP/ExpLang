#!/bin/bash
source "$(dirname "$0")/_env.sh"
# 阶段 1b · self 设定（模型自己选语言，prompt 不加任何标签）
# 14 chip: MATH-500 8 分片(dev 0-7) + AIME25 2 分片(dev 8-9) + OlymMATH 4 分片(dev 10-13)
set -u
M=$EXP/models/qwen3_4b_explang
OUT=$OUTROOT/qwen3_4b_explang
cd "$CODE" || exit 1
need_devs 14 || exit 1
mkdir -p $OUT/results $L

rc=0
pids=()
for j in 0 1 2 3 4 5 6 7; do
  chip=$(dev $j)
  ASCEND_RT_VISIBLE_DEVICES=$chip $V/bin/python -u $CODE/infer_eval_data_self.py --dataset math-500 \
    --model_path $M --output_dir $OUT --tp 1 --shard_index $j --num_shards 8 --seed 0 \
    > $L/b1b_self_math_shard$j.log 2>&1 &
  pids+=($!)
done
for j in 0 1; do
  chip=$(dev $((8+j)))
  ASCEND_RT_VISIBLE_DEVICES=$chip $V/bin/python -u $CODE/infer_eval_data_self.py --dataset aime25 \
    --model_path $M --output_dir $OUT --tp 1 --shard_index $j --num_shards 2 --seed 0 \
    > $L/b1b_self_aime_shard$j.log 2>&1 &
  pids+=($!)
done
for j in 0 1 2 3; do
  chip=$(dev $((10+j)))
  ASCEND_RT_VISIBLE_DEVICES=$chip $V/bin/python -u $CODE/infer_eval_data_self.py --dataset olymmath-easy \
    --model_path $M --output_dir $OUT --tp 1 --shard_index $j --num_shards 4 --seed 0 \
    > $L/b1b_self_olym_shard$j.log 2>&1 &
  pids+=($!)
done
wait_all "${pids[@]}" || rc=1

# merge the shards only when every one of them exists
for spec in "math-500_self_shard 8" "aime25_self_shard 2" "olymmath-easy_self_shard 4"; do
  set -- $spec
  if need_shards "$OUT/results" "$1" "$2"; then
    cat $OUT/results/$1*of$2.jsonl > $OUT/results/${1%_shard}.jsonl
  else
    rc=1
  fi
done
wc -l $OUT/results/math-500_self.jsonl $OUT/results/aime25_self.jsonl \
  $OUT/results/olymmath-easy_self.jsonl 2>/dev/null || true

if [ "$rc" -ne 0 ]; then
  echo "SELF_GEN_FAILED" >&2
  exit 1
fi
echo SELF_MERGED
