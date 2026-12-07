#!/bin/bash
source "$(dirname "$0")/_env.sh"
# Base Qwen3-4B: en (8 shards) + multi/prefix (6 pairs of languages).
# 14 chips: MATH-500 en on dev 0-7, the 6 multi pairs on dev 8-13.
set -u
cd "$CODE" || exit 1
need_devs 14 || exit 1
mkdir -p $OUTROOT/Qwen3-4B $L

rc=0
pids=()
for i in 0 1 2 3 4 5 6 7; do
  chip=$(dev $i)
  ASCEND_RT_VISIBLE_DEVICES=$chip $V/bin/python "$CODE/infer_eval_data_en.py" \
    --dataset math-500 --model_path $EXP/models/Qwen3-4B \
    --output_dir $OUTROOT/Qwen3-4B --tp 1 --shard_index $i --num_shards 8 \
    > $L/en_shard$i.log 2>&1 &
  pids+=($!)
  echo "launched shard $i on chip $chip pid $!"
done
wait_all "${pids[@]}" || rc=1
if need_shards "$OUTROOT/Qwen3-4B/results" "math-500_en_prefix_shard" 8; then
  cat $OUTROOT/Qwen3-4B/results/math-500_en_prefix_shard*of8.jsonl \
    > $OUTROOT/Qwen3-4B/results/math-500_en_prefix.jsonl
else
  rc=1
fi

# MATH-500 multi (prefix), 6 pairs on dev 8-13
i=0
pids=()
for langs in zh,es fr,de ja,ru it,pt ko,ar th,vi; do
  ASCEND_RT_VISIBLE_DEVICES=$(dev $((8+i))) $V/bin/python $CODE/multi_lang.py --dataset math-500 --langs $langs \
    --model_path $EXP/models/Qwen3-4B --output_dir $OUTROOT/Qwen3-4B --tp 1 \
    > $L/math-500_multi_$i.log 2>&1 &
  pids+=($!)
  i=$((i+1))
done
wait_all "${pids[@]}" || rc=1
$V/bin/python -u $CODE/merge_multi.py $OUTROOT/Qwen3-4B/results math-500 \
  $OUTROOT/Qwen3-4B/results/math-500_multilingual_prefix.jsonl || rc=1

if [ "$rc" -ne 0 ]; then
  echo "EN_FAILED" >&2
  exit 1
fi
echo ALLDONE_EN
