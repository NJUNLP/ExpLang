#!/bin/bash
source "$(dirname "$0")/_env.sh"
# en setting v5: 12 processes per model (math 8 + aime 2 + olym 2), with orphan
# cleanup and per-shard retries.
set -u
cd "$CODE" || exit 1
need_devs 12 || exit 1
dir() { case $1 in sft_ours) echo qwen3_4b_sft_ours;; sft_ctrl) echo qwen3_4b_sft_ctrl;; grpo_200) echo qwen3_4b_grpo_200;; rl_ctrl) echo qwen3_4b_rl_ctrl;; rl_naive) echo qwen3_4b_rl_naive;; esac; }

one_retry() { # name ds j n npu
  local name=$1 ds=$2 j=$3 n=$4 npu=$5
  local d out M f try
  d=$(dir "$name"); out=$OUTROOT/$d; M=$EXP/models/$d
  f=$out/results/${ds}_en_prefix_shard${j}of${n}.jsonl
  for try in 1 2 3; do
    rm -f "$f"   # never accept a shard left over from an earlier run
    ASCEND_RT_VISIBLE_DEVICES=$npu $V/bin/python -u $CODE/infer_eval_data_en.py --dataset $ds \
      --model_path $M --output_dir $out --tp 1 --shard_index $j --num_shards $n --seed 0 \
      > $L/matrix_${name}_en5_${ds}_s$j.log 2>&1
    [ -s "$f" ] && return 0
    echo "[en5] retry $name $ds shard$j try$try" >> $L/matrix_en5.log
    clean_orphans_own
  done
  return 1
}

# Concatenate the n shards of one dataset; non-zero if any shard is missing.
merge_shards() { # results_dir ds n out
  local R=$1 ds=$2 n=$3 out=$4 j f rc=0
  : > "$out"
  for j in $(seq 0 $((n - 1))); do
    f=$R/${ds}_en_prefix_shard${j}of${n}.jsonl
    if [ -s "$f" ]; then
      cat "$f" >> "$out"
    else
      echo "[matrix-en5] missing $f" >> $L/matrix_en5.log
      rc=1
    fi
  done
  return $rc
}

echo "[matrix-en5] START $(date -u +%FT%TZ)"
clean_orphans_own
status=0
for name in sft_ours sft_ctrl grpo_200 rl_ctrl rl_naive; do
  d=$(dir "$name"); R=$OUTROOT/$d/results
  pids=()
  rc=0
  for j in 0 1 2 3 4 5 6 7; do ( one_retry "$name" math-500 $j 8 "$(dev $j)" ) & pids+=($!); sleep 3; done
  for j in 0 1; do ( one_retry "$name" aime25 $j 2 "$(dev $((8 + j)))" ) & pids+=($!); sleep 3; done
  for j in 0 1; do ( one_retry "$name" olymmath-easy $j 2 "$(dev $((10 + j)))" ) & pids+=($!); sleep 3; done
  wait_all "${pids[@]}" || rc=1
  merge_shards "$R" math-500 8 "$R/math-500_en_prefix.jsonl" || rc=1
  merge_shards "$R" aime25 2 "$R/aime25_en_prefix.jsonl" || rc=1
  merge_shards "$R" olymmath-easy 2 "$R/olymmath-easy_en_prefix.jsonl" || rc=1
  if [ "$rc" -eq 0 ]; then
    echo "[matrix-en5] $name done $(date -u +%FT%TZ) math=$(wc -l < $R/math-500_en_prefix.jsonl 2>/dev/null)" | tee -a $L/matrix_en5.log
  else
    echo "[matrix-en5] $name INCOMPLETE (see $L/matrix_en5.log) $(date -u +%FT%TZ)" | tee -a $L/matrix_en5.log
    status=1
  fi
  clean_orphans_own
done
[ "$status" -eq 0 ] && echo "[matrix-en5] ALLDONE $(date -u +%FT%TZ)" || echo "[matrix-en5] FAILED $(date -u +%FT%TZ)"
exit $status
