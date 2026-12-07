#!/bin/bash
source "$(dirname "$0")/_env.sh"
# Ctrl SFT 模型 self 评测（8 chip，两阶段：math 8 分片 -> aime 1 + olym 2）
# AIME 只切 1 片，直接产出 aime25_self.jsonl（无 _shard 后缀）。
set -u
M=$EXP/models/qwen3_4b_sft_ctrl
OUT=$OUTROOT/qwen3_4b_sft_ctrl
cd "$CODE" || exit 1
need_devs 8 || exit 1
mkdir -p $OUT/results $L
echo "[sftctrl-self] start $(date -u +%FT%TZ)"

rc=0
pids=()
for j in 0 1 2 3 4 5 6 7; do
  ASCEND_RT_VISIBLE_DEVICES=$(dev $j) $V/bin/python -u $CODE/infer_eval_data_self.py --dataset math-500 \
    --model_path $M --output_dir $OUT --tp 1 --shard_index $j --num_shards 8 --seed 0 \
    > $L/sftctrl_self_math_shard$j.log 2>&1 &
  pids+=($!)
done
wait_all "${pids[@]}" || rc=1
echo "[sftctrl-self] math done $(date -u +%FT%TZ)"
if need_shards "$OUT/results" "math-500_self_shard" 8; then
  cat $OUT/results/math-500_self_shard*of8.jsonl > $OUT/results/math-500_self.jsonl
else
  rc=1
fi

# 第二阶段复用同一批芯片
pids=()
ASCEND_RT_VISIBLE_DEVICES=$(dev 0) $V/bin/python -u $CODE/infer_eval_data_self.py --dataset aime25 \
  --model_path $M --output_dir $OUT --tp 1 --shard_index 0 --num_shards 1 --seed 0 > $L/sftctrl_self_aime_s0.log 2>&1 &
pids+=($!)
ASCEND_RT_VISIBLE_DEVICES=$(dev 1) $V/bin/python -u $CODE/infer_eval_data_self.py --dataset olymmath-easy \
  --model_path $M --output_dir $OUT --tp 1 --shard_index 0 --num_shards 2 --seed 0 > $L/sftctrl_self_olym_s0.log 2>&1 &
pids+=($!)
ASCEND_RT_VISIBLE_DEVICES=$(dev 2) $V/bin/python -u $CODE/infer_eval_data_self.py --dataset olymmath-easy \
  --model_path $M --output_dir $OUT --tp 1 --shard_index 1 --num_shards 2 --seed 0 > $L/sftctrl_self_olym_s1.log 2>&1 &
pids+=($!)
wait_all "${pids[@]}" || rc=1
echo "[sftctrl-self] aime/olym done $(date -u +%FT%TZ)"

need_file "$OUT/results/aime25_self.jsonl" || rc=1
if need_shards "$OUT/results" "olymmath-easy_self_shard" 2; then
  cat $OUT/results/olymmath-easy_self_shard*of2.jsonl > $OUT/results/olymmath-easy_self.jsonl
else
  rc=1
fi
wc -l $OUT/results/*_self.jsonl 2>/dev/null || true

if [ "$rc" -ne 0 ]; then
  echo "[sftctrl-self] FAILED" >&2
  exit 1
fi
echo "[sftctrl-self] ALLDONE"
