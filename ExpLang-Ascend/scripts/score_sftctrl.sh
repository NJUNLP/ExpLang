#!/bin/bash
source "$(dirname "$0")/_env.sh"
# Ctrl SFT 模型打分：self 用 control_method none（模型无标签）；forced 用 prefix（baseline 诱导格式）
# 任一输入缺失/为空、或任一打分进程失败 -> 末尾打印 [sftctrl-score] FAILED 并以非零退出
set -u
M=$EXP/models/qwen3_4b_sft_ctrl
R=$OUTROOT/qwen3_4b_sft_ctrl/results
cd "$CODE" || exit 1

rc=0
pids=()

# AIME self: run_self_sftctrl.sh writes aime25_self.jsonl directly (num_shards=1).
# The branch below only helps if it was re-run with --num_shards 2.
if [ ! -s "$R/aime25_self.jsonl" ] && [ -s "$R/aime25_self_shard0of2.jsonl" ]; then
  if need_file "$R/aime25_self_shard0of2.jsonl" "$R/aime25_self_shard1of2.jsonl"; then
    cat "$R/aime25_self_shard0of2.jsonl" "$R/aime25_self_shard1of2.jsonl" > "$R/aime25_self.jsonl" || rc=1
  else
    rc=1
  fi
fi
# prefix 模式 forced：按数据集合并 12 语言
for ds in math-500 aime25 olymmath-easy; do
  $V/bin/python -u "$CODE/merge_multi.py" "$R" "$ds" "$R/${ds}_multilingual_prefix.jsonl" || rc=1
done
echo "[sftctrl-score] start $(date -u +%FT%TZ)"
for ds in math-500 aime25 olymmath-easy; do
  f=$R/${ds}_self.jsonl
  if ! need_file "$f"; then rc=1; continue; fi
  $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language self \
    --control_method none --model_path "$M" > "$L/sftctrl_score_self_$ds.log" 2>&1 &
  pids+=($!)
done
for ds in math-500 aime25 olymmath-easy; do
  f=$R/${ds}_multilingual_prefix.jsonl
  if ! need_file "$f"; then rc=1; continue; fi
  $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language multilingual \
    --control_method prefix --model_path "$M" --compliant_only > "$L/sftctrl_score_forced_${ds}_accf.log" 2>&1 &
  pids+=($!)
  $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language multilingual \
    --control_method prefix --model_path "$M" --strict_compliant > "$L/sftctrl_score_forced_${ds}_accstar.log" 2>&1 &
  pids+=($!)
done

if [ ${#pids[@]} -gt 0 ]; then
  wait_all "${pids[@]}" || rc=1
fi
if [ $rc -ne 0 ]; then
  echo "[sftctrl-score] FAILED $(date -u +%FT%TZ)" >&2
  exit $rc
fi
echo "[sftctrl-score] ALLDONE $(date -u +%FT%TZ)"
# informational only: a missing "Overall" here must not turn a successful run into exit 1
grep -H "Overall" $L/sftctrl_score_*.log || true
