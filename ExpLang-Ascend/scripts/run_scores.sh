#!/bin/bash
source "$(dirname "$0")/_env.sh"
# 阶段 1b · 打分：self 一轮 + forced 两轮（Acc_F = --compliant_only，Acc* = --strict_compliant）
# 9 个进程并行（纯 CPU：math_verify + lingua），按机器核数调整
# 任一输入缺失/为空、或任一打分进程失败 -> 末尾打印 SCORES_FAILED 并以非零退出
set -u
M=$EXP/models/qwen3_4b_explang
R=$OUTROOT/qwen3_4b_explang/results
cd "$CODE" || exit 1

rc=0
pids=()

for ds in math-500 aime25 olymmath-easy; do
  f=$R/${ds}_self.jsonl
  if ! need_file "$f"; then rc=1; continue; fi
  $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language self \
    --control_method lang_select --model_path "$M" > "$L/b1b_score_self_$ds.log" 2>&1 &
  pids+=($!)
done

for ds in math-500 aime25 olymmath-easy; do
  f=$R/${ds}_multilingual_select.jsonl
  if ! need_file "$f"; then rc=1; continue; fi
  $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language multilingual \
    --control_method lang_select --model_path "$M" --compliant_only \
    > "$L/b1b_score_forced_${ds}_accf.log" 2>&1 &
  pids+=($!)
  $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language multilingual \
    --control_method lang_select --model_path "$M" --strict_compliant \
    > "$L/b1b_score_forced_${ds}_accstar.log" 2>&1 &
  pids+=($!)
done

if [ ${#pids[@]} -gt 0 ]; then
  wait_all "${pids[@]}" || rc=1
fi
if [ $rc -ne 0 ]; then
  echo "SCORES_FAILED" >&2
  exit $rc
fi
echo "SCORES_ALLDONE"
grep -H "Overall\|Missing" $L/b1b_score_*.log || true
