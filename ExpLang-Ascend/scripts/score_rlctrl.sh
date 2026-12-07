#!/bin/bash
source "$(dirname "$0")/_env.sh"
# RL-Ctrl 打分：self 用 control_method none（模型无标签）；forced 用 prefix（baseline 诱导格式）
# 任一输入缺失/为空、或任一打分进程失败 -> 末尾打印 [rlctrl-score] FAILED 并以非零退出
set -u
M=$EXP/models/qwen3_4b_rl_ctrl
R=$OUTROOT/qwen3_4b_rl_ctrl/results
cd "$CODE" || exit 1

rc=0
pids=()

# prefix 模式 forced：按数据集合并 12 语言
for ds in math-500 aime25 olymmath-easy; do
  $V/bin/python -u "$CODE/merge_multi.py" "$R" "$ds" "$R/${ds}_multilingual_prefix.jsonl" || rc=1
done
echo "[rlctrl-score] start $(date -u +%FT%TZ)"
for ds in math-500 aime25 olymmath-easy; do
  f=$R/${ds}_self.jsonl
  if ! need_file "$f"; then rc=1; continue; fi
  $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language self \
    --control_method none --model_path "$M" > "$L/rlctrl_score_self_$ds.log" 2>&1 &
  pids+=($!)
done
for ds in math-500 aime25 olymmath-easy; do
  f=$R/${ds}_multilingual_prefix.jsonl
  if ! need_file "$f"; then rc=1; continue; fi
  $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language multilingual \
    --control_method prefix --model_path "$M" --compliant_only > "$L/rlctrl_score_forced_${ds}_accf.log" 2>&1 &
  pids+=($!)
  $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language multilingual \
    --control_method prefix --model_path "$M" --strict_compliant > "$L/rlctrl_score_forced_${ds}_accstar.log" 2>&1 &
  pids+=($!)
done

if [ ${#pids[@]} -gt 0 ]; then
  wait_all "${pids[@]}" || rc=1
fi
if [ $rc -ne 0 ]; then
  echo "[rlctrl-score] FAILED $(date -u +%FT%TZ)" >&2
  exit $rc
fi
echo "[rlctrl-score] ALLDONE $(date -u +%FT%TZ)"
grep -H "Overall" $L/rlctrl_score_*.log || true
