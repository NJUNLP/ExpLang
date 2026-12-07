#!/bin/bash
source "$(dirname "$0")/_env.sh"
# en 设定打分（5 个自训模型 × 3 数据集）
# 任一输入缺失/为空、或任一打分进程失败 -> 末尾打印 [en-score] FAILED 并以非零退出
set -u
cd "$CODE" || exit 1
dir() { case $1 in sft_ours) echo qwen3_4b_sft_ours;; sft_ctrl) echo qwen3_4b_sft_ctrl;; grpo_200) echo qwen3_4b_grpo_200;; rl_ctrl) echo qwen3_4b_rl_ctrl;; rl_naive) echo qwen3_4b_rl_naive;; esac; }
echo "[en-score] START $(date -u +%FT%TZ)"
rc=0
pids=()
n=0
# 每起 6 个进程等一波（保留原节流），波尾收集退出码
wave() {
  if [ ${#pids[@]} -gt 0 ]; then
    wait_all "${pids[@]}" || rc=1
    pids=()
  fi
}
for name in sft_ours sft_ctrl grpo_200 rl_ctrl rl_naive; do
  d=$(dir "$name"); R=$OUTROOT/$d/results; M=$EXP/models/$d
  for ds in math-500 aime25 olymmath-easy; do
    f=$R/${ds}_en_prefix.jsonl
    if need_file "$f"; then
      $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language en --control_method prefix \
        --model_path "$M" > "$L/matrix_score_${name}_en_${ds}.log" 2>&1 &
      pids+=($!)
      n=$((n+1)); if [ $((n%6)) -eq 0 ]; then wave; fi
    else
      rc=1
    fi
  done
done
wave

if [ $rc -ne 0 ]; then
  echo "[en-score] FAILED $(date -u +%FT%TZ)" >&2
  exit $rc
fi
echo "[en-score] ALLDONE $(date -u +%FT%TZ)"
for f in $L/matrix_score_*_en_*.log; do echo "--- $(basename $f)"; grep -a -e "Overall Accuracy" -e "Overall Thinking" "$f" | tail -2; done
