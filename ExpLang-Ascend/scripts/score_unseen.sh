#!/bin/bash
source "$(dirname "$0")/_env.sh"
# Table 4 打分：未见语言（Acc_F / Acc* / Compl）
# 任一输入缺失/为空、或任一打分进程失败 -> 末尾打印 [unseen-score] FAILED 并以非零退出
set -u
cd "$CODE" || exit 1
declare -A DIR=( [base]=Qwen3-4B [rlctrl]=qwen3_4b_rl_ctrl [ours]=qwen3_4b_grpo_200 )
echo "[unseen-score] START $(date -u +%FT%TZ)"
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
for name in base rlctrl ours; do
  d=${DIR[$name]}; R=$OUTROOT/$d/results; M=$EXP/models/$d
  for ds in math-500 aime25 olymmath-easy; do
    f=$R/${ds}_multilingual_unseen.jsonl
    if ! need_file "$f"; then rc=1; continue; fi
    for mode in accf accstar; do
      extra="--compliant_only"; [ "$mode" = accstar ] && extra="--strict_compliant"
      $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language multilingual \
        --control_method lang_select --model_path "$M" $extra > "$L/unseen_score_${name}_${ds}_${mode}.log" 2>&1 &
      pids+=($!)
      n=$((n+1)); if [ $((n%6)) -eq 0 ]; then wave; fi
    done
  done
done
wave

if [ $rc -ne 0 ]; then
  echo "[unseen-score] FAILED $(date -u +%FT%TZ)" >&2
  exit $rc
fi
echo "[unseen-score] ALLDONE $(date -u +%FT%TZ)"
for f in $L/unseen_score_*.log; do echo "--- $(basename $f)"; grep -a -e "Overall Accuracy" -e "Overall Language" "$f" | tail -2; done
