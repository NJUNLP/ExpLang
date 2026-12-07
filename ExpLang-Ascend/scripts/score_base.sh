#!/bin/bash
# Score the base Qwen3-4B rows produced by run_en.sh / run_ds2.sh.
# en:   {math-500,aime25,olymmath-easy}_en_prefix.jsonl
# multi:{math-500,aime25,olymmath-easy}_multilingual_prefix.jsonl
source "$(dirname "$0")/_env.sh"
# 任一输入缺失/为空、或任一打分进程失败 -> 末尾打印 [base-score] FAILED 并以非零退出
set -u

M=$EXP/models/Qwen3-4B
R=$OUTROOT/Qwen3-4B/results
cd "$CODE" || exit 1

echo "[base-score] START $(date -u +%FT%TZ)"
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
for ds in math-500 aime25 olymmath-easy; do
  f=$R/${ds}_en_prefix.jsonl
  if need_file "$f"; then
    $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language en \
      --control_method prefix --model_path "$M" > "$L/base_score_${ds}_en.log" 2>&1 &
    pids+=($!)
    n=$((n+1)); if [ $((n%6)) -eq 0 ]; then wave; fi
  else
    rc=1
  fi

  f=$R/${ds}_multilingual_prefix.jsonl
  if need_file "$f"; then
    for mode in accf accstar; do
      extra=--compliant_only
      [ "$mode" = accstar ] && extra=--strict_compliant
      $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language multilingual \
        --control_method prefix --model_path "$M" $extra > "$L/base_score_${ds}_${mode}.log" 2>&1 &
      pids+=($!)
      n=$((n+1)); if [ $((n%6)) -eq 0 ]; then wave; fi
    done
  else
    rc=1
  fi
done
wave

if [ $rc -ne 0 ]; then
  echo "[base-score] FAILED $(date -u +%FT%TZ)" >&2
  exit $rc
fi
echo "[base-score] ALLDONE $(date -u +%FT%TZ)"
for f in $L/base_score_*.log; do
  echo "--- $(basename "$f")"
  grep -a -e "Overall Accuracy" -e "Overall Language" "$f" | tail -2
done
