#!/bin/bash
source "$(dirname "$0")/_env.sh"
# 200 步模型 forced 评测：6 chip、每数据集 2 波（每波 6 语言），dev 0-5
set -u
M=$EXP/models/qwen3_4b_grpo_200
OUT=$OUTROOT/qwen3_4b_grpo_200
cd "$CODE" || exit 1
need_devs 6 || exit 1
mkdir -p $OUT/results $L
echo "[g200-forced] start $(date -u +%FT%TZ)"
wave () {
  local ds=$1; shift
  local i=0
  local -a pids=()
  local rc=0
  for lang in "$@"; do
    ASCEND_RT_VISIBLE_DEVICES=$(dev $i) $V/bin/python -u $CODE/multi_lang.py --dataset $ds \
      --langs $lang --model_path $M --output_dir $OUT --tp 1 --seed 0 --lang_select \
      > $L/g200_forced_${ds}_$lang.log 2>&1 &
    pids+=($!)
    i=$((i+1))
  done
  wait_all "${pids[@]}" || rc=1
  return $rc
}
rc=0
for ds in math-500 aime25 olymmath-easy; do
  wave $ds zh es fr de ja ru || rc=1
  echo "[g200-forced] ${ds} wave1 done $(date -u +%FT%TZ)"
  wave $ds it pt ko ar th vi || rc=1
  echo "[g200-forced] ${ds} wave2 done $(date -u +%FT%TZ)"
done
for ds in math-500 aime25 olymmath-easy; do
  $V/bin/python -u $CODE/merge_select.py $OUT/results $ds \
    $OUT/results/${ds}_multilingual_select.jsonl || rc=1
done
if [ "$rc" -ne 0 ]; then
  echo "[g200-forced] FAILED" >&2
  exit 1
fi
echo "[g200-forced] ALLDONE $(date -u +%FT%TZ)"
