#!/bin/bash
source "$(dirname "$0")/_env.sh"
# Table 4 消融：未见语言（id/he/ro/sw，标签 + 口头语前缀）—— base / RL-Ctrl / 200-step Ours
# 12 chip：3 个数据集 x 4 语言 = 12 个进程
set -u
cd "$CODE" || exit 1
need_devs 12 || exit 1
LANGS="id he ro sw"
DS="math-500 aime25 olymmath-easy"
declare -A DIR=( [base]=Qwen3-4B [rlctrl]=qwen3_4b_rl_ctrl [ours]=qwen3_4b_grpo_200 )
rc=0
echo "[unseen] START $(date -u +%FT%TZ)"
clean_orphans_own
for name in base rlctrl ours; do
  d=${DIR[$name]}; M=$EXP/models/$d; OUT=$OUTROOT/$d
  mkdir -p "$OUT/results" "$L"
  i=0
  pids=()
  for ds in $DS; do
    for lang in $LANGS; do
      ( ASCEND_RT_VISIBLE_DEVICES=$(dev $i) $V/bin/python -u $CODE/multi_lang.py --dataset $ds \
          --langs $lang --model_path $M --output_dir $OUT --tp 1 --seed 0 --lang_select \
          > $L/unseen_${name}_${ds}_${lang}.log 2>&1 ) &
      pids+=($!)
      i=$((i+1))
      sleep 2
    done
  done
  wait_all "${pids[@]}" || rc=1
  echo "[unseen] $name gen done $(date -u +%FT%TZ)"
  for ds in $DS; do
    $V/bin/python -u $CODE/merge_unseen.py $OUT/results $ds \
      $OUT/results/${ds}_multilingual_unseen.jsonl || rc=1
  done
  clean_orphans_own
done
if [ "$rc" -ne 0 ]; then
  echo "[unseen] FAILED" >&2
  exit 1
fi
echo "[unseen] ALLDONE $(date -u +%FT%TZ)"
