#!/bin/bash
source "$(dirname "$0")/_env.sh"
# 阶段 2 · SFT-Ours 的 forced 设定（12 种非英语，prompt 末尾拼 <lang_select> 标签）
# 每个 (dataset, lang) 一个进程，12 语言并发占 dev 0-11；按数据集分三波。
set -u
M=$EXP/models/qwen3_4b_sft_ours
OUT=$OUTROOT/qwen3_4b_sft_ours
LANGS="zh es fr de ja ru it pt ko ar th vi"
cd "$CODE" || exit 1
need_devs 12 || exit 1

run_wave () {
  local ds=$1
  local i=0
  local -a pids=()
  local rc=0
  for lang in $LANGS; do
    ASCEND_RT_VISIBLE_DEVICES=$(dev $i) $V/bin/python -u $CODE/multi_lang.py --dataset $ds \
      --langs $lang --model_path $M --output_dir $OUT --tp 1 --seed 0 --lang_select \
      > $L/sft_eval_forced_${ds}_$lang.log 2>&1 &
    pids+=($!)
    i=$((i+1))
  done
  wait_all "${pids[@]}" || rc=1
  echo "FORCED_${ds}_DONE"
  return $rc
}

rc=0
run_wave math-500 || rc=1
run_wave aime25 || rc=1
run_wave olymmath-easy || rc=1

for ds in math-500 aime25 olymmath-easy; do
  $V/bin/python -u $CODE/merge_select.py $OUT/results $ds \
    $OUT/results/${ds}_multilingual_select.jsonl || rc=1
done
if [ "$rc" -ne 0 ]; then
  echo "FORCED_FAILED" >&2
  exit 1
fi
echo FORCED_MERGED
