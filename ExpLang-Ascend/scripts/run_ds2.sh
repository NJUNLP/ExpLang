#!/bin/bash
source "$(dirname "$0")/_env.sh"
# Base Qwen3-4B: AIME-25 / OlymMATH en (1 + 4 shards) and multi/prefix (12 languages each).
# 14 chips: AIME en dev 0, AIME multi dev 1-3, OlymMATH en dev 4-7, OlymMATH multi dev 8-13.
set -u
cd "$CODE" || exit 1
need_devs 14 || exit 1
mkdir -p $OUTROOT/Qwen3-4B $L

rc=0
pids=()
# 1) AIME en  (dev 0)
ASCEND_RT_VISIBLE_DEVICES=$(dev 0) $V/bin/python "$CODE/infer_eval_data_en.py" --dataset aime25 \
  --model_path $EXP/models/Qwen3-4B --output_dir $OUTROOT/Qwen3-4B --tp 1 --num_shards 1 \
  > $L/aime25_en.log 2>&1 &
pids+=($!)
echo launched aime_en
# 2) AIME multi: 3 procs x 4 langs (dev 1-3)
i=0
for langs in zh,es,fr,de ja,ru,it,pt ko,ar,th,vi; do
  ASCEND_RT_VISIBLE_DEVICES=$(dev $((1+i))) $V/bin/python $CODE/multi_lang.py --dataset aime25 --langs $langs \
    --model_path $EXP/models/Qwen3-4B --output_dir $OUTROOT/Qwen3-4B --tp 1 \
    > $L/aime25_multi_$i.log 2>&1 &
  pids+=($!)
  echo launched aime_multi $langs
  i=$((i+1))
done
# 3) OlymMATH en: 4 shards (dev 4-7)
for j in 0 1 2 3; do
  ASCEND_RT_VISIBLE_DEVICES=$(dev $((4+j))) $V/bin/python "$CODE/infer_eval_data_en.py" --dataset olymmath-easy \
    --model_path $EXP/models/Qwen3-4B --output_dir $OUTROOT/Qwen3-4B --tp 1 \
    --shard_index $j --num_shards 4 > $L/olymmath-easy_en_$j.log 2>&1 &
  pids+=($!)
  echo launched olym_en $j
done
# 4) OlymMATH multi: 6 procs x 2 langs (dev 8-13)
i=0
for langs in zh,es fr,de ja,ru it,pt ko,ar th,vi; do
  ASCEND_RT_VISIBLE_DEVICES=$(dev $((8+i))) $V/bin/python $CODE/multi_lang.py --dataset olymmath-easy --langs $langs \
    --model_path $EXP/models/Qwen3-4B --output_dir $OUTROOT/Qwen3-4B --tp 1 \
    > $L/olymmath_multi_$i.log 2>&1 &
  pids+=($!)
  echo launched olym_multi $langs
  i=$((i+1))
done
wait_all "${pids[@]}" || rc=1

need_file "$OUTROOT/Qwen3-4B/results/aime25_en_prefix.jsonl" || rc=1
if need_shards "$OUTROOT/Qwen3-4B/results" "olymmath-easy_en_prefix_shard" 4; then
  cat $OUTROOT/Qwen3-4B/results/olymmath-easy_en_prefix_shard*of4.jsonl \
    > $OUTROOT/Qwen3-4B/results/olymmath-easy_en_prefix.jsonl
else
  rc=1
fi
for ds in aime25 olymmath-easy; do
  $V/bin/python -u $CODE/merge_multi.py $OUTROOT/Qwen3-4B/results $ds \
    $OUTROOT/Qwen3-4B/results/${ds}_multilingual_prefix.jsonl || rc=1
done

if [ "$rc" -ne 0 ]; then
  echo "DS2_FAILED" >&2
  exit 1
fi
echo ALLDONE_DS2
