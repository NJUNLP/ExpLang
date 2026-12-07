#!/bin/bash
source "$(dirname "$0")/_env.sh"
# 阶段 2 验收打分：self 三套 + forced 三套（Acc_F / Acc*）
# 任一输入缺失/为空、内联 python 生成 498 样本失败、或任一打分进程失败
# -> 末尾打印 SCORES_FAILED 并以非零退出
set -u
M=$EXP/models/qwen3_4b_sft_ours
R=$OUTROOT/qwen3_4b_sft_ours/results
cd "$CODE" || exit 1

rc=0
pids=()

# self: official (MATH-500 用剔除 2 条畸形 rollout 的 498 样本版；另跑 full 版留证据)
have_math500=0
if need_file "$R/math-500_self.jsonl"; then
  have_math500=1
  if ! $V/bin/python - "$R" <<'PY'
import json, sys
R = sys.argv[1]
bad = {"test/number_theory/109.json", "test/prealgebra/1356.json"}
n = 0
with open(R + "/math-500_self_excl2.jsonl", "w", encoding="utf-8") as out:
    with open(R + "/math-500_self.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("id") in bad:
                continue
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
print("math-500_self_excl2 samples:", n)
if n != 498:
    raise SystemExit(f"expected 498 rows after dropping the 2 malformed rollouts, got {n}")
PY
  then
    echo "[sft-score] failed to build math-500_self_excl2.jsonl" >&2
    rc=1
  fi
else
  rc=1
fi

if [ "$have_math500" -eq 1 ]; then
  f=$R/math-500_self_excl2.jsonl
  if need_file "$f"; then
    $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language self \
      --control_method lang_select --model_path "$M" > "$L/sft_score_self_math-500_excl2.log" 2>&1 &
    pids+=($!)
  else
    rc=1
  fi
  # The official scorer raises on the 2 malformed rollouts ("Language tag not
  # found", score_eval_data.py:252), so it only sees the pruned 498-sample file
  # above; the tolerant legacy scorer is the only one that reads all 500. Its
  # numbers are fractions, not percentages -- do not compare the two logs.
  f=$R/math-500_self.jsonl
  $V/bin/python -u "$CODE/legacy/score_eval_data_patched.py" --input_file "$f" --language self \
    --control_method lang_select --model_path "$M" > "$L/sft_score_self_math-500_patched.log" 2>&1 &
  pids+=($!)
fi

for ds in aime25 olymmath-easy; do
  f=$R/${ds}_self.jsonl
  if ! need_file "$f"; then rc=1; continue; fi
  $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language self \
    --control_method lang_select --model_path "$M" > "$L/sft_score_self_$ds.log" 2>&1 &
  pids+=($!)
done

# forced: compliant_only (Acc_F) + strict_compliant (Acc*)
for ds in math-500 aime25 olymmath-easy; do
  f=$R/${ds}_multilingual_select.jsonl
  if ! need_file "$f"; then rc=1; continue; fi
  $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language multilingual \
    --control_method lang_select --model_path "$M" --compliant_only \
    > "$L/sft_score_forced_${ds}_accf.log" 2>&1 &
  pids+=($!)
  $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language multilingual \
    --control_method lang_select --model_path "$M" --strict_compliant \
    > "$L/sft_score_forced_${ds}_accstar.log" 2>&1 &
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
# informational only: a missing "Overall" here must not turn a successful run into exit 1
grep -H -e Overall -e Missing $L/sft_score_*.log || true
