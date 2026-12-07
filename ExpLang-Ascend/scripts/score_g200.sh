#!/bin/bash
source "$(dirname "$0")/_env.sh"
# 200 步模型打分：self（math 剔除 1 个畸形样本）+ forced（Acc_F / Acc*）
# 任一输入缺失/为空、内联 python 生成 499 样本失败、或任一打分进程失败
# -> 末尾打印 [g200-score] FAILED 并以非零退出
set -u
M=$EXP/models/qwen3_4b_grpo_200
R=$OUTROOT/qwen3_4b_grpo_200/results
cd "$CODE" || exit 1

rc=0
pids=()

# math-500 self：test/algebra/2780.json 有 6 条缺标签 -> 官方 scorer 会 raise，剔除该样本（499）
have_math500=0
if need_file "$R/math-500_self.jsonl"; then
  have_math500=1
  if ! $V/bin/python - "$R" <<'PY'
import json, sys
R=sys.argv[1].rstrip('/') + '/'
bad='test/algebra/2780.json'
n=0
with open(R+'math-500_self_excl1.jsonl','w') as f:
    for line in open(R+'math-500_self.jsonl'):
        row=json.loads(line)
        if row.get('id')==bad: continue
        f.write(json.dumps(row, ensure_ascii=False)+'\n'); n+=1
print('math-500_self_excl1 samples:', n)
if n != 499:
    raise SystemExit(f'expected 499 rows after dropping the malformed rollout, got {n}')
PY
  then
    echo "[g200-score] failed to build math-500_self_excl1.jsonl" >&2
    rc=1
  fi
else
  rc=1
fi

echo "[g200-score] start $(date -u +%FT%TZ)"
if [ "$have_math500" -eq 1 ]; then
  f=$R/math-500_self_excl1.jsonl
  if need_file "$f"; then
    $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language self \
      --control_method lang_select --model_path "$M" > "$L/g200_score_self_math-500.log" 2>&1 &
    pids+=($!)
  else
    rc=1
  fi
  $V/bin/python -u "$CODE/legacy/score_eval_data_patched.py" --input_file "$R/math-500_self.jsonl" --language self \
    --control_method lang_select --model_path "$M" > "$L/g200_score_self_math-500_patched.log" 2>&1 &
  pids+=($!)
fi

for ds in aime25 olymmath-easy; do
  f=$R/${ds}_self.jsonl
  if ! need_file "$f"; then rc=1; continue; fi
  $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language self \
    --control_method lang_select --model_path "$M" > "$L/g200_score_self_$ds.log" 2>&1 &
  pids+=($!)
done

for ds in math-500 aime25 olymmath-easy; do
  f=$R/${ds}_multilingual_select.jsonl
  if ! need_file "$f"; then rc=1; continue; fi
  $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language multilingual \
    --control_method lang_select --model_path "$M" --compliant_only > "$L/g200_score_forced_${ds}_accf.log" 2>&1 &
  pids+=($!)
  $V/bin/python -u "$CODE/score_eval_data.py" --input_file "$f" --language multilingual \
    --control_method lang_select --model_path "$M" --strict_compliant > "$L/g200_score_forced_${ds}_accstar.log" 2>&1 &
  pids+=($!)
done

if [ ${#pids[@]} -gt 0 ]; then
  wait_all "${pids[@]}" || rc=1
fi
if [ $rc -ne 0 ]; then
  echo "[g200-score] FAILED $(date -u +%FT%TZ)" >&2
  exit $rc
fi
echo "[g200-score] ALLDONE $(date -u +%FT%TZ)"
# informational only: a missing "Overall" here must not turn a successful run into exit 1
grep -H "Overall" $L/g200_score_*.log || true
