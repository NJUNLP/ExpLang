import glob, os, json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from math_verify.metric import math_metric
from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig

# EXP 默认是 checkout 的 **父目录**（data/ models/ checkpoints/ 都在这一层），与
# scripts/_env.sh 里 EXP=$(cd "$ROOT/.." && pwd) 的约定一致；需要时用 EXP=... 覆盖。
_HERE = os.path.dirname(os.path.abspath(__file__))       # <repo>/scripts
_REPO = os.path.dirname(_HERE)                           # <repo>
EXP = os.environ.get("EXP") or os.path.dirname(_REPO)    # <repo>/..
fs = sorted(glob.glob(EXP + '/data/rl_raw/all/train-*.parquet'))
os.makedirs(EXP + '/data/rl', exist_ok=True)

# 只读转换需要的三列
dfs = [pd.read_parquet(f, columns=['problem', 'answer', 'uuid']) for f in fs]
df = pd.concat(dfs, ignore_index=True)
n0 = len(df)
df = df[df['uuid'].notna() & df['problem'].notna() & df['answer'].notna()].reset_index(drop=True)
print('shards %d  rows %d (dropped %d null)  unique_uuid %d  dup_uuid_rows %d' % (
    len(fs), len(df), n0 - len(df), df['uuid'].nunique(), df['uuid'].duplicated().sum()), flush=True)

rng = np.random.RandomState(42)
# mask 是在丢弃 uuid/problem/answer 为空的行之后才用 RandomState(42) 抽的：
# 只有原始分片本身没有空行时，这里才与 convert_rl_data_format.py 的切分完全一致。
mask = rng.uniform(0, 1, len(df)) <= 0.99
tr = df[mask].reset_index(drop=True)
te = df[~mask].reset_index(drop=True)
print('train %d  test %d (%.2f%%)' % (len(tr), len(te), 100 * len(te) / len(df)), flush=True)

PROMPT_T = pa.list_(pa.struct([('role', pa.string()), ('content', pa.string())]))
RM_T = pa.struct([('ground_truth', pa.string()), ('style', pa.string())])
EI_T = pa.struct([('index', pa.string())])


def build(sub):
    return pa.table({
        'data_source': pa.array(['open-r1/OpenR1-Math-220k'] * len(sub)),
        'prompt': pa.array([[{'role': 'user', 'content': p}] for p in sub['problem'].tolist()], type=PROMPT_T),
        'ability': pa.array(['math'] * len(sub)),
        'reward_model': pa.array([{'ground_truth': str(a), 'style': 'rule'} for a in sub['answer'].tolist()], type=RM_T),
        'extra_info': pa.array([{'index': u} for u in sub['uuid'].tolist()], type=EI_T),
    })


pq.write_table(build(tr), EXP + '/data/rl/all-train.parquet')
pq.write_table(build(te), EXP + '/data/rl/all-test.parquet')
sel = tr.iloc[sorted(rng.permutation(len(tr))[:51200])].reset_index(drop=True)
pq.write_table(build(sel), EXP + '/data/rl/all-train-51200.parquet')
print('written: all-train / all-test / all-train-51200(=51200 rows)', flush=True)

# ---- 统计：prompt 长度 ----
tok = AutoTokenizer.from_pretrained(EXP + '/models/Qwen3-4B', use_fast=True)
n = min(20000, len(tr))
lens = np.empty(n, dtype=np.int32)
for i in range(n):
    p = tr['problem'].iat[i]
    s = tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False,
                                add_generation_prompt=True, enable_thinking=True)
    lens[i] = len(tok(s)['input_ids'])
print('prompt tokens (n=%d sample): mean=%.0f p50=%d p95=%d p99=%d max=%d  >2048=%.2f%%' % (
    n, lens.mean(), np.percentile(lens, 50), np.percentile(lens, 95), np.percentile(lens, 99),
    lens.max(), 100 * (lens > 2048).mean()), flush=True)

# ---- 统计：ground_truth 可解析率 ----
vf = math_metric(gold_extraction_target=(LatexExtractionConfig(),),
                 pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()))
m = min(2000, len(tr))
ok = 0
bad = []
for i in range(m):
    ans = str(tr['answer'].iat[i])
    gold = '\\boxed{' + ans + '}'
    try:
        s, _ = vf([gold], [gold])   # gold 自比：能解析且判等即 1.0
        if s > 0.5:
            ok += 1
        else:
            bad.append(ans)
    except Exception:
        bad.append(ans)
print('ground_truth parse/self-verify rate: %d/%d = %.2f%%  bad_examples=%s' % (
    ok, m, 100 * ok / m, bad[:10]), flush=True)
print('DONE_RL_PREP', flush=True)
