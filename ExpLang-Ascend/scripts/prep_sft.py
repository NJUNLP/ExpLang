import json, os, subprocess
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

# EXP 默认是 checkout 的 **父目录**（data/ models/ checkpoints/ 都在这一层），与
# scripts/_env.sh 里 EXP=$(cd "$ROOT/.." && pwd) 的约定一致；需要时用 EXP=... 覆盖。
_HERE = os.path.dirname(os.path.abspath(__file__))       # <repo>/scripts
_REPO = os.path.dirname(_HERE)                           # <repo>
EXP = os.environ.get("EXP") or os.path.dirname(_REPO)    # <repo>/..
RAW = EXP + '/data/sft_raw'
OUT = EXP + '/data/sft'
BASE = 'https://hf-mirror.com/datasets/RiverGao/Qwen3-32B-LangSelect-Thinking-SFT-v2/resolve/main'
# 原始路径 -> 本地扁平文件名（只下载真正会被读取的两个转换结果；
# openr1-math/train.parquet 从未被读取，已不再下载）
FILES = {
    'converted/openr1-math_train.jsonl': 'converted_openr1-math_train.jsonl',
    'baseline/openr1-math_train_baseline.jsonl': 'baseline_openr1-math_train_baseline.jsonl',
}
os.makedirs(RAW, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

for remote, flat in FILES.items():
    dst = os.path.join(RAW, flat)
    if not (os.path.exists(dst) and os.path.getsize(dst) > 0):
        print('download', remote, flush=True)
        # -f: 404/403 不回写错误页面；check=True 让 curl 失败直接抛出
        subprocess.run(['curl', '-fsSL', '--retry', '8', '-o', dst, BASE + '/' + remote], check=True)
        if not (os.path.exists(dst) and os.path.getsize(dst) > 0):
            raise SystemExit('download failed (empty file): ' + dst)
    print('%-48s %d bytes' % (flat, os.path.getsize(dst)))


def load(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


ours = load(RAW + '/converted_openr1-math_train.jsonl')
base = load(RAW + '/baseline_openr1-math_train_baseline.jsonl')
print('ours n=%d  base n=%d' % (len(ours), len(base)), flush=True)
print('messages type:', type(ours[0]['messages']).__name__,
      'roles:', [m['role'] for m in ours[0]['messages']], flush=True)

# 标签严格格式检查（Ours）
import re
pat = re.compile(r'^<lang_select>\n([a-z]{2})\n</lang_select>\n<think>\n')
ok = sum(1 for r in ours if pat.match(r['messages'][-1]['content']))
print('strict tag format: %d/%d' % (ok, len(ours)), flush=True)


def build(rows, out):
    recs = [{'id': r['id'], 'messages': r['messages']} for r in rows]
    pd.DataFrame(recs).to_parquet(out, index=False)
    return recs


recs_o = build(ours, OUT + '/explang.parquet')
recs_b = build(base, OUT + '/baseline.parquet')

tok = AutoTokenizer.from_pretrained(EXP + '/models/Qwen3-4B', use_fast=True)


def stats(recs, label, cutoff=8192):
    tot = []
    asst = []
    for r in recs:
        s = tok.apply_chat_template(r['messages'], tokenize=False)
        tot.append(len(tok(s)['input_ids']))
        asst.append(len(tok(r['messages'][-1]['content'], add_special_tokens=False)['input_ids']))
    tot = np.array(tot)
    asst = np.array(asst)
    print('%-10s n=%4d  total: mean=%4.0f p50=%4d p95=%4d max=%5d  >%d=%d (%.1f%%)   assistant: mean=%4.0f p95=%4d max=%5d' % (
        label, len(recs), tot.mean(), np.percentile(tot, 50), np.percentile(tot, 95), tot.max(),
        cutoff, (tot > cutoff).sum(), 100 * (tot > cutoff).mean(),
        asst.mean(), np.percentile(asst, 95), asst.max()), flush=True)


stats(recs_o, 'explang')
stats(recs_b, 'baseline')
ids = [r['id'] for r in recs_o]
print('explang unique ids %d / %d  (同题不同语言，属设计)' % (len(set(ids)), len(ids)), flush=True)
print('empty assistant: %d' % sum(1 for r in recs_o if not r['messages'][-1]['content'].strip()), flush=True)
print('DONE_SFT_PREP', flush=True)
