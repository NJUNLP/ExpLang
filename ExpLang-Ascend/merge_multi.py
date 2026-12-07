"""Merge the prefix-based multi-language shards.

Usage::

    $V/bin/python merge_multi.py <results_dir> <dataset> <out.jsonl> [--expect N]

Reads ``{dataset}_multi_lang{lang}_shard*of*.jsonl`` (prefix setting, Table 1 /
Table 3 baselines) and concatenates the responses of each problem. The held-out
languages are written as ``select_lang*`` by ``run_unseen.sh``, so they cannot be
picked up here.

Fails loudly if the number of shard files is not ``--expect`` (default 12, one
per non-English language; 0 disables the check) or if the merged problems do not
all have one response per shard file.
"""
import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results_dir')
    ap.add_argument('dataset')
    ap.add_argument('out')
    ap.add_argument('--expect', type=int, default=12,
                    help='expected number of shard files (0 = do not check)')
    args = ap.parse_args()

    files = sorted(glob.glob(
        os.path.join(args.results_dir, f'{args.dataset}_multi_lang*_shard*of*.jsonl')))
    if not files:
        raise SystemExit(f'[{args.dataset}] no {args.dataset}_multi_lang* files under '
                         f'{args.results_dir}')
    if args.expect and len(files) != args.expect:
        raise SystemExit(
            f'[{args.dataset}] expected {args.expect} shard files, found {len(files)}: {files}')

    recs = {}
    for p in files:
        with open(p, encoding='utf-8') as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                rec = recs.setdefault(r['id'], {'id': r['id'], 'reference': r['reference'],
                                                'responses': []})
                rec['responses'].extend(r['responses'])
    if not recs:
        raise SystemExit(f'[{args.dataset}] no problems merged from {len(files)} files')

    counts = sorted({len(v['responses']) for v in recs.values()})
    if counts != [len(files)]:
        raise SystemExit(
            f'[{args.dataset}] incomplete merge: responses per problem {counts}, '
            f'expected {len(files)} (one per shard file)')

    with open(args.out, 'w', encoding='utf-8') as f:
        for v in recs.values():
            f.write(json.dumps(v, ensure_ascii=False) + '\n')
    print(f'[{args.dataset}] files {len(files)} problems {len(recs)} '
          f'resp_per_problem {counts} -> {args.out}')


if __name__ == '__main__':
    main()
