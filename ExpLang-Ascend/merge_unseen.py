"""Merge the held-out-language shards (Table 4, one generation per language).

Usage::

    $V/bin/python merge_unseen.py <results_dir> <dataset> <out.jsonl> [--expect N]

Reads ``{dataset}_select_lang{lang}_shard*of*.jsonl`` for ``id, he, ro, sw`` and
fails loudly if a language is missing or a problem does not get one response per
shard file (Table 4 is n=4: a 3-language merge used to look like success).

``merge_select.py`` covers the 12 seen languages and filters by an explicit
list, so the two merges never mix.
"""
import argparse
import glob
import json
import os

LANGS = ['id', 'he', 'ro', 'sw']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results_dir')
    ap.add_argument('dataset')
    ap.add_argument('out')
    ap.add_argument('--expect', type=int, default=len(LANGS),
                    help='expected number of shard files (0 = do not check)')
    args = ap.parse_args()

    by_lang = {}
    for lang in LANGS:
        by_lang[lang] = sorted(glob.glob(
            os.path.join(args.results_dir, f'{args.dataset}_select_lang{lang}_shard*of*.jsonl')))
    files = [p for lang in LANGS for p in by_lang[lang]]

    missing = [lang for lang in LANGS if not by_lang[lang]]
    if missing:
        raise SystemExit(
            f'[{args.dataset}] missing held-out-language shards for {missing}; '
            f'found {len(files)} files under {args.results_dir}')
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
