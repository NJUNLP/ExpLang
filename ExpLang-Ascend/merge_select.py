"""Merge the forced-setting (``--lang_select``) per-language shards.

Usage::

    $V/bin/python merge_select.py <results_dir> <dataset> <out.jsonl> [--expect N]

Reads ``{dataset}_select_lang{lang}_shard*of*.jsonl`` for the 12 *seen*
languages and concatenates the responses of each problem.

It fails loudly instead of writing a short file (a crashed language process used
to be invisible):
  * each of the 12 languages must have at least one shard file;
  * the total number of shard files must equal ``--expect`` (default 12; 0
    disables this second check);
  * every problem must end up with exactly one response per shard file.

The language list is explicit on purpose: the held-out languages (id/he/ro/sw,
Table 4) use the same file-name pattern and may share the same results
directory, so a bare ``select_lang*`` glob would silently merge 16 languages
into a file that is supposed to hold 12 (one generation per seen language).
"""
import argparse
import glob
import json
import os

# Table 3 languages (seen, non-English -- "en" is evaluated separately).
LANGS = ['zh', 'es', 'fr', 'de', 'ja', 'ru', 'it', 'pt', 'ko', 'ar', 'th', 'vi']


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
            f'[{args.dataset}] missing forced-language shards for {missing}; '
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
