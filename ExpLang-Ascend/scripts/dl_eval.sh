#!/bin/bash
source "$(dirname "$0")/_env.sh"
# Download / verify the evaluation sets used by the inference scripts.
#
# The scripts read them from <repo>/data/ (git-ignored):
#
#   data/math-500/test-00000-of-00001.parquet        problem, solution, answer, subject, level, unique_id  (500 rows)
#   data/aime_2025/train-00000-of-00001.parquet      id, problem, answer                                 (30 rows)
#   data/olymmath/en-easy/test-00000-of-00001.parquet problem, answer, subject, unique_id                (100 rows)
#
# MATH-500 and AIME-2025 come from the HuggingFace datasets cited in the paper
# (HuggingFaceH4/MATH-500, yentinglin/aime_2025). The OlymMATH en-easy subset
# (Sun et al., 2025, arXiv:2503.21380) is not fetched automatically: download
# the en-easy split of OlymMATH and convert it to a parquet with the columns
# above, or point the driver at it with `--dataset olymmath-easy` after placing
# it at data/olymmath/en-easy/.
set -u
cd "$CODE" || exit 1
mkdir -p data/math-500 data/aime_2025 data/olymmath/en-easy

$V/bin/python - <<'PY'
import os
import sys

from datasets import load_dataset

targets = [
    ("HuggingFaceH4/MATH-500", "test", "data/math-500/test-00000-of-00001.parquet"),
    ("yentinglin/aime_2025", "train", "data/aime_2025/train-00000-of-00001.parquet"),
]
required = {
    "data/math-500/test-00000-of-00001.parquet": ["problem", "answer", "unique_id"],
    "data/aime_2025/train-00000-of-00001.parquet": ["id", "problem", "answer"],
}

rc = 0
for repo, split, out in targets:
    if os.path.exists(out) and os.path.getsize(out) > 0:
        print(f"[skip] {out} exists")
        continue
    try:
        ds = load_dataset(repo, split=split)
        missing = [c for c in required[out] if c not in ds.column_names]
        if missing:
            raise SystemExit(f"{repo}: missing columns {missing} (got {ds.column_names})")
        ds.to_parquet(out)
        print(f"[ok] {repo} -> {out} ({len(ds)} rows)")
    except Exception as exc:
        print(f"[fail] {repo}: {type(exc).__name__}: {exc}", file=sys.stderr)
        rc = 1

oly = "data/olymmath/en-easy/test-00000-of-00001.parquet"
if os.path.exists(oly) and os.path.getsize(oly) > 0:
    print(f"[ok] {oly} present")
else:
    print(
        "[manual] data/olymmath/en-easy/test-00000-of-00001.parquet is missing.\n"
        "         OlymMATH en-easy (Sun et al., 2025, arXiv:2503.21380): place the\n"
        "         100-problem en-easy split at that path, columns: problem, answer,\n"
        "         subject, unique_id.",
        file=sys.stderr,
    )
    rc = 1
sys.exit(rc)
PY
rc=$?
[ "$rc" -eq 0 ] && echo EVAL_DATA_DONE || echo EVAL_DATA_INCOMPLETE
exit $rc
