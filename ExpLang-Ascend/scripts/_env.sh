#!/bin/bash
# Shared environment for the ExpLang-Ascend drivers.
#
# Layout assumed by the drivers (the one used for the paper runs):
#
#   $EXP/
#   |-- exp/            <- this repository (the code root)
#   |-- data/           <- training data built by scripts/prep_*.py
#   |-- models/         <- base / released / merged HF models
#   |-- checkpoints/    <- verl checkpoints
#   `-- pylibs/         <- side-loaded math-verify / lingua / ...
#
# The evaluation sets live inside the checkout, under <repo>/data/
# ({math-500,aime_2025,olymmath}/...; see the "Evaluation data" section of
# README.md). That directory is git-ignored.
#
# Everything below can be overridden from the environment, or from a
# per-machine file scripts/_env.local.sh (git-ignored) that is sourced first:
#
#   export EXP=/data/exp
#   export V=/opt/venv
#   export DEVS_TRAIN=0,1,2,3,4,5,6,7
#   export DEVS_GEN="0 1 2 3 4 5 6 7"

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -f "$ROOT/scripts/_env.local.sh" ] && . "$ROOT/scripts/_env.local.sh"

# $EXP defaults to the parent of the checkout, i.e. the sibling layout above.
EXP=${EXP:-$(cd "$ROOT/.." && pwd)}
CODE=${CODE:-$ROOT}
# Results and logs default to the checkout itself (out/ and logs/ are ignored
# by git); they do not have to live under a fixed $EXP/exp path.
WORK=${WORK:-$ROOT}
V=${V:-$EXP/venv}
PYLIBS=${PYLIBS:-$EXP/pylibs}

OUTROOT=${OUTROOT:-$WORK/out}
L=${L:-$WORK/logs}

# NPU ids used by the drivers.
#   DEVS_TRAIN : comma separated list for GRPO training (8 chips in the paper runs)
#   DEVS_GEN   : pool for generation/evaluation drivers; the i-th entry is taken
#                with `dev i`. The default is the chip range used by the paper
#                runs (2..15); change it to whatever is free on your machine.
DEVS_TRAIN=${DEVS_TRAIN:-0,1,2,3,4,5,6,7}
DEVS_GEN=${DEVS_GEN:-2 3 4 5 6 7 8 9 10 11 12 13 14 15}

export EXP CODE WORK V PYLIBS OUTROOT L DEVS_TRAIN DEVS_GEN
export PYTHONPATH="$PYLIBS:$CODE:${PYTHONPATH:-}"

if [ ! -x "$V/bin/python" ]; then
  echo "[_env] WARNING: no python at V=$V/bin/python." >&2
  echo "[_env]   export V=/path/to/the/python-env (see README 'Environment')." >&2
fi
mkdir -p "$L" 2>/dev/null || true

# ---------------------------------------------------------------------------
# Helpers shared by the drivers
# ---------------------------------------------------------------------------

# Number of ids in a comma or space separated list: ndev "0,1,2" -> 3
ndev() {
  local list=${1//,/ }
  set -- $list
  echo $#
}

# i-th NPU id of $DEVS_GEN (0-based): dev 0 -> first id.
# It only warns and falls back to 0 when the pool is exhausted, so every driver
# that indexes the pool must call `need_devs N || exit 1` first.
dev() {
  local -a ids=(${DEVS_GEN//,/ })
  local i=${1:-0}
  if [ "$i" -lt "${#ids[@]}" ]; then
    printf '%s\n' "${ids[$i]}"
  else
    echo "[_env] DEVS_GEN has only ${#ids[@]} ids, asked for #$((i + 1)); using 0" >&2
    printf '0\n'
  fi
}

# Abort unless $DEVS_GEN provides at least $1 *distinct* chips (duplicates are
# not counted: "2 2 2" is one chip, not three).
need_devs() {
  local want=$1 have
  have=$(for d in ${DEVS_GEN//,/ }; do printf '%s\n' "$d"; done | sort -u | wc -l | tr -d ' ')
  if [ "$have" -lt "$want" ]; then
    echo "[_env] this driver needs at least $want chips, DEVS_GEN has $have distinct:" \
      "set DEVS_GEN=\"0 1 2 ...\" for your machine." >&2
    return 1
  fi
}

# Abort unless every shard of one dataset is on disk and non-empty:
#   need_shards <dir> <prefix> <n>   ->  <dir>/<prefix><0..n-1>of<n>.jsonl
need_shards() {
  local dir=$1 pre=$2 n=$3 j rc=0
  for j in $(seq 0 $((n - 1))); do
    if [ ! -s "$dir/${pre}${j}of${n}.jsonl" ]; then
      echo "[_env] missing shard: $dir/${pre}${j}of${n}.jsonl" >&2
      rc=1
    fi
  done
  return $rc
}

# Abort unless every given path exists and is non-empty.
need_file() {
  local f rc=0
  for f in "$@"; do
    if [ ! -s "$f" ]; then
      echo "[_env] missing or empty: $f" >&2
      rc=1
    fi
  done
  return $rc
}

# wait for the given pids, non-zero if any of them failed
wait_all() {
  local rc=0 p
  for p in "$@"; do
    wait "$p" || rc=1
  done
  return $rc
}

# Kill only processes owned by the current user and scoped to this workspace.
# The original drivers killed every verl/VLLM process on the machine, which is
# unsafe on a shared server.
kill_own() {
  local pat="$1" scope="${2:-$EXP}" uid pid
  uid=$(id -u)
  ps -eo pid=,uid=,cmd= 2>/dev/null \
    | awk -v u="$uid" -v p="$pat" -v s="$scope" -v me="$$" '$1 != me && $2 == u && $0 ~ p && (s == "" || $0 ~ s) {print $1}' \
    | while read -r pid; do
        [ -n "$pid" ] && kill -9 "$pid" 2>/dev/null || true
      done
}

# Kill only this user's orphaned VLLM workers whose command line mentions $EXP.
clean_orphans_own() {
  local uid pid
  uid=$(id -u)
  ps -eo pid=,ppid=,uid=,comm=,cmd= 2>/dev/null \
    | awk -v u="$uid" -v e="${EXP:-}" -v me="$$" '$1 != me && $3 == u && $2 == 1 && $4 ~ /^VLLM/ && (e == "" || $0 ~ e) {print $1}' \
    | while read -r pid; do
        [ -n "$pid" ] && kill -9 "$pid" 2>/dev/null || true
      done
}
