#!/bin/bash
source "$(dirname "$0")/_env.sh"
# 下载 OpenR1-Math-220k 的 20 个 parquet 分片
# curl 带 --fail：404/403 不会把错误页面写成非空文件；分片缺失/为空就删残留并非零退出。
set -u
D=$EXP/data/rl_raw/all
BASE=https://hf-mirror.com/datasets/open-r1/OpenR1-Math-220k/resolve/main
mkdir -p "$D"
for i in $(seq -w 0 19); do
  f=all/train-000$i-of-00020.parquet
  out=$D/train-000$i-of-00020.parquet
  [ -s "$out" ] && continue
  curl -fsSL -C - --retry 8 --retry-delay 3 -o "$out" "$BASE/$f" || rm -f "$out"
  [ -s "$out" ] || { rm -f "$out"; echo "FAIL $out" >&2; exit 1; }
  echo "OK $i $(stat -c%s "$out")"
done
echo RL_DL_DONE
