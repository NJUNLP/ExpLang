#!/bin/bash
source "$(dirname "$0")/_env.sh"
# 下载官方训练后模型 RiverGao/qwen3_4b_openr1-math_explang (2 shards, 8.84 GB)
# 用 curl 并行拉分片（HF 客户端在超大文件上容易卡死）
# 所有 curl 都带 --fail：404/403 不会把错误页面写成非空文件；任一文件缺失/为空
# 就删掉残留并以非零退出，避免半截文件被下一次的 [ -s ] 跳过。
set -u
D=$EXP/models/qwen3_4b_explang
BASE=https://hf-mirror.com/RiverGao/qwen3_4b_openr1-math_explang/resolve/main
mkdir -p "$D"

SMALL="config.json generation_config.json model.safetensors.index.json tokenizer_config.json tokenizer.json vocab.json merges.txt special_tokens_map.json added_tokens.json chat_template.jinja"
for f in $SMALL; do
  out=$D/$f
  [ -s "$out" ] && continue
  curl -fsSL --retry 8 --retry-delay 3 -o "$out" "$BASE/$f" || rm -f "$out"
  [ -s "$out" ] || { rm -f "$out"; echo "FAIL $out" >&2; exit 1; }
  echo "OK $f $(stat -c%s "$out")"
done

# 大文件分片并行拉；每片单独看 curl 退出码 + 非空，失败时删掉残留（否则下次会被 [ -s ] 跳过）
pids=()
files=()
for f in model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
  out=$D/$f
  [ -s "$out" ] && continue
  curl -fsSL -C - --retry 8 --retry-delay 3 -o "$out" "$BASE/$f" &
  pids+=($!)
  files+=("$out")
done
bad=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}" || [ ! -s "${files[$i]}" ]; then
    rm -f "${files[$i]}"
    echo "FAIL ${files[$i]}" >&2
    bad=1
  fi
done
[ "$bad" -eq 0 ] || exit 1

# ---- Qwen3-4B base (3 shards) ----
DQ=$EXP/models/Qwen3-4B
BASEQ=https://hf-mirror.com/Qwen/Qwen3-4B/resolve/main
mkdir -p "$DQ"
# NOTE: only files that really exist in Qwen/Qwen3-4B. That repo has no
# special_tokens_map.json / added_tokens.json / chat_template.jinja (the released
# ExpLang repo does, the base repo does not); a missing name makes the `-f` curl
# fail and would abort the whole script before any weight is fetched.
QSMALL="config.json generation_config.json model.safetensors.index.json tokenizer_config.json tokenizer.json vocab.json merges.txt"
for f in $QSMALL; do
  out=$DQ/$f
  [ -s "$out" ] && continue
  curl -fsSL --retry 8 --retry-delay 3 -o "$out" "$BASEQ/$f" || rm -f "$out"
  [ -s "$out" ] || { rm -f "$out"; echo "FAIL $out" >&2; exit 1; }
  echo "OK Qwen3-4B/$f $(stat -c%s "$out")"
done

pids=()
files=()
for f in model-00001-of-00003.safetensors model-00002-of-00003.safetensors model-00003-of-00003.safetensors; do
  out=$DQ/$f
  [ -s "$out" ] && continue
  curl -fsSL -C - --retry 8 --retry-delay 3 -o "$out" "$BASEQ/$f" &
  pids+=($!)
  files+=("$out")
done
bad=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}" || [ ! -s "${files[$i]}" ]; then
    rm -f "${files[$i]}"
    echo "FAIL ${files[$i]}" >&2
    bad=1
  fi
done
[ "$bad" -eq 0 ] || exit 1

echo "=== sizes ==="
ls -l "$D"
ls -l "$DQ"
echo DL_DONE
