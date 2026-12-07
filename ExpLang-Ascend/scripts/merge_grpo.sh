#!/bin/bash
# Merge a verl FSDP actor checkpoint into a dense HF model.
#
# Usage:
#   bash scripts/merge_grpo.sh $EXP/checkpoints/grpo_200/global_step_200/actor \
#       $EXP/models/qwen3_4b_grpo_200
#
# For LoRA SFT checkpoints use merge_lora_sft.py instead (those are world_size=1).
source "$(dirname "$0")/_env.sh"
set -eu

if [ "$#" -ne 2 ]; then
    echo "usage: $0 <checkpoint/actor> <target_dir>" >&2
    exit 2
fi

SRC=$1
DST=$2
if [ ! -d "$SRC" ]; then
    echo "no such checkpoint directory: $SRC" >&2
    exit 2
fi

"$V/bin/python" -m verl.model_merger merge --backend fsdp --local_dir "$SRC" --target_dir "$DST"
