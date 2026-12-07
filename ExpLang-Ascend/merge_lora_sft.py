#!/usr/bin/env python
"""Merge a verl LoRA SFT checkpoint into a dense HuggingFace model.

把 verl SFT 的 LoRA checkpoint 合并成稠密 HF 模型。

verl 的 sft_trainer 用 FSDP 保存的是 PeftModel 的全量 state_dict
（键名形如 base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight），
本脚本重建同一结构的 PeftModel、加载权重、merge_and_unload，再按 HF 格式保存。

用法：
  python exp/merge_lora_sft.py \
    --base  $EXP/models/Qwen3-4B \
    --ckpt  $EXP/checkpoints/<run>/global_step_82/model_world_size_1_rank_0.pt \
    --out   $EXP/models/qwen3_4b_sft_ours

注意：world_size>1 时 checkpoint 是分片的（model_world_size_N_rank_R.pt），
需要先在相同 world_size 下合并或改用 verl 的 model_merger；本脚本只处理 world_size=1。
"""
import argparse
import json
import os

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="基座模型目录（如 models/Qwen3-4B）")
    ap.add_argument("--ckpt", required=True, help="model_world_size_1_rank_0.pt")
    ap.add_argument("--out", required=True, help="输出 HF 模型目录")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    ckpt_dir = os.path.dirname(args.ckpt)
    meta_path = os.path.join(ckpt_dir, "lora_train_meta.json")
    meta = {}
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
    r = int(meta.get("r", 8))
    alpha = int(meta.get("lora_alpha", 16))
    print(f"lora_meta: r={r} alpha={alpha} (from {meta_path})")

    dtype = getattr(torch, args.dtype)
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=dtype, device_map="cpu")
    model = get_peft_model(
        base,
        LoraConfig(r=r, lora_alpha=alpha, target_modules="all-linear",
                   task_type="CAUSAL_LM"),
    )
    n_lora = sum(1 for k in model.state_dict() if "lora_" in k)
    print(f"peft model lora tensors: {n_lora}")

    sd = torch.load(args.ckpt, map_location="cpu", mmap=True)
    if isinstance(sd, dict) and "model" in sd and "base_model.model.model.embed_tokens.weight" not in sd:
        sd = sd["model"]
    # A dense/actor checkpoint has no "lora_" keys at all: load_state_dict would
    # report everything as unexpected, missing_lora would be empty, and
    # merge_and_unload() would silently save the untouched base model as "merged".
    if not [k for k in sd if "lora_" in k]:
        raise RuntimeError(
            f"no LoRA tensors in {args.ckpt}: this is not a LoRA checkpoint "
            "(dense merges go through scripts/merge_grpo.sh or verl.model_merger)")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"load_state_dict: missing={len(missing)} unexpected={len(unexpected)}")
    missing_lora = [k for k in missing if "lora_" in k]
    if missing_lora:
        raise RuntimeError(f"checkpoint is missing {len(missing_lora)} LoRA tensors, e.g. {missing_lora[:3]}")
    if missing[:5]:
        print("  missing sample:", missing[:5])
    if unexpected[:5]:
        print("  unexpected sample:", unexpected[:5])

    merged = model.merge_and_unload()
    os.makedirs(args.out, exist_ok=True)
    merged.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base).save_pretrained(args.out)
    print(f"saved dense model to {args.out}")
    total = sum(p.numel() for p in merged.parameters())
    print(f"params: {total/1e9:.3f}B")


if __name__ == "__main__":
    main()
