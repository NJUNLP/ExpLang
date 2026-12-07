#!/bin/bash
source "$(dirname "$0")/_env.sh"
set -u
cd "$CODE" || exit 1
# Single-chip SFT: the chip is the first id of DEVS_GEN (not DEVS_TRAIN, which
# the GRPO drivers use); `dev 0` warns and falls back to 0 if the pool is empty.
need_devs 1 || exit 1
export ASCEND_RT_VISIBLE_DEVICES=$(dev 0)
echo "[driver] start_utc=$(date -u +%FT%TZ) chip=$ASCEND_RT_VISIBLE_DEVICES py=$V"
$V/bin/torchrun --nproc_per_node=1 --master_port=29521 \
  -m verl.trainer.sft_trainer \
  data.train_files=$EXP/data/sft/baseline.parquet \
  data.messages_key=messages data.max_length=8192 data.truncation=error \
  data.custom_cls.path=$CODE/sft_dataset_whole.py \
  data.custom_cls.name=WholeChatSFTDataset \
  data.train_batch_size=68 data.micro_batch_size_per_gpu=2 \
  data.use_dynamic_bsz=True data.max_token_len_per_gpu=8192 \
  data.num_workers=4 \
  model.path=$EXP/models/Qwen3-4B \
  model.lora_rank=8 model.lora_alpha=16 model.target_modules=all-linear \
  model.use_remove_padding=False \
  engine.use_torch_compile=False engine.model_dtype=bf16 \
  optim.lr=1e-4 optim.lr_scheduler_type=cosine optim.lr_warmup_steps_ratio=0.1 \
  trainer.total_training_steps=106 trainer.total_epochs=1 \
  trainer.save_freq=53 trainer.max_ckpt_to_keep=2 \
  trainer.logger=[console] trainer.project_name=exp_lang \
  trainer.experiment_name=sft_ctrl \
  trainer.default_local_dir=$EXP/checkpoints/sft_ctrl
rc=$?
echo "[driver] exit=$rc end_utc=$(date -u +%FT%TZ)"
exit $rc
