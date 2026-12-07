#!/bin/bash
source "$(dirname "$0")/_env.sh"
# 阶段 3 · L4c（可续跑版）：参数化步数/ckpt/续跑
set -u
STEPS=${STEPS:-200}
OUT=${OUT:-$EXP/checkpoints/grpo_l4c}
SAVE_FREQ=${SAVE_FREQ:-10}
RESUME_MODE=${RESUME_MODE:-disable}
EXP_NAME=${EXP_NAME:-grpo_l4c}
DIAG=${DIAG:-$L/exp_lang_reward_l4c.log}
cd "$CODE" || exit 1
export ASCEND_RT_VISIBLE_DEVICES=$DEVS_TRAIN
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export EXP_LANG_SWITCH_STEP=${SWITCH_STEP:-51}
export EXP_LANG_KV=1.0
export EXP_LANG_LOG_PATH=$DIAG
echo "[l4c] start_utc=$(date -u +%FT%TZ) steps=$STEPS out=$OUT resume=$RESUME_MODE save_freq=$SAVE_FREQ"
$V/bin/python -u -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="['$EXP/data/rl/all-train-51200.parquet']" \
  data.val_files="['$EXP/data/rl/all-test.parquet']" \
  data.train_batch_size=32 \
  data.max_prompt_length=2048 \
  data.max_response_length=4096 \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  data.seed=${DSEED:-1} \
  actor_rollout_ref.model.path=$EXP/models/qwen3_4b_sft_ours \
  actor_rollout_ref.model.use_remove_padding=False \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192 \
  actor_rollout_ref.actor.ppo_mini_batch_size=16 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.actor.checkpoint.save_contents=[model] \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.max_model_len=8192 \
  actor_rollout_ref.rollout.enable_prefix_caching=False \
  +actor_rollout_ref.rollout.agent.agent_loop_manager_class=exp_lang_agent_loop.ExpLangAgentLoopManager \
  reward.reward_manager.source=importlib \
  reward.reward_manager.name=ExpLangRewardManager \
  reward.reward_manager.module.path=$CODE/exp_lang_reward_manager.py \
  reward.num_workers=8 \
  trainer.logger=[console] \
  trainer.project_name=exp_lang \
  trainer.experiment_name=$EXP_NAME \
  trainer.use_v1=False \
  trainer.nnodes=1 \
  trainer.n_gpus_per_node=$(ndev "$DEVS_TRAIN") \
  trainer.total_epochs=1 \
  trainer.total_training_steps=$STEPS \
  trainer.val_before_train=False \
  trainer.test_freq=-1 \
  trainer.save_freq=$SAVE_FREQ \
  +trainer.max_actor_ckpt_to_keep=2 \
  trainer.resume_mode=$RESUME_MODE \
  trainer.default_local_dir=$OUT
rc=$?
echo "[l4c] exit=$rc end_utc=$(date -u +%FT%TZ)"
exit $rc
