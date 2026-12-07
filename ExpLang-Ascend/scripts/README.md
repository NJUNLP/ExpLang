# Ascend drivers

All shell drivers source `scripts/_env.sh`, which defines:

| variable | default | meaning |
|---|---|---|
| `EXP` | parent of this checkout | data / models / checkpoints / pylibs root |
| `CODE` | repo root | this repository (code) |
| `WORK` | repo root | output root (`out/`, `logs/`); both are git-ignored |
| `OUTROOT` | `$WORK/out` | evaluation results and generations |
| `L` | `$WORK/logs` | logs |
| `V` | `$EXP/venv` | Python / verl environment |
| `PYLIBS` | `$EXP/pylibs` | side-loaded math-verify / lingua / ... |
| `DEVS_TRAIN` | `0,1,2,3,4,5,6,7` | NPU ids for GRPO training (comma separated) |
| `DEVS_GEN` | `2 3 4 5 6 7 8 9 10 11 12 13 14 15` | NPU pool for generation/evaluation |

Override any of them from the environment, e.g. `EXP=/data/exp V=/opt/venv bash scripts/run_self.sh`.
Every value can also be put in `scripts/_env.local.sh` (git-ignored; copy
`_env.local.example.sh`). Evaluation drivers take the i-th id of `DEVS_GEN` with `dev i` and
abort via `need_devs` when the pool is too small: 14 chips for `run_en.sh`, `run_ds2.sh`,
`run_self.sh` and `run_self_sft.sh`; 12 for `run_forced.sh`, `run_forced_sft.sh`,
`run_forced_rlctrl.sh`, `run_forced_rlnaive.sh`, `run_unseen.sh`, `matrix_en5.sh`,
`run_self_g200.sh` and `run_self_rlnaive.sh`; 11 for `run_self_rlctrl.sh`; 8 for
`run_self_sftctrl.sh` (two phases reusing chips); 6 for `run_forced_g200.sh` and
`run_forced_sftctrl_prefix.sh`. GRPO drivers take `DEVS_TRAIN` and set
`trainer.n_gpus_per_node` from it; the SFT drivers use `dev 0`.

`_env.sh` also provides `kill_own <pattern> [scope]` and `clean_orphans_own`, which only touch
processes owned by the current user **and** whose command line mentions `$EXP` (the original
drivers killed every VLLM/verl process on the machine), plus `need_file` / `wait_all`, used by
the scoring drivers to fail loudly instead of reporting success with missing inputs.

## Data

| script | purpose |
|---|---|
| `dl_rl.sh` | download the 20 OpenR1-Math-220k parquet shards |
| `dl_model.sh` | download Qwen3-4B (3 shards) and the released ExpLang model (2 shards) |
| `dl_eval.sh` | download / verify MATH-500, AIME-2025 and the OlymMATH en-easy layout used by the inference scripts |
| `prep_sft.py` | download the released SFT JSONL and build `data/sft/{explang,baseline}.parquet` |
| `prep_rl.py` | build `data/rl/{all-train,all-test,all-train-51200}.parquet` from OpenR1-Math-220k |

`prep_sft.py` / `prep_rl.py` read `EXP` from the environment (default: the parent of the
checkout, the same default as `_env.sh`); set `EXP` before running them. `prep_sft.py` downloads
the released SFT JSONL from `hf-mirror.com` with `curl --fail` (a 404 leaves no truncated file
behind); `prep_rl.py` downloads nothing -- it converts what `dl_rl.sh` already fetched.

## SFT

| script | purpose |
|---|---|
| `run_sft_ours.sh` | LoRA SFT of ExpLang data, 82 steps, batch 89, r=8/alpha=16 |
| `run_sft_ctrl.sh` | LoRA SFT of the baseline data, 106 steps, batch 68 |

Merge the LoRA checkpoint with `merge_lora_sft.py` (world_size=1), e.g.
`$V/bin/python merge_lora_sft.py --base $EXP/models/Qwen3-4B --ckpt $EXP/checkpoints/sft_ours/global_step_82/model_world_size_1_rank_0.pt --out $EXP/models/qwen3_4b_sft_ours`.

## GRPO

| script | purpose |
|---|---|
| `run_grpo_l4c.sh` | two-stage GRPO (Ours); 200 steps by default, `SWITCH_STEP=51` |
| `run_grpo_ctrl.sh` | vanilla GRPO from SFT-Ctrl |
| `run_grpo_naive.sh` | vanilla GRPO from base Qwen3-4B |
| `supervisor_200_v3.sh` | 10-step chunked/resumable driver for `run_grpo_l4c.sh` |
| `supervisor_rlctrl.sh` | chunked driver for `run_grpo_ctrl.sh` |
| `supervisor_rlnaive.sh` | chunked driver for `run_grpo_naive.sh` |
| `wd5.sh` | py-spy stall watchdog used by the supervisors (`$3` = process pattern; install `py-spy` or set `PS=`) |

Merge a FSDP actor checkpoint into a dense HF model with `merge_grpo.sh`
(or directly `python -m verl.model_merger merge --backend fsdp --local_dir ... --target_dir ...`).
Use `merge_lora_sft.py` for the LoRA SFT checkpoints instead.

## Generation / evaluation

| script | model | purpose |
|---|---|---|
| `run_en.sh` | base Qwen3-4B | MATH-500 en (8 shards) + multi (6 pairs), then merge |
| `run_ds2.sh` | base Qwen3-4B | AIME-25 / OlymMATH en + multi, then merge |
| `run_self.sh` | released Explang | self setting, 14 chips |
| `run_forced.sh` | released Explang | forced tag+prefix, 12 languages |
| `run_self_sft.sh` / `run_forced_sft.sh` | SFT-Ours | self / forced |
| `run_self_sftctrl.sh` / `run_forced_sftctrl_prefix.sh` | SFT-Ctrl | self / forced (prefix) |
| `run_self_rlctrl.sh` / `run_forced_rlctrl.sh` | RL-Ctrl | self / forced (prefix) |
| `run_self_rlnaive.sh` / `run_forced_rlnaive.sh` | RL-Naive | self / forced (prefix) |
| `run_self_g200.sh` / `run_forced_g200.sh` | 200-step Ours | self / forced |
| `run_unseen.sh` | base / RL-Ctrl / 200-step Ours | Table 4 unseen languages |
| `matrix_en5.sh` | 5 self-trained models | en for math-500 / aime25 / olymmath-easy |

`run_scores.sh` scores the released Explang model; it requires `run_self.sh` and `run_forced.sh`
first. `score_g200.sh` scores both self and forced, so run it once after both `run_self_g200.sh`
and `run_forced_g200.sh`.

All generation drivers use the vLLM default `enforce_eager=False`. The archived base-multi rows
of Table 1 were produced with `--eager`; pass `--eager` to `multi_lang.py` to match them exactly.

## Scoring

| script | model |
|---|---|
| `run_scores.sh` | released Explang (self + forced) |
| `score_sft.sh` | SFT-Ours |
| `score_sftctrl.sh` | SFT-Ctrl |
| `score_rlctrl.sh` | RL-Ctrl |
| `score_rlnaive.sh` | RL-Naive |
| `score_g200.sh` | 200-step Ours (self + forced) |
| `score_unseen.sh` | Table 4 unseen (base / RL-Ctrl / 200-step Ours) |
| `score_en.sh` | en rows for the 5 self-trained models |
| `score_base.sh` | base Qwen3-4B en + multi |

Scoring uses `score_eval_data.py` (official scorer). Every scoring driver checks that its input
JSONL exists and is non-empty before launching, waits for all scorer processes, and exits
non-zero (printing `*_FAILED`) if any input is missing or any scorer failed — a run that prints
`*_ALLDONE` really completed. `score_sft.sh` also generates `math-500_self_excl2.jsonl`
(498 samples, count asserted) before scoring; `score_g200.sh` generates
`math-500_self_excl1.jsonl` (499 samples, count asserted). Both call the tolerant legacy scorer at
`../legacy/score_eval_data_patched.py` for the malformed rollouts, because the official scorer
raises on them. The legacy log prints fractions while the official one prints percentages ± s.e.;
do not compare the two.

Generation drivers behave the same way: they collect the exit status of their background jobs and
end with `*_FAILED` + non-zero exit if a shard or a merge is incomplete, so `*_ALLDONE` (printed
only on success) really means every dataset is complete.

Note on the baselines: `score_sftctrl.sh`, `score_rlctrl.sh` and `score_rlnaive.sh` pass
`--control_method none` for the self rows. In the official scorer that branch expects English,
so the "Language"/compliance line of those logs means "fraction of English thinking", not
compliance to a requested language (README caveat D10).

## Not included

Earlier one-off drivers (5-seed study, the Table 5-10 matrix, duplicate scoring helpers) are not
part of this snapshot.
