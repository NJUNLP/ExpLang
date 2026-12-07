# Code Repository for ExpLang

This is the code repository of the paper *ExpLang: Improved Exploration and Exploitation in LLM Reasoning with On-Policy Thinking Language Selection*.

Paper version referenced by this repository: **the NeurIPS 2026 submission**. The earlier
arXiv preprint (2602.21887) differs in the reward weights (it sets `lambda_v = 1` in both
stages and has no `|L_q| = 1` exception for `r_d`), so the "Known caveats" below refer to the
submission version.

# Data and Model
- The high-quality SFT dataset for language-selective thinking is available at [here](https://huggingface.co/datasets/RiverGao/Qwen3-32B-LangSelect-Thinking-SFT-v2) on HuggingFace;
- The trained model based on Qwen3-4B is available at [here](https://huggingface.co/RiverGao/qwen3_4b_openr1-math_explang) on HuggingFace.

---

# Ascend 910 Adaptation

This is the Ascend 910 version of the repository. It keeps the original code at the repository root and adds the Ascend training, reward, merge and evaluation drivers under `scripts/`. **No datasets, model weights, checkpoints, result JSONL, logs or report documents are included in this repository.**

## Repository layout

```text
$EXP/
├── exp/                  # this repository (the code root)
├── data/                 # training data built by scripts/prep_*.py
├── models/               # Qwen3-4B, released ExpLang, merged models
├── checkpoints/          # verl SFT / GRPO checkpoints
└── pylibs/               # side-loaded math-verify / lingua / ...
```

`$EXP` defaults to the parent of the checkout, so cloning the repository as `.../exp`
already gives this layout. The evaluation sets live inside the checkout, under
`<repo>/data/` (git-ignored); see [Evaluation data](#evaluation-data).

`scripts/_env.sh` centralizes the paths. It defines `ROOT` (this checkout), `CODE`,
`WORK` (output root, defaults to the checkout -- `out/` and `logs/` are git-ignored),
`OUTROOT`, `L`, `V` (the Python environment, default `$EXP/venv`), `PYLIBS`, and the NPU
lists `DEVS_TRAIN` / `DEVS_GEN`. Override any of them from the environment, or copy
`scripts/_env.local.example.sh` to `scripts/_env.local.sh` (git-ignored):

```bash
export EXP=/path/to/exp
export V=/path/to/venv
export DEVS_TRAIN=0,1,2,3,4,5,6,7
export DEVS_GEN="0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15"
source scripts/_env.sh
```

`scripts/README.md` indexes every driver.

## Environment

- 16 x Ascend 910 (64 GB HBM per chip), openEuler 24.03 aarch64.
- Driver 25.5.2, CANN 9.1.0-beta.3.
- Python 3.11.6 with torch 2.10.0, torch_npu 2.10.0.post4, vLLM 0.23.0, vLLM-Ascend 0.1.dev1 (git 93e5d5e), verl 0.9.0 (git 483b8a0), transformers 5.5.4, datasets 5.0.1.
- `requirements.txt` is the install list (it also pins the vLLM / verl / vLLM-Ascend source commits).
- `environment.txt` is the `pip freeze` of the machine used for the paper runs. It is a **record**, not an installer: 28 of its entries point at wheels that were installed from local CANN/ops directories of that machine (their host paths are shown as `<host>`), so they cannot be downloaded elsewhere.
- vLLM (`0fc695f`) and vLLM-Ascend (`93e5d5e`) are unmodified checkouts of the pinned commits. verl is the pinned `483b8a0` **plus three local patches** that were present in the checkout used for the runs; they are shipped as `patches/verl-0.9.0-local.patch` (see `patches/README.md`). Two of them are inert for this reproduction, but the SFT trainer one changes checkpoint-save behaviour if you change the step budget.
- `math-verify`, `lingua-language-detector`, `latex2sympy2_extended`, `jsonlines` and `langdetect` were side-loaded into `$EXP/pylibs` in the original environment; the drivers add that directory to `PYTHONPATH`. Installing them with `pip` also works.
- `py-spy` is used by `scripts/wd5.sh` to dump stacks when a training step stalls.

A minimal setup looks like this (the repository itself is cloned as `$EXP/exp`):

```bash
export EXP=/path/to/exp        # the directory that holds exp/ data/ models/ checkpoints/
export V=$EXP/venv             # every later command uses $V/bin/python
python3.11 -m venv $V && source $V/bin/activate
pip install -r requirements.txt                     # torch/torch_npu/vLLM; verl is replaced below
git clone https://github.com/verl-project/verl.git $EXP/verl
git -C $EXP/verl checkout 483b8a009ba3a97563edee3a19887e4862b8094a
git -C $EXP/verl apply $EXP/exp/patches/verl-0.9.0-local.patch
pip install -e $EXP/verl                            # the patched checkout wins over the pin above
```

## Data

### Training data

```bash
bash scripts/dl_rl.sh          # OpenR1-Math-220k parquet shards
bash scripts/dl_model.sh       # Qwen3-4B + the released ExpLang model
$V/bin/python scripts/prep_sft.py   # data/sft/{explang,baseline}.parquet
$V/bin/python scripts/prep_rl.py    # data/rl/{all-train,all-test,all-train-51200}.parquet
```

`prep_sft.py` / `prep_rl.py` read `EXP` from the environment (default: the parent of the
checkout) and download from `hf-mirror.com`; set `EXP` before running them. The original
`convert_*.py` utilities are included for reference, but the Ascend drivers build the parquet
files directly and do not call them. `generate_baseline.py` / `generate_langs_prefix.py` are
also original and not part of this reproduction path: they still probe `torch.cuda.device_count()`
and load the tokenizer with `use_fast=False`, so they do not run unmodified on Ascend.

### Evaluation data

The inference drivers read the three test sets from `<repo>/data/` (relative to `$CODE`,
git-ignored):

| path | rows | columns | source |
|---|---|---|---|
| `data/math-500/test-00000-of-00001.parquet` | 500 | `problem, solution, answer, subject, level, unique_id` | `HuggingFaceH4/MATH-500`, split `test` |
| `data/aime_2025/train-00000-of-00001.parquet` | 30 | `id, problem, answer` | `yentinglin/aime_2025`, split `train` |
| `data/olymmath/en-easy/test-00000-of-00001.parquet` | 100 | `problem, answer, subject, unique_id` | OlymMATH en-easy subset (Sun et al., 2025, arXiv:2503.21380) |

`bash scripts/dl_eval.sh` downloads the first two from HuggingFace and verifies that the
third one is in place (OlymMATH is not fetched automatically; put its en-easy split at the
path above). Nothing in `data/` inside the repository is committed.

## Quick start

### 1. LoRA SFT

```bash
bash scripts/run_sft_ours.sh   # 82 steps, batch 89, LoRA r=8/alpha=16
bash scripts/run_sft_ctrl.sh   # 106 steps, batch 68
```

Merge the LoRA checkpoints (`world_size=1`):

```bash
$V/bin/python merge_lora_sft.py --base $EXP/models/Qwen3-4B \
  --ckpt $EXP/checkpoints/sft_ours/global_step_82/model_world_size_1_rank_0.pt \
  --out $EXP/models/qwen3_4b_sft_ours
$V/bin/python merge_lora_sft.py --base $EXP/models/Qwen3-4B \
  --ckpt $EXP/checkpoints/sft_ctrl/global_step_106/model_world_size_1_rank_0.pt \
  --out $EXP/models/qwen3_4b_sft_ctrl
```

`merge_lora_sft.py` reads `lora_train_meta.json` from the checkpoint directory when present and
fails if any `lora_` tensor is missing. The `sft_ours` checkpoint itself is not shipped: run
`scripts/run_sft_ours.sh` first (only `checkpoints/sft_ctrl/global_step_106` and the three GRPO
checkpoints are kept on the original server).

### 2. Two-stage GRPO

```bash
bash scripts/supervisor_200_v3.sh   # RL Ours: 200 steps (explore 50 + exploit 150)
bash scripts/supervisor_rlctrl.sh   # RL Ctrl: vanilla GRPO from SFT(Ctrl)
bash scripts/supervisor_rlnaive.sh  # RL Naive: vanilla GRPO from base
```

Key settings: 8 chips (`DEVS_TRAIN`), 32 prompts x 8 rollouts = 256 samples/step, lr 1e-6,
KL off, chunk 10 steps, `SWITCH_STEP=51`, `save_contents=[model]`. The supervisors save
model-only checkpoints every 10 steps and restart the trainer with `resume_mode=auto`; the
dataloader seed is changed on each restart (see D3/D4).

Merge the FSDP GRPO checkpoints into dense HF models:

```bash
bash scripts/merge_grpo.sh $EXP/checkpoints/grpo_200/global_step_200/actor \
  $EXP/models/qwen3_4b_grpo_200
bash scripts/merge_grpo.sh $EXP/checkpoints/rl_ctrl_200/global_step_200/actor \
  $EXP/models/qwen3_4b_rl_ctrl
bash scripts/merge_grpo.sh $EXP/checkpoints/rl_naive_200/global_step_200/actor \
  $EXP/models/qwen3_4b_rl_naive
```

### 3. Evaluation

NPU ids come from `DEVS_GEN`: every driver takes the i-th id of that list with `dev i` and
aborts with a clear message when there are not enough chips. The paper runs used chips 2-15
(kept as the default). Requirements: **14** chips for `run_en.sh`, `run_ds2.sh`, `run_self.sh`,
`run_self_sft.sh`; **12** for `run_forced*.sh` (except the two 6-chip ones below), `run_unseen.sh`,
`matrix_en5.sh`, `run_self_g200.sh`, `run_self_rlnaive.sh`; **11** for `run_self_rlctrl.sh`;
**8** for `run_self_sftctrl.sh` (two phases that reuse the same chips); **6** for
`run_forced_g200.sh` and `run_forced_sftctrl_prefix.sh`. GRPO training takes its chips from
`DEVS_TRAIN` and derives `trainer.n_gpus_per_node` from that list; the two LoRA SFT drivers run on
a single chip, the first id of `DEVS_GEN` (`dev 0`).

All drivers use the vLLM default `enforce_eager=False`. The archived base-multi rows of Table 1
were produced with `--eager`; add `--eager` to the `multi_lang.py` call if you need to match
those JSONL files exactly.

The base Qwen3-4B rows (en + multi):

```bash
bash scripts/run_en.sh && bash scripts/run_ds2.sh
bash scripts/score_base.sh
```

The released ExpLang model (Table 2 self / Table 3 forced / Table 4 unseen):

```bash
bash scripts/run_self.sh      # self: math-500 / aime25 / olymmath-easy
bash scripts/run_forced.sh    # forced tag+prefix: 12 languages
bash scripts/run_scores.sh    # scores both self and forced
```

The SFT / RL variants:

```bash
# SFT-Ours
bash scripts/run_self_sft.sh && bash scripts/run_forced_sft.sh && bash scripts/score_sft.sh
# SFT-Ctrl
bash scripts/run_self_sftctrl.sh && bash scripts/run_forced_sftctrl_prefix.sh && bash scripts/score_sftctrl.sh
# RL-Ctrl
bash scripts/run_self_rlctrl.sh && bash scripts/run_forced_rlctrl.sh && bash scripts/score_rlctrl.sh
# RL-Naive
bash scripts/run_self_rlnaive.sh && bash scripts/run_forced_rlnaive.sh && bash scripts/score_rlnaive.sh
```

The 200-step Ours model:

```bash
bash scripts/run_self_g200.sh
bash scripts/run_forced_g200.sh
bash scripts/score_g200.sh     # scores both self and forced; run once, after both
```

Table 4 (unseen languages):

```bash
bash scripts/run_unseen.sh && bash scripts/score_unseen.sh
```

en rows for the five self-trained models:

```bash
bash scripts/matrix_en5.sh && bash scripts/score_en.sh
```

The scorer is the official `score_eval_data.py` (18,904 B). `Acc*` uses `--strict_compliant`
(correct **and** compliant); `--compliant_only` is the non-paper `Acc_F`. Forced prompts use
`<lang_select>\n{lang}\n</lang_select>\n<think>\n{oral prefix}`; the *response* recorded by
`multi_lang.py` is prefixed the same way, which is how the official scorer infers the expected
language for the forced setting. Table 4 uses one generation per held-out language (n=4).
`score_sft.sh` and `score_g200.sh` also call the tolerant `legacy/score_eval_data_patched.py` for
the malformed MATH-500 self rollouts (2 rows for SFT-Ours, 1 for the 200-step model); the official
scorer raises on them, which is why it only ever sees the pruned copies. The legacy log prints
fractions (`0.6230`) while the official one prints percentages ± s.e. (`62.3 ± 1.1`), so do not
compare the two logs.

## Known caveats

- **D1**: KL regularization is disabled throughout; the paper enables it during exploitation (Appendix C: "β = 0 during exploration and the configured nonzero KL coefficient during exploitation"; Appendix D.1: KL loss coefficient 0.001).
- **D2**: explore `λ_v=1.0` follows the released repository code; the NeurIPS 2026 submission sets `λ_p = λ_v = 0.5` (§3.3).
- **D3/D4**: the dataloader seed changes on every restart, and the chunked restarts save model-only checkpoints (no Adam state), so an exact continuation of an interrupted run is not possible.
- **D5**: in the forced setting the baselines receive a language-specific oral prefix, while Ours receives the `<lang_select>` tag **plus** the same prefix (see D8); the only prompt difference is the tag line itself.
- **D6**: all evaluations cap the response at 4096 tokens. This is the paper's own setting (Appendix D.1), not a deviation of this reproduction, but it makes these numbers incomparable with longer-response evaluations.
- **D7**: the reward implementation computes `r_d`/`r_p` over the whole 256-sample batch, while the paper §3.3 defines them within the same-prompt 8-rollout group; `r_p` also rewards correct responses, and `r_d` is still 0.2 when all compliant samples use one language (the paper defines 0 in that case); out-of-list tags are grouped together. The reported numbers are valid for this implementation, but a strict paper-faithful rerun would need grouping by prompt uid and retraining.
- **D8**: the tag prompt also carries the target language's oral prefix. A tag-only rerun (2026-11-17) showed that the prefix is necessary: compliance dropped to 0 (base) and 19.4 (RL-Ctrl), and Ours fell from 73.9 to 71.0, so the tag+prefix numbers are the paper-consistent ones.
- **D9**: `multi_lang.py` uses the paper Figure 4 oral prefix for `ro` ("În regulă"). Table 4 was **re-run on 2026-11-16** with it: every archived `*_multilingual_unseen.jsonl` uses "În regulă", and the rerun moved Ours Acc* from 61.7/15.0/8.5 to **60.6/14.2/7.5** (paper: 61.4/15.0/8.2). Only older, superseded generations used "Bine". `en` is "Okay"; unknown language codes fail loudly instead of silently using an empty prefix.
- **D10**: in the official scorer, `--control_method none` (used for the SFT-Ctrl / RL-Ctrl / RL-Naive self rows, which have no language tag) hard-codes the expected language to `en`. The "Language"/compliance column of those logs therefore means "fraction of English thinking", not compliance to a requested language. The paper's self table (Table 2: Acc / Pass@12 / Tokens) has no such column, so the reported numbers are unaffected; do not compare that column across models.
- **D11**: Table 4 draws one generation per held-out language (n=4), so its standard errors are large — the compliance column reaches about ±25. Those SEs measure across-language heterogeneity over four runs, not sampling precision: do not read them as confidence intervals, and do not interpret a single cell (e.g. base on AIME-2025) on its own.

## What is not in this repository

- `data/` parquet, evaluation-result JSONL, logs, reports and model weights are intentionally excluded. They are archived separately; the seven final models (≈53 GiB) and four checkpoints (≈58 GiB, `sft_ctrl` + three GRPO) remain on the original server.
- The base model and released ExpLang model are available on HuggingFace (links above); the five self-trained models can be regenerated with the scripts here.
- Not implemented in this reproduction: Table 5 (LoRA vs full SFT), Table 6 (w/o explore), Table 7 (naive exploit), Table 8 (explore/exploit ratio), Table 9/10 analyses, and the 8B/32B rows.

## Directory map

```text
.
├── README.md
├── NOTICE                          # provenance and third-party content
├── requirements.txt                # install list
├── environment.txt                 # exact pip freeze of the paper machine (record only)
├── patches/verl-0.9.0-local.patch  # local verl patches used for the runs
├── docs/                           # delivery / diff notes (Chinese, zh-CN)
├── plot/                           # original plotting scripts (the font asset is not shipped)
├── convert_*.py generate_*.py      # original data-generation utilities
├── infer_eval_data_*.py            # Ascend-patched inference entry points
├── score_eval_data.py              # official scorer (2026-11-06 version)
├── lang_select_reward.py           # original reward implementation (reference)
├── lang_select_reward_fixed.py     # patched reward (timeout / zero-division)
├── exp_lang_reward_manager.py      # custom verl RewardManager (two-stage reward)
├── exp_lang_agent_loop.py          # custom AgentLoopManager (batch reward hook)
├── sft_dataset_whole.py            # whole-conversation SFT dataset renderer
├── merge_lora_sft.py               # LoRA -> dense merge
├── naive_reward.py                 # vanilla GRPO baseline reward
├── multi_lang.py                   # multi/forced generation (prefix and tag+prefix)
├── merge_multi.py merge_select.py merge_unseen.py merge_to_parquet.py
├── legacy/score_eval_data_patched.py  # tolerant scorer used for malformed-rollout checks
└── scripts/                        # Ascend training / evaluation drivers (+ README)
```

`docs/CODE_DIFFS.md` lists the differences against the upstream repository (per file for the
adapted ones); `docs/HANDOVER.zh.md` is the handover note for the recipient of this package.

## Citation

If you use this code or the Ascend adaptation, please cite the original ExpLang paper (NeurIPS 2026 submission). See `NOTICE` for the licensing status of the upstream code.
