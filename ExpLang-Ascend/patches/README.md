# patches/

## `verl-0.9.0-local.patch`

The verl checkout used for the paper runs was **not** a clean
`verl-project/verl@483b8a0`. It carried five uncommitted modifications; this
patch contains the three that belong to this code base:

| file | change | effect on this reproduction |
|---|---|---|
| `verl/trainer/sft_trainer.py` | optional `data.train_sampler_shuffle`; save a checkpoint at the end of the last epoch | none for the delivered 82/106-step runs (`global_step >= total_training_steps` already saves), but the behaviour differs if you change `trainer.total_training_steps` |
| `verl/trainer/main_ppo.py` | `VERL_CUSTOM_TRAINER_MODULE` import hook | inert unless the env var is set |
| `verl/utils/device.py` | `lru_cache` on `get_npu_versions()` | startup speed only |

The two `verl/trainer/distillation/**` modifications that were present in that
checkout belong to an unrelated project and are **not** needed here; they are
intentionally not included.

### Apply

```bash
git clone https://github.com/verl-project/verl.git
cd verl && git checkout 483b8a009ba3a97563edee3a19887e4862b8094a
git apply /path/to/ExpLang-Ascend/patches/verl-0.9.0-local.patch
pip install -e .
```

The patch applies to that exact commit only (it was generated with `git diff`
against it).
