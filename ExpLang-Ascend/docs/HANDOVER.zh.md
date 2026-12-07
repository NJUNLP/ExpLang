# ExpLang-Ascend 接收说明（交付版）

本仓库是论文 *ExpLang: Improved Exploration and Exploitation in LLM Reasoning with
On-Policy Thinking Language Selection*（NeurIPS 2026 投稿版）的 **昇腾 910 复现代码仓**。
上游原仓库为 `https://github.com/NJUNLP/ExpLang`（commit `117d4c1`）；本仓按原仓库的目录
习惯平铺原代码，昇腾相关的训练 / 奖励 / 合并 / 评测驱动集中在 `scripts/`。

**仓库不含**数据集、模型权重、checkpoint、结果 JSONL、日志或报告正文。

## 1. 目录与规模

- 81 个文件（不含 `.git`），其中 `scripts/` 43 个；
- 与上游逐文件对照：4 个未改、14 个有改动、2 个删除、63 个新增 —— 详见
  [`docs/CODE_DIFFS.md`](CODE_DIFFS.md)；
- 许可与第三方内容（字体、模型、数据）见根目录 [`NOTICE`](../NOTICE)。

## 2. 推荐的落地布局

驱动默认按"仓库 = `$EXP/exp`，其余目录与它同级"来解析路径（`scripts/_env.sh` 里可覆盖）：

```text
$EXP/
├── exp/                  # 本仓库（代码根）
├── data/                 # 训练数据：scripts/prep_sft.py、prep_rl.py 生成
├── models/               # Qwen3-4B、released ExpLang、合并后的模型
├── checkpoints/          # verl SFT / GRPO checkpoint
├── pylibs/               # 侧载的 math-verify / lingua / ...（可选）
└── venv/                 # Python 环境（默认 $V）
```

评测集放在**仓库内**的 `data/`（已被 `.gitignore` 忽略）：

| 路径 | 行数 | 列 | 来源 |
|---|---|---|---|
| `data/math-500/test-00000-of-00001.parquet` | 500 | `problem, solution, answer, subject, level, unique_id` | `HuggingFaceH4/MATH-500`（test） |
| `data/aime_2025/train-00000-of-00001.parquet` | 30 | `id, problem, answer` | `yentinglin/aime_2025`（train） |
| `data/olymmath/en-easy/test-00000-of-00001.parquet` | 100 | `problem, answer, subject, unique_id` | OlymMATH en-easy（Sun et al., 2025, arXiv:2503.21380） |

`bash scripts/dl_eval.sh` 会下载前两个并检查第三个是否就位。

## 3. 环境

- 16 × Ascend 910（单芯片 64 GB HBM），openEuler 24.03 aarch64；
- 驱动 25.5.2，CANN 9.1.0-beta.3，Python 3.11.6；
- torch 2.10.0 / torch_npu 2.10.0.post4 / vLLM 0.23.0 / vLLM-Ascend 0.1.dev1（git 93e5d5e）/
  verl 0.9.0（git 483b8a0）/ transformers 5.5.4 / datasets 5.0.1；
- **两个文件的分工**：`requirements.txt` 是安装清单；`environment.txt` 是论文机器的
  `pip freeze` 记录，其中 28 条是来自本机 CANN/ops 目录的本地 wheel（路径已被替换成 `<host>`），
  **不能当安装清单用**。
- **verl 需要打补丁**：论文运行时用的 verl 在 `483b8a0` 之上有 3 处本地修改（SFT trainer 的
  sampler/末端保存、`main_ppo` 的注册钩子、`device.py` 的缓存），已导出为
  [`patches/verl-0.9.0-local.patch`](../patches/verl-0.9.0-local.patch)，应用方法与影响见
  [`patches/README.md`](../patches/README.md)。vLLM 与 vLLM-Ascend 无本地改动。

最小步骤：

```bash
export EXP=/path/to/exp                 # 本仓库放在 $EXP/exp
python3.11 -m venv $EXP/venv && source $EXP/venv/bin/activate
pip install -r requirements.txt
git clone https://github.com/verl-project/verl.git $EXP/verl
git -C $EXP/verl checkout 483b8a009ba3a97563edee3a19887e4862b8094a
git -C $EXP/verl apply $EXP/exp/patches/verl-0.9.0-local.patch
pip install -e $EXP/verl
cp $EXP/exp/scripts/_env.local.example.sh $EXP/exp/scripts/_env.local.sh   # 按机器改 EXP/V/DEVS_*
```

## 4. 卡与路径

- 训练：`DEVS_TRAIN`（默认 `0,1,2,3,4,5,6,7`），驱动自动把它换算成 `trainer.n_gpus_per_node`；
- 评测：`DEVS_GEN`（默认 `2 3 4 5 … 15`，即论文运行用的芯片区间），驱动用 `dev i` 取
  第 i 个 id；`need_devs` 会在卡不够时直接报错。需求：14 张（`run_en`、`run_ds2`、`run_self`、
  `run_self_sft`）、12 张（多数 `run_forced*`、`run_unseen`、`matrix_en5`、`run_self_g200`、
  `run_self_rlnaive`）、11 张（`run_self_rlctrl`）、8 张（`run_self_sftctrl`）、6 张
  （`run_forced_g200`、`run_forced_sftctrl_prefix`）。
- 结果与日志默认落在仓库内 `out/`、`logs/`（已 gitignore）；覆盖 `WORK` 可改。
- README 里所有 `python …` 都写成 `$V/bin/python …`，因为依赖装在 venv 里（系统 `python` 没有 pandas/pyarrow）。

## 5. 跑哪几步

1. 训练数据：`bash scripts/dl_rl.sh`、`bash scripts/dl_model.sh`、
   `$V/bin/python scripts/prep_sft.py`、`$V/bin/python scripts/prep_rl.py`；
2. 评测数据：`bash scripts/dl_eval.sh`（+ 手工放 OlymMATH en-easy）；
3. LoRA SFT：`bash scripts/run_sft_ours.sh` / `run_sft_ctrl.sh`，再用 `merge_lora_sft.py` 合并；
4. 两阶段 GRPO：`bash scripts/supervisor_200_v3.sh`（另有 `supervisor_rlctrl.sh` / `supervisor_rlnaive.sh`），
   再用 `scripts/merge_grpo.sh` 合并；
5. 评测与打分：`scripts/README.md` 的表格逐一列出（`run_self*` → `score_*`，`run_forced*` → `score_*`，
   `run_unseen.sh` → `score_unseen.sh`，`matrix_en5.sh` → `score_en.sh`）。

完整说明见仓库根 [`README.md`](../README.md)，驱动索引见 [`scripts/README.md`](../scripts/README.md)。

## 6. 需要知道的偏差

根 README 的 "Known caveats" 逐条登记了 D1–D11（KL 关闭、`λ_v`、dataloader seed、接口口径、
4096 截断、奖励组作用域、口头语前缀、`ro` 前缀、基线 self 行的语言列口径、Table 4 的 n=4
标准误）。**若要对外引用表格数字，请连同这些 caveat 一起引用**；其中 D7（奖励整批统计 vs
论文同 prompt 组）是最实质的实现 / 论文差异，D1（KL 全程关 vs 论文 exploit 期开 KL）与
D2（`λ_v=1.0` vs 投稿版 0.5）同样是会改变数字的口径差异。

## 7. 不包含 / 已删除的内容

- 数据集、模型权重、checkpoint、结果 JSONL、日志、报告：均不在仓库内。服务器上保留了 7 个
  合并后的模型（≈53 GiB）与 4 个 checkpoint（`sft_ctrl/global_step_106`、三个
  `*/global_step_200`，≈58 GiB）；`checkpoints/sft_ours` 已随合并删除，需要时重跑
  `run_sft_ours.sh`；
- 一次性的 5-seed 研究、Table 5–10 矩阵、重复打分脚本已在清理中删除，未包含在本快照里；
- 上游的 `assets/Times New Roman.ttf` 已删除（商业字体，不宜再分发）；`plot/*.py` 会回退到
  serif 字体，需要原图字体时按 `plot/README.md` 从上游 commit 恢复。

## 8. 校验

压缩包的 SHA-256 在包外的 `README-接收说明.md` 里给出（仓库内文件改了就重算，所以不写进
仓库）。收到后建议：

```powershell
Get-FileHash -Algorithm SHA256 .\ExpLang-Ascend-code-v1.2.1-2026-11-18.tar.gz
tar -tzf .\ExpLang-Ascend-code-v1.2.1-2026-11-18.tar.gz | Select-Object -First 5   # 单层 ExpLang-Ascend/
```

仓库自身可用 `git -C ExpLang-Ascend status` 检查，工作区应为干净状态。
