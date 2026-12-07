# 代码差异说明：上游仓库 vs 昇腾适配版

比较对象：

- **上游**：`https://github.com/NJUNLP/ExpLang`，commit `117d4c1`（论文正文引用的地址是
  `https://github.com/RiverGao/ExpLang`），`git ls-tree` 共 **20 个文件**，无 LICENSE。
- **本仓**：本目录，**81 个文件**（不含 `.git`；其中 `scripts/` 43 个）。

> 换行：仓库内统一为 LF（新增 `.gitattributes`，`* text=auto`）。比较一律按 LF 归一化；
> Windows 工作区里部分上游文件是 CRLF，直接按字节比会显示"改动"，实际内容未变。

## 1. 总览

| 类别 | 数量 | 文件 |
|---|---|---|
| 内容完全未改 | 4 | `convert_rl_data_format.py`、`convert_sft_data_format.py`、`lang_select_reward.py`、`merge_to_parquet.py` |
| 有改动 | 14 | `.gitignore`、`README.md`、`score_eval_data.py`、5 个 `infer_eval_data_*.py`、`generate_baseline.py`、`generate_langs_prefix.py`、4 个 `plot/*.py` |
| 删除 | 2 | `__pycache__/lang_select_reward.cpython-311.pyc`（上游误提交）、`assets/Times New Roman.ttf`（商业字体，见 §8.2） |
| 新增 | 63 | 14 个根目录文件 + `legacy/` 1 + `patches/` 2 + `plot/README.md` + `docs/` 2 + `scripts/` 43 |

其中 `score_eval_data.py` 的差异来自**作者 2026-11-06 提供的官方新版**（上游 10,811 B / 266 行
→ 18,904 B / 477 行，sha256 `03ce66f4…`），不是昇腾适配；公开 GitHub `main` 仍是旧版。
我们自己的容错版作为 `legacy/score_eval_data_patched.py` 保留，仅用于畸形 rollout 的对比。

## 2. 五个 `infer_eval_data_*.py` 的昇腾适配

这些是改动最实质的部分，集中在**推理入口 / 设备与并行 / 输出组织**，不改提示词、不改指标定义。

### 2.1 共同的适配

1. **设备数不再用 CUDA API**：`num_gpus = torch.cuda.device_count()` → `args.tp`
   （`torch_npu 2.10` 下 `torch.cuda.*` 没有 shim，返回 0）。例外：`multi_dp` 没有 `--tp`，
   它用 `len(avail_gpus)`。
2. **tokenizer 改用 fast**：`use_fast=False` → `True`（transformers 5.5.4）。
3. **可复现采样**：新增 `--seed`（en / self），传给 vLLM `LLM(seed=...)`。
4. **多卡数据分片**：新增 `--shard_index/--num_shards`，`dataset.shard(..., contiguous=True)`；
   仅 en / multi / self 有这两个参数（ood 与 multi_dp 没有）；
   输出名追加 `_shard{i}of{N}`（`num_shards==1` 时不加），供 14 chip 并行评测后 merge。
5. **Ascend 图执行开关**：新增 `--eager`（en / self），传给 vLLM `enforce_eager`。交付的驱动一律
   不传（默认 `False`）；只有归档的 base-multi 行当时用过 `--eager`。
6. **数据路径修正**：`load_dataset("data/olymmath", "en-easy", …)` →
   `load_dataset("data/olymmath/en-easy", …)`；`en-hard` 分支同样修正（本轮补全）。
7. **输出汇总**：self 额外加 `--limit`（smoke 测试）与 `problems/responses_per_problem` 日志；
   注意 `--limit` 与这两行日志**只有 self 有**，en 没有。
8. **跳过长 prompt 后的错位修复**：五个脚本都加了 `kept_items`——过滤超长 prompt 后
   `zip(kept_items, responses)` 才能把 response 对回正确的 `id`；原版 `zip(batch, responses)`
   会从第一条 skip 开始整体错位。
9. `--lang_select` 从 `type=bool` 改为 `action='store_true'`（en / multi / multi_dp / ood；
   self 没有该参数），避免 `--lang_select False` 被解析成 `True`。

### 2.2 逐文件差异

| 文件 | 具体改动 |
|---|---|
| `infer_eval_data_en.py` | 上述 1/2/3/4/5/6/8/9；新增 `--shard_index --num_shards --eager --seed --tp` |
| `infer_eval_data_multi.py` | 上述 1/2/4/6/8/9；新增 `--shard_index --num_shards --tp` |
| `infer_eval_data_multi_dp.py` | 上述 2/6/8/9 + `CUDA_VISIBLE_DEVICES` → `ASCEND_RT_VISIBLE_DEVICES`；`--skip_generation` 也由 `type=bool` 改为 `store_true`（上游该脚本**从来没有** `--tp`）；该脚本不被任何 Ascend 驱动调用 |
| `infer_eval_data_ood.py` | 上述 1/2/6/8/9；新增 `--tp` |
| `infer_eval_data_self.py` | 上述 1/2/3/4/5/6/8 + `--limit`、skip 计数日志 |

> 结论：这 5 个脚本的改动都是 **Ascend/transformers/vLLM 运行环境适配 + 并行评测工程**，
> 不是算法变更。

## 3. `lang_select_reward.py` 与 `lang_select_reward_fixed.py`

原版**未改**（逐字节一致，仅换行）。新增的 `lang_select_reward_fixed.py` 是同一实现的修补版，
**奖励公式和系数完全未动**，只改 4 处：

1. `math_metric` 从函数内多次构造改为模块级 `_VERIFY_FUNC` 复用（性能）；
2. `except TimeoutException` 移到 `except Exception` **之前**；
3. 去掉 Timeout 分支的 `print` 调试输出；
4. `r2s_norm = 0.2 * np.array(r2s) / max(r2s)` 加 `max(r2s)==0` 保护，避免全批没有合规样本时产生 NaN。

> **订正**：上一版本文档曾把第 2 点说成"原版被宽泛异常先捕获，Timeout 分支成死代码"，这是错的。
> `math_verify.errors.TimeoutException` 继承 **`BaseException`**，`except Exception` 抓不到它，
> 原顺序下分支本来就能命中；对调顺序是纯格式改动。**真正改变行为的只有第 4 处零除保护**。

## 4. 新增的根目录 / 支撑文件（上游没有）

| 文件 | 作用 |
|---|---|
| `exp_lang_reward_manager.py` | verl `RewardManager`：逐条 r1/r3/r4 编码进 `reward_score`（带 `SENTINEL`），整批 r_d / 语言组 pass@k 写回 `rm_scores`，输出逐步诊断 JSONL |
| `exp_lang_agent_loop.py` | `ExpLangAgentLoopManager(AgentLoopManager)`：整批出口调用 `recompute_rm_scores` |
| `sft_dataset_whole.py` | 整段对话逐字渲染的 SFT 数据集（只对 assistant 段建 loss mask） |
| `merge_lora_sft.py` | LoRA checkpoint → 稠密 HF 权重（`world_size=1`） |
| `naive_reward.py` | vanilla GRPO 的 correctness-only reward（RL-Ctrl / RL-Naive 基线） |
| `multi_lang.py` | multi / forced 生成：13 个 seen 语言（含 en）+ 4 个 unseen 语言的 prefix 表；`--lang_select` 时拼标签；未知语言直接报错 |
| `merge_multi.py` / `merge_select.py` / `merge_unseen.py` | 合并逐语言分片；**select/unseen 各自带显式语言白名单**，避免 12 语言表被 unseen 文件污染 |
| `legacy/score_eval_data_patched.py` | 容错版 scorer（缺标签 / 缺 `<think>` 不崩） |
| `requirements.txt` / `environment.txt` | 安装清单 / 论文机器的精确 `pip freeze`（仅作记录） |
| `NOTICE` / `.gitattributes` / `.gitignore`（改） | 许可与第三方内容说明、换行规范、忽略规则 |
| `patches/verl-0.9.0-local.patch` + `patches/README.md` | 论文环境里 verl 上 3 个本地补丁及其说明 |
| `plot/README.md` | 4 个绘图脚本的输入/输出与字体说明 |
| `docs/` | 本文件与接收说明 |

## 5. `scripts/`（43 个文件，上游没有）

上游不包含训练主循环、SFT 配置、数据准备和评测编排，这些驱动补上了：

- **公共环境**：`_env.sh`（`EXP/CODE/WORK/OUTROOT/L/V/PYLIBS`、`DEVS_TRAIN/DEVS_GEN`、`dev`/`ndev`/`need_devs`/`need_file`/`wait_all`、只杀自己进程的 `kill_own`）、`_env.local.example.sh`；
- **数据**：`prep_sft.py`、`prep_rl.py`、`dl_model.sh`、`dl_rl.sh`、`dl_eval.sh`（MATH-500 / AIME-2025 下载 + OlymMATH 布局检查）；
- **SFT**：`run_sft_ours.sh`（82 步 / batch 89）、`run_sft_ctrl.sh`（106 步 / batch 68）；
- **GRPO**：`run_grpo_l4c.sh`（Ours）、`run_grpo_ctrl.sh`、`run_grpo_naive.sh`，以及 `supervisor_*.sh`（10 步分块、resume 前删 `data.pt` 换 seed）与 `wd5.sh`（py-spy 卡死看门狗，只匹配自己的 trainer）；
- **模型合并**：`merge_grpo.sh`（FSDP → HF）；
- **评测**：`run_self_*`、`run_forced_*`、`run_unseen.sh`、`run_en.sh`、`run_ds2.sh`、`matrix_en5.sh`；
- **打分**：`run_scores.sh`、`score_*.sh`（校验输入、收集退出码，缺结果时非零退出）。

所有 shell 驱动都 `source scripts/_env.sh`，不再硬编码代码根或 chip 号：芯片一律从
`DEVS_TRAIN`（训练）或 `DEVS_GEN`（评测，`dev i` 取第 i 个）来，`need_devs` 在卡不够时直接报错。

## 6. 哪些差异是"昇腾必需"，哪些是"复现选择"

**环境必需**：`torch.cuda.device_count()` → `--tp`；`ASCEND_RT_VISIBLE_DEVICES`；`enforce_eager` 开关；
tokenizer `use_fast=True`；多 chip 分片 + seed + 分片命名；本地 OlymMATH 路径修正；verl 的三个本地补丁（见 `patches/README.md`）。

**复现 / 工程选择**：奖励按整批 256 统计（D7）；强制评测 prompt 带口头语前缀（D8）；
KL 全程关（D1）；explore `λ_v=1.0`（D2）；分块 resume（D4）；4096 截断（D6）；`ro` 前缀（D9）；
`score_eval_data.py` 的 `--control_method none` 口径（D10）。

## 7. 未改动的部分

- 数据转换 `convert_rl_data_format.py`、`convert_sft_data_format.py`；
- 奖励参考实现 `lang_select_reward.py`；
- `merge_to_parquet.py`。

数据格式、奖励定义与原始评测指标没有被昇腾适配改动。

## 8. 2026-11-17 交付清理（第二轮，本轮）

### 8.1 代码修正

- **下载**：`dl_model.sh` / `dl_rl.sh` / `prep_sft.py` 的 `curl` 全部加 `--fail` 并校验非空，404 不再被写成
  "非空文件"然后被永久跳过；`prep_sft.py` 删掉从不使用的 `openr1-math/train.parquet` 下载。
- **打分**：9 个打分驱动改为先 `need_file` 校验输入、再 `wait_all` 收集退出码；缺结果时打印
  `*_FAILED` 并以非零退出（以前会打印 `ALLDONE`、exit 0）。
- **芯片**：21 个驱动去掉硬编码 chip（2–15 / 0–11 / `DEVS="0 1 2 4…"`），统一走 `dev i` 与
  `need_devs`；GRPO 训练用 `DEVS_TRAIN` 并自动推导 `trainer.n_gpus_per_node`。
- **路径**：`_env.sh` 的 `EXP` 默认改为"仓库的父目录"、`WORK` 默认改为仓库自身（结果/日志落在
  `out/`、`logs/`，已 gitignore）、`V` 默认 `$EXP/venv`；新增 `scripts/_env.local.sh` 覆盖机制，
  仓库里不再出现个人目录名或第三方项目的 venv 路径。
- **zip 错位**：`generate_baseline.py`、`generate_langs_prefix.py` 补上 `kept_items` 修复
  （与 5 个 infer 脚本同一个 bug）。
- **合并**：`merge_select.py` / `merge_unseen.py` 加语言白名单并检查"没有任何分片"；
  `merge_multi.py` 加空输入检查。
- **奖励**：`exp_lang_reward_manager.py` 的编码加 `SENTINEL`，`recompute_rm_scores` 用哨兵位
  区分"逐条编码"与"最终奖励"，两条路径同时生效时会显式报错而不是静默算错。
- **看门狗**：`wd5.sh` 不再把自身命令行当成训练进程（原来 `pgrep` 永远命中自己，"训练退出即收工"
  是死代码）；`supervisor_*.sh` 的 `alive()` 同样排除 `wd5.sh`；`matrix_en5.sh` 重试前先删旧分片，
  合并前校验分片齐全。
- **字体/许可**：删除 `assets/Times New Roman.ttf`（商业字体），4 个 `plot/*.py` 改为"有则用、
  无则回退 serif"，并新增 `NOTICE`、`plot/README.md`。

### 8.2 文档

- README 补：评测数据来源与列结构、venv 重建 + verl 补丁、"最少需要几张卡"、论文版本引用、
  `--eager` 说明、`sft_ours` checkpoint 未随仓库、D10（基线 self 行的语言列口径）。
- 修正：released 模型的表号（Table 2/3/4，而非 Table 1）；`python xxx.py` → `$V/bin/python xxx.py`；
  `scripts/README.md` 删掉"已删除脚本"清单（对收件人是死引用）；本文件订正 §3 的 `TimeoutException` 解释、
  §2 的 `--limit`/`--tp`/`--skip_generation` 描述。

### 8.3 仓库卫生

- `.git`：**重建为单提交快照**（不再携带上游历史与中间 commit）。因此旧历史里的个人目录名、
  旧机器注释、上游误提交的 `.pyc`（含原作者家目录路径）与商业字体 `.ttf` 都不再随包分发；
  `.git/config` 里没有 remote、没有凭据，`git status` 干净。上游来源记录见 `NOTICE` 与本文 §1
  （`117d4c1`），需要逐个文件对照时克隆上游即可。
- `.gitattributes`（`* text=auto`，`.sh/.py/.md/.patch/.txt` 强制 LF）；`scripts/*.sh` 在 git
  索引里是 `100755`，发布的 tar 包也在 Linux 上打包，解压后保持 `755`。
- `scripts/README.md` 的索引与实际文件逐一对应（43/43）。

## 9. 2026-11-18 第三轮修正

- **`dl_model.sh`**：删掉 Qwen3-4B 文件清单里 3 个上游不存在的文件
  （`special_tokens_map.json`、`added_tokens.json`、`chat_template.jinja`；HF 上 404）。
  此前脚本会在下基座权重之前 `exit 1`。
- **`score_sft.sh`**：官方 scorer 只跑剔除 2 条畸形 rollout 的 498 样本版；full 版只交给
  容错的 `legacy/score_eval_data_patched.py`（官方 scorer 会在缺标签的 rollout 上 raise，
  以前每次都以 `SCORES_FAILED` 退出）。
- **`prep_sft.py` / `prep_rl.py`**：`EXP` 默认值改为"checkout 的父目录"，与 `_env.sh` 一致
  （以前默认是仓库根，`dl_rl.sh` 下的数据 `prep_rl.py` 看不到）。
- **失败传播**：15 个生成驱动改用 `wait_all` 收集退出码，缺分片用 `need_shards` 拦，
  失败打印 `*_FAILED` 并 `exit 1`；`merge_{select,unseen,multi}.py` 增加"语言/分片齐全 +
  每题响应数一致"的断言（以前少一个语言也照样 `ALLDONE`）。
- **小修**：`_env.sh` 的 `need_devs` 去重计数、新增 `need_shards`；两个 SFT 驱动加
  `need_devs 1`；`score_*.sh` 末尾的 `grep` 不再决定退出码；498/499 样本数改为断言；
  `merge_lora_sft.py` 对"没有 LoRA 张量"的 checkpoint 直接报错；
  `exp_lang_reward_manager.py` 的日志默认写回仓库内 `logs/`，`rm_scores` 缺失时报错而不是
  静默把编码码当奖励。
- **文档**：`README` 的目录图（删 `assets/`、补 `merge_to_parquet.py`）、训练卡来源
  （GRPO 用 `DEVS_TRAIN`、SFT 用 `dev 0`）、minimal setup 显式 `export EXP/V`、
  legacy 与官方 scorer 的量纲差异、`scripts/README.md` 的"git 历史可恢复"死引用与
  `prep_rl.py` 不下载的表述、`plot/README.md` 的 `$V/bin/python` 与 matplotlib 说明。
- **Known caveats 订正**：D5 补"Ours = 标签 + 前缀"；D6 说明 4096 是论文自己的设定
  （附录 D.1）而非本复现的偏差；D8 补实测数字（纯标签下合规率 0 / 19.4，Ours 73.9→71.0）；
  D9 更新为"Table 4 已于 2026-11-16 用 `În regulă` 重跑，交付结果均为新前缀，Ours Acc\*
  61.7/15.0/8.5 → 60.6/14.2/7.5（论文 61.4/15.0/8.2）"；新增 D11（Table 4 的 n=4，
  合规率 SE 约 ±25，不可当置信度）。
