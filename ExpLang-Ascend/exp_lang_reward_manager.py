#!/usr/bin/env python
"""ExpLang GRPO reward manager for verl's experimental reward loop.

ExpLang 的 GRPO 奖励管理器（verl 0.9.0 experimental reward_loop）。

设计要点：
* 逐条可算的分量：r1 格式（0.2）、r3 正确性（0/1，math_verify）、r4 合规（0.2）。
* 整批才能算的分量：explore 期的 r_d = 0.2 * k_min/k，exploit 期的语言组 pass@k。
* `reward_extra_info` 在 `assemble_rm_scores` **之后**才并入 batch，所以跨样本统计
  只能放在 `assemble_rm_scores`；而它是 **classmethod**（在 driver 进程执行，
  没有 init_class 状态），因此逐条分量必须编码进 `reward_score` 这一个 float 里：

      code = SENTINEL + a1*10000 + langid*100 + a4*10 + a3
      a1 = (r1>0)          # 格式合规
      a3 = (r3>=0.5)       # 数学答案正确
      a4 = (r4>0)          # 思考语言 == 标签语言
      langid = 1..13       # lang_list 下标 +1；0 = 无标签/列表外语言

      固定的 SENTINEL（1_000_000）把"编码码"与真实奖励（0~1.6）分开，否则下游
      无法判断 rm_scores 里放的是逐条编码还是最终奖励。

explore:  reward = 0.2*a1 + r2norm + KV*a3 + 0.2*a4,  r2norm = 0.2*(n/count)/max(n/count)
          （等价于 0.2*k_min/k，且只对合规样本给分——与仓库代码一致）
exploit:  reward = 0.2*a1 + 0.2*a4 + 0.5*a3 + 0.5*any_correct_in_language_group

阶段切换用 `data.meta_info["global_steps"]`（不能用调用计数：验证集也会调本函数）。
环境变量：EXP_LANG_SWITCH_STEP（默认 51）、EXP_LANG_KV（默认 1.0，仓库口径；
论文口径为 0.5）、EXP_LANG_FORCE_PHASE（explore/exploit，调试用）、
EXP_LANG_LOG_PATH（诊断日志路径）。
"""

import importlib.util
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (os.path.join(_EXP_ROOT, "pylibs"), _HERE):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from verl import DataProto  # noqa: E402
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase  # noqa: E402

# 复用 L0 单测过的奖励核心（同一个 detector / math_verify 实例），避免口径漂移
_core_path = os.path.join(_HERE, "lang_select_reward_fixed.py")
_spec = importlib.util.spec_from_file_location("exp_lang_reward_core", _core_path)
_CORE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_CORE)

detector = _CORE.detector
lang_list = _CORE.lang_list
select_pattern = _CORE.select_pattern
think_pattern = _CORE.think_pattern

try:
    from math_verify.errors import TimeoutException
except Exception:  # pragma: no cover
    TimeoutException = Exception

# math_verify 的 math_metric 内部用 signal.alarm 做超时，**在非主线程会直接抛 ValueError**
# （实测：verl 的 reward worker 在 Ray actor 的异步线程里跑 run_single，r3 会整批恒 0）。
# 库本身建议：threaded 环境下关掉 timeout（parsing_timeout=None / timeout_seconds=None）。
# 下面这套与 `math_metric(gold=(Latex,), pred=(Expr, Latex))` 的语义一致，只是不设 signal 超时。
from math_verify import parse as _mv_parse, verify as _mv_verify  # noqa: E402
from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig  # noqa: E402

_GOLD_EXTRACTION = [LatexExtractionConfig()]
_PRED_EXTRACTION = [ExprExtractionConfig(), LatexExtractionConfig()]


def _verify_func(golds, preds, **_kwargs):
    gold = _mv_parse(golds[0], _GOLD_EXTRACTION, parsing_timeout=None)
    pred = _mv_parse(preds[0], _PRED_EXTRACTION, parsing_timeout=None)
    score = 1.0 if _mv_verify(gold, pred, timeout_seconds=None) else 0.0
    return score, None

LANG_ID = {lang: i + 1 for i, lang in enumerate(lang_list)}
# largest packed code: a1*10000 + 13*100 + a4*10 + a3 = 11311
CODE_MAX = 10000 + len(lang_list) * 100 + 10 + 1
CODE_SENTINEL = 1_000_000
SWITCH_STEP = int(os.environ.get("EXP_LANG_SWITCH_STEP", "51"))
KV = float(os.environ.get("EXP_LANG_KV", "1.0"))
FORCE_PHASE = os.environ.get("EXP_LANG_FORCE_PHASE", "").strip().lower()
LOG_PATH = os.environ.get("EXP_LANG_LOG_PATH", os.path.join(_HERE, "logs", "exp_lang_reward.log"))


def _thinking_trace(solution_str: str) -> str:
    m = think_pattern.search(solution_str)
    if m:
        return m.group(1).strip()
    if "<think>" in solution_str:
        return solution_str.split("<think>")[-1]
    return ""


def _extract(solution_str: str, ground_truth: str) -> dict:
    """逐条计算 r1 / r3 / r4 与语言标签（不依赖 batch）。"""
    t0 = time.time()
    m = select_pattern.search(solution_str)
    if m:
        r1 = 0.2
        target_lang = m.group(1).strip()
    else:
        r1 = 0.0
        target_lang = None

    r3 = 0.0
    err = ""
    try:
        gt_boxed = "\\boxed{" + str(ground_truth) + "}"
        r3 = float(_verify_func([gt_boxed], [solution_str])[0])
    except TimeoutException:
        r3 = 0.0
        err = "timeout"
    except Exception as e:  # 不允许静默：math_verify 在非主线程会因为 signal 直接抛异常
        r3 = 0.0
        err = f"{type(e).__name__}: {e}"[:200]

    trace = _thinking_trace(solution_str)
    thinking_lang = None
    if trace:
        try:
            lang_obj = detector.detect_language_of(trace)
            if lang_obj is not None:
                thinking_lang = lang_obj.iso_code_639_1.name.lower()
        except Exception:
            thinking_lang = None
    compliant = bool(thinking_lang) and (thinking_lang == target_lang)
    r4 = 0.2 if compliant else 0.0

    return {
        "r1": r1,
        "r3": r3,
        "r4": r4,
        "target_lang": target_lang,
        "thinking_lang": thinking_lang,
        "compliant": compliant,
        "ms": round((time.time() - t0) * 1000.0, 1),
        "err": err,
    }


def encode(comp: dict) -> float:
    a1 = 1 if comp["r1"] > 0 else 0
    a3 = 1 if comp["r3"] >= 0.5 else 0
    a4 = 1 if comp["compliant"] else 0
    langid = LANG_ID.get(comp["target_lang"] or "", 0)
    return float(CODE_SENTINEL + a1 * 10000 + langid * 100 + a4 * 10 + a3)


def unpack(code) -> int:
    """SENTINEL 编码 -> 0..CODE_MAX；不是编码码时直接报错，不静默当奖励用。"""
    c = int(round(float(code)))
    if c < CODE_SENTINEL or c > CODE_SENTINEL + CODE_MAX:
        raise ValueError(f"value {code} is not an ExpLang reward code (sentinel={CODE_SENTINEL})")
    return c - CODE_SENTINEL


def unpack_codes(codes) -> list[int]:
    return [unpack(c) for c in codes]


def decode(code) -> dict:
    """0..CODE_MAX 的编码码 -> 各分量（SENTINEL 已由 unpack 去掉）。"""
    c = int(round(float(code)))
    return {
        "a1": c // 10000,
        "langid": (c // 100) % 100,
        "a4": (c // 10) % 10,
        "a3": c % 10,
    }


def _lang_name(langid: int) -> str:
    if 1 <= langid <= len(lang_list):
        return lang_list[langid - 1]
    return "NONE/OTHER"


def _rewards_from_codes(codes, step: int, tag: str) -> list[float]:
    """把逐条 code 变成整批奖励（explore: r_d；exploit: 语言组 pass@k），并打印诊断。"""
    n = len(codes)
    dec = [decode(s) for s in codes]
    a1 = np.array([d["a1"] > 0 for d in dec], dtype=np.float64)
    a3 = np.array([d["a3"] > 0 for d in dec], dtype=np.float64)
    a4 = np.array([d["a4"] > 0 for d in dec], dtype=np.float64)
    langid = [d["langid"] for d in dec]

    counts = defaultdict(int)
    for k in langid:
        counts[k] += 1

    phase = FORCE_PHASE or ("explore" if step < SWITCH_STEP else "exploit")
    if phase == "explore":
        raw = np.zeros(n, dtype=np.float64)
        for i, k in enumerate(langid):
            if a4[i] > 0 and 1 <= k <= len(lang_list):
                raw[i] = n / counts[k]
        mx = float(raw.max()) if n else 0.0
        r2 = 0.2 * raw / mx if mx > 0 else np.zeros(n, dtype=np.float64)
        rewards = 0.2 * a1 + r2 + KV * a3 + 0.2 * a4
    else:
        any_correct = defaultdict(bool)
        for i, k in enumerate(langid):
            if a3[i] > 0:
                any_correct[k] = True
        p3 = np.array([0.5 if any_correct[k] else 0.0 for k in langid], dtype=np.float64)
        r2 = 0.2 * a4
        rewards = 0.2 * a1 + r2 + 0.5 * a3 + p3

    rewards = np.nan_to_num(rewards, nan=0.0, posinf=0.0, neginf=0.0)

    # ---- 诊断（每步一行，写日志 + stdout）----
    try:
        info = {
            "ts": time.strftime("%H:%M:%S"),
            "hook": tag,
            "step": step,
            "phase": phase,
            "n": n,
            "langs": {_lang_name(k): int(v) for k, v in sorted(counts.items(), key=lambda kv: -kv[1])},
            "r1_mean": round(float(a1.mean()), 4),
            "r3_mean": round(float(a3.mean()), 4),
            "r4_mean": round(float(a4.mean()), 4),
            "r2_mean": round(float(r2.mean()), 4),
            "reward_mean": round(float(rewards.mean()), 4),
            "reward_std": round(float(rewards.std()), 4),
            "reward_min": round(float(rewards.min()), 4),
            "reward_max": round(float(rewards.max()), 4),
            "kv": KV,
            "switch_step": SWITCH_STEP,
        }
        line = json.dumps(info, ensure_ascii=False)
        print(f"[EXP-LANG] {line}", flush=True)
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception as e:  # 诊断永远不能拖垮训练
        print(f"[EXP-LANG] diagnostics failed: {e}", flush=True)

    return [float(x) for x in rewards]


class ExpLangRewardManager(RewardManagerBase):
    def __init__(self, config, tokenizer, compute_score=None, reward_router_address=None, reward_model_tokenizer=None):
        super().__init__(config, tokenizer, compute_score)

    @classmethod
    def init_class(cls, config, tokenizer):
        super().init_class(config, tokenizer)
        cls.tokenizer = tokenizer
        cls.config = config

    async def run_single(self, data: DataProto) -> dict:
        item = data[0]
        responses = item.batch["responses"]
        rlen = responses.shape[-1]
        valid = int(item.batch["attention_mask"][-rlen:].sum())
        text = self.tokenizer.decode(responses[:valid], skip_special_tokens=True)

        reward_model = item.non_tensor_batch["reward_model"]
        if isinstance(reward_model, dict):
            ground_truth = reward_model["ground_truth"]
        else:  # numpy 0-d object array
            ground_truth = reward_model.item()["ground_truth"]

        # 注意：**不要**放进 run_in_executor——math_verify 的验证/超时依赖 signal，
        # 在 ThreadPoolExecutor 线程里调用会抛 "signal only works in main thread"，
        # 被 _extract 的兜底 except 吞掉后表现为 r3 全批恒 0（2026-11-07 实测踩过）。
        comp = _extract(text, ground_truth)
        code = encode(comp)
        if comp.get("err"):
            print(f"[EXP-LANG] extract error: {comp['err']}", flush=True)
        return {
            "reward_score": code,
            "reward_extra_info": {
                "exp_lang": comp["target_lang"] or "NONE",
                "exp_thinking_lang": comp["thinking_lang"] or "NONE",
                "exp_r1": comp["r1"],
                "exp_r3": comp["r3"],
                "exp_r4": comp["r4"],
                "exp_compliant": int(comp["compliant"]),
                "exp_ms": comp["ms"],
            },
        }

    # This path writes *final* rewards.  recompute_rm_scores() expects codes and is only
    # used on the streaming path (where rm_scores carries codes); do not call both on one batch.
    @classmethod
    def assemble_rm_scores(cls, data: DataProto, scores: list[float]) -> torch.Tensor:
        n = len(scores)
        if n != len(data):
            raise ValueError(f"score/data length mismatch: {n} vs {len(data)}")
        try:
            step = int(data.meta_info.get("global_steps", 0) or 0)
        except Exception:
            step = 0
        rewards = _rewards_from_codes(unpack_codes(scores), step, tag="assemble_rm_scores")
        return super().assemble_rm_scores(data, rewards)

    # ------------------------------------------------------------------
    # 注意：当前 verl 0.9.0 的默认路径是 **async rollout + 流式奖励**：
    # 每条样本的 reward 在 AgentLoopWorker 里算好后，由
    # `verl/experimental/agent_loop/agent_loop.py:1086-1092` 直接写进 rm_scores
    # （`rm_scores[:, valid_len-1] = scores`），**根本不会调用 assemble_rm_scores**。
    # 因此整批统计必须在 AgentLoopManager.generate_sequences 的出口再做一次，
    # 由 exp_lang_agent_loop.ExpLangAgentLoopManager 调用下面这个方法。
    # ------------------------------------------------------------------
    @classmethod
    def recompute_rm_scores(cls, data: DataProto, step: int) -> None:
        """整批可见的出口：从 rm_scores 里取回逐条 code，重算含 r_d / pass@k 的奖励并原地写回。"""
        if "rm_scores" not in data.batch.keys():
            # Do not fall through: the batch would then keep the per-sample
            # *codes* (~1e6 + ...) and be optimised as if they were rewards.
            raise RuntimeError(
                "recompute_rm_scores: batch has no rm_scores; the streaming reward "
                "path did not run, so per-sample codes would be used as raw rewards")
        rs = data.batch["rm_scores"]
        # SENTINEL 校验：这里必须拿到"逐条编码"，误把最终奖励（0~1.6）传进来时要报错
        try:
            codes = unpack_codes(rs.sum(dim=1).tolist())
        except ValueError as exc:
            raise ValueError(
                "rm_scores do not look like ExpLang codes; "
                "assemble_rm_scores and recompute_rm_scores must not both run on one batch"
            ) from exc
        rewards = _rewards_from_codes(codes, step, tag="agent_loop_generate_sequences")

        prompt_length = data.batch["prompts"].size(1)
        valid = data.batch["attention_mask"][:, prompt_length:].sum(dim=1).long()
        idx = (valid - 1).clamp(min=0)
        with torch.no_grad():
            rs.zero_()
            rs[torch.arange(rs.size(0), device=rs.device), idx.to(rs.device)] = torch.tensor(
                rewards, dtype=rs.dtype, device=rs.device
            )
        return None
