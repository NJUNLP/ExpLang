"""Correctness-only reward used by the RL(Naive) / RL(Ctrl) baselines.

vanilla GRPO 奖励（RL-Ctrl / RL-Naive 基线用）

只算数学正确性 0/1：从 rollout 文本里抽取答案与 ground_truth 做等价判定。
没有语言项（r_d / language pass@k）、没有显式格式项——与论文 RLVR(Naive)/(Ctrl) 基线的
"vanilla GRPO" 口径一致。判定内核与 ExpLang 的 r3 相同（math_verify，无 signal 超时）。
"""
from math_verify import parse as _mv_parse, verify as _mv_verify, LatexExtractionConfig, ExprExtractionConfig

_GOLD_EXTRACTION = [LatexExtractionConfig()]
_PRED_EXTRACTION = [ExprExtractionConfig(), LatexExtractionConfig()]


def _is_correct(ground_truth: str, solution_str: str) -> float:
    gold = _mv_parse("\\boxed{" + str(ground_truth) + "}", _GOLD_EXTRACTION, parsing_timeout=None)
    pred = _mv_parse(solution_str, _PRED_EXTRACTION, parsing_timeout=None)
    return 1.0 if _mv_verify(gold, pred, timeout_seconds=None) else 0.0


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    try:
        return _is_correct(ground_truth, solution_str)
    except Exception:
        return 0.0
