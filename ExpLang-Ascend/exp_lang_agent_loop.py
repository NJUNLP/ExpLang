#!/usr/bin/env python
"""AgentLoopManager hook that writes the batch-level rewards (r_d / language pass@k).

ExpLang 的 AgentLoopManager 子类：在整批出口把 batch 级奖励（r_d / 语言组 pass@k）写回 rm_scores。

为什么需要这一层（实测，2026-11-07）：
verl 0.9.0 默认走 **async rollout + 流式奖励**，每条样本的 reward 在 AgentLoopWorker 里算完后，
由 `verl/experimental/agent_loop/agent_loop.py` 的 `_postprocess` 直接写进 `rm_scores`
（`rm_scores[:, valid_len-1] = reward_score`），**从不调用 `assemble_rm_scores`**。
而 `k_min/k` 与"语言组 pass@k"必须看整批，所以只能在 `AgentLoopManager.generate_sequences`
（它把 N 个 worker 的 chunk `DataProto.concat` 成整批之后）再做一次后处理。

挂载方式（不要改 verl 源码）：
    +actor_rollout_ref.rollout.agent.agent_loop_manager_class=exp_lang_agent_loop.ExpLangAgentLoopManager
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (_HERE, os.path.join(_EXP_ROOT, "pylibs")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from verl.experimental.agent_loop.agent_loop import AgentLoopManager  # noqa: E402
from verl.utils.ray_utils import auto_await  # noqa: E402

from exp_lang_reward_manager import ExpLangRewardManager  # noqa: E402


class ExpLangAgentLoopManager(AgentLoopManager):
    @auto_await
    async def generate_sequences(self, prompts):
        output = await super().generate_sequences(prompts)
        try:
            step = int(prompts.meta_info.get("global_steps", 0) or 0)
        except Exception:
            step = 0
        try:
            ExpLangRewardManager.recompute_rm_scores(output, step)
        except Exception as e:
            # 后处理失败必须显式暴露：奖励算错却继续训练，比直接崩掉更难排查。
            print(f"[EXP-LANG] recompute_rm_scores failed: {type(e).__name__}: {e}", flush=True)
            raise
        return output
