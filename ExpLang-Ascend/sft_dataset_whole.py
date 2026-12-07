"""Whole-conversation SFT dataset that renders every message verbatim.

按"整段对话逐字渲染"的自定义 SFT 数据集（保留 <lang_select> 与 <think>）。

为什么需要它：verl 自带的 MultiTurnSFTDataset 对每一轮单独 apply_chat_template 再拼接。
Qwen3 的模板有两个会破坏本任务数据的行为：
  1. 只有"最后一条 assistant 消息"才保留 <think>；单条渲染时思考段被剥掉
     （实测 7073 字 → 2058 字，token 3512 → 1048）。
  2. 即使整段渲染，模板会把 `<think>` 之前的 `<lang_select> ar </lang_select>` 丢掉
     （它只保留 <think> 内的 reasoning + </think> 之后的 content）。
两者都会让 SFT 学不到"选语言 + 用该语言思考"。

本类改为逐字渲染：
  <|im_start|>user\n{content}<|im_end|>\n
  <|im_start|>assistant\n{content}<|im_end|>\n
prompt = 除最后一条 assistant 外的全部内容 + '<|im_start|>assistant\n'
loss_mask 只在 assistant 生成部分为 1。

用法（Hydra 覆盖）：
  data.custom_cls.path=$CODE/sft_dataset_whole.py
  data.custom_cls.name=WholeChatSFTDataset
"""
import torch

from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset


def render_messages(messages, add_generation_prompt=False):
    parts = []
    for message in messages:
        role = message["role"]
        content = message["content"] if isinstance(message["content"], str) else ""
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


class WholeChatSFTDataset(MultiTurnSFTDataset):
    def __getitem__(self, item):
        messages = self.messages[item]
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError(f"sample {item}: expected >=2 messages, got {messages!r}")

        prompt_text = render_messages(messages[:-1], add_generation_prompt=True)
        full_text = render_messages(messages, add_generation_prompt=False)
        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False).input_ids
        full_ids = self.tokenizer(full_text, add_special_tokens=False).input_ids

        n_prompt = len(prompt_ids)
        if full_ids[:n_prompt] != prompt_ids:
            raise ValueError(
                f"sample {item}: prompt is not a prefix of the full rendering "
                f"({n_prompt} vs {len(full_ids)} tokens)"
            )
        if len(full_ids) > self.max_length:
            if self.truncation == "error":
                raise ValueError(f"sample {item}: {len(full_ids)} > max_length={self.max_length}")
            full_ids = full_ids[: self.max_length]
            n_prompt = min(n_prompt, self.max_length)

        input_ids = torch.tensor(full_ids, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        loss_mask = torch.zeros_like(input_ids)
        loss_mask[n_prompt:] = 1
        position_ids = torch.arange(input_ids.shape[0], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "loss_mask": loss_mask,
        }
