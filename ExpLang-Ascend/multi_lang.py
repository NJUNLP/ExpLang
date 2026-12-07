"""Multi-language and forced-tag generation for the evaluation tables.

多语言评测生成入口：默认（prefix）用于 multi 设定，--lang_select 用于 forced 设定
（Table 1 multi / Table 3 forced / Table 4 unseen）。
"""
import os, time, argparse, json
import torch, torch_npu
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from datasets import load_dataset

# 昇腾适配补丁（阶段 1b）：新增 --lang_select，用于论文 Table 3 的 forced 设定
#   原版只支持 prefix 诱导（<think>\n{口头语}），对应 multi 设定；
#   forced 设定要在 prompt 末尾拼 <lang_select>\n{lang}\n</lang_select>\n<think>\n{口头语}。

lang_prefixes = {
    "en": "Okay",  # en is evaluated by infer_eval_data_en.py; kept here so --langs en is not silent
    "zh": "好的", "es": "De acuerdo", "fr": "D'accord", "de": "In Ordnung",
    "ja": "わかりました", "ru": "Хорошо", "it": "Va bene", "pt": "Tudo bem",
    "ko": "알겠습니다", "ar": "حسنًا", "th": "ตกลง", "vi": "Được rồi",
    # Table 4 未见语言（只在评测用，训练数据中没有）
    "id": "Oke", "he": "בסדר", "ro": "În regulă", "sw": "Sawa",  # ro: 2026-11-16 起用论文 Figure 4 的前缀；Table 4 已按该前缀重跑（更早的结果用 Bine，见 README.md D9）
}
ap = argparse.ArgumentParser()
ap.add_argument('--langs', required=True)
ap.add_argument('--shard_index', type=int, default=0)
ap.add_argument('--num_shards', type=int, default=1)
ap.add_argument('--tp', type=int, default=1)
ap.add_argument('--eager', action='store_true')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--dataset', default='math-500')
ap.add_argument('--model_path', required=True)
ap.add_argument('--output_dir', required=True)
ap.add_argument('--lang_select', action='store_true', help='forced setting: prepend <lang_select> tag to the prompt')
args = ap.parse_args()
_langs = [x for x in args.langs.split(',') if x]
_unknown = [x for x in _langs if x not in lang_prefixes]
if _unknown:
    raise SystemExit(f"unknown language(s): {_unknown}; known: {sorted(lang_prefixes)}")

tok = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
if args.dataset == 'math-500':
    ds = load_dataset('data/math-500', split='test')
elif args.dataset == 'aime25':
    ds = load_dataset('data/aime_2025', split='train').rename_column('id', 'unique_id')
elif args.dataset == 'olymmath-easy':
    ds = load_dataset('data/olymmath/en-easy', split='test')
else:
    raise ValueError(args.dataset)
if args.num_shards > 1:
    ds = ds.shard(num_shards=args.num_shards, index=args.shard_index, contiguous=True)
items = list(ds)
base_prompts, meta = [], []
skipped = 0
for it in items:
    p = tok.apply_chat_template([{"role": "user", "content": it["problem"]}], tokenize=False,
                                add_generation_prompt=True, enable_thinking=True)
    if len(tok(p)["input_ids"]) > 4096:
        skipped += 1
        continue
    base_prompts.append(p); meta.append(it)
print('dataset', args.dataset, 'shard', args.shard_index, 'prompts', len(base_prompts),
      'skipped_long', skipped, 'npu', torch.npu.device_count(), 'lang_select', args.lang_select, flush=True)

t0 = time.time()
llm = LLM(model=args.model_path, tensor_parallel_size=args.tp, dtype=torch.bfloat16,
          gpu_memory_utilization=0.9, max_model_len=8192, enable_prefix_caching=True,
          enforce_eager=args.eager, seed=args.seed)
print('engine_load_s', round(time.time() - t0, 1), flush=True)
sp = SamplingParams(n=1, temperature=0.1, top_p=0.9, max_tokens=4096)
outdir = os.path.join(args.output_dir, 'results')
os.makedirs(outdir, exist_ok=True)
for lang in _langs:
    if args.lang_select:
        prefix = f"<lang_select>\n{lang}\n</lang_select>\n<think>\n{lang_prefixes[lang]}"
        fname = f"{args.dataset}_select_lang{lang}_shard{args.shard_index}of{args.num_shards}.jsonl"
    else:
        prefix = f"<think>\n{lang_prefixes[lang]}"
        fname = f"{args.dataset}_multi_lang{lang}_shard{args.shard_index}of{args.num_shards}.jsonl"
    prompts = [p + "\n" + prefix for p in base_prompts]
    t0 = time.time()
    outs = llm.generate(prompts, sampling_params=sp)
    dt = time.time() - t0
    ntok = sum(len(o.token_ids) for r in outs for o in r.outputs)
    path = os.path.join(outdir, fname)
    with open(path, 'w', encoding='utf-8') as f:
        for it, r in zip(meta, outs):
            f.write(json.dumps({"id": it["unique_id"], "reference": it["answer"], "lang": lang,
                                "responses": [prefix + o.text.strip() for o in r.outputs]},
                               ensure_ascii=False) + "\n")
    print(f'lang {lang} gen_s {dt:.1f} tokens {ntok} tok_per_s {ntok/dt:.1f} -> {path}', flush=True)
print('ALLDONE_LANGS', args.langs, flush=True)
