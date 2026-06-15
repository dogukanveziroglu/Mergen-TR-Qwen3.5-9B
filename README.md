<div align="center">

<img src="logo.png" alt="Mergen-TR-Qwen3.5-9B" width="200"/>

# Mergen-TR-Qwen3.5-9B

**Turkish reasoning LLM · 9B parameters · built on Qwen3.5-9B**

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow)](https://huggingface.co/dogukanvzr/Mergen-TR-Qwen3.5-9B)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Base](https://img.shields.io/badge/base-Qwen3.5--9B-555)](https://huggingface.co/Qwen/Qwen3.5-9B)

</div>

**Mergen-TR-Qwen3.5-9B** is a 9-billion-parameter, Turkish-focused reasoning model
with a hybrid *thinking* mode. It is post-trained on a curated Turkish corpus on
top of Qwen3.5-9B, strengthening mathematical reasoning, chain-of-thought and
Turkish generation.

## Highlights

| Benchmark | Score | Where it lands |
|---|:---:|---|
| **Turkish-MMLU** (leaderboard, 6,200 q) | **74.3** | Above Llama 3.1 70B, Qwen3 14B and Gemma 2 27B |
| **TurkishMMLU** (Yüksel et al. 2024) · CoT | **84.4** | Above Claude 3 Opus (81.8) and GPT-4 Turbo (79.2) |
| **GSM8K-TR** (grade-school math) | **87.5** | +1.2 over the base model |

A 9B model on the accuracy band of ~30B-class open models. Full model card,
charts and the complete evaluation methodology live on
**[🤗 Hugging Face](https://huggingface.co/dogukanvzr/Mergen-TR-Qwen3.5-9B)**.

## Quickstart

### Transformers

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "dogukanvzr/Mergen-TR-Qwen3.5-9B"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype="bfloat16", device_map="auto")

messages = [{"role": "user",
             "content": "Divan edebiyatında kaside ile gazel arasındaki farkları açıkla."}]
text = tok.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True,
    enable_thinking=True)                 # hybrid thinking mode
inputs = tok(text, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=8192, do_sample=False,
                     repetition_penalty=1.05)
print(tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

### vLLM (serving)

```bash
vllm serve dogukanvzr/Mergen-TR-Qwen3.5-9B --dtype bfloat16 --max-model-len 16384
```

**Tips**
- For knowledge / reasoning use `enable_thinking=True` with `max_new_tokens ≥ 8192`;
  a tight budget truncates the reasoning chain and lowers quality.
- For short, direct answers set `enable_thinking=False`.
- If you parse answers programmatically, read **after** the `</think>` tag.

## Evaluation

Every number is produced with **thinking ON**, **greedy** decoding, and a generous
generation budget (`max_new_tokens` 8K for Turkish-MMLU, 16K for academic
TurkishMMLU / GSM8K-TR). Thinking-style models are systematically under-scored by
short-generation protocols, so the budget matters. Evaluation sets are
decontaminated against all benchmark sources. See the
[full methodology on Hugging Face](https://huggingface.co/dogukanvzr/Mergen-TR-Qwen3.5-9B#evaluation-methodology-full-transparency).

> Benchmark comparison rows mix values reported by different harnesses
> (leaderboard / source papers); they are not strictly same-run comparisons.

## Model details

| | |
|---|---|
| Base model | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) |
| Parameters | ~9.5B |
| Languages | Turkish (primary) |
| Modes | hybrid — thinking / non-thinking |
| Post-training | supervised fine-tuning + preference optimization |
| License | Apache-2.0 |

## License

Released under the **Apache-2.0** license, inheriting the license of the base model
[Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B).
