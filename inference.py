"""Minimal inference example for Mergen-TR-Qwen3.5-9B.

    pip install transformers torch
    python inference.py
"""
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "dogukanvzr/Mergen-TR-Qwen3.5-9B"


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype="bfloat16", device_map="auto")

    messages = [{"role": "user",
                 "content": "Bir su deposu 6 saatte doluyor, tahliye musluğu 9 "
                            "saatte boşaltıyor. İkisi de açıkken depo kaç saatte dolar?"}]
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=8192, do_sample=False,
                         repetition_penalty=1.05)
    print(tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
