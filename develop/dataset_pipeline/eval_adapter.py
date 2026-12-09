import json
import os
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from chatlaw.prompt import build_prompt

BASE = os.path.join(PROJECT_ROOT, "chatlaw", "resources", "llm")
ADAPTER = os.path.join(BASE, "lora_adapter")
TEST = os.path.join(PROJECT_ROOT, "develop", "resources", "finetuning_dataset", "test.json")
OUT = os.path.join(PROJECT_ROOT, "develop", "resources", "adapter_eval.json")
MAX_NEW_TOKENS = 192


def generate(tokenizer, model, prompt):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main():
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(PROJECT_ROOT, "chatlaw", "resources", "tokenizer"), local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        BASE,
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    base.eval()
    model = PeftModel.from_pretrained(base, ADAPTER)
    model.eval()

    samples = json.load(open(TEST, encoding="utf-8"))
    results = []
    for idx, sample in enumerate(samples, 1):
        prompt = build_prompt(sample["question"], sample["reference"])
        with model.disable_adapter():
            base_answer = generate(tokenizer, model, prompt)
        adapter_answer = generate(tokenizer, model, prompt)
        results.append(
            {
                "case_id": sample["meta"].get("case_id"),
                "type": sample["meta"].get("sample_type", sample["meta"].get("negative_type")),
                "title": sample["meta"].get("title", ""),
                "question": sample["question"],
                "reference": [f"{r['law_name']} {r['article']}" for r in sample["reference"]],
                "base_answer": base_answer,
                "adapter_answer": adapter_answer,
            }
        )
        print(f"[{idx}/{len(samples)}] {sample['meta'].get('case_id')} {sample['meta'].get('title','')[:30]}")
        print("BASE:", base_answer[:200].replace("\n", " "))
        print("ADAPTER:", adapter_answer[:200].replace("\n", " "))
        torch.cuda.empty_cache()

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("saved", OUT)


if __name__ == "__main__":
    main()
