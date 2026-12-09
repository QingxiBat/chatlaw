import json
import os
import shutil
import sys
from collections import Counter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from transformers import AutoTokenizer

from chatlaw.prompt import build_prompt

BASE = os.path.join(PROJECT_ROOT, "develop", "resources", "finetuning_dataset")
BACKUP = os.path.join(PROJECT_ROOT, "develop", "resources", "finetuning_dataset_v2")
TOKENIZER_PATH = os.path.join(PROJECT_ROOT, "chatlaw", "resources", "tokenizer")
MAX_LENGTH = 1024


def key_of(r):
    return "|".join(
        [
            r["meta"].get("case_id", ""),
            r["meta"].get("source_file", ""),
            r["meta"].get("variant", ""),
            r["meta"].get("context_type", "clean"),
            r["question"],
        ]
    )


def token_len(tokenizer, r):
    user = build_prompt(r["question"], r.get("reference", []))
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}, {"role": "assistant", "content": r["answer"]}],
        tokenize=False,
        add_generation_prompt=False,
    )
    return len(tokenizer(text, truncation=False, add_special_tokens=False)["input_ids"])


def main():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, local_files_only=True)
    os.makedirs(BACKUP, exist_ok=True)
    for name in ["dataset.json", "train.json", "test.json"]:
        src = os.path.join(BASE, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(BACKUP, name))

    dataset = json.load(open(os.path.join(BASE, "dataset.json"), encoding="utf-8"))
    keep = set()
    dropped = []
    for r in dataset:
        n = token_len(tokenizer, r)
        r["meta"]["tokens"] = n
        if n <= MAX_LENGTH:
            keep.add(key_of(r))
        else:
            dropped.append({"case_id": r["meta"].get("case_id"), "variant": r["meta"].get("variant"), "tokens": n})
    dataset = [r for r in dataset if key_of(r) in keep]
    with open(os.path.join(BASE, "dataset.json"), "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    for name in ["train.json", "test.json"]:
        path = os.path.join(BASE, name)
        rows = json.load(open(path, encoding="utf-8"))
        rows = [r for r in rows if key_of(r) in keep]
        for r in rows:
            r["meta"]["tokens"] = token_len(tokenizer, r)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        print(name, len(rows), dict(Counter(r["meta"].get("context_type", "clean") for r in rows)))

    print("dataset", len(dataset), dict(Counter(r["meta"].get("context_type", "clean") for r in dataset)))
    print("dropped", len(dropped))
    for d in dropped:
        print("DROP", d)


if __name__ == "__main__":
    main()
