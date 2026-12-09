import json
import os
import random
import re
import sys
from collections import Counter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from transformers import AutoTokenizer

from chatlaw.prompt import build_prompt

QA_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "generated_qa.json")
NEG_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "negative_samples.json")
OUT_DIR = os.path.join(PROJECT_ROOT, "develop", "resources", "finetuning_dataset")
OUT_PATH = os.path.join(OUT_DIR, "dataset.json")
STATS_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "dataset_stats.json")
TOKENIZER_PATH = os.path.join(PROJECT_ROOT, "chatlaw", "resources", "tokenizer")

MAX_LENGTH = 1024
CITE_RE = re.compile(r"《([^》]{2,60})》\s*第[一二三四五六七八九十百千零〇两\d]+条")


def token_len(tokenizer, question, answer, reference):
    user = build_prompt(question, reference)
    messages = [
        {"role": "user", "content": user},
        {"role": "assistant", "content": answer},
    ]
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    ids = tokenizer(full_text, truncation=False, add_special_tokens=False)["input_ids"]
    return len(ids)


def main():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, local_files_only=True)
    cases = json.load(open(QA_PATH, encoding="utf-8"))
    negatives = json.load(open(NEG_PATH, encoding="utf-8"))

    dataset = []
    issues = []
    for rec in cases:
        dataset.append(
            {
                "question": rec["question"],
                "answer": rec["answer"],
                "reference": rec["reference"],
                "meta": {
                    "case_id": rec["case_id"],
                    "source_file": rec["source_file"],
                    "title": rec.get("title", ""),
                    "category": rec.get("meta", {}).get("category", ""),
                    "review_status": "approved",
                    "sample_type": "case",
                },
            }
        )
    for rec in negatives:
        dataset.append(
            {
                "question": rec["question"],
                "answer": rec["answer"],
                "reference": rec.get("reference", []),
                "meta": rec["meta"],
            }
        )

    for i, rec in enumerate(dataset):
        q, a, refs = rec["question"], rec["answer"], rec["reference"]
        if not q or not a:
            issues.append((i, "empty"))
            continue
        if not (0 <= len(refs) <= 3):
            issues.append((i, "ref_count"))
        n = token_len(tokenizer, q, a, refs)
        rec["meta"]["tokens"] = n
        if n > MAX_LENGTH:
            issues.append((i, f"tokens={n}"))

        ntype = rec["meta"].get("negative_type")
        if ntype == "non_legal":
            if CITE_RE.search(a) or "未检索到直接对应法条" in a:
                issues.append((i, "non_legal_bad"))
        elif ntype == "no_law":
            if "未检索到直接对应法条" not in a:
                issues.append((i, "missing_fallback_phrase"))
            if CITE_RE.search(a):
                issues.append((i, "fallback_cites_law"))

    questions = [r["question"] for r in dataset]
    if len(set(questions)) != len(questions):
        issues.append((-1, "duplicate_question"))

    if issues:
        print("VALIDATION ISSUES:")
        for i, msg in issues:
            print(i, msg, dataset[i]["meta"].get("case_id") if i >= 0 else "")
        raise SystemExit(1)

    random.Random(2).shuffle(dataset)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    tokens = [r["meta"]["tokens"] for r in dataset]
    law_counter = Counter()
    type_counter = Counter(r["meta"].get("sample_type", r["meta"].get("negative_type")) for r in dataset)
    for r in dataset:
        for ref in r["reference"]:
            law_counter[ref.get("law_name_norm", "")] += 1

    stats = {
        "total": len(dataset),
        "case_samples": sum(1 for r in dataset if r["meta"].get("sample_type") == "case"),
        "negative_samples": len(negatives),
        "tokens": {
            "min": min(tokens),
            "max": max(tokens),
            "avg": round(sum(tokens) / len(tokens), 1),
        },
        "types": dict(type_counter),
        "laws": dict(law_counter.most_common()),
    }
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("dataset:", OUT_PATH)


if __name__ == "__main__":
    main()
