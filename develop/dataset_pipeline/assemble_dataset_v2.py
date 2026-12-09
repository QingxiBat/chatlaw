import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transformers import AutoTokenizer

from chatlaw.prompt import build_prompt
from validate_dataset import BANNED, citation_matches, extract_citations

BASE = os.path.join(PROJECT_ROOT, "develop", "resources", "finetuning_dataset")
V1 = os.path.join(PROJECT_ROOT, "develop", "resources", "finetuning_dataset_v1")
AUDITED = os.path.join(PROJECT_ROOT, "develop", "resources", "audited_qa_v2_repaired.json")
RAG = os.path.join(PROJECT_ROOT, "develop", "resources", "generated_qa_rag.json")
NEG1 = os.path.join(PROJECT_ROOT, "develop", "resources", "negative_samples.json")
NEG2 = os.path.join(PROJECT_ROOT, "develop", "resources", "negative_samples_extra.json")
STATS = os.path.join(PROJECT_ROOT, "develop", "resources", "dataset_stats_v2.json")
SPLIT = os.path.join(PROJECT_ROOT, "develop", "resources", "split_report_v2.json")
TOKENIZER_PATH = os.path.join(PROJECT_ROOT, "chatlaw", "resources", "tokenizer")
MAX_LENGTH = 1024


def token_len(tokenizer, question, answer, reference):
    user = build_prompt(question, reference)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}, {"role": "assistant", "content": answer}],
        tokenize=False,
        add_generation_prompt=False,
    )
    return len(tokenizer(text, truncation=False, add_special_tokens=False)["input_ids"])


def coarse_category(case):
    text = " ".join([case.get("title", ""), case.get("category", "")])
    if "刑事" in text:
        return "刑事"
    if "行政" in text:
        return "行政"
    if "公益诉讼" in text:
        return "公益诉讼"
    if "劳动" in text:
        return "劳动"
    if any(k in text for k in ["专利", "著作权", "商标", "不正当竞争", "垄断", "知识产权", "技术秘密", "软件"]):
        return "知识产权"
    if "继承" in text:
        return "继承"
    if "离婚" in text or "婚姻" in text or "监护" in text:
        return "婚姻家庭"
    if any(k in text for k in ["相邻", "排除妨害", "所有权", "物权", "业主", "物业", "饲养动物"]):
        return "物权/相邻"
    if "侵权" in text or "生命权" in text or "名誉" in text:
        return "侵权"
    if "合同" in text or "买卖" in text or "借款" in text or "保险" in text or "租赁" in text:
        return "合同"
    return "其他"


def validate_case_sample(sample):
    issues = []
    q, a, refs = sample["question"], sample["answer"], sample.get("reference", [])
    context_type = sample.get("meta", {}).get("context_type", "clean")
    if not q or not a:
        issues.append("empty")
    if not (1 <= len(refs) <= 5):
        issues.append("ref_count")
    cites = extract_citations(a)
    if context_type == "rag":
        if not cites:
            if "未检索到直接对应法条" not in a:
                issues.append("rag_missing_fallback")
            if "依据：" in a:
                issues.append("rag_yiju_without_cite")
        else:
            if "依据：" not in a:
                issues.append("no_yiju")
            for law, art in cites:
                if not any(citation_matches(law, art, ref, {}) for ref in refs):
                    issues.append(f"citation_not_in_refs:{law}{art}")
    else:
        if "依据：" not in a:
            issues.append("no_yiju")
        if not cites:
            issues.append("no_citation")
        for law, art in cites:
            if not any(citation_matches(law, art, ref, {}) for ref in refs):
                issues.append(f"citation_not_in_refs:{law}{art}")
    for phrase in BANNED:
        if phrase in a or phrase in q:
            issues.append(f"banned:{phrase}")
    if re.search(r"第[一二三四五六七八九十百千零〇两\d]+条", q) or re.search(r"《[^》]*(法|条例|规定|解释|法典)》", q):
        issues.append("question_cites_law")
    if len(q) > 220 or len(q) < 10:
        issues.append("question_length")
    if len(a) > 480 or len(a) < 80:
        issues.append("answer_length")
    return issues


def validate_negative(sample):
    issues = []
    a = sample["answer"]
    ntype = sample["meta"].get("negative_type")
    if sample.get("reference"):
        issues.append("negative_has_ref")
    if ntype == "non_legal":
        if extract_citations(a) or "未检索到直接对应法条" in a:
            issues.append("non_legal_bad")
    elif ntype == "no_law":
        if "未检索到直接对应法条" not in a:
            issues.append("missing_fallback")
        if extract_citations(a):
            issues.append("fallback_cites_law")
    else:
        issues.append("unknown_negative_type")
    return issues


def main():
    audited = json.load(open(AUDITED, encoding="utf-8"))
    rag_samples = json.load(open(RAG, encoding="utf-8")) if os.path.isfile(RAG) else []
    negatives = json.load(open(NEG1, encoding="utf-8")) + json.load(open(NEG2, encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, local_files_only=True)

    dataset = []
    dropped = []
    for s in audited:
        issues = validate_case_sample(s)
        n = token_len(tokenizer, s["question"], s["answer"], s.get("reference", []))
        if n > MAX_LENGTH:
            issues.append(f"tokens:{n}")
        if issues:
            dropped.append({"case_id": s.get("case_id"), "variant": s.get("meta", {}).get("variant"), "issues": issues})
            continue
        dataset.append(
            {
                "question": s["question"],
                "answer": s["answer"],
                "reference": s.get("reference", []),
                "meta": {
                    "case_id": s["case_id"],
                    "source_file": s["source_file"],
                    "title": s.get("title", ""),
                    "category": s.get("meta", {}).get("category", ""),
                    "sample_type": "case",
                    "context_type": "clean",
                    "variant": s.get("meta", {}).get("variant", "core"),
                    "review_status": s.get("meta", {}).get("review_status", "pending"),
                    "tokens": n,
                },
            }
        )
    for s in rag_samples:
        issues = validate_case_sample(s)
        n = token_len(tokenizer, s["question"], s["answer"], s.get("reference", []))
        if n > MAX_LENGTH:
            issues.append(f"tokens:{n}")
        if issues:
            dropped.append({"case_id": s.get("case_id"), "variant": s.get("meta", {}).get("variant"), "issues": issues})
            continue
        dataset.append(
            {
                "question": s["question"],
                "answer": s["answer"],
                "reference": s.get("reference", []),
                "meta": {
                    "case_id": s["case_id"],
                    "source_file": s["source_file"],
                    "title": s.get("title", ""),
                    "category": s.get("meta", {}).get("category", ""),
                    "sample_type": "case",
                    "context_type": "rag",
                    "variant": s.get("meta", {}).get("variant", "rag_core"),
                    "retrieval_hit": s.get("meta", {}).get("retrieval_hit", False),
                    "retrieved_count": s.get("meta", {}).get("retrieved_count", len(s.get("reference", []))),
                    "review_status": s.get("meta", {}).get("review_status", "pending"),
                    "tokens": n,
                },
            }
        )
    for s in negatives:
        issues = validate_negative(s)
        n = token_len(tokenizer, s["question"], s["answer"], [])
        if n > MAX_LENGTH:
            issues.append(f"tokens:{n}")
        if issues:
            dropped.append({"case_id": s["meta"].get("case_id"), "issues": issues})
            continue
        dataset.append(
            {
                "question": s["question"],
                "answer": s["answer"],
                "reference": [],
                "meta": {
                    "case_id": s["meta"]["case_id"],
                    "source_file": s["meta"].get("source_file", "synthetic"),
                    "title": s["meta"].get("title", ""),
                    "category": s["meta"].get("category", ""),
                    "sample_type": s["meta"].get("negative_type"),
                    "variant": "negative",
                    "review_status": s["meta"].get("review_status", "approved"),
                    "tokens": n,
                },
            }
        )

    case_groups = defaultdict(list)
    for r in dataset:
        if r["meta"]["sample_type"] == "case":
            case_groups[r["meta"]["case_id"] + "|" + r["meta"]["source_file"]].append(r)
    categories = defaultdict(list)
    for key, items in case_groups.items():
        categories[coarse_category(items[0]["meta"])].append(key)

    rng = random.Random(20261209)
    test_keys = set()
    split_stats = {}
    for cat, keys in sorted(categories.items()):
        keys = list(keys)
        rng.shuffle(keys)
        n_test = max(1, round(len(keys) * 0.2)) if len(keys) >= 2 else 0
        chosen = set(keys[:n_test])
        test_keys.update(chosen)
        split_stats[cat] = {"cases": len(keys), "test_cases": len(chosen), "train_cases": len(keys) - len(chosen)}

    train, test = [], []
    for r in dataset:
        if r["meta"]["sample_type"] == "case":
            key = r["meta"]["case_id"] + "|" + r["meta"]["source_file"]
            (test if key in test_keys else train).append(r)
    negs = [r for r in dataset if r["meta"]["sample_type"] != "case"]
    rng.shuffle(negs)
    n_neg_test = max(1, round(len(negs) * 0.2)) if negs else 0
    test.extend(negs[:n_neg_test])
    train.extend(negs[n_neg_test:])

    rng.shuffle(train)
    rng.shuffle(test)

    qkeys = [(r["question"], r["meta"].get("context_type", "clean")) for r in dataset]
    if len(set(qkeys)) != len(qkeys):
        drop_counts = Counter(qkeys)
        dropped.append({"duplicate_questions": [q for q, c in drop_counts.items() if c > 1]})

    os.makedirs(V1, exist_ok=True)
    for name in ["dataset.json", "train.json", "test.json"]:
        src = os.path.join(BASE, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(V1, name))
    os.makedirs(BASE, exist_ok=True)
    for name, rows in [("dataset.json", dataset), ("train.json", train), ("test.json", test)]:
        with open(os.path.join(BASE, name), "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)

    stats = {
        "total": len(dataset),
        "case_samples": sum(1 for r in dataset if r["meta"]["sample_type"] == "case"),
        "negative_samples": len(negs),
        "contexts": dict(Counter(r["meta"].get("context_type", "clean") for r in dataset)),
        "train": len(train),
        "test": len(test),
        "case_count": len(case_groups),
        "test_case_count": len(test_keys),
        "tokens": {
            "min": min(r["meta"]["tokens"] for r in dataset),
            "max": max(r["meta"]["tokens"] for r in dataset),
            "avg": round(sum(r["meta"]["tokens"] for r in dataset) / len(dataset), 1),
        },
        "split_by_category": split_stats,
        "dropped": dropped,
    }
    with open(STATS, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    with open(SPLIT, "w", encoding="utf-8") as f:
        json.dump({"test_case_keys": sorted(test_keys), "split_by_category": split_stats}, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
