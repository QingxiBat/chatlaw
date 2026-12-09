import json
import os
import sys
import tokenize

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoTokenizer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
CLIENT_PY = os.path.join(PROJECT_ROOT, "chatlaw-flutter-client", "python")
sys.path.insert(0, CLIENT_PY)
import rag
sys.path.remove(CLIENT_PY)

from chatlaw.prompt import build_prompt
from validate_dataset import canon_article, normalize_law

VS = os.path.join(PROJECT_ROOT, "chatlaw", "resources", "vectorstore")
TEST = os.path.join(PROJECT_ROOT, "develop", "resources", "finetuning_dataset", "test.json")
OUT = os.path.join(PROJECT_ROOT, "develop", "resources", "rag_probe.json")


def main():
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(PROJECT_ROOT, "chatlaw", "resources", "tokenizer"), local_files_only=True)
    embeddings = HuggingFaceEmbeddings(
        model_name=os.path.join(VS, "embedding_model"),
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = FAISS.load_local(os.path.join(VS, "law_faiss"), embeddings, allow_dangerous_deserialization=True)
    exact_index = rag.load_exact_index(os.path.join(VS, "law_article_index.json"))
    candidates = rag.build_law_name_candidates(exact_index)

    samples = json.load(open(TEST, encoding="utf-8"))
    results = []
    for i, sample in enumerate(samples, 1):
        docs = rag.retrieve_laws(vectorstore, sample["question"], exact_index, candidates)
        records = [rag._doc_to_record(doc) for doc in docs]
        prompt = build_prompt(sample["question"], docs)
        tokens = len(tokenizer(prompt, truncation=False, add_special_tokens=False)["input_ids"])
        gold = {(normalize_law(r.get("law_name_norm") or r.get("law_name") or ""), canon_article(r.get("article",""))) for r in sample["reference"]}
        retrieved = {(normalize_law(r.get("law_name_norm") or r.get("law_name") or ""), canon_article(r.get("article",""))) for r in records}
        hit = gold & retrieved
        results.append(
            {
                "case_id": sample["meta"].get("case_id"),
                "question": sample["question"],
                "docs": records,
                "prompt_tokens": tokens,
                "gold": sorted(gold),
                "retrieval_hit": sorted(hit),
            }
        )
        print(f"[{i}/{len(samples)}] docs={len(records)} tokens={tokens} hit={len(hit)}/{len(gold)}")
        print("  retrieved:", [(r["law_name"], r["article"]) for r in records])
    json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", OUT)


if __name__ == "__main__":
    main()

