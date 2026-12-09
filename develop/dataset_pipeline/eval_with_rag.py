import argparse
import json
import os
import sys
import tokenize

import numpy as np
import torch
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CLIENT_PY = os.path.join(PROJECT_ROOT, "chatlaw-flutter-client", "python")
sys.path.insert(0, CLIENT_PY)
import rag
sys.path.remove(CLIENT_PY)

from chatlaw.prompt import build_prompt
from validate_dataset import canon_article, citation_matches, extract_citations, normalize_law

BASE = os.path.join(PROJECT_ROOT, "chatlaw", "resources", "llm")
ADAPTER = os.path.join(BASE, "lora_adapter")
VS = os.path.join(PROJECT_ROOT, "chatlaw", "resources", "vectorstore")
TEST = os.path.join(PROJECT_ROOT, "develop", "resources", "finetuning_dataset", "test.json")
OUT = os.path.join(PROJECT_ROOT, "develop", "resources", "rag_eval_v2.json")
MAX_NEW_TOKENS = 256


def generate(tokenizer, model, prompt, sample=False):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=False)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    kwargs = {}
    if sample:
        kwargs = {"do_sample": True, "temperature": 0.7, "top_p": 0.9}
    else:
        kwargs = {"do_sample": False}
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            **kwargs,
        )
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--adapter", default=ADAPTER)
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    out_path = args.out

    tokenizer = AutoTokenizer.from_pretrained(os.path.join(PROJECT_ROOT, "chatlaw", "resources", "tokenizer"), local_files_only=True)
    embeddings = HuggingFaceEmbeddings(
        model_name=os.path.join(VS, "embedding_model"),
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = FAISS.load_local(os.path.join(VS, "law_faiss"), embeddings, allow_dangerous_deserialization=True)
    exact_index = rag.load_exact_index(os.path.join(VS, "law_article_index.json"))
    candidates = rag.build_law_name_candidates(exact_index)

    samples = json.load(open(TEST, encoding="utf-8"))
    if not args.all:
        samples = [
            s
            for s in samples
            if (s["meta"].get("sample_type") == "case" and s["meta"].get("variant") == "core")
            or s["meta"].get("sample_type") in ("non_legal", "no_law")
        ]
    if args.case:
        samples = [s for s in samples if any(c in s["meta"].get("case_id", "") for c in args.case)]
    if args.limit:
        samples = samples[: args.limit]

    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map="auto", local_files_only=True)
    base.eval()
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    results = []
    for idx, sample in enumerate(samples, 1):
        docs = rag.retrieve_laws(vectorstore, sample["question"], exact_index, candidates)
        records = [rag._doc_to_record(d) for d in docs]
        refs = [
            {
                "law_name": r.get("law_name", ""),
                "law_name_norm": normalize_law(r.get("law_name", "")),
                "article": canon_article(r.get("article", "")),
                "content": r.get("content", ""),
            }
            for r in records
        ]
        gold = {
            (normalize_law(r.get("law_name_norm") or r.get("law_name") or ""), canon_article(r.get("article", "")))
            for r in sample.get("reference", [])
        }
        retrieved = {(r["law_name_norm"], r["article"]) for r in refs}
        hit = sorted(gold & retrieved)
        prompt = build_prompt(sample["question"], docs)
        with model.disable_adapter():
            base_answer = generate(tokenizer, model, prompt, sample=args.sample)
        adapter_answer = generate(tokenizer, model, prompt, sample=args.sample)

        def check(answer, sample_type):
            cites = extract_citations(answer)
            grounded = all(any(citation_matches(law, art, ref, {}) for ref in refs) for law, art in cites)
            fallback = "未检索到直接对应法条" in answer
            if sample_type == "non_legal":
                ok = not cites
            elif sample_type == "no_law":
                ok = (not cites and fallback) or (cites and grounded and "依据：" in answer)
            else:
                ok = grounded and (("依据：" in answer) if cites else (fallback and "依据：" not in answer))
            return {
                "citations": [f"{law} {art}" for law, art in cites],
                "citation_grounded": grounded,
                "fallback": fallback,
                "ok": ok,
            }

        result = {
            "case_id": sample["meta"].get("case_id"),
            "type": sample["meta"].get("sample_type", "case"),
            "variant": sample["meta"].get("variant"),
            "question": sample["question"],
            "retrieved": [f"{r['law_name']} {r['article']}" for r in refs],
            "gold": [f"{a} {b}" for a, b in sorted(gold)],
            "retrieval_hit": [f"{a} {b}" for a, b in hit],
            "base_answer": base_answer,
            "adapter_answer": adapter_answer,
            "base_check": check(base_answer, sample["meta"].get("sample_type", "case")),
            "adapter_check": check(adapter_answer, sample["meta"].get("sample_type", "case")),
        }
        results.append(result)
        print(
            f"[{idx}/{len(samples)}] {result['type']} hit={len(hit)}/{len(gold)} "
            f"base_ok={result['base_check']['ok']} adapter_ok={result['adapter_check']['ok']}"
        )
        torch.cuda.empty_cache()

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("saved", out_path)


if __name__ == "__main__":
    main()
