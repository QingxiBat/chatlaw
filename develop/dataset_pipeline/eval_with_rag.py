import argparse
import json
import os
import sys
import time

import torch
from langchain_community.vectorstores import FAISS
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

from chatlaw.answer_guard import allowed_citations_from_prompt, guard_answer
from chatlaw.prompt import build_prompt
from validate_dataset import canon_article, citation_matches, extract_citations, normalize_law

RESOURCES = os.path.join(PROJECT_ROOT, "chatlaw", "resources")
VS = os.path.join(RESOURCES, "vectorstore")
TEST = os.path.join(PROJECT_ROOT, "develop", "resources", "finetuning_dataset_v2", "test.json")
OUT_DIR = os.path.join(PROJECT_ROOT, "develop", "resources")
MAX_NEW_TOKENS = 512

PRESETS = {
    "openi": {
        "base": os.path.join(RESOURCES, "llm_base_backup"),
        "adapter": None,
    },
    "v2": {
        "base": os.path.join(RESOURCES, "llm"),
        "adapter": None,
    },
    "v2-lora": {
        "base": os.path.join(RESOURCES, "llm_base_backup"),
        "adapter": os.path.join(PROJECT_ROOT, "models", "chatlaw-lora-v2"),
    },
}


def generate(tokenizer, model, prompt, sample=False, max_new_tokens=MAX_NEW_TOKENS):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=False)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    if sample:
        kwargs = {"do_sample": True, "temperature": 0.7, "top_p": 0.9}
    else:
        kwargs = {"do_sample": False}
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            **kwargs,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    input_len = inputs["input_ids"].shape[1]
    new_tokens = output[0][input_len:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return answer, int(input_len), int(len(new_tokens)), elapsed


def check_answer(answer, sample_type, refs):
    cites = extract_citations(answer)
    grounded = all(any(citation_matches(law, art, ref, {}) for ref in refs) for law, art in cites)
    fallback = "未检索到直接对应法条" in answer
    if sample_type == "non_legal":
        ok = not cites
    elif sample_type == "no_law":
        ok = bool((not cites and fallback) or (cites and grounded and "依据：" in answer))
    else:
        ok = grounded and (("依据：" in answer) if cites else (fallback and "依据：" not in answer))
    return {
        "citations": [f"{law} {art}" for law, art in cites],
        "citation_grounded": grounded,
        "fallback": fallback,
        "ok": ok,
    }


def summarize(rows):
    groups = {"overall": rows}
    for sample_type in ("case", "non_legal", "no_law"):
        groups[sample_type] = [r for r in rows if r["type"] == sample_type]
    for variant in ("core", "evidence", "risk", "rag_core", "negative"):
        groups[f"variant:{variant}"] = [r for r in rows if r["variant"] == variant]
    groups["subset_30"] = [r for r in rows if r.get("in_30_subset")]

    summary = {}
    for name, items in groups.items():
        n = len(items)
        if n == 0:
            continue
        raw_ok = sum(1 for r in items if r["raw_check"]["ok"])
        guarded_ok = sum(1 for r in items if r["guarded_check"]["ok"])
        raw_grounded = sum(1 for r in items if r["raw_check"]["citation_grounded"])
        raw_fallback = sum(1 for r in items if r["raw_check"]["fallback"])
        raw_had_cites = sum(1 for r in items if r["raw_check"]["citations"])
        guarded_fallback = sum(1 for r in items if r["guarded_check"]["fallback"])
        summary[name] = {
            "n": n,
            "raw_pass": raw_ok,
            "raw_pass_rate": round(raw_ok / n, 4),
            "guarded_pass": guarded_ok,
            "guarded_pass_rate": round(guarded_ok / n, 4),
            "raw_citation_grounded": raw_grounded,
            "raw_citation_rate": round(raw_grounded / n, 4),
            "raw_fallback": raw_fallback,
            "raw_had_citations": raw_had_cites,
            "guarded_fallback": guarded_fallback,
            "avg_generation_seconds": round(
                sum(r["generation_seconds"] for r in items) / n, 3
            ),
            "avg_output_tokens": round(sum(r["output_tokens"] for r in items) / n, 1),
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=sorted(PRESETS), default="v2")
    parser.add_argument("--base", default=None, help="本地基座目录；覆盖 --preset")
    parser.add_argument("--adapter", default=None, help="可选 LoRA adapter 目录；覆盖 --preset")
    parser.add_argument("--no-adapter", action="store_true", help="强制不加载 adapter")
    parser.add_argument("--model-name", default=None, help="结果里的模型名称")
    parser.add_argument("--test", default=TEST)
    parser.add_argument("--out", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--all", action="store_true", help="评测完整 test 集（默认仅 30 条子集）")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    args = parser.parse_args()

    preset = PRESETS[args.preset]
    base_dir = args.base or preset["base"]
    adapter_dir = None if args.no_adapter else (args.adapter or preset["adapter"])
    if args.adapter and args.no_adapter:
        raise SystemExit("--adapter 与 --no-adapter 不能同时使用")
    if args.base and not args.adapter and not args.no_adapter and args.preset == "v2-lora":
        adapter_dir = None
    model_name = args.model_name or (
        f"{os.path.basename(adapter_dir)}-on-{os.path.basename(base_dir)}"
        if adapter_dir
        else os.path.basename(base_dir)
    )
    out_path = args.out or os.path.join(OUT_DIR, f"rag_eval_{model_name}.json")

    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(RESOURCES, "tokenizer"), local_files_only=True
    )
    embeddings = HuggingFaceEmbeddings(
        model_name=os.path.join(VS, "embedding_model"),
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = FAISS.load_local(
        os.path.join(VS, "law_faiss"), embeddings, allow_dangerous_deserialization=True
    )
    exact_index = rag.load_exact_index(os.path.join(VS, "law_article_index.json"))
    candidates = rag.build_law_name_candidates(exact_index)

    samples = json.load(open(args.test, encoding="utf-8"))
    if not args.all:
        samples = [
            s
            for s in samples
            if (s["meta"].get("sample_type") == "case" and s["meta"].get("variant") == "core")
            or s["meta"].get("sample_type") in ("non_legal", "no_law")
        ]
    if args.case:
        samples = [
            s for s in samples if any(c in s["meta"].get("case_id", "") for c in args.case)
        ]
    if args.limit:
        samples = samples[: args.limit]

    print(f"[Model] name={model_name} base={base_dir} adapter={adapter_dir}")
    started = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    model = AutoModelForCausalLM.from_pretrained(
        base_dir,
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    model.eval()
    if adapter_dir:
        if os.path.exists(os.path.join(base_dir, ".chatlaw_local_model")):
            print("[Warn] base 目录含 .chatlaw_local_model（可能是已合并的 v2），请确认没有重复加载 adapter")
        model = PeftModel.from_pretrained(model, adapter_dir)
        model.eval()
    load_seconds = time.perf_counter() - started
    gpu_after_load_gb = None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        gpu_after_load_gb = round(torch.cuda.memory_allocated() / 1024 ** 3, 2)

    results = []
    for idx, sample in enumerate(samples, 1):
        sample_type = sample["meta"].get("sample_type", "case")
        variant = sample["meta"].get("variant")
        in_30_subset = (sample_type == "case" and variant == "core") or sample_type in (
            "non_legal",
            "no_law",
        )
        retrieval_start = time.perf_counter()
        docs = rag.retrieve_laws(vectorstore, sample["question"], exact_index, candidates)
        retrieval_seconds = time.perf_counter() - retrieval_start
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
            (
                normalize_law(r.get("law_name_norm") or r.get("law_name") or ""),
                canon_article(r.get("article", "")),
            )
            for r in sample.get("reference", [])
        }
        retrieved = {(r["law_name_norm"], r["article"]) for r in refs}
        hit = sorted(gold & retrieved)
        prompt = build_prompt(sample["question"], docs)
        raw_answer, prompt_tokens, output_tokens, generation_seconds = generate(
            tokenizer, model, prompt, sample=args.sample, max_new_tokens=args.max_new_tokens
        )
        allowed = allowed_citations_from_prompt(prompt)
        guarded_answer = guard_answer(raw_answer, allowed)
        raw_check = check_answer(raw_answer, sample_type, refs)
        guarded_check = check_answer(guarded_answer, sample_type, refs)

        result = {
            "case_id": sample["meta"].get("case_id"),
            "type": sample_type,
            "variant": variant,
            "in_30_subset": in_30_subset,
            "question": sample["question"],
            "retrieved": [f"{r['law_name']} {r['article']}" for r in refs],
            "gold": [f"{a} {b}" for a, b in sorted(gold)],
            "retrieval_hit": [f"{a} {b}" for a, b in hit],
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "generation_seconds": round(generation_seconds, 3),
            "retrieval_seconds": round(retrieval_seconds, 3),
            "raw_answer": raw_answer,
            "guarded_answer": guarded_answer,
            "raw_check": raw_check,
            "guarded_check": guarded_check,
        }
        results.append(result)
        print(
            f"[{idx}/{len(samples)}] {sample_type}/{variant} hit={len(hit)}/{len(gold)} "
            f"raw_ok={raw_check['ok']} guarded_ok={guarded_check['ok']} {generation_seconds:.1f}s"
        )
        torch.cuda.empty_cache()

    total_seconds = time.perf_counter() - started
    gpu_peak_gb = gpu_peak_reserved_gb = gpu_total_gb = None
    if torch.cuda.is_available():
        gpu_peak_gb = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
        gpu_peak_reserved_gb = round(torch.cuda.max_memory_reserved() / 1024 ** 3, 2)
        gpu_total_gb = round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2)

    payload = {
        "meta": {
            "model": model_name,
            "preset": args.preset,
            "base": base_dir,
            "adapter": adapter_dir,
            "test": args.test,
            "sample_count": len(samples),
            "decoding": "sample(t=0.7,top_p=0.9)" if args.sample else "greedy",
            "max_new_tokens": args.max_new_tokens,
            "load_seconds": round(load_seconds, 2),
            "total_seconds": round(total_seconds, 2),
            "gpu_after_load_gb": gpu_after_load_gb,
            "gpu_peak_allocated_gb": gpu_peak_gb,
            "gpu_peak_reserved_gb": gpu_peak_reserved_gb,
            "gpu_total_gb": gpu_total_gb,
        },
        "summary": summarize(results),
        "results": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("saved", out_path)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
