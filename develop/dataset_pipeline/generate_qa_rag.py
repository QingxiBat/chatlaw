import argparse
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CLIENT_PY = os.path.join(PROJECT_ROOT, "chatlaw-flutter-client", "python")
sys.path.insert(0, CLIENT_PY)
import rag
sys.path.remove(CLIENT_PY)

from chatlaw.prompt import build_prompt as build_training_prompt
from deepseek_client import chat_json
from validate_dataset import BANNED, canon_article, citation_matches, extract_citations, normalize_law

VS = os.path.join(PROJECT_ROOT, "chatlaw", "resources", "vectorstore")
CASES = os.path.join(PROJECT_ROOT, "develop", "resources", "cases_structured.json")
QA = os.path.join(PROJECT_ROOT, "develop", "resources", "generated_qa_v2.json")
TOKENIZER_PATH = os.path.join(PROJECT_ROOT, "chatlaw", "resources", "tokenizer")
OUT = os.path.join(PROJECT_ROOT, "develop", "resources", "generated_qa_rag.json")
FAIL = os.path.join(PROJECT_ROOT, "develop", "resources", "generation_rag_failures.json")

SYSTEM_PROMPT = """你是 ChatLaw 法律咨询助手。系统会给你实际检索到的法条（可能相关，也可能不相关）。

必须遵守：
1. 只能引用【检索到的法条】中的条文；禁止引用未检索到的法条、编造条号或编造条文内容。
2. 如果检索到的法条都不能支持回答，不要引用它们，必须明确写出“未检索到直接对应法条”，并基于常识谨慎回答。
3. 如果有引用法条，回答以结论/建议开头，说明理由，最后以“依据：《法律名》第X条。”结尾；如果没有引用任何法条，不要写“依据：”，但必须包含“未检索到直接对应法条”。
4. 不得编造具体金额、裁判结果或调解结果；事实/证据不足时使用条件式表述，避免“一定”“通常不会”“必然”等绝对结论。
5. 不得出现“本院认为/判决如下/原告/被告/上诉人/再审申请人”等判词式表述；对姓名、身份证号、住址、电话脱敏。
6. 回答不超过 420 字。
7. 只输出 JSON：{"answer":"...","used_refs":[1,2]}；used_refs 是实际引用的检索结果编号，未引用则为空数组。"""


def doc_to_ref(doc):
    rec = rag._doc_to_record(doc)
    raw = rec.get("law_name", "") or ""
    return {
        "law_name_raw": raw,
        "law_name": raw.split("_")[0],
        "law_name_norm": normalize_law(raw),
        "article": canon_article(rec.get("article", "")),
        "content": rec.get("content", ""),
        "source": rec.get("source", ""),
    }


def build_rag_prompt(case, question, refs):
    lines = [
        "【案件背景（仅供把握结论方向，回答中不要声称本案判决/调解结果）】",
        f"标题：{case['title']}",
        f"裁判规则/要旨：{case.get('rule','')[:1200]}",
        f"最终生效结果：{case.get('result','')[:1500]}",
        f"基本案情：{case.get('facts','')[:1500]}",
        "",
        "【检索到的法条】（系统实际召回，可能相关也可能不相关）",
    ]
    for i, ref in enumerate(refs, 1):
        content = ref["content"].replace("\n", " ")
        if len(content) > 500:
            content = content[:500] + "…"
        lines.append(f"[{i}] 《{ref['law_name_raw']}》{ref['article']}：{content}")
    lines.append("")
    lines.append(f"【用户问题】{question}")
    lines.append("")
    lines.append("请输出 JSON。")
    return "\n".join(lines)


def valid_answer(answer, refs):
    if not answer:
        return False, "empty"
    cites = extract_citations(answer)
    for law, art in cites:
        if not any(citation_matches(law, art, ref, {}) for ref in refs):
            return False, f"citation_not_in_retrieved:{law}{art}"
    for phrase in BANNED:
        if phrase in answer:
            return False, f"banned:{phrase}"
    if cites:
        if "依据：" not in answer:
            return False, "missing_yiju"
    else:
        if "未检索到直接对应法条" not in answer:
            return False, "missing_fallback"
        if "依据：" in answer:
            return False, "yiju_without_citation"
    if len(answer) > 460 or len(answer) < 80:
        return False, "answer_length"
    return True, "ok"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--case", default=None)
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--fail-out", default=FAIL)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, local_files_only=True)
    embeddings = HuggingFaceEmbeddings(
        model_name=os.path.join(VS, "embedding_model"),
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = FAISS.load_local(os.path.join(VS, "law_faiss"), embeddings, allow_dangerous_deserialization=True)
    exact_index = rag.load_exact_index(os.path.join(VS, "law_article_index.json"))
    candidates = rag.build_law_name_candidates(exact_index)

    cases = json.load(open(CASES, encoding="utf-8"))
    qa = json.load(open(QA, encoding="utf-8"))
    case_map = {c["case_id"] + "|" + c["source_file"]: c for c in cases}
    core = [s for s in qa if s.get("meta", {}).get("variant") == "core"]
    core.sort(key=lambda s: (s["case_id"], s["source_file"]))
    if args.case:
        core = [s for s in core if args.case in s["source_file"] or args.case == s["case_id"]]
    else:
        core = core[args.start:]
        if args.limit:
            core = core[: args.limit]

    existing = {}
    if os.path.isfile(args.out):
        for item in json.load(open(args.out, encoding="utf-8")):
            existing[item["case_id"] + "|" + item["source_file"]] = item

    failures = []
    for i, sample in enumerate(core, 1):
        key = sample["case_id"] + "|" + sample["source_file"]
        case = case_map.get(key)
        if not case:
            failures.append({"case_id": sample["case_id"], "source_file": sample["source_file"], "error": "no_case"})
            continue
        docs = rag.retrieve_laws(vectorstore, sample["question"], exact_index, candidates)
        refs = [doc_to_ref(d) for d in docs]
        if not refs:
            failures.append({"case_id": sample["case_id"], "source_file": sample["source_file"], "error": "no_retrieval"})
            print(f"[{i}/{len(core)}] FAIL {sample['case_id']} no_retrieval")
            continue
        gold = {(normalize_law(r.get("law_name_norm") or r.get("law_name") or ""), canon_article(r.get("article", ""))) for r in sample.get("reference", [])}
        retrieved = {(r["law_name_norm"], r["article"]) for r in refs}
        hit = sorted(gold & retrieved)
        prompt = build_rag_prompt(case, sample["question"], refs)
        try:
            result = chat_json(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=1800,
            )
            answer = str(result.get("answer", "")).strip()
            ok, reason = valid_answer(answer, refs)
            if not ok:
                repair_prompt = prompt + "\n\n你上一次输出不符合约束：" + reason + "。请严格只使用检索到的法条；若无法支持，必须写“未检索到直接对应法条”。重新输出 JSON。"
                result = chat_json(
                    [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": repair_prompt}],
                    temperature=0.1,
                    max_tokens=1800,
                )
                answer = str(result.get("answer", "")).strip()
                ok, reason = valid_answer(answer, refs)
            if not ok:
                failures.append({"case_id": sample["case_id"], "source_file": sample["source_file"], "error": reason, "answer": answer})
                print(f"[{i}/{len(core)}] FAIL {sample['case_id']} {reason}")
                continue
            used_ids = []
            for x in result.get("used_refs", []) or []:
                try:
                    idx = int(x)
                except (TypeError, ValueError):
                    continue
                if 1 <= idx <= len(refs):
                    used_ids.append(idx)
            used_refs = [refs[idx - 1] for idx in used_ids]
            training_prompt = build_training_prompt(sample["question"], refs)
            full_prompt_tokens = len(tokenizer(training_prompt, truncation=False, add_special_tokens=False)["input_ids"])
            answer_tokens = len(tokenizer(answer, truncation=False, add_special_tokens=False)["input_ids"])
            if full_prompt_tokens + answer_tokens > 1024:
                failures.append({"case_id": sample["case_id"], "error": f"tokens:{full_prompt_tokens + answer_tokens}"})
                print(f"[{i}/{len(core)}] FAIL {sample['case_id']} tokens")
                continue
            rec = {
                "case_id": sample["case_id"],
                "source_file": sample["source_file"],
                "title": case["title"],
                "question": sample["question"],
                "answer": answer,
                "reference": refs,
                "mapping_note": sample.get("mapping_note", ""),
                "meta": {
                    "case_id": sample["case_id"],
                    "source_file": sample["source_file"],
                    "title": case["title"],
                    "category": case.get("meta", {}).get("案由", ""),
                    "sample_type": "case",
                    "variant": "rag_core",
                    "context_type": "rag",
                    "retrieval_hit": bool(hit),
                    "retrieved_count": len(refs),
                    "review_status": "pending",
                },
                "source_result": case.get("result", ""),
                "source_rule": case.get("rule", ""),
                "used_refs": [f"{r['law_name']} {r['article']}" for r in used_refs],
            }
            existing[key] = rec
            print(f"[{i}/{len(core)}] OK {sample['case_id']} docs={len(refs)} hit={len(hit)}/{len(gold)} answer={len(answer)}")
        except Exception as exc:
            failures.append({"case_id": sample["case_id"], "source_file": sample["source_file"], "error": repr(exc)})
            print(f"[{i}/{len(core)}] FAIL {sample['case_id']} {exc}")
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(list(existing.values()), f, ensure_ascii=False, indent=2)
        with open(args.fail_out, "w", encoding="utf-8") as f:
            json.dump(failures, f, ensure_ascii=False, indent=2)

    print("done", len(existing), "failures", len(failures))


if __name__ == "__main__":
    main()
