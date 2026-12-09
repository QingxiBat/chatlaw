import json
import os
import re
import sys
from collections import Counter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from transformers import AutoTokenizer

from chatlaw.prompt import build_prompt

QA_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "generated_qa.json")
REFS_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "resolved_refs.json")
INDEX_PATH = os.path.join(PROJECT_ROOT, "chatlaw", "resources", "vectorstore", "law_article_index.json")
TOKENIZER_PATH = os.path.join(PROJECT_ROOT, "chatlaw", "resources", "tokenizer")
REPORT_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "validation_report.json")
SUMMARY_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "validation_summary.txt")
CSV_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "review_worksheet.csv")

MAX_LENGTH = 1024
TARGET_MAX = 980

CITE_RE = re.compile(r"《([^》]{2,60})》\s*(第[一二三四五六七八九十百千零〇两\d]+条(?:之[一二三四五六七八九十]+)?)")
BANNED = ["本院认为", "判决如下", "原告", "被告", "上诉人", "被上诉人", "再审申请人", "公诉机关"]
STOP_NAMES = {
    "劳动", "合同", "纠纷", "公司", "有限", "责任", "中国", "人民", "指导", "案例",
    "检例", "指导性", "指导案例", "最高", "人民法院", "人民检察院", "买卖合同",
    "服务", "网络", "侵权", "继承", "离婚", "物业", "银行", "保险", "交通",
    "危险驾驶", "侵犯公民个人信息", "教育培训", "著作权", "不正当竞争", "公益诉讼",
}
ADDRESS_RE = re.compile(r"(?:省|市|区|县)[^，。；、\s]{0,8}(?:市|区|县|街道|路|镇)|(?:街道|路|巷|弄)\d+号|\d+号(?:楼|室|院)")
LONG_NUM_RE = re.compile(r"\d{11,}")
CN_DIGITS = "零一二三四五六七八九"


def int_to_cn(n):
    if n < 10:
        return CN_DIGITS[n]
    if n < 20:
        return "十" + (CN_DIGITS[n % 10] if n % 10 else "")
    if n < 100:
        return CN_DIGITS[n // 10] + "十" + (CN_DIGITS[n % 10] if n % 10 else "")
    if n < 1000:
        s = CN_DIGITS[n // 100] + "百"
        r = n % 100
        if r == 0:
            return s
        if r < 10:
            return s + "零" + CN_DIGITS[r]
        return s + int_to_cn(r)
    if n < 10000:
        s = CN_DIGITS[n // 1000] + "千"
        r = n % 1000
        if r == 0:
            return s
        if r < 100:
            return s + "零" + int_to_cn(r)
        return s + int_to_cn(r)
    return str(n)


def canon_article(raw):
    raw = raw.strip()
    m = re.match(r"^第?([一二三四五六七八九十百千零〇两\d]+)条(?:之([一二三四五六七八九十]+))?$", raw)
    if not m:
        return raw
    num, sub = m.group(1), m.group(2)
    base = "第" + (int_to_cn(int(num)) if num.isdigit() else num) + "条"
    if sub:
        base += "之" + sub
    return base


def normalize_law(name):
    s = name.strip().replace("《", "").replace("》", "")
    s = re.sub(r"_(\d{8})$", "", s)
    s = s.replace("中华人民共和国", "")
    s = re.sub(r"\s+", "", s)
    return s


def extract_citations(text):
    return [(normalize_law(m.group(1)), canon_article(m.group(2))) for m in CITE_RE.finditer(text or "")]


def citation_matches(cite_law, cite_art, ref, index):
    ref_law = ref.get("law_name_norm") or normalize_law(ref.get("law_name", ""))
    ref_art = canon_article(ref.get("article", ""))
    if cite_law != ref_law:
        return False
    if cite_art == ref_art:
        return True
    if cite_art.startswith(ref_art + "之"):
        return cite_art in (ref.get("content", "") or "")
    if ref_art.startswith(cite_art + "之"):
        return True
    return False


def name_candidates(title):
    text = re.sub(r"[（(].*?[）)]", "", title)
    text = text.replace("案", "")
    parts = re.split(r"诉|与|、|等|及|和|，|,|——|：|:", text)
    out = []
    for p in parts:
        p = p.strip()
        if 2 <= len(p) <= 8 and re.fullmatch(r"[\u4e00-\u9fa5]+", p):
            if p not in STOP_NAMES and not any(p.startswith(s) for s in ["指导", "检例", "最高"]):
                out.append(p)
    return out


def question_ngrams(text, n=3):
    s = re.sub(r"[\s，。！？、；：“”‘’（）《》,.!?;:()\[\]]", "", text or "")
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def main():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    index = json.load(open(INDEX_PATH, encoding="utf-8"))
    refs = json.load(open(REFS_PATH, encoding="utf-8"))
    ref_map = {r["case_id"] + "|" + r["source_file"]: r for r in refs}
    records = json.load(open(QA_PATH, encoding="utf-8"))

    results = []
    issue_counter = Counter()
    for rec in records:
        issues = []
        question = rec.get("question", "")
        answer = rec.get("answer", "")
        refs_list = rec.get("reference", [])
        key = rec["case_id"] + "|" + rec["source_file"]
        ref_rec = ref_map.get(key, {})

        if not (1 <= len(refs_list) <= 3):
            issues.append("reference_count")
        for ref in refs_list:
            idx_key = f"{ref.get('law_name_norm')}::{ref.get('article')}"
            item = index.get(idx_key)
            if not item:
                issues.append("ref_not_in_index")
            elif item.get("content") != ref.get("content"):
                issues.append("ref_content_mismatch")

        cites = extract_citations(answer)
        if not cites:
            issues.append("no_citation")
        for law, art in cites:
            if not any(citation_matches(law, art, ref, index) for ref in refs_list):
                issues.append(f"citation_not_in_refs:{law}{art}")
        if answer and "依据：" not in answer:
            issues.append("no_yiju_prefix")

        for phrase in BANNED:
            if phrase in answer or phrase in question:
                issues.append(f"banned:{phrase}")

        if re.search(r"第[一二三四五六七八九十百千零〇两\d]+条", question) or re.search(
            r"《[^》]*(法|条例|规定|解释|法典)》", question
        ):
            issues.append("question_contains_law_citation")
        if len(question) < 20 or len(question) > 200:
            issues.append("question_length")
        if len(answer) < 120 or len(answer) > 460:
            issues.append("answer_length")

        if LONG_NUM_RE.search(question) or LONG_NUM_RE.search(answer):
            issues.append("long_number")
        if ADDRESS_RE.search(answer):
            issues.append("address_in_answer")
        for name in name_candidates(rec.get("title", "")):
            if name in question or name in answer:
                issues.append(f"name:{name}")

        user_content = build_prompt(question, refs_list)
        messages = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": answer},
        ]
        full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        prompt_text = tokenizer.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True)
        full = tokenizer(full_text, truncation=False, add_special_tokens=False)
        prompt = tokenizer(prompt_text, truncation=False, add_special_tokens=False)
        full_len = len(full["input_ids"])
        prompt_len = len(prompt["input_ids"])
        fully_masked = prompt_len >= min(MAX_LENGTH, full_len)
        if fully_masked:
            issues.append("fully_masked")
        if full_len > MAX_LENGTH:
            issues.append("exceeds_max_length")
        elif full_len > TARGET_MAX:
            issues.append("near_max_length")

        results.append(
            {
                "case_id": rec["case_id"],
                "source_file": rec["source_file"],
                "title": rec.get("title", ""),
                "question": question,
                "answer": answer,
                "refs": [f"{r.get('law_name_norm')} {r.get('article')}" for r in refs_list],
                "full_tokens": full_len,
                "prompt_tokens": prompt_len,
                "answer_tokens": full_len - prompt_len,
                "questions_chars": len(question),
                "answer_chars": len(answer),
                "issues": sorted(set(issues)),
                "pass": not issues,
            }
        )
        for issue in set(issues):
            issue_counter[issue.split(":")[0]] += 1

    questions = [r["question"] for r in results]
    grams = [question_ngrams(q) for q in questions]
    dup_pairs = []
    for i in range(len(grams)):
        for j in range(i + 1, len(grams)):
            a, b = grams[i], grams[j]
            if not a or not b:
                continue
            jac = len(a & b) / len(a | b)
            if jac > 0.75:
                dup_pairs.append((results[i]["case_id"], results[j]["case_id"], round(jac, 3)))
                if "near_duplicate_question" not in results[i]["issues"]:
                    results[i]["issues"].append("near_duplicate_question")
                    results[i]["pass"] = False
                if "near_duplicate_question" not in results[j]["issues"]:
                    results[j]["issues"].append("near_duplicate_question")
                    results[j]["pass"] = False
                issue_counter["near_duplicate_question"] += 1

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    passed = sum(1 for r in results if r["pass"])
    failed = [r for r in results if not r["pass"]]
    lines = [
        f"total={len(results)} pass={passed} fail={len(failed)}",
        f"tokens: min={min(r['full_tokens'] for r in results)} max={max(r['full_tokens'] for r in results)} "
        f"avg={sum(r['full_tokens'] for r in results) / len(results):.1f}",
        f"answer_chars: max={max(r['answer_chars'] for r in results)} "
        f"avg={sum(r['answer_chars'] for r in results) / len(results):.1f}",
        "",
        "issue_counts:",
    ]
    for k, v in issue_counter.most_common():
        lines.append(f"  {k}: {v}")
    lines.append("")
    lines.append("failed_cases:")
    for r in failed:
        lines.append(f"- {r['case_id']} | {r['title'][:40]} | {','.join(r['issues'])}")
    if dup_pairs:
        lines.append("")
        lines.append("duplicate_pairs:")
        for a, b, jac in dup_pairs:
            lines.append(f"- {a} ~ {b} jaccard={jac}")
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    with open(CSV_PATH, "w", encoding="utf-8-sig") as f:
        f.write("case_id,title,question,answer,refs,full_tokens,issues,status\n")
        for r in results:
            q = r["question"].replace('"', '""')
            a = r["answer"].replace('"', '""')
            refs_s = "；".join(r["refs"])
            status = "PASS" if r["pass"] else "FAIL"
            f.write(
                f'"{r["case_id"]}","{r["title"]}","{q}","{a}","{refs_s}",{r["full_tokens"]},"{",".join(r["issues"])}","{status}"\n'
            )

    print("\n".join(lines[:30]))
    print(f"报告: {REPORT_PATH}")
    print(f"清单: {CSV_PATH}")


if __name__ == "__main__":
    main()
