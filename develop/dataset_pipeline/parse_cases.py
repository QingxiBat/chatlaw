import json
import os
import re

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_DIR = os.path.join(PROJECT_ROOT, "develop", "resources", "case_raw")
OUT_FILE = os.path.join(PROJECT_ROOT, "develop", "resources", "cases_structured.json")

HEADER_NAMES = [
    "关键词",
    "裁判要点",
    "裁判摘要",
    "要旨",
    "指导意义",
    "相关法条",
    "相关规定",
    "基本案情",
    "简要案情",
    "裁判结果",
    "裁判理由",
    "检察机关的意见和理由",
    "案件索引",
    "专家点评",
    "维权指引",
    "本案法律依据",
]

HEADER_RE = re.compile(
    r"^[ \t]*(?:[【\[])?(" + "|".join(sorted(map(re.escape, HEADER_NAMES), key=len, reverse=True)) + r")(?:[】\]])?[ \t:：]*(.*)$",
    re.MULTILINE,
)

MULTI_NOTICE_RE = re.compile(r"^[ \t]*指导案例(\d+)号[ \t]*$", re.MULTILINE)
MULTI_COMPILATION_RE = re.compile(r"^[ \t]*案例([一二三四五六七八九十]+)[ \t]*$", re.MULTILINE)

FOOTER_MARKERS = ["©北大法宝", "扫描二维码阅读原文", "原文链接：", "北大法宝为您提供"]

LAW_BRACKET_RE = re.compile(r"《([^》]{2,80})》")
ARTICLE_RE = re.compile(r"第([一二三四五六七八九十百千零〇两\d]+)条")
ARTICLE_AR_RE = re.compile(r"第(\d+)条")

KEY_PREFIXES = [
    "案由",
    "案 号",
    "案号",
    "文书类型",
    "公开类型",
    "审理法院",
    "审结日期",
    "案件类型",
    "终审结果",
    "审理程序",
    "案例发文",
    "案例编号",
    "来源",
    "发布日期",
    "权责关键词",
    "制定机关",
    "发文字号",
    "公布日期",
    "施行日期",
    "时效性",
    "效力位阶",
    "法规类别",
    "专题分类",
    "相关企业",
    "发布主题",
    "案例特征",
]


def normalize(text):
    text = text.replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\u00a0\u1680\u2000-\u200b\u202f\u205f\u3000]", " ", text)
    return text


def strip_footer(text):
    cut = len(text)
    for marker in FOOTER_MARKERS:
        idx = text.find(marker)
        if idx != -1:
            cut = min(cut, idx)
    return text[:cut]


def split_cases(text, source_file):
    text = strip_footer(normalize(text))
    parts = []
    notice = list(MULTI_NOTICE_RE.finditer(text))
    if len(notice) >= 2:
        for i, m in enumerate(notice):
            start = m.start()
            end = notice[i + 1].start() if i + 1 < len(notice) else len(text)
            parts.append(("notice", m.group(1), text[start:end]))
        return parts
    comp = list(MULTI_COMPILATION_RE.finditer(text))
    if len(comp) >= 2:
        for i, m in enumerate(comp):
            start = m.start()
            end = comp[i + 1].start() if i + 1 < len(comp) else len(text)
            parts.append(("compilation", m.group(1), text[start:end]))
        return parts
    return [("single", None, text)]


def extract_metadata(text):
    meta = {}
    for line in text.split("\n"):
        s = line.strip()
        for key in KEY_PREFIXES:
            if s.startswith(key):
                rest = s[len(key):].lstrip(" :：")
                if rest:
                    meta.setdefault(key.replace(" ", ""), rest)
                break
    return meta


def extract_sections(text):
    matches = list(HEADER_RE.finditer(text))
    sections = {}
    for i, m in enumerate(matches):
        name = m.group(1)
        inline = (m.group(2) or "").strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        content = (inline + "\n" + body).strip() if inline else body
        if name not in sections or len(content) > len(sections[name]):
            sections[name] = content
    return sections


def clean_title_lines(segment, kind):
    lines = [ln.strip() for ln in segment.split("\n")]
    lines = [ln for ln in lines if ln]
    case_no = None
    idx = 0
    if kind == "notice" and lines and re.fullmatch(r"指导案例\d+号", lines[0]):
        case_no = lines[0]
        idx = 1
    elif kind == "compilation" and lines and re.fullmatch(r"案例[一二三四五六七八九十]+", lines[0]):
        case_no = lines[0]
        idx = 1
    title = lines[idx] if idx < len(lines) else ""
    subtitle = ""
    if idx + 1 < len(lines) and lines[idx + 1].startswith("——"):
        subtitle = lines[idx + 1].lstrip("—").strip()
    return title, subtitle, case_no


CN_DIGITS = "零一二三四五六七八九"


def int_to_cn(n):
    if n < 0:
        return str(n)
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
    if raw.startswith("第"):
        raw = raw[1:]
    if raw.endswith("条"):
        raw = raw[:-1]
    if raw.isdigit():
        return "第" + int_to_cn(int(raw)) + "条"
    return "第" + raw + "条"


def normalize_law_name(name):
    s = name.strip().replace("《", "").replace("》", "")
    s = re.sub(r"_(\d{8})$", "", s)
    s = re.sub(r"[（(]\d{4}[^）)]*[）)]$", "", s)
    s = s.replace("中华人民共和国", "")
    s = s.replace("<", "〈").replace(">", "〉")
    s = re.sub(r"\s+", "", s)
    return s


def parse_bracket_citations(text):
    out = []
    if not text:
        return out
    matches = list(LAW_BRACKET_RE.finditer(text))
    for i, m in enumerate(matches):
        law = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        span = text[start:end]
        for am in ARTICLE_RE.finditer(span):
            out.append(
                {
                    "law_name": law,
                    "law_name_norm": normalize_law_name(law),
                    "article": canon_article(am.group(1)),
                }
            )
    return out


def parse_appendix_citations(text):
    out = []
    if not text:
        return out
    for line in re.split(r"[\n；;]", text):
        s = line.strip()
        if not s or "第" not in s:
            continue
        m = re.match(
            r"^([\u4e00-\u9fa5A-Za-z（）()〈〉<>、\s]{2,80}?)\s+第?([0-9一二三四五六七八九十百千零〇两]+)条",
            s,
        )
        if m:
            law = m.group(1).strip()
            if len(law) < 3:
                continue
            out.append(
                {
                    "law_name": law,
                    "law_name_norm": normalize_law_name(law),
                    "article": canon_article(m.group(2)),
                }
            )
    return out


def dedupe_citations(items):
    seen = set()
    uniq = []
    for item in items:
        key = (item["law_name_norm"], item["article"])
        if key not in seen:
            seen.add(key)
            uniq.append(item)
    return uniq


def parse_citations(text):
    return dedupe_citations(parse_bracket_citations(text))


def parse_one(kind, case_no, segment, meta_source, source_file):
    title, subtitle, embedded_no = clean_title_lines(segment, kind)
    sections = extract_sections(segment)
    meta = extract_metadata(meta_source)
    citations = parse_bracket_citations(sections.get("相关法条", ""))
    citations += parse_bracket_citations(sections.get("相关规定", ""))
    citations += parse_appendix_citations(sections.get("本案法律依据", ""))
    uniq = dedupe_citations(citations)

    rule = sections.get("裁判要点") or sections.get("要旨") or sections.get("裁判摘要") or ""
    if sections.get("裁判要点"):
        rule_source = "裁判要点"
    elif sections.get("要旨"):
        rule_source = "要旨"
    elif sections.get("裁判摘要"):
        rule_source = "裁判摘要"
    elif sections.get("裁判理由"):
        rule_source = "裁判理由"
    elif sections.get("检察机关的意见和理由"):
        rule_source = "检察机关的意见和理由"
    else:
        rule_source = ""
    facts = sections.get("基本案情") or sections.get("简要案情") or ""
    summary = sections.get("裁判摘要", "")
    if summary and not facts:
        m = re.search(
            r"(?m)^[ \t]*(原告|被告|上诉人|被上诉人|申请人|再审申请人|公诉机关|原审被告|附带民事诉讼原告人|原审原告|原审第三人|第三人)[：:]",
            summary,
        )
        if m:
            rule = summary[: m.start()].strip()
            facts = summary[m.start():].strip()
        else:
            m2 = re.search(r"(?m)^[ \t]*.{0,40}(诉称|辩称)[：:]", summary)
            if m2:
                rule = summary[: m2.start()].strip()
                facts = summary[m2.start():].strip()
            else:
                paragraphs = [p.strip() for p in summary.split("\n") if p.strip()]
                if len(paragraphs) > 1:
                    rule = paragraphs[0]
                    facts = "\n".join(paragraphs[1:])
    reasoning = sections.get("裁判理由") or sections.get("检察机关的意见和理由") or sections.get("指导意义") or ""
    result = sections.get("裁判结果") or ""

    return {
        "case_id": case_no or meta.get("案例编号") or os.path.splitext(source_file)[0],
        "source_file": source_file,
        "kind": kind,
        "title": title,
        "subtitle": subtitle,
        "meta": meta,
        "keywords": sections.get("关键词", ""),
        "rule": rule,
        "rule_source": rule_source,
        "facts": facts,
        "reasoning": reasoning,
        "result": result,
        "citations": uniq,
        "sections": sections,
        "complete": bool((rule or reasoning) and facts),
    }


def main():
    index_path = os.path.join(RAW_DIR, "index.json")
    index = json.load(open(index_path, encoding="utf-8"))
    records = []
    skipped = []
    for it in index:
        path = os.path.join(RAW_DIR, it["text_file"])
        text = open(path, encoding="utf-8-sig").read()
        meta_source = strip_footer(normalize(text))
        parts = split_cases(text, it["source_file"])
        for kind, no, segment in parts:
            rec = parse_one(kind, no, segment, meta_source, it["source_file"])
            if rec["complete"]:
                records.append(rec)
            else:
                skipped.append(
                    {
                        "source_file": it["source_file"],
                        "kind": kind,
                        "case_no": no,
                        "title": rec["title"],
                        "has_rule": bool(rec["rule"]),
                        "has_facts": bool(rec["facts"]),
                        "citations": rec["citations"],
                    }
                )

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    skip_file = os.path.join(PROJECT_ROOT, "develop", "resources", "cases_skipped.json")
    with open(skip_file, "w", encoding="utf-8") as f:
        json.dump(skipped, f, ensure_ascii=False, indent=2)
    print(f"解析完成: {len(records)} 条可用, {len(skipped)} 条跳过")
    no_cite = sum(1 for r in records if not r["citations"])
    print(f"无法条引用: {no_cite}")
    with open(os.path.join(PROJECT_ROOT, "develop", "resources", "law_citation_stats.json"), "w", encoding="utf-8") as f:
        stats = {}
        for r in records:
            for c in r["citations"]:
                stats.setdefault(c["law_name"], set()).add(c["article"])
        json.dump({k: sorted(v) for k, v in sorted(stats.items())}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
