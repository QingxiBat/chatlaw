import re

CITE_RE = re.compile(r"《([^》]{2,80})》\s*(第[一二三四五六七八九十百千零〇两\d]+条(?:之[一二三四五六七八九十]+)?)")
CN_DIGITS = "零一二三四五六七八九"


def normalize_law_name(name):
    s = (name or "").strip().replace("《", "").replace("》", "")
    s = re.sub(r"_(\d{8})$", "", s)
    s = re.sub(r"[（(]\d{4}[^）)]*[）)]$", "", s)
    s = s.replace("中华人民共和国", "")
    s = re.sub(r"\s+", "", s)
    return s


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
    raw = (raw or "").strip()
    m = re.match(r"^第?([一二三四五六七八九十百千零〇两\d]+)条(?:之([一二三四五六七八九十]+))?$", raw)
    if not m:
        return raw
    num, sub = m.group(1), m.group(2)
    base = "第" + (int_to_cn(int(num)) if num.isdigit() else num) + "条"
    if sub:
        base += "之" + sub
    return base


def citation_pairs(text):
    return [(normalize_law_name(m.group(1)), canon_article(m.group(2))) for m in CITE_RE.finditer(text or "")]


def allowed_citations_from_prompt(prompt_text):
    m = re.search(r"【法律条文】（用户不可见）(.*?)【问题】", prompt_text or "", re.S)
    if not m:
        return set()
    block = m.group(1)
    if "未检索到可用法律条文" in block:
        return set()
    return set(citation_pairs(block))


def is_allowed(law, article, allowed):
    law = normalize_law_name(law)
    article = canon_article(article)
    if (law, article) in allowed:
        return True
    for a_law, a_article in allowed:
        if a_law != law:
            continue
        if article.startswith(a_article + "之") or a_article.startswith(article + "之"):
            return True
    return False


def guard_answer(answer, allowed):
    if not answer:
        return answer
    matches = list(CITE_RE.finditer(answer))
    if not matches:
        return answer
    valid = []
    invalid = []
    for m in matches:
        law = normalize_law_name(m.group(1))
        article = canon_article(m.group(2))
        if is_allowed(law, article, allowed):
            if (law, article) not in [(a, b) for a, b, _ in valid]:
                valid.append((law, m.group(1).strip(), article))
        else:
            invalid.append(m)

    guarded = answer
    for m in invalid:
        guarded = guarded.replace(m.group(0), "相关法律规定")
    guarded = re.sub(r"依据：.*$", "", guarded, flags=re.S).rstrip()
    if valid:
        cites = "、".join(f"《{orig}》{article}" for _, orig, article in valid)
        guarded = guarded + "\n依据：" + cites + "。"
    elif invalid and "未检索到直接对应法条" not in guarded:
        guarded = guarded + "\n未检索到直接对应法条。"
    return guarded.strip()
