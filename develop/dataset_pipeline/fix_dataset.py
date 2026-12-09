import json
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QA_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "generated_qa.json")
REFS_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "resolved_refs.json")


def find(records, title_key):
    return next(r for r in records if title_key in r.get("title", ""))


def main():
    records = json.load(open(QA_PATH, encoding="utf-8"))
    refs = json.load(open(REFS_PATH, encoding="utf-8"))
    ref_map = {r["case_id"] + "|" + r["source_file"]: r for r in refs}

    rec = find(records, "指导性案例221号")
    rec["question"] = rec["question"].replace(
        "现在我想以其他参与的企业和协会为被告，要求连带赔偿",
        "现在我想起诉其他参与的企业和协会，要求连带赔偿",
    )

    rec = find(records, "华泰财产保险")
    rec["question"] = (
        "我公司承保的车辆被对方全责撞坏，已向被保险人赔付8万多元，现在想代位追偿肇事司机和对方保险公司，"
        "该去哪个法院起诉？事故发生地、司机和对方保险公司住所地、被保险人住所地分属不同城市，"
        "能否在被保险人住所地起诉？"
    )
    rec["answer"] = (
        rec["answer"]
        .replace("应向侵权行为地或被告住所地法院起诉", "应向侵权行为地或对方住所地法院起诉")
        .replace("不宜向被保险人住所地所在的北京东城法院起诉", "不宜向被保险人住所地法院起诉")
        .replace(
            "本案事故发生地在北京朝阳，肇事司机和对方保险公司住所地在河北张家口，因此可向北京朝阳或河北张家口有管辖权的法院起诉；东城仅是被保险人住址，不能据此确定管辖。",
            "本案可向事故发生地或肇事司机、对方保险公司住所地有管辖权的法院起诉；被保险人住所地不能作为确定管辖的依据。",
        )
    )

    rec = find(records, "指导性案例271号")
    rec["answer"] = (
        rec["answer"]
        .replace("依据：《中华人民共和国刑法》第一百三十三条之一；《中华人民共和国道路交通安全法》第二十二条、第九十一条。",
                 "依据：《中华人民共和国刑法》第一百三十三条之一；《中华人民共和国道路交通安全法》第二十二条。")
        .replace("行政上，醉酒驾驶还会被吊销驾驶证，五年内不得重新取得。", "")
    )
    rec["reference"] = [r for r in rec["reference"] if not (r["law_name_norm"] == "道路交通安全法" and r["article"] == "第九十一条")]

    rec = find(records, "指导性案例279号")
    key = rec["case_id"] + "|" + rec["source_file"]
    selected = ref_map[key]["selected"]
    art53 = next(r for r in selected if r["law_name_norm"] == "著作权法" and r["article"] == "第五十三条")
    new_refs = []
    for r in rec["reference"]:
        if r["law_name_norm"] == "著作权法" and r["article"] == "第十条":
            new_refs.append(
                {
                    "law_name_raw": art53["law_name_raw"],
                    "law_name": art53["law_name"],
                    "law_name_norm": art53["law_name_norm"],
                    "article": art53["article"],
                    "content": art53["content"],
                }
            )
        else:
            new_refs.append(r)
    rec["reference"] = new_refs
    rec["answer"] = rec["answer"].replace(
        "依据：《中华人民共和国著作权法》第十条、第五十四条。",
        "依据：《中华人民共和国著作权法》第五十三条、第五十四条。",
    )
    rec["reference"] = [
        r
        for r in rec["reference"]
        if not (r["law_name_norm"] == "著作权法" and r["article"] == "第五十三条")
    ]
    rec["answer"] = rec["answer"].replace(
        "依据：《中华人民共和国著作权法》第五十三条、第五十四条。",
        "依据：《中华人民共和国著作权法》第五十四条。",
    )

    rec = find(records, "检例第97号")
    rec["answer"] = (
        "这类有营运性质的内河运输事故，通常优先按重大责任事故罪评价；一线驾驶人员主要违反交通运输法规的，"
        "也可能涉交通肇事罪；投资、调度等管理人员未尽安全管理职责的，也可能被追究重大责任事故罪。"
        "本案无资质、无安全设施、无适任船员，属生产经营活动，"
        "按重大责任事故罪更能全面评价；负责人、投资人对安全管理失职且与事故有因果关系的，也可能担责。"
        "建议主动投案、如实供述，固定联营协议、调度记录、资质和培训证据，配合调查争取从宽。"
        "依据：《中华人民共和国刑法》第一百三十三条、第一百三十四条。"
    )

    with open(QA_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print("fixed", len(records))


if __name__ == "__main__":
    main()
