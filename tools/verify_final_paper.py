"""核验期末课程论文：在 Word 另存的期末模板副本上只做了填写，模板原文、表格与样式都没有改动。

检查：
1. 样式、编号、设置、字体、主题、页脚等部件与模板一致（XML 规范化后比较），页面设置 sectPr 不变；
2. 模板中的非空段落按原顺序全部保留且 XML 完全相同，只有“自拟题目”被替换为论文题目；
3. 模板表格的表格属性与列宽不变；
4. 表头填写、题目、参考文献方框与生成脚本一致；正文引用 [1]–[n] 都出现且不越界；表、图编号连续。

用法：python tools/verify_final_paper.py <期末模板副本.docx> <论文.docx> [输出 json]
"""
from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"paper"))
from build_final_paper import REFS, STUDENT, TITLE  # noqa: E402

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
q = lambda tag: "{%s}%s" % (W, tag)
SAME_PARTS = ["word/styles.xml", "word/numbering.xml", "word/settings.xml", "word/fontTable.xml",
              "word/theme/theme1.xml", "word/webSettings.xml", "word/footer1.xml", "word/header1.xml",
              "word/footnotes.xml", "word/endnotes.xml"]


def c14n(el):
    return etree.tostring(el, method="c14n")


def text(el):
    return "".join(t.text or "" for t in el.iter(q("t")))


def main(template, paper, out=None):
    zt, zp = zipfile.ZipFile(template), zipfile.ZipFile(paper)
    problems, info = [], {}
    for part in SAME_PARTS:
        if part in zt.namelist():
            if part not in zp.namelist():
                problems.append(f"部件缺失: {part}")
            elif c14n(etree.fromstring(zt.read(part))) != c14n(etree.fromstring(zp.read(part))):
                problems.append(f"部件被改动: {part}")
    dt, dp = etree.fromstring(zt.read("word/document.xml")), etree.fromstring(zp.read("word/document.xml"))
    bt, bp = dt.find(q("body")), dp.find(q("body"))
    if c14n(bt.find(q("sectPr"))) != c14n(bp.find(q("sectPr"))):
        problems.append("页面设置 sectPr 被改动")

    # 模板非空段落：按顺序在论文中找到 XML 完全相同的段落
    sig = [c14n(p) for p in bp.iter(q("p"))]
    pos, kept, replaced = 0, 0, []
    for p in bt.iter(q("p")):
        t = text(p).strip()
        if not t:
            continue
        if t == "自拟题目":
            replaced.append(t); continue
        s = c14n(p)
        while pos < len(sig) and sig[pos] != s:
            pos += 1
        if pos == len(sig):
            problems.append(f"模板段落缺失或被改: {t[:40]}"); pos = 0; continue
        kept += 1; pos += 1
    info["template_paragraphs_kept"] = kept
    info["template_paragraphs_replaced"] = replaced

    # 模板表格：表格属性与列宽按顺序保留
    ptabs = [(c14n(t.find(q("tblPr"))), c14n(t.find(q("tblGrid")))) for t in bp.iter(q("tbl"))]
    pos = 0
    ttabs = list(bt.iter(q("tbl")))
    for t in ttabs:
        key = (c14n(t.find(q("tblPr"))), c14n(t.find(q("tblGrid"))))
        while pos < len(ptabs) and ptabs[pos] != key:
            pos += 1
        if pos == len(ptabs):
            problems.append("模板表格的属性或列宽被改动"); pos = 0; continue
        pos += 1
    info["template_tables"] = len(ttabs); info["paper_tables"] = len(ptabs)

    # 填写内容
    full = [text(p) for p in bp.iter(q("p"))]
    if TITLE not in full:
        problems.append("题目未填写")
    for row in dp.iter(q("tr")):
        cells = [text(c).strip() for c in row.iter(q("tc"))]
        for i, c in enumerate(cells[:-1]):
            if c in STUDENT and cells[i + 1] != STUDENT[c]:
                problems.append(f"表头 {c} 填写不符: {cells[i + 1]!r}")
    ref_cells = [tc for tc in dp.iter(q("tc")) if any(text(p).startswith("[1] ") for p in tc.iter(q("p")))]
    if len(ref_cells) != 1:
        problems.append(f"参考文献方框数量异常: {len(ref_cells)}")
    else:
        refs = [text(p) for p in ref_cells[0].iter(q("p")) if text(p).strip()]
        if refs != REFS:
            problems.append("参考文献方框内容与生成脚本不一致")
    template_texts = {text(p).strip() for p in bt.iter(q("p")) if text(p).strip()}
    body_text = "".join(t for t in full if not t.startswith("[") and t.strip() not in template_texts)
    cited_seq = [int(n) for n in re.findall(r"\[(\d+)\]", body_text)]
    cited = sorted(set(cited_seq))
    first_order = list(dict.fromkeys(cited_seq))
    info["cited"] = cited
    info["cited_first_order"] = first_order
    if cited != list(range(1, len(REFS) + 1)):
        problems.append(f"正文引用与参考文献不对应: {cited}")
    if first_order != list(range(1, len(REFS) + 1)):
        problems.append(f"正文参考文献首次引用未按顺序编号: {first_order}")
    tabs = [int(m) for m in re.findall(r"^表(\d+)  ", "\n".join(full), re.M)]   # 表题、图题的编号后是两个空格
    figs = [int(m) for m in re.findall(r"^图(\d+)  ", "\n".join(full), re.M)]
    info["tables"], info["figures"] = tabs, figs
    if tabs != list(range(1, len(tabs) + 1)) or figs != list(range(1, len(figs) + 1)):
        problems.append(f"表或图编号不连续: 表{tabs} 图{figs}")
    info["inline_images"] = len(list(dp.iter("{http://schemas.openxmlformats.org/drawingml/2006/picture}pic")))
    if info["inline_images"] != len(figs):
        problems.append(f"嵌入图片数与图题数不符: {info['inline_images']} vs {len(figs)}")

    result = {"template": str(template), "paper": str(paper), "ok": not problems, "problems": problems, **info}
    if out:
        Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
