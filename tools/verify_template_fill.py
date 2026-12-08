"""核验按原始模板填写的实验报告：模板原文与样式未改，填写内容与本次运行结果一致。

用法: python tools/verify_template_fill.py <模板.docx> <报告.docx> <运行目录> [输出 json]
"""
from pathlib import Path
import hashlib, json, re, sys, zipfile

import pandas as pd
from lxml import etree

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
NS = {'w': W}
q = lambda tag: '{%s}%s' % (W, tag)
SAME_PARTS = ['word/styles.xml', 'word/numbering.xml', 'word/settings.xml', 'word/fontTable.xml',
              'word/theme/theme1.xml', 'word/webSettings.xml']
EXPECTED_EDITS = ('学院', '专业', '报告人', '图1：', '图2：', '图3：')
chinese = lambda s: len(re.findall(r'[一-鿿]', s))


def c14n(el):
    return etree.tostring(el, method='c14n')


def text(el):
    return ''.join(t.text or '' for t in el.iter(q('t')))


def load(path):
    z = zipfile.ZipFile(path)
    return z, etree.fromstring(z.read('word/document.xml'))


def main(template, report, run, out=None):
    run = Path(run)
    zt, dt = load(template); zr, dr = load(report)
    problems = []
    # 1. 样式、编号、主题、字体等部件逐字节（规范化后）一致
    for part in SAME_PARTS:
        if part in zt.namelist() and c14n(etree.fromstring(zt.read(part))) != c14n(etree.fromstring(zr.read(part))):
            problems.append(f'部件被改动: {part}')
    bt, br = dt.find(q('body')), dr.find(q('body'))
    if c14n(bt.find(q('sectPr'))) != c14n(br.find(q('sectPr'))):
        problems.append('页面设置 sectPr 被改动')
    # 2. 模板非空段落按原顺序全部保留，且 XML 完全相同（封面空栏与图题占位除外）
    tp = [p for p in bt.iter(q('p'))]
    rp = [p for p in br.iter(q('p'))]
    r_sig = [(text(p), c14n(p)) for p in rp]
    pos = 0; kept = 0; edited = []
    for p in tp:
        t = text(p)
        if not t.strip():
            continue
        if t.strip().startswith(EXPECTED_EDITS):
            edited.append(t.strip()[:6]); continue
        sig = c14n(p)
        while pos < len(r_sig) and r_sig[pos][1] != sig:
            pos += 1
        if pos == len(r_sig):
            problems.append(f'模板段落缺失或格式被改: {t.strip()[:40]}'); pos = 0; continue
        kept += 1; pos += 1
    # 3. 模板表格：表格属性、列宽与表头行不变
    def tables(body):
        out = {}
        for tbl in body.iter(q('tbl')):
            prev = tbl.getprevious()
            if prev is not None and prev.tag == q('p') and re.match(r'^表\d', text(prev).strip()):
                out[text(prev).strip()] = tbl
        return out
    tt, rt = tables(bt), tables(br)
    for cap, tbl in tt.items():
        if cap not in rt:
            problems.append(f'模板表格缺失: {cap}'); continue
        new = rt[cap]
        for tag in ['tblPr', 'tblGrid']:
            if c14n(tbl.find(q(tag))) != c14n(new.find(q(tag))):
                problems.append(f'{cap} 的 {tag} 被改动')
        if c14n(tbl.find(q('tr'))) != c14n(new.find(q('tr'))):
            problems.append(f'{cap} 的表头被改动')
    # 4. 填写内容与运行结果一致
    metric = lambda n: json.loads((run/'metrics'/f'metrics_{n}_test.json').read_text())
    rows = lambda cap: [[text(c).strip() for c in tr.findall(q('tc'))] for tr in rt[cap].findall(q('tr'))[1:]]
    f4 = lambda v: f'{v:.4f}'
    t3 = rows('表3  模型总体性能')
    order3 = ['majority', 'tfidf_lr', 'sbert_lr', 'bert_base', 'bert_improved', 'transfer_finetuned']
    if len(t3) != 6:
        problems.append(f'表3 行数 {len(t3)}')
    for row, n in zip(t3, order3):
        m = metric(n)
        if row[1:5] != [f4(m[k]) for k in ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1']] or not row[5]:
            problems.append(f'表3 数值不符: {n}')
    best = max(order3[:5], key=lambda n: metric(n)['macro_f1']); mb = metric(best)
    for row in rows('表4  最佳模型类别级结果'):
        if row[0] == 'Macro Average':
            exp = [str(sum(v['support'] for v in mb['per_class'].values())), f4(mb['macro_precision']), f4(mb['macro_recall']), f4(mb['macro_f1'])]
        else:
            v = mb['per_class'][row[0]]; exp = [str(v['support']), f4(v['precision']), f4(v['recall']), f4(v['f1'])]
        if row[1:] != exp:
            problems.append(f'表4 数值不符: {row[0]}')
    for row, n in zip(rows('表7  原任务与迁移任务对比'), ['tfidf_lr', 'qnli_tfidf_lr', 'transfer_zeroshot', 'transfer_finetuned']):
        m = metric(n)
        if row[1:3] != [f4(m['accuracy']), f4(m['macro_f1'])] or not row[3]:
            problems.append(f'表7 数值不符: {n}')
    t2 = rows('表2  训练配置记录')
    if len(t2) != 5 or not all(all(c for c in r) for r in t2):
        problems.append('表2 未填满或行数不是 5')
    t1 = rows('表1  数据统计记录')[:4]
    if not all(all(c for c in r[:5]) for r in t1):
        problems.append('表1 未填满')
    cases = pd.read_csv(run/'predictions/manual_reviewed_errors.csv')
    t5 = rows('表5  典型误判样本（建议错误类型：长而空泛、部分回答、隐式回答、主题转移、明确拒答、标签边界模糊、数据噪声）')
    if len(t5) != len(cases) or len(t5) < 10:
        problems.append(f'表5 行数 {len(t5)}，案例 {len(cases)}')
    for k, (row, x) in enumerate(zip(t5, cases.to_dict('records')), 1):
        if row[0] != str(k) or row[3] != x['gold'] or row[4] != x['pred'] or f"test:{x['idx']}" not in row[5]:
            problems.append(f'表5 第 {k} 行与案例不符')
    # 5. 图号连续、每图下有编号标题与不少于 50 字的解释、图片在题注上方
    caps = [(i, p) for i, p in enumerate(rp) if re.match(r'^图\d+：', text(p).strip())]
    nums = [int(re.match(r'^图(\d+)：', text(p).strip()).group(1)) for _, p in caps]
    if nums != list(range(1, len(nums)+1)) or len(nums) < 3:
        problems.append(f'图号不连续: {nums}')
    for i, p in caps:
        title = text(p).strip()
        if '_' in title or len(title) < 5:
            problems.append(f'图题未填写: {title}')
        if not list(rp[i-1].iter('{http://schemas.openxmlformats.org/drawingml/2006/main}blip')):
            problems.append(f'图片不在题注上方: {title}')
        if chinese(text(rp[i+1])) < 50:
            problems.append(f'图解释不足 50 字: {title}')
    # 6. 字数与禁用表述
    body_text = [text(p) for p in rp]
    macro = next((t for t in body_text if t.startswith('本任务采用 Macro-F1 为主指标')), '')
    if chinese(macro) < 150:
        problems.append('Macro-F1 论述不足 150 字')
    start = next(i for i, t in enumerate(body_text) if t.startswith('本实验把回答清晰度识别'))
    end = next(i for i, t in enumerate(body_text) if t.strip() == '参考文献')
    conclusion = chinese(''.join(body_text[start:end]))
    if conclusion < 300:
        problems.append('结论不足 300 字')
    for bad in ['表 8', '表8', '（待运行', '[待运行']:
        if any(bad in t for t in body_text):
            problems.append(f'出现过期引用: {bad}')
    result = dict(passed=not problems, template=str(template), report=str(report),
                  report_sha256=hashlib.sha256(Path(report).read_bytes()).hexdigest(),
                  template_sha256=hashlib.sha256(Path(template).read_bytes()).hexdigest(),
                  identical_parts=[p for p in SAME_PARTS if p in zt.namelist()],
                  template_paragraphs_kept_identical=kept, template_paragraphs_filled=edited,
                  template_tables_checked=sorted(tt), figures=len(nums), cases=len(t5),
                  macro_rationale_chinese_chars=chinese(macro), conclusion_chinese_chars=conclusion,
                  problems=problems)
    if out:
        Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ('template_tables_checked',)}, ensure_ascii=False, indent=1))
    return result


if __name__ == '__main__':
    r = main(*sys.argv[1:])
    sys.exit(0 if r['passed'] else 1)
