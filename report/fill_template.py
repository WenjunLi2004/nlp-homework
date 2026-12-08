"""把实验结果填进课程原始报告模板（Word 另存的 .docx 副本）。

模板里的原有文字、方框、表格、样式一律不改：
- 方框（蓝色标题条）里是老师给的要求与参考资料，本脚本只在方框下方、标题底下写正文；
- 表1–表5、表7 只填空白单元格，模板行数不够时照原行格式复制新行；
- “图1/图2/图3：____” 只把下划线换成图题，图片放在题注上方，解释放在题注下方；
- 新写的正文使用模板默认的“正文”样式，新增表格照抄模板表格的边框与表头格式，不新建、不修改任何样式。

正文、表格与图片都由 build_lab_report.py / report_results.py 按运行结果生成，这里只负责按模板位置摆放。
"""
from pathlib import Path
import argparse, copy, json, re, sys

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/'report'))
import build_lab_report as B  # noqa: E402

COVER = {'学院': '计算机与软件学院', '专业': '计算机科学与技术（创新班）',
         '报告人': '李文俊', '学号': '2023150001', '班级': '计科创新班'}
TABLE_WIDTH = 7835          # 与模板表格同宽（dxa）
FIG_WIDTH_CM = 13.6         # 正文大方框内可用宽度约 14 cm


# ---------------------------------------------------------------- 记录生成器输出
class _NoRows:
    rows = []


class Recorder:
    """与 build_lab_report.Report 接口相同，只记录内容块，不生成文档。"""
    def __init__(self, draft=False, end_date=None):
        self.blocks = []; self.figure_no = 0; self.draft = draft; self.end_date = end_date

    def p(self, text, bold=False):
        self.blocks.append({'kind': 'p', 'text': text})

    def h(self, text, level=1):
        self.blocks.append({'kind': 'h', 'text': text, 'level': level})

    def table(self, title, headers, rows, widths=None):
        self.blocks.append({'kind': 'table', 'title': title, 'headers': [str(x) for x in headers],
                            'rows': [[str(v) for v in r] for r in rows], 'widths': widths})
        return _NoRows()

    def fig(self, path, caption, explanation, width=14.4):
        path = Path(path)
        alt = path.parent.parent/'report_figures'/path.name
        if alt.exists():
            path = alt
        assert path.exists(), path
        assert len(explanation) >= 50, caption
        self.blocks.append({'kind': 'fig', 'path': str(path), 'caption': caption, 'explanation': explanation})

    def code(self, title, lines, explanation):
        self.blocks.append({'kind': 'code', 'title': title, 'lines': lines.strip('\n'), 'explanation': explanation})

    def finish(self, path):
        pass


def record(run):
    holder = {}

    class Capture(Recorder):
        def __init__(self, *a, **k):
            super().__init__(*a, **k); holder['r'] = self
    original = B.Report
    B.Report = Capture
    try:
        B.build(run, None)
    finally:
        B.Report = original
    return holder['r'].blocks


class Blocks:
    def __init__(self, blocks):
        self.b = blocks; self.used = set()

    def _take(self, pred, desc):
        hits = [i for i, x in enumerate(self.b) if pred(x)]
        assert len(hits) == 1, ('内容块不唯一或缺失', desc, len(hits))
        assert hits[0] not in self.used, ('内容块被重复使用', desc)
        self.used.add(hits[0])
        return self.b[hits[0]]

    def p(self, prefix):
        return self._take(lambda x: x['kind'] == 'p' and x['text'].startswith(prefix), prefix)['text']

    def table(self, title):
        return self._take(lambda x: x['kind'] == 'table' and x['title'] == title, title)

    def fig(self, name):
        return self._take(lambda x: x['kind'] == 'fig' and Path(x['path']).name == name, name)

    def code(self, title):
        return self._take(lambda x: x['kind'] == 'code' and x['title'] == title, title)

    def unused(self):
        return [x for i, x in enumerate(self.b) if i not in self.used and x['kind'] != 'h']


def fix_refs(text):
    """表格编号改成模板写法（表1），并改掉旧版正文里指向已不存在编号的引用。"""
    text = text.replace('表 8 对照两次运行：', '下表对照两次运行：').replace('见表 8', '见下表')
    text = text.replace('另一平台从头复现的对应结果见表 8 及其说明。', '另一平台从头复现的对应结果见“实验过程及内容”第 5 项“复现验证”。')
    text = text.replace('两个问题的分析见下文“二 迁移分析问题”。', '两个问题的分析见下方“（二）迁移分析问题”。')
    text = text.replace('这段说明图对应', '这段代码对应')
    assert '表 8' not in text and '表8' not in text, text
    return re.sub(r'表 (\d)', r'表\1', text)


# ---------------------------------------------------------------- XML 工具
def txt(el):
    return ''.join(t.text or '' for t in el.iter(qn('w:t')))


def el(tag, **attrs):
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn(k), str(v))
    return e


def run_el(text, rpr=None, bold=False):
    r = el('w:r')
    if rpr is not None:
        r.append(copy.deepcopy(rpr))
    elif bold:
        pr = el('w:rPr'); pr.append(el('w:b')); r.append(pr)
    t = el('w:t'); t.text = text; t.set(qn('xml:space'), 'preserve'); r.append(t)
    return r


class Filler:
    def __init__(self, template):
        self.d = Document(template)
        self.body = self.d.element.body
        allp = list(self.body.iter(qn('w:p')))
        self.cap_proto = copy.deepcopy(self._find(allp, '表1  数据统计记录'))
        self.fig_proto = copy.deepcopy(self._find(allp, '图3：', prefix=True))
        code = self._find(allp, 'from datasets import load_dataset', prefix=True)
        self.code_ppr = copy.deepcopy(code.find(qn('w:pPr')))
        for ind in self.code_ppr.findall(qn('w:ind')):
            self.code_ppr.remove(ind)          # 模板代码行的右缩进是为方框排版设的，新代码块不需要
        self.code_rpr = copy.deepcopy(code.find(qn('w:r')).find(qn('w:rPr')))
        fonts = self.code_rpr.find(qn('w:rFonts'))
        for attr in ['w:ascii', 'w:hAnsi', 'w:cs']:
            fonts.set(qn(attr), 'Consolas')    # 代码用等宽字体；颜色、字号沿用模板代码行
        t3 = self.table_after('表3  模型总体性能')
        rows = t3.findall(qn('w:tr'))
        self.tbl_proto = copy.deepcopy(t3)
        self.head_proto = copy.deepcopy(rows[0]); self.row_proto = copy.deepcopy(rows[1])

    # -- 查找
    @staticmethod
    def _find(paras, text, prefix=False):
        hits = [p for p in paras if (txt(p).strip().startswith(text) if prefix else txt(p).strip() == text.strip())]
        assert len(hits) == 1, ('模板锚点不唯一或缺失', text, len(hits))
        return hits[0]

    def para(self, text, prefix=False):
        return self._find(list(self.body.iter(qn('w:p'))), text, prefix)

    def table_after(self, caption):
        p = self.para(caption)
        nxt = p.getnext()
        assert nxt is not None and nxt.tag == qn('w:tbl'), caption
        return nxt

    def box_after(self, text):
        """返回包含某个蓝色标题条的方框表格（嵌套表）。"""
        p = self.para(text)
        tbl = p
        while tbl.tag != qn('w:tbl'):
            tbl = tbl.getparent()
        return tbl

    # -- 新段落
    def body_p(self, text):
        p = el('w:p'); ppr = el('w:pPr')
        ppr.append(el('w:ind', **{'w:firstLineChars': 200, 'w:firstLine': 420}))
        p.append(ppr); p.append(run_el(text))
        return p

    def label_p(self, text):
        p = el('w:p'); ppr = el('w:pPr'); ppr.append(el('w:keepNext')); p.append(ppr)
        p.append(run_el(text, bold=True))
        return p

    def code_p(self, lines):
        p = el('w:p'); p.append(copy.deepcopy(self.code_ppr))
        for i, line in enumerate(lines.split('\n')):
            if i:
                r = el('w:r'); r.append(copy.deepcopy(self.code_rpr)); r.append(el('w:br')); p.append(r)
            p.append(run_el(line, self.code_rpr))
        return p

    def caption_p(self, title):
        p = copy.deepcopy(self.cap_proto)
        runs = p.findall(qn('w:r'))
        for r in runs[1:]:
            p.remove(r)
        runs[0].find(qn('w:t')).text = title
        runs[0].find(qn('w:t')).set(qn('xml:space'), 'preserve')
        return p

    def image_p(self, path):
        para = self.d.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.keep_with_next = True
        para.add_run().add_picture(str(path), width=Cm(FIG_WIDTH_CM))
        p = para._p; p.getparent().remove(p)
        return p

    def fig_caption_p(self, number, title):
        p = copy.deepcopy(self.fig_proto)
        set_placeholder(p, number, title)
        return p

    def spacer_p(self):
        return el('w:p')

    # -- 新表格（照抄模板表格格式）
    def new_table(self, headers, rows, widths):
        tbl = copy.deepcopy(self.tbl_proto)
        for tr in tbl.findall(qn('w:tr')):
            tbl.remove(tr)
        grid = tbl.find(qn('w:tblGrid'))
        for g in list(grid):
            grid.remove(g)
        ws = [round(TABLE_WIDTH*w/sum(widths)) for w in widths]
        ws[-1] += TABLE_WIDTH-sum(ws)
        for w in ws:
            grid.append(el('w:gridCol', **{'w:w': w}))
        tbl.append(self._row(self.head_proto, headers, ws, header=True))
        for r in rows:
            tbl.append(self._row(self.row_proto, r, ws))
        return tbl

    def _row(self, proto, values, ws, header=False):
        tr = copy.deepcopy(proto)
        cells = tr.findall(qn('w:tc'))
        first, other = cells[0], cells[1]
        rpr = copy.deepcopy(first.find('.//' + qn('w:r')).find(qn('w:rPr')))
        for c in cells:
            tr.remove(c)
        for j, (v, w) in enumerate(zip(values, ws)):
            tc = copy.deepcopy(first if (j == 0 or header) else other)
            tc.find(qn('w:tcPr')).find(qn('w:tcW')).set(qn('w:w'), str(w))
            ppr = copy.deepcopy(tc.find(qn('w:p')).find(qn('w:pPr')))
            for p in tc.findall(qn('w:p')):
                tc.remove(p)
            for line in str(v).split('\n'):
                p = el('w:p'); p.append(copy.deepcopy(ppr)); p.append(run_el(line, rpr)); tc.append(p)
            tr.append(tc)
        return tr


def set_placeholder(p, number, title):
    runs = p.findall(qn('w:r'))
    texts = [r.find(qn('w:t')) for r in runs]
    under = [t for t in texts if t is not None and set(t.text or '') == {'_'}]
    assert under, '图题占位格式异常'
    under[0].text = title
    for extra in under[1:]:
        extra.text = ''
    digits = [t for t in texts if t is not None and (t.text or '').strip().isdigit()]
    assert len(digits) == 1
    digits[0].text = str(number)


def fill_cell(tc, text, rpr):
    """往模板空白单元格填字：沿用单元格原段落格式；原有文字不动，多行时追加段落。"""
    ps = tc.findall(qn('w:p'))
    base = ps[0]
    lines = str(text).split('\n')
    if txt(tc).strip():
        start = 0; anchor = ps[-1]           # 已有标签文字：原文保留，身份说明另起一行
    else:
        base.append(run_el(lines[0], rpr)); start = 1; anchor = base
    for line in lines[start:]:
        p = el('w:p')
        ppr = base.find(qn('w:pPr'))
        if ppr is not None:
            p.append(copy.deepcopy(ppr))
        p.append(run_el(line, rpr)); anchor.addnext(p); anchor = p


def row_label_rpr(tr):
    r = tr.find('.//' + qn('w:r'))
    return copy.deepcopy(r.find(qn('w:rPr')))


def clone_row(tr, label):
    new = copy.deepcopy(tr)
    cells = new.findall(qn('w:tc'))
    for c in cells[1:]:
        for p in c.findall(qn('w:p')):
            for r in p.findall(qn('w:r')):
                p.remove(r)
    ts = list(cells[0].iter(qn('w:t')))
    ts[0].text = label
    for t in ts[1:]:
        t.text = ''
    return new


def fill_cover(d):
    for p in list(d.element.body)[:24]:
        if p.tag != qn('w:p'):
            continue
        runs = p.findall(qn('w:r'))
        for label, value in COVER.items():
            idx = [i for i, r in enumerate(runs) if txt(r).strip() in (label, label + '：')]
            if not idx:
                continue
            i = idx[0] + 1
            if txt(runs[idx[0]]).strip() == label:
                assert txt(runs[i]) == '：'; i += 1
            blanks = []
            while i < len(runs) and txt(runs[i]) and not txt(runs[i]).strip() and runs[i].find('.//' + qn('w:u')) is not None:
                blanks.append(runs[i]); i += 1
            assert blanks, ('封面空栏未找到', label)
            total = sum(len(txt(r)) for r in blanks)
            width = sum(2 if ord(c) > 0x2E80 else 1 for c in value)
            rest = max(2, total-width-1)
            ts = [r.find(qn('w:t')) for r in blanks]
            ts[0].text = ' ' + value + ' '*(rest//2)
            for t in ts[1:]:
                t.text = ''
            ts[-1].text += ' '*(rest-rest//2)
            for t in ts:
                t.set(qn('xml:space'), 'preserve')


# ---------------------------------------------------------------- 主流程
def build(run, template, out):
    run = Path(run).resolve()
    blocks = Blocks(record(run))
    F = Filler(template)
    fill_cover(F.d)

    load = lambda n: json.loads((run/'metrics'/f'{n}.json').read_text())
    metric = lambda n: load('metrics_' + n + '_test')
    metrics = {n: metric(n) for n in B.CN}
    best = max(metrics, key=lambda n: metrics[n]['macro_f1'])
    fig_no = [0]

    def put(anchor, *els):
        for e in els:
            anchor.addnext(e); anchor = e
        return anchor

    def P(anchor, text):
        return put(anchor, F.body_p(fix_refs(text)))

    def L(anchor, text):
        return put(anchor, F.label_p(text))

    def T(anchor, title, headers=None, rows=None, widths=None):
        blk = blocks.table(title) if headers is None else {'title': title, 'headers': headers, 'rows': rows, 'widths': widths}
        cap = re.sub(r'^表 (\d)', r'表\1', blk['title'])
        return put(anchor, F.caption_p(cap), F.new_table(blk['headers'], blk['rows'], blk['widths']), F.spacer_p())

    def FIG(anchor, name, caption=None):
        blk = blocks.fig(name)
        fig_no[0] += 1
        return put(anchor, F.image_p(blk['path']), F.fig_caption_p(fig_no[0], caption or blk['caption']),
                   F.body_p(fix_refs(blk['explanation'])))

    # ------------------------------------------------ 实验目的与要求
    a = F.para('形成可重复运行的代码、配置、预测文件和实验报告。')
    P(a, blocks.p('本实验以 QEvasion 中的目标问题'))

    # ------------------------------------------------ 任务定义（参考论文链接之后、“方法、步骤：”之前）
    a = F.para('https://aclanthology.org/2024.findings-emnlp.300/')
    a = P(a, blocks.p('输入字段为 question 和 interview_answer'))
    a = T(a, '标签体系与数值编码')
    a = P(a, blocks.p('需要说明的是，实验讲解课件第 7 页'))
    P(a, blocks.p('三分类由 clarity_label 监督'))

    # ------------------------------------------------ 方法、步骤：（一）（二）方框之下
    rep_note = blocks.p('表 1 的均值取清洗前样本')
    cleaning = rep_note.split('不是完整数据集规模。', 1)[1].strip()
    a = F.box_after('（一）数据准备')
    a = L(a, '（一）数据准备')
    a = P(a, '依赖由 setup.sh 建立虚拟环境后按 requirements.txt 安装，包括 datasets、pandas、scikit-learn、matplotlib、seaborn、transformers、sentence-transformers 与 PyTorch，版本号均已固定。数据用 load_dataset 按固定的 commit revision 读取，读取日期一并记录，见下表；读取与字段映射的代码见“实验过程及内容”第 1 项。')
    a = T(a, '固定数据及模型版本')
    a = T(a, '原始 QEvasion 全字段类型与缺失率')
    a = P(a, blocks.p('缺失定义为 null'))
    a = P(a, cleaning)
    a = T(a, '实际训练验证测试划分')
    a = P(a, blocks.p('QEvasion 以 url 为组'))
    a = L(a, '（二）探索性数据分析')
    a = P(a, '训练集和测试集的样本数、字段类型与缺失比例见上表和表1；clarity_label 与 evasion_label 的类别分布见图1，question 与 interview_answer 的长度分布及其按 clarity_label 的比较见图2，按发言人和采访 url 统计的样本量见图5，各图的解释见“关键图表与运行截图”。数据泄漏方面，train 与 val 按采访 url 分组、互不重叠，官方 test 与开发数据共享的采访在“数据处理分析”中单独报告。')
    a = P(a, blocks.p('本任务采用 Macro-F1 为主指标'))
    P(a, '表1 按任务书格式统计样本数、缺失样本与平均长度。缺失样本指问题、回答或标签任一核心字段缺失的行数；样本数与平均长度按清洗前的数据计算，长度单位为空白分隔词 / 字符；迁移数据指以固定种子从 QNLI 官方数据中下采样的实验子集，不是完整数据集规模。')

    # ------------------------------------------------ 表1 填写
    t1 = F.table_after('表1  数据统计记录')
    rows1 = {r[0]: r for r in blocks.table('表 1  数据统计记录')['rows']}
    mapping = {'train': 'QEvasion train', 'test': 'QEvasion test', '迁移数据-train': 'QNLI train', '迁移数据-test': 'QNLI test'}
    for tr in t1.findall(qn('w:tr'))[1:5]:
        tcs = tr.findall(qn('w:tc')); key = txt(tcs[0]).strip(); src = rows1[mapping[key]]
        rpr = row_label_rpr(tr)
        qw, qc = src[3].split(' / '); aw, ac = src[4].split(' / ')
        for tc, v in zip(tcs[1:], [src[1], src[2], f'{qw} 词 / {qc} 字符', f'{aw} 词 / {ac} 字符']):
            fill_cell(tc, v, rpr)

    # ------------------------------------------------ （三）（四）（五）方框之下、表2之前
    a = t1
    a = L(a, '（三）模型与基线')
    for prefix in ['TF-IDF 使用 question', 'SBERT 使用冻结的', 'RoBERTa-base 使用', '组合改进同时启用三项开关', '在相同验证集上，unigram']:
        a = P(a, blocks.p(prefix))
    a = L(a, '（四）训练配置与复现要求')
    a = P(a, blocks.p('运行平台为 macOS 27.0'))
    a = P(a, blocks.p('测试预测保存 gold'))
    a = L(a, '（五）评价指标与数据划分')
    a = P(a, blocks.p('所有模型只在 train 上拟合参数'))
    P(a, '评价时对所有模型统一计算 Macro-F1、Accuracy、每类 Precision / Recall / F1 和混淆矩阵，结果见表3、表4 与图6—图8；验证集的构造见上文“（一）数据准备”中的划分说明。')

    # ------------------------------------------------ 表2 填写（模板三行之外，照原行补“预训练表示”“预训练模型+改进”两行）
    t2 = F.table_after('表2  训练配置记录')
    src2 = blocks.table('表 2  训练配置记录')['rows']
    trs = t2.findall(qn('w:tr'))
    tf_row, pm_row, tr_row = trs[1], trs[2], trs[3]
    rep_row = clone_row(pm_row, '预训练表示'); pm_row.addprevious(rep_row)
    imp_row = clone_row(pm_row, '预训练模型+改进'); pm_row.addnext(imp_row)
    for tr, src in zip([tf_row, rep_row, pm_row, imp_row, tr_row], src2):
        tcs = tr.findall(qn('w:tc')); rpr = row_label_rpr(tr)
        ident = src[0].split('\n')[1] if '\n' in src[0] else ''
        if ident:
            fill_cell(tcs[0], ident, rpr)
        for tc, v in zip(tcs[1:], src[1:]):
            fill_cell(tc, v, rpr)
    P(t2, blocks.p('表 2 按任务书格式记录'))

    # ------------------------------------------------ 实验过程及内容：实验过程记录 1–5
    a = F.box_after('实验过程记录')
    a = L(a, '1. 数据读取与标签映射')
    a = P(a, '读取与字段映射的核心代码如下，完整实现见 src/data.py；运行输出截图见图3。')
    code = blocks.code('读取版本固定的数据并构造字段映射')
    a = put(a, F.code_p(code['lines']))
    a = P(a, code['explanation'])
    a = L(a, '2. 数据分布与长度分析')
    a = P(a, '标签分布图和长度分布图分别为图1、图2，采访来源与发言人分布为图5，均放在下方“关键图表与运行截图”中并逐图解释。')
    a = L(a, '3. 模型训练')
    a = P(a, '运行环境与随机种子见“方法、步骤”（四），各模型在验证集上选定的最佳配置见表2 及其说明。实际耗时与关键日志如下。')
    a = P(a, blocks.p('实际计时中，TF-IDF'))
    a = T(a, '神经模型实际训练与验证耗时')
    a = T(a, '基础版 seed42 的逐轮训练日志')
    a = P(a, blocks.p('训练损失从第 1 轮'))
    a = L(a, '4. 结果生成')
    a = P(a, '每个模型的测试指标保存为 metrics/metrics_<模型>_test.json，与模板表格对应的汇总保存为 metrics/表1_数据统计.csv、表2_训练配置.csv、表3_模型总体性能.csv、表4_最佳模型类别级.csv 和 表7_迁移对比.csv；逐样本预测保存为 predictions/predictions_<模型>.csv，包含 gold、prediction 与各类别概率。')
    a = P(a, blocks.p('本次结果覆盖'))
    a = P(a, blocks.p('提交目录中的 README.md'))
    a = L(a, '5. 复现验证')
    a = P(a, blocks.p('复现材料固定数据与模型 revision'))
    code = blocks.code('从新进程执行完整实验')
    a = put(a, F.code_p(code['lines']))
    a = P(a, code['explanation'])
    a = P(a, blocks.p('为落实“重新启动环境后'))
    a = P(a, blocks.p('表 8 对照两次运行'))
    rp = blocks.table('表 8  报告运行与从头复现运行对照')
    T(a, '报告运行与从头复现运行对照', rp['headers'], rp['rows'], rp['widths'])

    # ------------------------------------------------ 表3（模板五行之外补“预训练模型”一行）
    t3 = F.table_after('表3  模型总体性能')
    src3 = blocks.table('表 3  模型总体性能  官方测试集 n=308，神经模型取 seed42')['rows']
    trs = t3.findall(qn('w:tr'))
    rep3 = trs[3]; assert txt(rep3.findall(qn('w:tc'))[0]).strip() == '预训练表示'
    base3 = clone_row(rep3, '预训练模型'); rep3.addnext(base3)
    trs = t3.findall(qn('w:tr'))[1:]
    assert len(trs) == len(src3) == 6
    for tr, src in zip(trs, src3):
        tcs = tr.findall(qn('w:tc')); rpr = row_label_rpr(tr)
        if '\n' in src[0]:
            fill_cell(tcs[0], src[0].split('\n')[1], rpr)
        for tc, v in zip(tcs[1:], src[1:]):
            fill_cell(tc, v, rpr)
    a = P(t3, '表3 在官方测试集 308 条上计算，神经模型取预先固定的 seed42。' + fix_refs(blocks.p('表 3 所有行使用同一 test 顺序')))

    # ------------------------------------------------ 表4
    t4 = F.table_after('表4  最佳模型类别级结果')
    src4 = {r[0]: r for r in blocks.table(next(x['title'] for x in blocks.b if x['kind'] == 'table' and x['title'].startswith('表 4')))['rows']}
    for tr in t4.findall(qn('w:tr'))[1:]:
        tcs = tr.findall(qn('w:tc')); src = src4[txt(tcs[0]).strip()]; rpr = row_label_rpr(tr)
        for tc, v in zip(tcs[1:], src[1:]):
            fill_cell(tc, v, rpr)
    P(t4, f'表4 为表3 中测试集观察最高的 {B.CN[best]}（seed42）的逐类结果，Macro Average 行为三类等权平均。')

    # ------------------------------------------------ 关键图表与运行截图：图1–图3 填入占位，图4–图5 补在其后
    for n, name, title in [(1, 'fig_label_distribution_qevasion.png', None), (2, 'fig_length_distribution_qevasion.png', None),
                           (3, 'evidence_data.png', '数据读取、字段映射与固定划分的运行输出')]:
        ph = F.para(f'图{n}：', prefix=True)
        blk = blocks.fig(name)
        fig_no[0] += 1; assert fig_no[0] == n
        ph.addprevious(F.image_p(blk['path']))
        set_placeholder(ph, n, title or blk['caption'])
        a = put(ph, F.body_p(fix_refs(blk['explanation'])))
    a = FIG(a, 'evidence_results.png', '模型指标与预测文件核验的运行输出')
    FIG(a, 'fig_group_distribution_qevasion.png')

    # ------------------------------------------------ 数据处理分析：（一）方框下逐题回答
    cm = metrics[best]['confusion_matrix']; labs = metrics[best]['labels']; pc = metrics[best]['per_class']
    hard = min(pc, key=lambda k: pc[k]['f1']); i = labs.index(hard)
    others = '，'.join(f'{cm[i][j]} 条被判为{B.SHORT[labs[j]]}' for j in range(3) if j != i)
    fp = '、'.join(f'{B.SHORT[labs[j]]} {cm[j][i]} 条' for j in range(3) if j != i and cm[j][i])
    a = F.box_after('（一）总体结果分析')
    a = L(a, '1. 哪个类别最难')
    a = P(a, blocks.p('按 F1 最难的类别是'))
    sup = {k: pc[k]['support'] for k in pc}; minority = min(sup, key=sup.get)
    confused = max((j for j in range(3) if j != i), key=lambda j: cm[i][j])
    size_txt = (f'该类有 {sup[hard]} 条，多于{B.SHORT[minority]}的 {sup[minority]} 条，可见最难的类别不一定是样本最少的类别' if hard != minority
                else f'该类同时也是样本最少的类别，只有 {sup[hard]} 条')
    a = P(a, f'结合图7 的混淆矩阵，{B.SHORT[hard]}（{hard}）的 {sup[hard]} 条测试样本中只有 {cm[i][i]} 条被正确识别，{others}，召回率为 {pc[hard]["recall"]:.4f}；另有{fp}被误判为{B.SHORT[hard]}，精确率为 {pc[hard]["precision"]:.4f}。{size_txt}；主要困难在于它与{B.SHORT[labs[confused]]}的边界。')
    a = FIG(a, 'fig_model_comparison.png')
    a = FIG(a, f'fig_cm_{best}.png')
    a = FIG(a, 'fig_cm_tfidf_lr.png')
    a = L(a, '2. TF-IDF 基线依赖的表面词汇与长度特征')
    a = T(a, 'TF-IDF 各类权重最高的词汇特征')
    a = P(a, blocks.p('这些特征由同一训练集'))
    a = P(a, blocks.p('长度方面，TF-IDF'))
    a = L(a, '3. 预训练模型相对传统基线的提升来源')
    a = P(a, blocks.p(B.CN['sbert_lr'] + ' 相对 TF-IDF 的类别 F1 变化'))
    a = P(a, blocks.p(B.CN['bert_base'] + ' 相对 TF-IDF 的类别 F1 变化'))
    a = L(a, '4. 不同发言人、采访与长回答上的表现')
    a = T(a, '回答长度分层性能')
    a = FIG(a, 'fig_error_by_length.png')
    a = P(a, blocks.p('TF-IDF + LR 从'))
    a = P(a, blocks.p('课件要求回答：如果同一场采访'))
    a = FIG(a, 'fig_leakage_split.png')
    a = FIG(a, 'fig_error_by_president.png')
    a = L(a, '5. 多种子与单项消融')
    a = T(a, '三种子 Macro-F1 与总体标准差')
    a = P(a, blocks.p('组合改进相对基础版的三种子均值变化'))
    a = T(a, '单项消融  全部为 seed42')
    a = P(a, blocks.p('相对同为 seed42 的基础版'))
    a = P(a, blocks.p('消融是在同一基本训练配置上'))
    P(a, blocks.p('表 5 包含'))

    # ------------------------------------------------ 表5（模板 5 行，照原行补到 12 行）
    t5 = F.table_after('表5  典型误判样本（建议错误类型：长而空泛、部分回答、隐式回答、主题转移、明确拒答、标签边界模糊、数据噪声）')
    blocks.table('表 5  典型误判样本（逐条复核）')
    cases = pd.read_csv(run/'predictions/manual_reviewed_errors.csv')
    trs = t5.findall(qn('w:tr'))
    last = trs[-1]
    for k in range(len(trs)-1, len(cases)):
        new = clone_row(last, str(k+1)); last.addnext(new); last = new
    trs = t5.findall(qn('w:tr'))[1:]
    assert len(trs) == len(cases) >= 10
    for tr, x in zip(trs, cases.to_dict('records')):
        tcs = tr.findall(qn('w:tc')); rpr = row_label_rpr(tr)
        vals = [x['text_a'], x['excerpt'], x['gold'], x['pred'], f"{x['type']}（test:{x['idx']}）"]
        for tc, v in zip(tcs[1:], vals):
            fill_cell(tc, v, rpr)
    # 模板这一列只放“误差类型/原因”的简述；逐条的完整解释放在表下正文，序号与表5 对应。
    a = P(t5, '表5 各行的错误解释如下，序号与表5 对应。')
    for k, x in enumerate(cases.to_dict('records'), 1):
        a = P(a, f"（{k}）test:{x['idx']}：{x['analysis']}")
    a = P(a, blocks.p('test:167 的 pig'))
    a = L(a, '可检验的改进假设')
    a = P(a, blocks.p('假设一：'))
    P(a, blocks.p('假设二：'))

    # ------------------------------------------------ 跨场景迁移实验
    a = F.box_after('（一）迁移数据选择')
    a = P(a, blocks.p('目标数据为 GLUE 的 QNLI'))
    a = T(a, '表 6  迁移字段与协议变化')
    P(a, blocks.p('零样本迁移使用 QEvasion'))
    t7 = F.table_after('表7  原任务与迁移任务对比')
    src7 = blocks.table('表 7  原任务与迁移任务对比')['rows']
    for tr, src in zip(t7.findall(qn('w:tr'))[1:], src7):
        tcs = tr.findall(qn('w:tc')); rpr = row_label_rpr(tr)
        assert src[0].split('\n')[0] == txt(tcs[0]).strip()
        ident = src[0].split('\n')[1]
        for tc, v in zip(tcs[1:], [src[1], src[2], ident + '：' + src[3]]):
            fill_cell(tc, v, rpr)
    a = P(t7, blocks.p('表 7 的后三行'))
    FIG(a, 'fig_cm_transfer_finetuned.png')
    a = F.box_after('（二）迁移分析问题')
    a = P(a, blocks.p('政治问答中的“回避”'))
    P(a, blocks.p('原模型直接迁移与重新训练'))

    # ------------------------------------------------ 实验结论（结论方框内、要点之后）与参考文献
    a = F.para('实验过程中遇到的工程或分析困难，以及解决方法。')
    for prefix in ['本实验把回答清晰度识别', '在统一 train/val/test 后', '逐条分析补充了', '迁移到 QNLI 后', '实验中遇到的工程与分析困难']:
        a = P(a, blocks.p(prefix))
    a = L(a, '参考文献')
    for k in range(1, 7):
        text = blocks.p(f'[{k}] ')
        p = el('w:p'); p.append(run_el(text)); a = put(a, p)

    left = blocks.unused()
    assert not left, ('有内容块没有放进报告', [x.get('text', x.get('title', x.get('path', '')))[:30] for x in left])
    assert fig_no[0] == 12, fig_no[0]
    F.d.core_properties.author = '李文俊'
    F.d.save(out)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--template', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    print(build(a.run, a.template, a.output))
