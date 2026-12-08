"""基于课程原报告修改；结果从指定运行目录读取，禁止静默回退旧结果。"""
from pathlib import Path
import argparse,copy,json,hashlib,datetime,textwrap
from docx import Document
from docx.shared import Pt,Cm,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH,WD_BREAK
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent.parent
REF=ROOT/'report/template_original.docx'
ASSET=ROOT/'report/assets'
CN={'majority':'多数类基线','tfidf_lr':'TF-IDF + LR','sbert_lr':'SBERT + LR','bert_base':'RoBERTa 基础版','bert_improved':'RoBERTa 组合改进'}
SHORT={'Clear Reply':'明确回答','Ambivalent Reply':'模糊回答','Clear Non-Reply':'明确不回答'}

class Report:
 def __init__(self,draft=False,end_date=None):
  self.draft=draft
  self.d=Document(REF)
  # 保留完整封面、节设置及教师评阅栏。正文外层框表解除，修复跨页表头和大段分页。
  self.teacher=copy.deepcopy(self.d.tables[1]._tbl)
  for p in self.teacher.iter(qn("w:p")):
   ts=list(p.iter(qn("w:t")))
   if "2026" in "".join(t.text or "" for t in ts):
    for t in ts:t.text=""
    if ts:ts[0].text="     年     月     日"
    pp=p.find(qn("w:pPr"))
    if pp is None:pp=OxmlElement("w:pPr");p.insert(0,pp)
    jc=pp.find(qn("w:jc"))
    if jc is None:jc=OxmlElement("w:jc");pp.append(jc)
    jc.set(qn("w:val"),"right")
  body=self.d.element.body
  start=list(body).index(self.d.tables[0]._tbl)
  for e in list(body)[start:]:
   if e.tag!=qn('w:sectPr'):body.remove(e)
  for sname,size,bold in [('Title',22,True),('Heading 1',14,True),('Heading 2',11,True),('Lab Caption',9,False)]:
   s=self.d.styles[sname] if sname in self.d.styles else self.d.styles.add_style(sname,WD_STYLE_TYPE.PARAGRAPH)
   s.font.name='Times New Roman';s.font.size=Pt(size);s.font.bold=bold;s.font.color.rgb=RGBColor(0,0,0)
   s.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'宋体')
   s.paragraph_format.keep_with_next=sname.startswith('Heading')
  normal=self.d.styles['Normal'];normal.font.name='Times New Roman';normal.font.size=Pt(10.5)
  normal.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'宋体')
  normal.paragraph_format.line_spacing=Pt(16);normal.paragraph_format.space_after=Pt(4)
  normal.paragraph_format.widow_control=True
  # 正文按明确设置的行距排版，避免宋体替代字体被旧文档网格撑成多倍行高。
  for sname in ['Normal','Title','Heading 1','Heading 2','Lab Caption']:
   pp=self.d.styles[sname].element.get_or_add_pPr()
   snap=pp.find(qn('w:snapToGrid'))
   if snap is None:snap=OxmlElement('w:snapToGrid');pp.append(snap)
   snap.set(qn('w:val'),'0')
  # 封面不再用未来日期冒充完成/提交日期。
  for p in self.d.paragraphs:
   pp=p._p.get_or_add_pPr()
   if pp.find(qn('w:snapToGrid')) is None:
    snap=OxmlElement('w:snapToGrid');snap.set(qn('w:val'),'1');pp.append(snap)
   p.paragraph_format.space_before=Pt(0);p.paragraph_format.space_after=Pt(0)
   p.paragraph_format.line_spacing=1.0
   if not p.text.strip():
    p.paragraph_format.line_spacing=Pt(8)
    for run in p.runs:run.font.size=Pt(8)
   if '实验时间：' in p.text:
    end=end_date or datetime.date(2026,9,20)
    self.replace(p,f'      实验时间：        2026年9月19日 至 {end.month}月{end.day}日')
   if '实验报告提交时间：' in p.text:self.replace(p,'      实验报告提交时间：                         ')
   if '深 圳 大 学 实 验 报 告' in p.text:
    p.style=self.d.styles['Title'];p.alignment=WD_ALIGN_PARAGRAPH.CENTER
  self.d.add_page_break()
  self.figure_no=0
 def replace(self,p,text):
  r=copy.deepcopy(p.runs[0]._r.rPr) if p.runs and p.runs[0]._r.rPr is not None else None
  p.clear();run=p.add_run(text)
  if r is not None:run._r.insert(0,r)
 def p(self,text,bold=False):
  p=self.d.add_paragraph(style='Normal');r=p.add_run(text);r.bold=bold
  return p
 def h(self,text,level=1):
  p=self.d.add_paragraph(text,style=f'Heading {level}');p.paragraph_format.space_before=Pt(10);p.paragraph_format.space_after=Pt(6)
  return p
 def table(self,title,headers,rows,widths=None):
  cap=self.d.add_paragraph(title,style='Lab Caption');cap.alignment=1;cap.paragraph_format.keep_with_next=True
  t=self.d.add_table(rows=1,cols=len(headers));t.autofit=False
  if widths:
   for c,w in zip(t.columns,widths):c.width=Cm(w)
  for i,h in enumerate(headers):t.rows[0].cells[i].text=str(h)
  for row in rows:
   cells=t.add_row().cells
   for c,v in zip(cells,row):c.text=str(v)
  pr=t._tbl.tblPr
  borders=OxmlElement('w:tblBorders')
  for edge in ['top','left','bottom','right','insideH','insideV']:
   el=OxmlElement('w:'+edge);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'D9D9D9');borders.append(el)
  pr.append(borders)
  header=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(header)
  for j,row in enumerate(t.rows):
   nosplit=OxmlElement('w:cantSplit');row._tr.get_or_add_trPr().append(nosplit)
   if widths:
    for c,w in zip(row.cells,widths):c.width=Cm(w)
   for c in row.cells:
    c.vertical_alignment=1
    if j==0:
     sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'F1F3F5');c._tc.get_or_add_tcPr().append(sh)
    for p in c.paragraphs:
     p.alignment=WD_ALIGN_PARAGRAPH.LEFT
     p.paragraph_format.keep_with_next=(j < len(t.rows)-1) if len(t.rows)<=7 else (j<2 or j==len(t.rows)-2)
     p.paragraph_format.line_spacing=Pt(13);p.paragraph_format.space_before=Pt(3);p.paragraph_format.space_after=Pt(3)
     for r in p.runs:r.font.size=Pt(9);r.bold=j==0;r.font.name='Times New Roman';r._r.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'宋体')
  self.d.add_paragraph().paragraph_format.space_after=Pt(2)
  return t
 def fig(self,path,caption,explanation,width=14.4):
  path=Path(path)
  alt=path.parent.parent/"report_figures"/path.name
  if alt.exists():path=alt
  if not path.exists():
   if self.draft:return self.p('[待运行产物：'+path.name+']')
   raise FileNotFoundError(path)
  assert len(explanation)>=50,('Figure explanation too short',caption)
  self.figure_no+=1
  p=self.d.add_paragraph();p.alignment=1;p.paragraph_format.keep_with_next=True
  p.paragraph_format.line_spacing=1.0
  p.add_run().add_picture(str(path),width=Cm(width))
  cap=self.d.add_paragraph(f'图 {self.figure_no}  {caption}',style='Lab Caption');cap.alignment=1;cap.paragraph_format.keep_with_next=True
  self.p(explanation)
 def code(self,title,lines,explanation):
  lines=lines.strip().splitlines();font=ImageFont.truetype('/System/Library/Fonts/Menlo.ttc',28)
  h=94+len(lines)*42;im=Image.new('RGB',(1450,h),'#f1f3f5');dr=ImageDraw.Draw(im)
  dr.rounded_rectangle((18,18,1432,h-18),radius=16,fill='#20242b')
  for i,col in enumerate(['#fa6a60','#f3bf4f','#58c46e']):dr.ellipse((40+24*i,34,53+24*i,47),fill=col)
  for i,line in enumerate(lines):
   assert dr.textlength(line,font=font)<=1366,('Code line too long',title,line)
   dr.text((42,70+42*i),line,font=font,fill='#e9eef5')
  path=ASSET/f'code_{hashlib.sha256(title.encode()).hexdigest()[:8]}.png';im.save(path)
  self.fig(path,title+'  代码说明图',explanation)
 def finish(self,path):
  # 教师评阅栏保留为正式表格；删除原结论行，避免复用过时正文。
  for tr in list(self.teacher.findall(qn('w:tr')))[:1]:self.teacher.remove(tr)
  teacher_rows=list(self.teacher.findall(qn('w:tr')))
  for i,tr in enumerate(teacher_rows):
   pr=tr.find(qn('w:trPr'))
   if pr is None:pr=OxmlElement('w:trPr');tr.insert(0,pr)
   if pr.find(qn('w:cantSplit')) is None:pr.append(OxmlElement('w:cantSplit'))
   for p in tr.iter(qn('w:p')):
    pp=p.find(qn('w:pPr'))
    if pp is None:pp=OxmlElement('w:pPr');p.insert(0,pp)
    keep=pp.find(qn('w:keepNext'))
    if keep is None:keep=OxmlElement('w:keepNext');pp.append(keep)
    keep.set(qn('w:val'),'1' if i<len(teacher_rows)-1 else '0')
  self.d.element.body.insert(len(self.d.element.body)-1,self.teacher)
  # 恢复模板备注原文（两条），不删改教师模板文字。
  self.p('注：1、报告内的项目或内容设置，可根据实际情况加以调整和补充。')
  self.p('    2、教师批改学生实验报告时间应在学生提交实验报告时间后10日内。')
  for t in self.d.tables:
   for row in t.rows:
    for p in row.cells[0].paragraphs:
     if '指导教师批阅意见' in p.text:p.paragraph_format.keep_with_next=True
  self.d.core_properties.title='对话问答回避检测与跨场景迁移分析'
  self.d.core_properties.author='李文俊'
  self.d.core_properties.subject='自然语言处理实验报告'
  # 删除替换正文后不再引用的旧图片关系，避免把旧结果作为隐藏媒体带入交付文件。
  used={v for el in self.d.element.iter() for k,v in el.attrib.items()
        if k.startswith('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}')}
  for rid,rel in list(self.d.part.rels.items()):
   if rel.reltype.endswith('/image') and rid not in used:self.d.part.drop_rel(rid)
  self.d.save(path)

def build(run,out,draft=False):
 def load(n):return json.loads((run/'metrics'/f'{n}.json').read_text())
 def metric(n):return load('metrics_'+n+'_test')
 run_status=json.loads((run/'run_status.json').read_text())
 end_date=datetime.datetime.fromisoformat(run_status.get('finished_at',run_status.get('resumed_at',run_status['started_at']))).date()
 repro_file=run/'final_audit/reproduction.json'
 repro=json.loads(repro_file.read_text()) if repro_file.exists() else None
 if repro:end_date=max(end_date,datetime.datetime.fromisoformat(repro['finished_at']).date())
 r=Report(draft=draft,end_date=end_date); eda=load('eda_qevasion');rep=eda['data_report'];qnli=load('eda_qnli')['data_report'];fig=run/'figures'
 r.h('实验目的与要求')
 r.p('本实验以 QEvasion 中的目标问题与完整访谈回答为输入，比较稀疏词汇表示、冻结句向量和预训练编码器微调三种建模方式。实验重点是识别回答是否真正回应问题，建立使用相同训练集、验证集和官方测试集的对照，并通过类别级评估、逐条误判复核和 QNLI 迁移实验解释模型的适用边界。最终产物包括代码、固定版本配置、逐样本预测、运行日志及本报告。')
 r.h('任务定义')
 r.p('输入字段为 question 和 interview_answer，分别映射为 text_a 和 text_b；interview_question 保留作审计背景，不替代目标子问题。输出是互斥的三分类标签。Ambivalent 在原数据中规范化为 Ambivalent Reply，其余名称不变。分类边界可能依赖语境，每条样本只对应一个固定评估标签；标注疑点在误差分析中记录，评估时保留原金标。[1]')
 r.table('标签体系与数值编码',['ID','主标签','细粒度标签'],[
  [0,'Clear Reply','Explicit'],[1,'Ambivalent Reply','Dodging、Implicit、Deflection、General、Partial/half-answer'],[2,'Clear Non-Reply','Declining to answer、Claims ignorance、Clarification']],[.95,3.55,9.9])
 r.p('需要说明的是，实验讲解课件第 7 页的标签表把 Implicit 列在 Clear Reply 之下，而本次数据文件中 evasion_label 为 Implicit 的样本在 clarity_label 上全部标为 Ambivalent（清洗后开发数据共 474 条）；上表按数据文件的实际标签记录映射，评估也以数据文件的金标为准。')
 r.p('三分类由 clarity_label 监督。细粒度 evasion_label 只在组合改进和辅助头消融中作为训练信号；官方测试集不提供细粒度标签，因此本实验不报告九分类测试 F1。president、title、url、date 保留用于审计，均不拼入模型输入。数据源为 Hugging Face 的 ailsntua/QEvasion。[1]')
 r.h('实验过程及内容')
 r.h('一 运行环境与复现协议',2)
 r.p('运行平台为 macOS 27.0、Apple M4、24 GB 统一内存，使用本机 MPS。Python 3.13.15、PyTorch 2.14.0、Transformers 5.16.1、Sentence Transformers 6.0.1、scikit-learn 1.9.0；完整依赖由 requirements.txt 和本次 environment_freeze.txt 记录。随机种子固定 Python random、NumPy 和 PyTorch；PYTHONHASHSEED=42 在新解释器启动前设置。CUDA 上的混合精度开关不作用于本次 MPS 运行。')
 r.code('从新进程执行完整实验', '''bash setup.sh
bash verify_repro.sh '''+(repro['output_dir'] if repro else 'runs/reproduction-YYYYMMDD')+'''
# Refuse an existing output directory.
# EDA -> TF-IDF -> SBERT -> RoBERTa -> QNLI -> analysis
# Independent validation recomputes metrics from all predictions.''', 'verify_repro.sh 创建独立输出目录，按顺序启动各阶段的新 Python 进程，最后重新核算预测文件。运行保留已下载的预训练模型与原始数据快照，但不会复用旧实验的句向量、模型检查点、预测或评估缓存。已有目录会报错退出，避免覆盖历史证据。')
 r.p('所有模型只在 train 上拟合参数。TF-IDF 与 SBERT 使用同一固定 val 按 Macro-F1 选超参数；RoBERTa 按同一 val 的 Macro-F1 选择检查点。最终不把 val 合回训练集。候选得分相同时保留预先定义的网格顺序。官方 test 的 308 条样本保留不变。历史试验已观察过官方测试结果，本次固定协议后的结果用于课程实验复现，不作为全新盲测证据。')
 r.table('固定数据及模型版本',['资源','commit revision','读取日期'],[
  ['QEvasion',rep['revision'],rep['accessed']],['GLUE QNLI',qnli['revision'],qnli['accessed']],
  ['RoBERTa-base','e2da8e2f811d1448a5b465c236feacd80ffbac7b','按 revision 固定'],['all-mpnet-base-v2','e8c3b32edf5434bc2275fc9bab85f82640a19130','按 revision 固定']], [3.0,8.9,2.5])
 r.h('二 数据读取与审计',2)
 r.code('读取版本固定的数据并构造字段映射', '''ds = load_dataset("ailsntua/QEvasion", revision=REVISION)
text_a = raw["question"].map(clean_whitespace)
text_b = raw["interview_answer"].map(clean_whitespace)
label = raw["clarity_label"].map(label_map)
group = raw["url"]
# sample_id = "qevasion:" + source_split + ":" + source_row''', '这段说明图对应 src/data.py 的数据流程。程序先记录原始字段类型、缺失数和缺失比例，再做核心字段清洗。sample_id 包含原始分区与行号，分区清单另存问答对 SHA-256；预测文件因此可以追溯到原始样本，而不仅是当前 DataFrame 的临时行号。')
 rows=[]
 for name,f in rep['raw_schema']['train']['fields'].items():
  g=rep['raw_schema']['test']['fields'][name]
  rows.append([name,f['dtype'].replace("Value('",'').replace("')",''),f"{f['missing_count']}/3448 ({100*f['missing_fraction']:.1f}%)",f"{g['missing_count']}/308 ({100*g['missing_fraction']:.1f}%)"])
 r.table('原始 QEvasion 全字段类型与缺失率',['字段','类型','train 缺失','test 缺失'],rows,[5.2,1.4,3.9,3.9])
 r.p('缺失定义为 null 或去空白后为空的字符串，不将 False、0 视为缺失。核心 question、interview_answer、clarity_label 在 train/test 中均无缺失；官方 test 的 president、title、date、evasion_label 等字段却全部缺失。数据完整性检查按字段分别报告。annotator 与 GPT 生成字段只做结构审计，不作为模型特征，也不用于填补真实标签。')
 rows=[]
 for tag,re in [('QEvasion',rep),('QNLI',qnli)]:
  for a in re['raw_audit']:
   after=re['final_sizes']['test'] if a['split']=='test' else re['final_sizes']['train']+re['final_sizes']['val']
   rows.append([tag+' '+a['split'],a['n_raw'],a['missing_core_rows'],f"{a['len_a_mean_words']} / {a['len_a_mean_chars']}",f"{a['len_b_mean_words']} / {a['len_b_mean_chars']}",after])
 r.table('表 1  数据统计记录',['分区','原始数','核心缺失','问题词/字符','回答词/字符','清洗后'],rows,[3,1.3,1.5,3,3.1,1.5])
 r.p('表 1 的均值取清洗前样本；QNLI 的“原始数”指固定种子下采样后的实验子集，不是完整数据集规模。QEvasion 原始 train 为 3448 条，发现 76 个重复问答对组，其中 16 组标签冲突。冲突组全部移除，其余相同问答对保留首条，共减少 92 条，清洗后为 3356 条。官方 test 为 308 条，无核心缺失、重复问答对或冲突，全部保留。异常长回答不因长度直接删除。')
 r.table('实际训练验证测试划分',['集合','Clear Reply','Ambivalent Reply','Clear Non-Reply','合计'],[[k,*[rep['label_distribution'][k][l] for l in rep['labels']],rep['final_sizes'][k]] for k in ['train','val','test']],[2,3.1,3.5,3.8,2])
 r.p('QEvasion 以 url 为组，GroupShuffleSplit(random_state=42, test_size=0.20) 将清洗后的开发数据分成 2710 条 train 和 646 条 val。20% 指组比例，不保证样本数恰好为 20%。train 与 val 无共同采访，三种分区两两没有完全相同问答对；train 与 test 仍共享 32 个采访 url，val 与 test 共享 7 个。保留官方 test 的同时，在误差分析中单独描述这一局限，不能据此宣称已消除全部语义相似样本泄漏。')
 r.h('三 探索性数据分析',2)
 r.fig(fig/'fig_label_distribution_qevasion.png','主标签与细粒度标签分布','上半图展示实际 train、val、test 的三分类计数。下半图统计清洗后的开发数据 train+val 共 3356 条；其中实际用于模型拟合的 train 为 2710 条。模糊回答占多数，细粒度 Partial/half-answer 仅 74 条；长尾意味着细粒度辅助学习可能不稳定，但仅凭频数不能断定九分类不适合建模。')
 r.fig(fig/'fig_length_distribution_qevasion.png','问题与完整回答的长度分布','本图使用清洗后的开发数据 3356 条，上方为问题和回答的总体词数分布，下方按主标签比较两种长度。问题中位数为 12 词，回答中位数为 207 词，43.65% 的回答超过 256 个空白分隔词。词数不能等同于子词 token 的截断位置，模型预算还包括问题和特殊符号；箱线图为提高可读性不显示离群点，原始长样本并未删除。')
 r.fig(fig/'fig_group_distribution_qevasion.png','采访来源与发言人分布','开发数据包含 287 个采访 url。标题 The President’s News Conference 对应 89 个不同 url，说明按 title 字面值划分会把不同采访混成一组；因此使用 url 分组。不同发言人的类别构成不同，后续分组得分还受话题、样本量和标签比例影响，不能单独解释为发言风格差异。')
 macro='本任务采用 Macro-F1 为主指标，是因为三类样本数量明显不平衡，而且识别少数类也是实验目标。官方测试集中模糊回答有 206 条，占 66.88%；如果模型对所有输入都输出这一类，准确率看起来已经较高，却完全不能识别明确回答与明确不回答。Macro-F1 先分别计算每一类的 Precision 与 Recall，再计算各类 F1 并等权平均，使少数类的失败不会被多数类样本数掩盖。但 Macro-F1 也不是万能指标：明确不回答只有 23 条，少量预测变化便可能明显改变其 F1。因此报告同时列出 Accuracy、类别级 Precision/Recall/F1、support 和混淆矩阵，保留多种子波动。多数类模型只是简单参照，分数不是理论下界；三种子的标准差也不代表显著性检验。'
 assert len(macro)>150;r.p(macro)
 r.h('四 模型与训练配置',2)
 r.p('TF-IDF 使用 question + " [SEP] " + interview_answer，保持大小写归一化，sublinear_tf=True、min_df=2、max_df=0.9、max_features=200000，不按文本长度截断。比较 unigram 与 unigram+bigram、class_weight∈{None, balanced}、C∈{0.5, 1, 4}，共 12 个候选。词表及 IDF 只由 train 拟合，val 独有词不会进入词表。Logistic Regression 采用 lbfgs 数值迭代，max_iter=2000。')
 r.p('SBERT 使用冻结的 sentence-transformers/all-mpnet-base-v2 编码器。[2][6] 分别编码问题 u 和回答 v，比较 [u,v,|u-v|,u*v]、[u,v] 和拼接文本整体编码三种表示；维度分别为 3072、1536、768。句向量归一化，最大长度 384 个 token，编码批大小 32。C 与 class_weight 网格同 TF-IDF，共 18 个候选；LR 的 max_iter=3000。两者使用相同分类器家族和数据，但表示组合、维度及所选正则化不同，因此得分差异不能严格归因于单一变量。')
 r.p('RoBERTa-base 使用 <s> question </s></s> answer </s> 的句对形式，取首位置表示经 dropout=0.1 和线性头进行三分类。基础版用未加权交叉熵、longest_first 截断、总长 256 token。AdamW 学习率 2×10⁻⁵、weight_decay=0.01，bias 与名字含 LayerNorm 的参数免衰减；批大小 16，验证批大小 64，最多 4 轮，warmup 为总步数的 10%，梯度范数裁剪 1.0。固定验证集 Macro-F1 连续两轮不提升即早停，最终恢复最佳轮次；最佳轮次与停止轮次分别记录。')
 r.p('组合改进同时启用三项开关：按 n/(K·nₖ) 计算类别损失权重；问题最多保留 64 token，回答预算按 3:1 分配给开头和结尾；共享编码器增加九分类辅助头，训练损失为 L=L₃+0.3L₉。头尾截断受 Sun 等人长文本策略启发，但本文比例由实现指定，原文 head+tail 为 128+382，本实验采用的 3:1 预算是不同的设置。[3] 基础版与组合版使用种子 42、2023、20240101；单独开启每项改进的消融只使用种子 42。')
 r.p('测试预测保存 gold、prediction、各类别概率、sample_id、原始行号及分组字段。训练脚本保存全部种子的逐样本预测，而非只保存代表种子。三种子表报告总体标准差（ddof=0）；单种子消融只提供探索性证据。每次训练仍使用同一个固定数据划分，变化的是模型随机初始化和训练随机性。')
 if draft:
  r.h('数据处理分析');r.p('运行尚未完成；正式版本由本次预测与核验文件填入结果和逐条分析案例。')
  r.finish(out);return
 verify=load('verification');assert verify['passed']
 # Dynamic result sections appended by second module.
 from report_results import append_results
 append_results(r,run,load,metric,rep,qnli,CN,SHORT)
 r.finish(out)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--output',required=True);ap.add_argument('--draft',action='store_true');a=ap.parse_args()
 build(Path(a.run).resolve(),Path(a.output).resolve(),a.draft)
