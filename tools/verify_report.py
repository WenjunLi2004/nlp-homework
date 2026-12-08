"""核对最终 Word 内的交付内容；排版仍须逐页渲染检查。"""
from pathlib import Path
import argparse,csv,hashlib,json,re,zipfile
from lxml import etree

ap=argparse.ArgumentParser();ap.add_argument('docx');ap.add_argument('--run',required=True);a=ap.parse_args()
doc=Path(a.docx).resolve();run=Path(a.run).resolve()
with zipfile.ZipFile(doc) as z:root=etree.fromstring(z.read('word/document.xml'))
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
def tx(e):return ''.join(e.xpath('.//w:t/text()',namespaces=ns))
body=root.find('w:body',ns);pars=[tx(p) for p in body.findall('w:p',ns)];text='\n'.join(pars)
required=['实验目的与要求','任务定义','实验过程及内容','数据处理分析','跨场景迁移实验','一 迁移数据选择与字段适配','二 迁移分析问题','结果核验与复现材料','实验结论','参考文献']
for title in required:assert title in pars,('Missing section',title)
for phrase in ['待运行产物','运行尚未完成','TODO','FIXME']:assert phrase not in text,('Unfinished text',phrase)
chinese=lambda s:len(re.findall(r'[\u4e00-\u9fff]',s))
macro=max((chinese(p) for p in pars if 'Macro-F1' in p and '主指标' in p),default=0)
conclusion=chinese(''.join(pars[pars.index('实验结论')+1:pars.index('参考文献')]))
assert macro>=150,('Macro-F1 rationale',macro)
assert conclusion>=300,('Conclusion',conclusion)
captions=[int(re.match(r'^图 (\d+) ',p)[1]) for p in pars if re.match(r'^图 (\d+) ',p)]
assert captions==list(range(1,len(captions)+1)) and len(captions)>=10,('Figure sequence',captions)
for i,p in enumerate(pars):
 if re.match(r'^图 (\d+) ',p):assert chinese(pars[i+1])>=50,('Figure explanation',p)
assert len(root.xpath('.//a:blip',namespaces=ns))==len(captions),'Missing embedded figure'
tables=body.findall('w:tbl',ns)
table_by_caption={};preceding=''
for element in body:
 if element.tag==f"{{{ns['w']}}}p" and tx(element):preceding=tx(element)
 if element.tag==f"{{{ns['w']}}}tbl":table_by_caption[preceding]=element
def table_rows(caption):
 return [[tx(c) for c in r.findall('w:tc',ns)] for r in table_by_caption[caption].findall('w:tr',ns)[1:]]
def metric(name):return json.loads((run/'metrics'/f'metrics_{name}_test.json').read_text())
model_labels={'majority':'多数类基线','tfidf_lr':'TF-IDF + LR','sbert_lr':'SBERT + LR','bert_base':'RoBERTa 基础版','bert_improved':'RoBERTa 组合改进'}
main=next(t for t in tables if {'Macro-P','Macro-R','Macro-F1'}.issubset({tx(c) for c in t.findall('w:tr',ns)[0].findall('w:tc',ns)}))
assert [tx(c) for c in main.findall('w:tr',ns)[0].findall('w:tc',ns)]==['模型','Accuracy','Macro-P','Macro-R','Macro-F1','备注'],'Table 3 header'
rows=[[tx(c) for c in row.findall('w:tc',ns)] for row in main.findall('w:tr',ns)[1:]]
assert len(rows)==6,('Table 3 rows',len(rows))
for (name,label),row in zip(list(model_labels.items())+[('transfer_finetuned','RoBERTa（QNLI 适配）')],rows):
 m=json.loads((run/'metrics'/f'metrics_{name}_test.json').read_text())
 assert row[0].endswith(label) and row[1:5]==[f'{m[k]:.4f}' for k in ['accuracy','macro_precision','macro_recall','macro_f1']] and row[5],('Report metric row',name,row)
assert rows[-1][0].startswith('迁移数据模型'),'Table 3 transfer row'
t2=next(t for t in tables if [tx(c) for c in t.findall('w:tr',ns)[0].findall('w:tc',ns)]==['模型','文本表示向量长度','文字最大长度','学习率','训练轮数','随机种子'])
t2rows=[[tx(c) for c in r.findall('w:tc',ns)] for r in t2.findall('w:tr',ns)[1:]]
assert len(t2rows)==5 and t2rows[-1][0].startswith('迁移模型') and all(r[5] for r in t2rows),('Table 2',t2rows)
best=max(model_labels,key=lambda n:metric(n)['macro_f1']);mb=metric(best)
t4=next(t for t in tables if [tx(c) for c in t.findall('w:tr',ns)[0].findall('w:tc',ns)]==['类别','样本数','Precision','Recall','F1'])
t4rows=[[tx(c) for c in r.findall('w:tc',ns)] for r in t4.findall('w:tr',ns)[1:]]
for lab,v in mb['per_class'].items():assert [lab,str(v['support']),f"{v['precision']:.4f}",f"{v['recall']:.4f}",f"{v['f1']:.4f}"] in t4rows,('Table 4 row',lab)
assert ['Macro Average',str(sum(v['support'] for v in mb['per_class'].values())),f"{mb['macro_precision']:.4f}",f"{mb['macro_recall']:.4f}",f"{mb['macro_f1']:.4f}"] in t4rows,'Table 4 macro row'
seeds=table_rows('三种子 Macro-F1 与总体标准差')
for n,label in [('bert_base','基础版'),('bert_improved','组合改进')]:
 m=json.loads((run/'metrics'/f'multiseed_{n}.json').read_text())
 expected=[label,*[f"{x['macro_f1']:.4f}" for x in m['runs']],f"{m['macro_f1_mean']:.4f} ± {m['macro_f1_std']:.4f}"]
 assert expected in seeds,('Multiseed report row',n)
ablations=table_rows('单项消融  全部为 seed42')
for n,label in [('bert_base','基础版'),('bert_abl_cw','仅类别权重'),('bert_abl_ht','仅头尾截断'),('bert_abl_aux','仅细粒度辅助'),('bert_improved','组合改进')]:
 m=metric(n);expected=[label,f"{m['macro_f1']:.4f}",f"{m['accuracy']:.4f}",str(m['meta']['best_epoch']),str(len(m['meta']['history']))]
 assert expected in ablations,('Ablation report row',n)
t7=table_by_caption['表 7  原任务与迁移任务对比']
assert [tx(c) for c in t7.findall('w:tr',ns)[0].findall('w:tc',ns)]==['实验设置','Accuracy','Macro-F1','主要结论'],'Table 7 header'
transfer=table_rows('表 7  原任务与迁移任务对比')
assert [r[0][:len(k)] for r,k in zip(transfer,['原方法基线','迁移数据基线','直接迁移','适配后训练'])]==['原方法基线','迁移数据基线','直接迁移','适配后训练'] and all(r[3] for r in transfer),('Table 7 rows',transfer)
for row,n in zip(transfer,['tfidf_lr','qnli_tfidf_lr','transfer_zeroshot','transfer_finetuned']):
 m=metric(n);assert row[1:3]==[f"{m['accuracy']:.4f}",f"{m['macro_f1']:.4f}"],('Transfer report row',n)
assert len(transfer)==4
timing=table_rows('神经模型实际训练与验证耗时')
assert len(timing)==10
ordered=[n+s for n in ['bert_base','bert_improved'] for s in ['','_seed2023','_seed20240101']]+['bert_abl_cw','bert_abl_ht','bert_abl_aux','transfer_finetuned']
for row,n in zip(timing,ordered):
 meta=metric(n)['meta']
 assert row[1:]==[str(meta['config']['seed']),f"{meta['train_seconds']/60:.1f}",f"{meta['best_val_macro_f1']:.4f}",f"{meta['best_epoch']} / {len(meta['history'])}"],('Timing report row',n)
with (run/'predictions/manual_reviewed_errors.csv').open() as f:cases=list(csv.DictReader(f))
case_table=next(t for t in tables if '问题与回答摘录' in tx(t))
case_rows=case_table.findall('w:tr',ns)[1:]
assert len(case_rows)==len(cases)>=10,'Case count'
for r,c in zip(case_rows,cases):
 assert tx(r).startswith('test:'+c['idx']),('Case identity',c['idx'])
 assert c['text_a'] in tx(r),('Case question',c['idx'])
 assert c['excerpt'] in tx(r),('Case quote',c['idx'])
 short={'Clear Reply':'明确回答','Ambivalent Reply':'模糊回答','Clear Non-Reply':'明确不回答'}
 assert tx(r.findall('w:tc',ns)[2])==short[c['gold']]+'↓'+short[c['pred']],('Case labels',c['idx'])
rp_file=run/'final_audit/reproduction.json'
repro_rows=0
if rp_file.exists():
 rp=json.loads(rp_file.read_text());assert rp['passed'],'Reproduction not passed'
 t8=table_rows('表 8  报告运行与从头复现运行对照')
 for row,x in zip(t8,rp['rows']):
  assert row==[x['label'],f"{x['report']:.4f}",f"{x['repro']:.4f}",f"{x['diff']:+.4f}",'完全相同' if x['predictions_identical'] else '不同'],('Table 8 row',x['model'])
 assert len(t8)==len(rp['rows']);repro_rows=len(t8)
assert '注：1、报告内的项目或内容设置，可根据实际情况加以调整和补充。' in pars,'Template note 1'
assert any('2、教师批改学生实验报告时间应在学生提交实验报告时间后10日内。' in p for p in pars),'Template note 2'
teacher=tx(tables[-1])
assert '指导教师批阅意见' in teacher and '指导教师签字' in teacher
assert not re.search(r'20\d{2}|[0-9]+分',teacher),'Teacher fields unexpectedly filled'
v=json.loads((run/'metrics/verification.json').read_text());assert v['passed']
result={'passed':True,'docx_sha256':hashlib.sha256(doc.read_bytes()).hexdigest(),
        'macro_rationale_chinese_chars':macro,'conclusion_chinese_chars':conclusion,
        'figures':len(captions),'case_count':len(cases),'model_rows_checked':len(model_labels),
        'multiseed_rows_checked':len(seeds),'ablation_rows_checked':len(ablations),
        'transfer_rows_checked':len(transfer),'timing_rows_checked':len(timing),
        'table2_rows_checked':len(t2rows),'table3_rows_checked':len(rows),'table4_rows_checked':len(t4rows),
        'reproduction_rows_checked':repro_rows,
        'visual_review_required':True}
(run/'metrics/report_content_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps(result,ensure_ascii=False,indent=2))
