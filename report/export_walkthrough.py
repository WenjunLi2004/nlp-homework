"""从最终 DOCX 生成带左侧目录的自包含说明页，防止两份正文不一致。"""
from pathlib import Path
import argparse,html,re,base64,json,hashlib
from docx import Document
from docx.oxml.ns import qn
ap=argparse.ArgumentParser();ap.add_argument('docx');ap.add_argument('html');ap.add_argument('--run',required=True);a=ap.parse_args()
p=Path(a.docx);d=Document(p);run=Path(a.run);v=json.loads((run/'metrics/verification.json').read_text());assert v['passed']
esc=html.escape;parts=[];nav=[];section=0;body_started=False
images={rId:rel.target_part for rId,rel in d.part.rels.items() if '/image' in rel.reltype}
def inline(e):
 out=[]
 for x in e.iter():
  if x.tag==qn('w:t'):out.append(esc(x.text or ''))
  elif x.tag==qn('w:br'):out.append('<br>')
  elif x.tag==qn('a:blip'):
   rel=x.get(qn('r:embed'))
   if rel in images:
    part=images[rel];out.append('<img loading="lazy" src="data:'+part.content_type+';base64,'+base64.b64encode(part.blob).decode()+'" alt="实验图表">')
 return ''.join(out)
for el in d.element.body:
 if el.tag==qn('w:p'):
  text=inline(el)
  if not text.strip():continue
  pp=el.find(qn('w:pPr'));style=pp.find(qn('w:pStyle')) if pp is not None else None
  sid=style.get(qn('w:val')) if style is not None else ''
  if sid=='Heading1':body_started=True
  if not body_started:continue
  if sid in ['Heading1','Heading2']:
   section+=1;ident='section-'+str(section);label=''.join(el.itertext())
   label=''.join(x.text or '' for x in el.iter(qn('w:t')))
   tag='h2' if sid=='Heading1' else 'h3';parts.append(f'<{tag} id="{ident}">{text}</{tag}>');nav.append(f'<a class="level-{tag}" href="#{ident}">{esc(label)}</a>')
  else:parts.append('<p>'+text+'</p>')
 elif el.tag==qn('w:tbl'):
  if not body_started:continue
  if '指导教师批阅意见' in ''.join(x.text or '' for x in el.iter(qn('w:t'))):break
  rows=[]
  for i,tr in enumerate(el.findall(qn('w:tr'))):
   cells=[]
   for tc in tr.findall(qn('w:tc')):
    content='<br>'.join(inline(p) for p in tc.findall(qn('w:p')))
    cells.append('<'+('th' if i==0 else 'td')+'>'+content+'</'+('th' if i==0 else 'td')+'>')
   rows.append('<tr>'+''.join(cells)+'</tr>')
  parts.append('<div class="table-scroll"><table>'+''.join(rows)+'</table></div>')
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>自然语言处理实验报告与复现说明</title><style>
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;color:#1f2933;background:#f4f6f8;font:16px/1.9 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}aside{position:fixed;inset:0 auto 0 0;width:265px;overflow:auto;background:#fff;border-right:1px solid #dce1e5;padding:28px 20px}aside b{font-size:19px}aside a{display:block;color:#36566e;text-decoration:none;font-size:14px;line-height:1.6;margin:10px 0}aside .level-h3{padding-left:12px;color:#667582;font-size:13px}main{max-width:1110px;margin-left:265px;padding:45px 50px}article{background:white;padding:38px;border:1px solid #e0e5e9;border-radius:12px}h1{font-size:30px;line-height:1.4;margin:0 0 12px}h2{font-size:24px;margin-top:44px;scroll-margin-top:24px}h3{font-size:19px;margin-top:30px;scroll-margin-top:24px}p{overflow-wrap:anywhere}img{max-width:100%;height:auto;display:block;margin:22px auto}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.7}th,td{border:1px solid #d4dce2;padding:9px;vertical-align:top;min-width:65px;overflow-wrap:anywhere}th{background:#edf2f5;text-align:left}.table-scroll{overflow:auto;margin:22px 0}.status{color:#347254;background:#edf7ef;padding:12px 16px;border-radius:6px;font-size:14px}.meta{font-size:14px;color:#697782}@media(max-width:900px){aside{position:static;width:auto;max-height:280px}main{margin:0;padding:20px}article{padding:22px}table{min-width:650px}.table-scroll:before{content:"表格可左右滑动查看";display:block;position:sticky;left:0;color:#697782;font-size:13px;margin-bottom:8px}}@media print{aside{display:none}main{margin:0;padding:0}article{border:0;padding:0}}
</style><aside><b>自然语言处理实验</b><p class="meta">李文俊 · 2023150001</p>NAV</aside><main><h1>对话问答回避检测与跨场景迁移分析</h1><p class="meta">与最终 Word 报告同源生成 · 固定训练与验证划分</p><div class="status">预测文件一致性核验通过：MODELS 个模型 / ROWS 行预测。记录完成于 FINISHED。</div><article>BODY</article></main></html>'''
assert section>=8 and len(parts)>30,'Missing report body or navigation headings'
page=page.replace('NAV',''.join(nav)).replace('MODELS',str(v['models'])).replace('ROWS',str(v['prediction_rows'])).replace('FINISHED',esc(v['full_run_finished'])).replace('BODY',''.join(parts))
page=page.replace('<meta charset="utf-8">','<meta charset="utf-8"><meta name="source-docx-sha256" content="'+hashlib.sha256(p.read_bytes()).hexdigest()+'">')
Path(a.html).write_text(page);print(a.html)
