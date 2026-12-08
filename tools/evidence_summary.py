"""从实际保存的文件生成简短证据文本；内容为文件核验输出。"""
from pathlib import Path
import json,sys,datetime
r=Path(sys.argv[1]).resolve()
print('NLP lab verification output')
print('Generated:', datetime.datetime.now().astimezone().isoformat())
print('Run:',r.name)
d=json.loads((r/'cache/data_report_qevasion.json').read_text())
print('Dataset: ailsntua/QEvasion @',d['revision'])
print('Field map: question -> text_a; interview_answer -> text_b')
print('Labels: Clear Reply / Ambivalent Reply / Clear Non-Reply')
print('Train / validation / test:', ' / '.join(str(d['final_sizes'][s]) for s in ['train','val','test']))
print('Train-validation interview overlap:',d['group_leakage_check']['train∩val'])
print('Train-test identical question-answer pairs:',d['group_leakage_check']['train∩test(问答对)'])
print('Test manifest SHA256:',d['split_sha256']['test'])
print('Missing question / answer / clarity:',*[d['raw_schema']['test']['fields'][s]['missing_count'] for s in ['question','interview_answer','clarity_label']])
print('Missing president / title / evasion:',*[d['raw_schema']['test']['fields'][s]['missing_count'] for s in ['president','title','evasion_label']])
print('\nModel                         Macro-F1    Accuracy    Fit rows')
for n in ['tfidf_lr','sbert_lr','bert_base','bert_improved','transfer_zeroshot','transfer_finetuned']:
 p=r/'metrics'/f'metrics_{n}_test.json'
 if p.exists():
  m=json.loads(p.read_text());print(f"{n:28}  {m['macro_f1']:.6f}    {m['accuracy']:.6f}    {m.get('meta',{}).get('fit_rows','n/a')}")
v=r/'metrics/verification.json'
if v.exists():
 d=json.loads(v.read_text()); print('\nSaved prediction consistency:', 'PASSED' if d['passed'] else 'FAILED')
 print('Validated models / prediction rows:',d['models'],'/',d['prediction_rows'])
 print('Finished:',d['full_run_finished'])
else:
 print('\nSaved prediction consistency: PENDING')
