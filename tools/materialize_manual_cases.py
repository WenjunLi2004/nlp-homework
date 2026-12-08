from pathlib import Path
import json,sys,hashlib
import pandas as pd
root=Path(__file__).resolve().parent.parent
run=Path(sys.argv[1]).resolve()
p=pd.read_csv(run/'predictions/predictions_bert_base.csv')
notes=json.loads((root/'report/manual_case_notes.json').read_text())
rows=[];excluded=[];changed_prediction=[]
for n in notes:
 r=p.iloc[n['idx']]
 assert hashlib.sha256(r.text_a.encode()).hexdigest()==n['question_sha256'],'Reviewed question changed'
 assert hashlib.sha256(r.text_b.encode()).hexdigest()==n['answer_sha256'],'Reviewed answer changed'
 assert r.gold==n['reviewed_gold'],'Reviewed gold label changed'
 assert n['excerpt'] in r.text_b,(n['idx'],'excerpt not verbatim')
 if r.gold_id==r.pred_id:
  excluded.append(n['idx']);continue
 if r.pred!=n['reviewed_pred']:
  changed_prediction.append(n['idx']);continue
 rows.append(dict(**n,sample_id=r.sample_id,text_a=r.text_a,text_b=r.text_b,gold=r.gold,pred=r.pred,
                  model='bert_base',seed=42,confidence=float(r.filter(like='p_').max()),
                  gold_changed=False,reviewer='Codex full-text review; Claude final audit 2026-09-28'))
assert len(rows)>=10,f'Only {len(rows)} reviewed cases remain misclassified; manually review more.'
available=len(rows);rows=rows[:12]
pd.DataFrame(rows).to_csv(run/'predictions/manual_reviewed_errors.csv',index=False)
(run/'metrics/manual_review_summary.json').write_text(json.dumps(dict(case_count=len(rows),available_reviewed_errors=available,excluded_now_correct=excluded,excluded_prediction_changed=changed_prediction,selection='First 12 still-misclassified cases with reviewed prediction unchanged, in reviewed notes order',notes_source='report/manual_case_notes.json',gold_labels_modified=False),ensure_ascii=False,indent=2))
print('Manual case verification passed:',len(rows),'cases; excluded as now correct:',excluded)
