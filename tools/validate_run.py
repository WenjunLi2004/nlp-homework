"""核验完整实验产物；任何缺失、指标不符、概率错误或划分变化均返回非零。"""
from pathlib import Path
import argparse, hashlib, json, sys, zipfile
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'src'))
from evaluate import compute_metrics

def validate(out, partial=False):
    expected=['majority','tfidf_lr','sbert_lr','bert_base','bert_base_seed2023','bert_base_seed20240101',
              'bert_improved','bert_improved_seed2023','bert_improved_seed20240101',
              'bert_abl_cw','bert_abl_ht','bert_abl_aux','qnli_majority','qnli_tfidf_lr',
              'transfer_zeroshot','transfer_finetuned']
    reports={t:json.loads((out/'cache'/f'data_report_{t}.json').read_text()) for t in ['qevasion','qnli']}
    manifests={t:json.loads((out/'cache'/f'split_manifest_{t}.json').read_text()) for t in reports}
    for t,m in manifests.items():
        for split,rows in m.items():
            digest=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
            assert digest==reports[t]['split_sha256'][split], (t,split,'split hash')
        assert not ({r['sample_id'] for r in m['train']} & {r['sample_id'] for r in m['val']})
        assert not ({r['sample_id'] for r in m['train']+m['val']} & {r['sample_id'] for r in m['test']})
    checked=[]
    for n in expected:
        if partial and not (out/'metrics'/f'metrics_{n}_test.json').exists() and not (out/'predictions'/f'predictions_{n}.csv').exists():
            continue
        task='qnli' if n.startswith(('qnli_','transfer_')) else 'qevasion'
        m=json.loads((out/'metrics'/f'metrics_{n}_test.json').read_text())
        p=pd.read_csv(out/'predictions'/f'predictions_{n}.csv')
        labels=reports[task]['labels']; ids=[r['sample_id'] for r in manifests[task]['test']]
        assert len(p)==308 and p.sample_id.tolist()==ids, (n,'test identities')
        text_hashes=[hashlib.sha256(json.dumps([r.text_a,r.text_b],ensure_ascii=False).encode()).hexdigest()
                     for r in p.itertuples()]
        assert text_hashes==[r['pair_sha256'] for r in manifests[task]['test']],(n,'test text')
        assert p.gold_id.tolist()==[r['label_id'] for r in manifests[task]['test']],(n,'gold')
        assert p.gold.tolist()==[labels[i] for i in p.gold_id], (n,'label mapping')
        assert p.pred.tolist()==[labels[i] for i in p.pred_id],(n,'prediction mapping')
        probs=p[['p_'+label.replace(' ','_') for label in labels]].to_numpy()
        assert np.isfinite(probs).all() and (probs>=0).all() and (probs<=1).all(), (n,'probability range')
        assert np.allclose(probs.sum(1),1,atol=1e-6), (n,'probability sum')
        assert np.array_equal(probs.argmax(1),p.pred_id), (n,'probability argmax')
        actual=compute_metrics(p.gold_id,p.pred_id,labels)
        for k in ['accuracy','macro_precision','macro_recall','macro_f1','weighted_f1']:
            assert abs(actual[k]-m[k])<1e-10, (n,k)
        assert actual['confusion_matrix']==m['confusion_matrix'],(n,'confusion')
        for label in labels:
            for key in ['precision','recall','f1','support']:
                assert abs(actual['per_class'][label][key]-m['per_class'][label][key])<1e-10,(n,label,key)
        if n not in ('majority','qnli_majority','transfer_zeroshot'):
            assert m['meta']['fit_rows']==reports[task]['final_sizes']['train'],(n,'train rows')
            assert m['meta']['validation_rows']==reports[task]['final_sizes']['val'],(n,'val rows')
            assert m['meta']['selection_protocol']=='fixed_train_val_macro_f1',(n,'selection')
        checked.append(dict(model=n,rows=len(p),macro_f1=m['macro_f1']))
    for name in ['bert_base','bert_improved']:
        m=json.loads((out/'metrics'/f'multiseed_{name}.json').read_text())
        assert [r['seed'] for r in m['runs']]==[42,2023,20240101],(name,'seed order')
        individuals=[json.loads((out/'metrics'/f'metrics_{name+s}_test.json').read_text())
                     for s in ['','_seed2023','_seed20240101']]
        for key in ['macro_f1','accuracy']:
            scores=[v[key] for v in individuals]
            assert all(abs(a-b[key])<1e-10 for a,b in zip(scores,m['runs'])),(name,key,'run records')
            assert round(float(np.mean(scores)),4)==m[key+'_mean'],(name,key,'mean')
            assert round(float(np.std(scores)),4)==m[key+'_std'],(name,key,'std')
    status=json.loads((out/'run_status.json').read_text())
    if partial:
        changed=[n for n,h in status['source_sha256'].items() if hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h]
        assert not changed,('Source changed before resume',changed)
        result=dict(passed=True,scope='available_artifacts_only',pipeline_complete=False,
                    models=len(checked),prediction_rows=sum(x['rows'] for x in checked),checks=checked)
        (out/'metrics'/'partial_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print(json.dumps(result,ensure_ascii=False,indent=2));return
    assert status['status'] in ('completed','completed_resumed') and status['exit_code']==0, 'full pipeline incomplete'
    assert status['clean_experiment_cache'] is True and not status['source_changed_during_run']
    if (out/'source_snapshot.zip').exists():
        with zipfile.ZipFile(out/'source_snapshot.zip') as snapshot:
            for name,digest in status['source_sha256'].items():
                assert hashlib.sha256(snapshot.read(name)).hexdigest()==digest,('Source snapshot',name)
    resumed=status['status']=='completed_resumed'
    if resumed:
        assert status['initial_attempt_completed'] is False
        recovery=json.loads((out/'resume_execution.json').read_text())
        required={'bert_abl_cw','bert_abl_ht','bert_abl_aux','finetune_summary','transfer','error_analysis','summarize'}
        assert required.issubset({x['stage'] for x in recovery['stages'] if x['exit_code']==0}), 'Resume stages incomplete'
        for name,digest in recovery['preserved_artifacts_sha256'].items():
            assert hashlib.sha256((out/name).read_bytes()).hexdigest()==digest,('Changed preserved result',name)
    result=dict(passed=True,models=len(checked),prediction_rows=sum(x['rows'] for x in checked),
                checks=checked,full_run_started=status['started_at'],full_run_finished=status['finished_at'],
                elapsed_seconds=status['elapsed_seconds'],bitwise_repeatability_tested=False,
                execution_mode='interrupted_then_resumed' if resumed else 'uninterrupted',
                uninterrupted_full_run_verified=not resumed)
    (out/'metrics'/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('output');ap.add_argument('--partial',action='store_true');a=ap.parse_args()
    validate(Path(a.output).resolve(),a.partial)
