"""Run a missing ablation with the unchanged original configuration, or rebuild its summary."""
from pathlib import Path
import copy,json,sys
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'src'))
from common import CACHE_DIR,METRIC_DIR,dump_json,pick_device
from data import load_task
from model_bert import train_one
from run_finetune import ABLATIONS,SEEDS,make_configs

stage=sys.argv[1]
if stage in ABLATIONS:
    splits,spec,_=load_task('qevasion')
    base,_=make_configs(False)
    cfg=copy.deepcopy(base)
    for key,value in ABLATIONS[stage].items():setattr(cfg,key,value)
    # Persist the auxiliary-only ablation for later two-head diagnostics without retraining.
    checkpoint=CACHE_DIR/'bert_abl_aux_qevasion.pt' if stage=='bert_abl_aux' else None
    train_one(splits,spec,cfg,stage,save_state_path=checkpoint)
elif stage=='finetune_summary':
    load=lambda name:json.loads((METRIC_DIR/(name+'.json')).read_text())
    ablations={}
    for name,flags in ABLATIONS.items():
        m=load('metrics_'+name+'_test');meta=m['meta']
        ablations[name]={k:m[k] for k in ['macro_f1','accuracy']}
        ablations[name].update(best_epoch=meta['best_epoch'],train_seconds=meta['train_seconds'],flags=flags)
    dump_json(dict(preset='default',device=pick_device(),seeds=list(SEEDS),
                   base=load('multiseed_bert_base'),improved=load('multiseed_bert_improved'),
                   ablation=ablations),METRIC_DIR/'finetune_summary.json')
else:raise SystemExit('Unknown stage: '+stage)
