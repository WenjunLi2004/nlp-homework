"""回归检查：验证集独有词不得进入 TF-IDF 词表；选参不得读取 test。"""
import os,tempfile,sys
from pathlib import Path
os.environ['NLP_OUTPUT_DIR']=tempfile.mkdtemp(prefix='nlp-isolation-')
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'src'))
import pandas as pd
from adapters import get_spec
from selection import validation_search
from model_tfidf import build, SEP
from data import joined_text
spec=get_spec('qevasion')
train=pd.DataFrame([dict(text_a='training question',text_b='traininganswer '+w,label_id=i)
                    for i,w in enumerate(['apple','banana','cherry']) for _ in range(5)])
val=pd.DataFrame([dict(text_a='validationexclusive',text_b='sentineltoken '+w,label_id=i)
                  for i,w in enumerate(['apple','banana','cherry']) for _ in range(2)])
class Splits(dict):
    def __getitem__(self,key):
        assert key!='test','Selection accessed test'
        return super().__getitem__(key)
seen=[]
def fit(cfg,tr,va):
    assert tr is train and va is val
    model=build(cfg).fit(joined_text(tr,SEP),tr.label_id)
    assert 'validationexclusive' not in model['tfidf'].vocabulary_
    assert 'sentineltoken' not in model['tfidf'].vocabulary_
    seen.append(len(tr));return model.predict(joined_text(va,SEP))
grid=[dict(ngram_range=(1,1),class_weight=None,C=.5),dict(ngram_range=(1,2),class_weight='balanced',C=1.)]
trials,mode=validation_search(fit,grid,Splits(train=train,val=val),spec)
assert seen==[15,15] and len(trials)==2
print('PASS: no validation vocabulary leakage; no test access; all candidates use same train/val')
