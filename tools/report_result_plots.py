"""仅读取本次实际指标与分组 CSV，绘制报告可读字号的结果图。"""
from pathlib import Path
import sys,os,json
import pandas as pd
import numpy as np
run=Path(sys.argv[1]).resolve();os.environ['NLP_OUTPUT_DIR']=str(run)
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'src'))
from common import setup_matplotlib
plt=setup_matplotlib();plt.rcParams.update({'font.size':11,'axes.titlesize':12,'axes.labelsize':11,'xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':9})
import seaborn as sns
out=run/'report_figures';out.mkdir(exist_ok=True)
cn={'majority':'多数类','tfidf_lr':'TF-IDF','sbert_lr':'SBERT','bert_base':'基础微调','bert_improved':'组合改进'}
model_colors={'多数类':'#66C2A5','TF-IDF':'#FC8D62','SBERT':'#8DA0CB','基础微调':'#E78AC3','组合改进':'#A6D854'}
labels=['Clear Reply','Ambivalent Reply','Clear Non-Reply'];lc=['明确回答','模糊回答','明确不回答']
ms={n:json.loads((run/'metrics'/f'metrics_{n}_test.json').read_text()) for n in cn}
def save(f,n):f.tight_layout();f.savefig(out/n,dpi=220);plt.close(f)
f,ax=plt.subplots(2,1,figsize=(6.5,6.6))
d=pd.DataFrame([{'模型':cn[n],'指标':key,'数值':m[k]} for n,m in ms.items() for k,key in [('accuracy','Accuracy'),('macro_f1','Macro-F1')]])
sns.barplot(data=d,x='模型',y='数值',hue='指标',ax=ax[0],palette=['#83AFCC','#356E93'])
for c in ax[0].containers:ax[0].bar_label(c,fmt='%.3f',fontsize=9,padding=2)
ax[0].set_ylim(0,1);ax[0].set_xlabel('');ax[0].set_title('官方测试集总体表现  n=308')
d=pd.DataFrame([{'模型':cn[n],'类别':lc[i],'F1':m['per_class'][label]['f1']} for n,m in ms.items() for i,label in enumerate(labels)])
sns.barplot(data=d,x='类别',y='F1',hue='模型',ax=ax[1],palette=model_colors);ax[1].set_ylim(0,1);ax[1].set_xlabel('');ax[1].legend(ncols=3,loc='upper center');ax[1].set_title('三类回答的 F1')
save(f,'fig_model_comparison.png')
for n in [*cn,'transfer_finetuned']:
 if n=='majority':continue
 m=json.loads((run/'metrics'/f'metrics_{n}_test.json').read_text());cm=np.array(m['confusion_matrix']);row=cm/cm.sum(1,keepdims=True);tick=lc if len(cm)==3 else ['包含答案','不包含答案']
 f,ax=plt.subplots(1,2,figsize=(6.5,3.4));
 for a,data,fmt,title in [(ax[0],cm,'d','绝对计数'),(ax[1],row,'.2f','按真实类别归一化')]:
  sns.heatmap(data,annot=True,fmt=fmt,cmap='Blues',cbar=False,xticklabels=tick,yticklabels=tick,ax=a,annot_kws={'size':12});a.set_title(title);a.set_xlabel('预测类别');a.set_ylabel('真实类别');a.tick_params(axis='x',rotation=22);a.tick_params(axis='y',rotation=0)
 save(f,f'fig_cm_{n}.png')
for file,name,xx in [('error_by_length.csv','fig_error_by_length.png','长度区间'),('leakage_split.csv','fig_leakage_split.png','模型'),('error_by_president.csv','fig_error_by_president.png','发言人')]:
 d=pd.read_csv(run/'metrics'/file);d['模型']=d['模型'].replace({'TF-IDF + LR':'TF-IDF','句向量 + LR':'SBERT','RoBERTa 基础微调':'基础微调','RoBERTa 改进微调':'组合改进'})
 if xx=='长度区间':
  f,ax=plt.subplots(2,1,figsize=(6.5,6.1))
  for a,key in zip(ax,['Accuracy','Macro-F1']):
   sns.barplot(data=d,x=xx,y=key,hue='模型',ax=a,palette=model_colors);a.set_ylim(0,1);a.set_title('按回答词数分层的 '+key);a.set_xlabel('');a.legend(ncols=4,loc='upper center')
 elif xx=='模型':
  d['测试子集']=d['测试子集'].replace({'训练时见过该场记者会':'实际 train 中出现','完全未见过':'实际 train 中未出现'})
  f,ax=plt.subplots(figsize=(6.5,4));sns.barplot(data=d,x=xx,y='Macro-F1',hue='测试子集',ax=ax,palette=['#BD8963','#668FAF']);ax.set_ylim(0,1);ax.set_xlabel('');ax.set_title('按采访 url 是否在实际 train 中出现分组');ax.legend(loc='upper center',ncols=2)
 else:
  f,ax=plt.subplots(figsize=(6.5,4.2));sns.barplot(data=d,x=xx,y='Macro-F1',hue='模型',ax=ax,palette=model_colors);ax.set_ylim(0,1);ax.set_xlabel('');ax.set_xticks(range(len(d[xx].unique())),[v.replace(' ','\n',1) for v in d[xx].unique()]);ax.set_title('发言人分组的探索性非嵌套 OOF')
 save(f,name)
print('Result figures generated from current metrics:',out)
