"""从本次运行数据生成适合报告宽度的图；不改训练或评价结果。"""
from pathlib import Path
import argparse,os,sys,json
import pandas as pd
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('run');args=ap.parse_args();run=Path(args.run).resolve()
os.environ['NLP_OUTPUT_DIR']=str(run);sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'src'))
from common import setup_matplotlib
from data import load_task
plt=setup_matplotlib();plt.rcParams.update({'font.size':12,'axes.titlesize':12,'axes.labelsize':11,'xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':10})
import seaborn as sns
out=run/'report_figures';out.mkdir(exist_ok=True)
splits,spec,rep=load_task('qevasion',write_report=False);pool=pd.concat([splits['train'],splits['val']])
labels=spec.labels;cn=['明确回答','模糊回答','明确不回答'];colors=['#377DA3','#BD6B2B','#2D8A73']
def save(fig,name):fig.tight_layout();fig.savefig(out/name,dpi=220);plt.close(fig)
fig,ax=plt.subplots(2,1,figsize=(6.5,5.0),gridspec_kw={'height_ratios':[1,1.35]})
x=np.arange(3)
for i,s in enumerate(['train','val','test']):
 vals=[int((splits[s].label==l).sum()) for l in labels];bars=ax[0].bar(x+(i-1)*.25,vals,.24,label=s,color=colors[i]);ax[0].bar_label(bars,fontsize=9,padding=2)
ax[0].set_xticks(x,cn);ax[0].set_ylabel('样本数');ax[0].set_title('固定划分的三类回答标签');ax[0].legend();ax[0].set_ylim(0,1850)
ev=pool.evasion_label.value_counts();zh={'Explicit':'显性回答','Dodging':'回避','Implicit':'隐性回答','Deflection':'转向其他对象','General':'泛泛而谈','Declining to answer':'拒绝回答','Claims ignorance':'声称不知情','Clarification':'请求澄清','Partial/half-answer':'部分回答'}
bars=ax[1].barh([zh[v] for v in ev.index],ev.values,color='#6490B3');ax[1].bar_label(bars,padding=3,fontsize=10);ax[1].invert_yaxis();ax[1].grid(axis='y',visible=False);ax[1].set_xlim(0,1170);ax[1].set_xlabel('样本数');ax[1].set_title('开发数据 train + val 的九类标签  n=3356')
save(fig,'fig_label_distribution_qevasion.png')
fig,ax=plt.subplots(2,2,figsize=(6.5,5.8))
a=pool.text_a.str.split().map(len);b=pool.text_b.str.split().map(len)
for axis,v,title in [(ax[0,0],a,'问题长度'),(ax[0,1],b,'完整回答长度')]:
 axis.hist(v,bins=28,color='#6B97B9');axis.set_title(title);axis.set_xlabel('空白分隔词数');axis.set_ylabel('样本数')
d=pool.assign(类别=pool.label.map(dict(zip(labels,cn))),问题词数=a,回答词数=b)
for axis,col,title in [(ax[1,0],'问题词数','问题长度按类别'),(ax[1,1],'回答词数','回答长度按类别')]:
 sns.boxplot(data=d,x='类别',y=col,order=cn,ax=axis,showfliers=False,color='#93B2C9');axis.set_title(title);axis.set_xlabel('');axis.set_xticks(range(3),['明确\n回答','模糊\n回答','明确\n不回答']);axis.set_ylabel('词数')
save(fig,'fig_length_distribution_qevasion.png')
fig,ax=plt.subplots(2,1,figsize=(6.5,5.6))
v=pool.president.value_counts();bars=ax[0].barh(v.index,v.values,color='#58A389');ax[0].bar_label(bars,padding=4);ax[0].invert_yaxis();ax[0].grid(axis='y',visible=False);ax[0].set_xlim(0,1500);ax[0].set_title('开发数据的发言人分布  n=3356');ax[0].set_xlabel('样本数')
g=pool.groupby('group').size();ax[1].hist(g,bins=24,color='#D6A85C');ax[1].set_xlabel('每个采访的样本数');ax[1].set_ylabel('采访数');ax[1].set_title('采访 url 的样本量分布  287 个采访')
save(fig,'fig_group_distribution_qevasion.png')
# 保存原始分组构成，使长度效应与标签分布能同时核验。
t=splits['test'].copy();t['长度区间']=pd.cut(t.text_b.str.split().map(len),bins=[0,50,150,300,np.inf],labels=['≤50','51–150','151–300','>300'])
pd.crosstab(t['长度区间'],t.label).reindex(columns=labels).to_csv(run/'metrics/length_group_class_counts.csv')
print('Generated readable report figures:',out)
