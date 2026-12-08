from pathlib import Path
import json
import pandas as pd

def f(v):return f'{v:.4f}'

def append_results(r,run,load,metric,rep,qnli,CN,SHORT):
 fig=run/'figures';metrics={n:metric(n) for n in CN};best=max(metrics,key=lambda n:metrics[n]['macro_f1'])
 b=metrics['bert_base'];im=metrics['bert_improved'];bs=load('multiseed_bert_base');ims=load('multiseed_bert_improved')
 tmeta=metrics['tfidf_lr']['meta'];smeta=metrics['sbert_lr']['meta'];qm=metric('transfer_finetuned')['meta']
 tcfg=tmeta['config'];scfg=smeta['config']
 ng='unigram+bigram' if '2' in str(tcfg['ngram_range']) else 'unigram'
 rep_name={'pair':'[u,v,|u−v|,u·v]','concat':'[u,v]','joint':'拼接文本整体编码'}.get(scfg['variant'],scfg['variant'])
 r.table('表 2  训练配置记录',['模型','文本表示向量长度','文字最大长度','学习率','训练轮数','随机种子'],[
 ['TF-IDF + LR',f"{tmeta['vector_dim']}（稀疏）",'不截断','—（lbfgs 求解）','—（迭代上限 2000）','42'],
 ['预训练表示\nSBERT + LR',f"{smeta['feature_dim']}（{smeta['feature_dim']//768}×768）",'384 token','—（lbfgs 求解）','—（迭代上限 3000）','42'],
 ['预训练模型\nRoBERTa 基础版','768','256 token\nlongest_first','2×10⁻⁵',f"最多 4；seed42 最佳 {b['meta']['best_epoch']} / 实际 {len(b['meta']['history'])}",'42 / 2023 / 20240101'],
 ['预训练模型+改进\nRoBERTa 组合改进','768','256 token；问题≤64，回答头尾 3:1','2×10⁻⁵',f"最多 4；seed42 最佳 {im['meta']['best_epoch']} / 实际 {len(im['meta']['history'])}",'42 / 2023 / 20240101'],
 ['迁移模型\nRoBERTa（QNLI 适配）','768','256 token；回答头尾截断','2×10⁻⁵',f"最多 4；最佳 {qm['best_epoch']} / 实际 {len(qm['history'])}",'42'],
 ],[3.0,2.2,2.7,1.8,2.9,1.8])
 r.p(f"表 2 按任务书格式记录。TF-IDF 与 SBERT 的分类器是逻辑回归，用 lbfgs 求解凸优化问题，没有学习率和训练轮数，表中以迭代上限代替；随机种子只固定 LR 的随机状态。在固定验证集上选定的配置为：TF-IDF 使用 {ng}、class_weight={tcfg['class_weight']}、C={tcfg['C']}；SBERT 使用 {rep_name} 表示、class_weight={scfg['class_weight']}、C={scfg['C']}。三个 RoBERTa 模型均用 AdamW，批大小 16。")
 tf=load('search_tfidf_lr');best_uni=max((v for v in tf['trials'] if v['ngram_range']==[1,1]),key=lambda v:v['val_macro_f1']);best_bi=max((v for v in tf['trials'] if v['ngram_range']==[1,2]),key=lambda v:v['val_macro_f1'])
 r.p(f"在相同验证集上，unigram 的最佳 Macro-F1 为 {f(best_uni['val_macro_f1'])}，unigram+bigram 为 {f(best_bi['val_macro_f1'])}；该比较以验证得分选定最终设置，不根据测试成绩挑选 n-gram。SBERT 最佳验证分数为 {f(metrics['sbert_lr']['meta']['val_macro_f1'])}。12 项 TF-IDF 和 18 项 SBERT 网格结果完整保存在 search_*.json/csv。")
 tfmeta=metrics['tfidf_lr']['meta'];sbmeta=metrics['sbert_lr']['meta']
 r.p(f"实际计时中，TF-IDF 的 12 项验证搜索耗时 {tfmeta['search_seconds']:.2f} 秒，所选配置重新拟合耗时 {tfmeta['fit_seconds']:.2f} 秒；SBERT 编码耗时 {sbmeta['encode_seconds']:.2f} 秒，18 项验证搜索耗时 {sbmeta['search_seconds']:.2f} 秒。两者计时范围不同，不直接作为端到端速度排名。神经模型的计时范围是训练循环及每轮验证，不包含模型下载、初始化与最终测试；各次运行处于本机不同负载条件，耗时用于记录复现成本。")
 timing=[]
 for prefix,label in [('bert_base','基础版'),('bert_improved','组合改进')]:
  for suffix,seed in [('',42),('_seed2023',2023),('_seed20240101',20240101)]:
   meta=metric(prefix+suffix)['meta']
   timing.append([label,str(seed),f"{meta['train_seconds']/60:.1f}",f(meta['best_val_macro_f1']),f"{meta['best_epoch']} / {len(meta['history'])}"])
 for name,label in [('bert_abl_cw','仅类别权重'),('bert_abl_ht','仅头尾截断'),('bert_abl_aux','仅细粒度辅助'),('transfer_finetuned','QNLI 适配')]:
  meta=metric(name)['meta'];timing.append([label,'42',f"{meta['train_seconds']/60:.1f}",f(meta['best_val_macro_f1']),f"{meta['best_epoch']} / {len(meta['history'])}"])
 r.table('神经模型实际训练与验证耗时',['设置','种子','耗时 分钟','最佳验证 F1','最佳 / 实际轮次'],timing,[3.5,2.1,2.7,3,3.1])
 hist=b['meta']['history']
 r.table('基础版 seed42 的逐轮训练日志',['轮次','训练损失','验证 Macro-F1','验证 Accuracy','累计秒数'],[[h['epoch'],f(h['train_loss']),f(h['val_macro_f1']),f(h['val_accuracy']),h['elapsed_s']] for h in hist],[1.3,3,3.6,3.4,3.1])
 r.p(f"训练损失从第 1 轮的 {f(hist[0]['train_loss'])} 变为最后一轮的 {f(hist[-1]['train_loss'])}；最终用于测试的是第 {b['meta']['best_epoch']} 轮，而非按训练损失或测试分数选择的轮次。表中数值直接来自保存的 history 字段，各模型完整日志在 logs/bert.log 和 resume_run.log 中。")
 r.h('数据处理分析')
 r.h('一 总体性能与类别级评估',2)
 label3={'majority':'多数类基线','tfidf_lr':'TF-IDF + LR','sbert_lr':'预训练表示\nSBERT + LR','bert_base':'预训练模型\nRoBERTa 基础版','bert_improved':'预训练模型+改进\nRoBERTa 组合改进'}
 note3={'majority':'全部预测为 Ambivalent Reply，仅作简单参照','tfidf_lr':f"val 选定 {ng}、class_weight={tcfg['class_weight']}、C={tcfg['C']}",
  'sbert_lr':'冻结 all-mpnet-base-v2 编码器，只训练 LR','bert_base':f"seed42；三种子 {bs['macro_f1_mean']:.4f}±{bs['macro_f1_std']:.4f}",
  'bert_improved':f"seed42；三种子 {ims['macro_f1_mean']:.4f}±{ims['macro_f1_std']:.4f}"}
 rows3=[[label3[n],*[f(m[k]) for k in ['accuracy','macro_precision','macro_recall','macro_f1']],note3[n]] for n,m in metrics.items()]
 qf=metric('transfer_finetuned')
 rows3.append(['迁移数据模型\nRoBERTa（QNLI 适配）',*[f(qf[k]) for k in ['accuracy','macro_precision','macro_recall','macro_f1']],'QNLI 308 条二分类子集，任务不同，不参与上面五行的排序'])
 r.table('表 3  模型总体性能  官方测试集 n=308，神经模型取 seed42',['模型','Accuracy','Macro-P','Macro-R','Macro-F1','备注'],rows3,[3.4,1.7,1.7,1.7,1.7,4.2])
 r.p(f"表 3 所有行使用同一 test 顺序、标签映射和指标实现。前五行是 QEvasion 上的主对照，最后一行来自 QNLI 子集，标签与任务都不同，只作流程可复用的佐证。五组主对照中，测试集观察最高分是 {CN[best]}，Macro-F1 为 {f(metrics[best]['macro_f1'])}，相对 TF-IDF 的差值为 {metrics[best]['macro_f1']-metrics['tfidf_lr']['macro_f1']:+.4f}。这里的排序仅限表 3，不包含其他种子或单项消融，也不代表经过独立新测试验证的模型选择结果。多数类的 Accuracy 为 {f(metrics['majority']['accuracy'])}，但 Macro-F1 仅为 {f(metrics['majority']['macro_f1'])}，说明单看准确率容易遗漏少数类失败。")
 r.fig(fig/'fig_model_comparison.png','各模型总体性能与类别级 F1','上图比较 Accuracy 与 Macro-F1，下图展开三类 F1。两部分必须结合解释：总体准确率可以由多数类表现推动，而 Macro-F1 对三类等权。图中神经模型取预先固定的 seed42，随机性另见多种子表，不把单次最高值当作稳定水平。')
 pc=metrics[best]['per_class'];mbest=metrics[best]
 rows4=[[k,v['support'],f(v['precision']),f(v['recall']),f(v['f1'])] for k,v in pc.items()]
 rows4.append(['Macro Average',sum(v['support'] for v in pc.values()),f(mbest['macro_precision']),f(mbest['macro_recall']),f(mbest['macro_f1'])])
 r.table(f'表 4  最佳模型类别级结果（{CN[best]}，seed42）',['类别','样本数','Precision','Recall','F1'],rows4,[4.6,1.8,2.6,2.6,2.6])
 hardest=min(pc,key=lambda k:pc[k]['f1']);r.p(f"按 F1 最难的类别是 {hardest}，F1={f(pc[hardest]['f1'])}，样本数为 {pc[hardest]['support']}。少数类与最难类别未必相同；应从 Precision、Recall 和混淆方向判断，是漏掉该类还是过多误报该类。明确不回答的 support 仅 23，几个样本的变化就足以显著改变该类指标，故保留实际计数。")
 for n in ['sbert_lr','bert_base']:
  diffs={lab:metrics[n]['per_class'][lab]['f1']-metrics['tfidf_lr']['per_class'][lab]['f1'] for lab in SHORT}
  strongest=max(diffs,key=diffs.get)
  r.p(f"{CN[n]} 相对 TF-IDF 的类别 F1 变化为："+'；'.join(f"{SHORT[lab]} {value:+.4f}" for lab,value in diffs.items())+f"。其中差值最大的是{SHORT[strongest]}。该分解说明总体 Macro-F1 的变化来自哪些类别，不把预训练模型的收益理解成所有类别都等幅提高。")
 feats=load('tfidf_top_features')
 r.table('TF-IDF 各类权重最高的词汇特征',['类别','正向权重前 8 项'],[[SHORT[lab],'、'.join(feats[lab][:8])] for lab in SHORT],[3.4,11])
 r.p('这些特征由同一训练集和已选配置重新拟合后导出，按各类 LR 系数降序排列。较高的正系数表示该特征在模型中支持相应类别；实际贡献还要乘以当前样本的 TF-IDF 数值，并与其他类别的分数比较。词汇模型能利用拒答措辞或话题相关性，但拼接文本的 n-gram 不能显式表示“拒绝的信息是否正是目标问题所问”。高权重列表揭示可利用的表面线索，尚不足以证明过度依赖；检验这一点需保持答案相同、改变目标问题的最小对照。')
 bins=[0,50,150,300,10**9];tags=['≤50 词','51-150 词','151-300 词','＞300 词']
 def by_len(n):
  p=pd.read_csv(run/f'predictions/predictions_{n}.csv');p['bin']=pd.cut(p.text_b.str.split().map(len),bins=bins,labels=tags)
  return {t:g for t,g in p.groupby('bin',observed=True)}
 pct=lambda g,col,lab:100*(g[col]==lab).mean()
 lt,lb=by_len('tfidf_lr'),by_len('bert_base');sh,lo=lt[tags[0]],lt[tags[-1]]
 long_nr=pct(lo,'pred','Clear Non-Reply')
 long_txt='没有一条判为明确不回答' if long_nr==0 else f'判为明确不回答的只有 {long_nr:.1f}%'
 r.p(f"长度方面，TF-IDF 的预测类别明显随回答长度偏移：≤50 词的 {len(sh)} 条短回答中，它把 {pct(sh,'pred','Clear Non-Reply'):.1f}% 判为明确不回答，而金标中该类只占 {pct(sh,'gold','Clear Non-Reply'):.1f}%；＞300 词的 {len(lo)} 条长回答中，它把 {pct(lo,'pred','Ambivalent Reply'):.1f}% 判为模糊回答（金标 {pct(lo,'gold','Ambivalent Reply'):.1f}%），{long_txt}。基础 RoBERTa 对同一批短回答判为明确不回答的比例为 {pct(lb[tags[0]],'pred','Clear Non-Reply'):.1f}%，更接近金标。TF-IDF 没有显式的长度特征，可能的原因是短回答的非零特征少、单个拒答措辞在归一化后权重高，长回答则充满政策议题词，于是模型学到了与长度相关的类别倾向。这是分组统计上的相关，控制类别构成和措辞之后才能确认长度本身的作用。")
 r.fig(fig/f'fig_cm_{best}.png',f'{CN[best]} 的测试集混淆矩阵','左侧为真实类别到预测类别的整数计数，右侧按真实类别逐行归一化，因而对角线等于各类召回率。横轴始终为预测、纵轴为真实；颜色较深不意味着所有类别都表现良好，还需注意 support 不均衡和非对角线误判。')
 r.fig(fig/'fig_cm_tfidf_lr.png','TF-IDF 基线的测试集混淆矩阵','该图与上一图采用相同标签顺序和同一官方测试集，可直接比较具体类别的误判流向。差异对应当前固定 train/val 协议下各模型的完整设置，不能仅由是否使用 bigram 或某个词汇特征解释。各样本概率可在 predictions_tfidf_lr.csv 中复核。')
 r.h('二 多种子与单项消融',2)
 rows=[]
 for n,s in [('基础版',bs),('组合改进',ims)]:
  rows.append([n,*[f(x['macro_f1']) for x in s['runs']],f"{s['macro_f1_mean']:.4f} ± {s['macro_f1_std']:.4f}"])
 r.table('三种子 Macro-F1 与总体标准差',['模型','42','2023','20240101','均值 ± 标准差'],rows,[3,2,2,2.4,5])
 delta=ims['macro_f1_mean']-bs['macro_f1_mean']
 direction='取得了观察到的均值提升' if delta>0 else '没有取得均值提升'
 small=abs(delta)<min(bs['macro_f1_std'],ims['macro_f1_std'])
 sd_txt=(f"这一差值小于两组各自的标准差（{bs['macro_f1_std']:.4f}、{ims['macro_f1_std']:.4f}），种子间波动足以覆盖它，因此不能视为稳定提升。" if small
         else f"这一差值超过两组各自的标准差（{bs['macro_f1_std']:.4f}、{ims['macro_f1_std']:.4f}），但三种子仍不足以做显著性检验。")
 r.p(f"组合改进相对基础版的三种子均值变化为 {delta:+.4f}。在本次配置和样本范围内，叠加类别权重、头尾截断和辅助监督{direction}，{sd_txt}需要结合单项消融和验证曲线分析各因素。标准差描述这些运行的离散程度，不是置信区间。"+('另一平台从头复现的对应结果见表 8 及其说明。' if (run/'final_audit/reproduction.json').exists() else ''))
 rows=[]
 for n,label in [('bert_base','基础版'),('bert_abl_cw','仅类别权重'),('bert_abl_ht','仅头尾截断'),('bert_abl_aux','仅细粒度辅助'),('bert_improved','组合改进')]:
  m=metric(n);rows.append([label,f(m['macro_f1']),f(m['accuracy']),m['meta']['best_epoch'],len(m['meta']['history'])])
 r.table('单项消融  全部为 seed42',['设置','Macro-F1','Accuracy','最佳轮次','实际轮次'],rows,[4.4,2.5,2.5,2.5,2.5])
 changes=[f"{label} {metric(n)['macro_f1']-b['macro_f1']:+.4f}" for n,label in [('bert_abl_cw','仅类别权重'),('bert_abl_ht','仅头尾截断'),('bert_abl_aux','仅细粒度辅助')]]
 r.p('相对同为 seed42 的基础版，单项 Macro-F1 变化分别为：'+'；'.join(changes)+f"。组合改进在 seed42 的差值为 {im['macro_f1']-b['macro_f1']:+.4f}，而三种子均值差为 {delta:+.4f}，两种统计口径需分开解读。不能根据单个种子决定是否保留某项机制，再把同一个测试集上的差值当作独立验证。")
 r.p('消融是在同一基本训练配置上分别只开启一项开关，便于观察候选机制，但当前每项只有一个种子，无法证明效果稳定，也不能将组合效果简单分解为三个差值相加。头尾策略可能补回末尾信息，也可能截掉中间证据；辅助标签可能提供额外监督，也可能引入目标竞争。这些解释属于待检验假设。')
 r.h('三 长度分层与采访来源',2)
 lengths=pd.read_csv(run/'metrics/error_by_length.csv')
 lengths['模型']=lengths['模型'].replace({'句向量 + LR':'SBERT + LR','RoBERTa 基础微调':'RoBERTa 基础版','RoBERTa 改进微调':'RoBERTa 组合改进'})
 r.table('回答长度分层性能',['模型','长度区间','样本数','Accuracy','Macro-F1'],[[x['模型'],x['长度区间'],x['样本数'],f(x['Accuracy']),f(x['Macro-F1'])] for x in lengths.to_dict('records')],[3.7,2.8,1.6,3.1,3.2])
 r.fig(fig/'fig_error_by_length.png','回答长度分组的 Accuracy 与 Macro-F1','上图按长度组比较 Accuracy，下图比较 Macro-F1，两者不能混为一谈。长度组之间的类别构成和样本数量不同，某组 Accuracy 较高可能只是多数类更集中。长度通过空白分词统计，不能视作精确的子词截断量；具体计数和分数见相邻分层表。')
 statements=[]
 for name,g in lengths.groupby('模型',sort=False):
  a=g.iloc[0];z=g.iloc[-1];statements.append(f"{name} 从 {a['长度区间']} 到 {z['长度区间']}，Accuracy {f(a['Accuracy'])}→{f(z['Accuracy'])}，Macro-F1 {f(a['Macro-F1'])}→{f(z['Macro-F1'])}")
 r.p('；'.join(statements)+'。Accuracy 与 Macro-F1 的变化方向须分别依据分层表判断。即使 Macro-F1 随长度组下降，也只能作为相关现象，不能排除话题、类别比例和表达方式的共同影响。')
 ana=load('error_analysis');seen=ana['leakage_test_seen_interviews'];lk=rep['group_leakage_check']
 r.p(f"课件要求回答：如果同一场采访的相似问答同时出现在训练集与测试集中，会发生什么？同一场记者会的问答共享议题、人物、措辞乃至回答习惯，模型可以借助这些场次特有的线索给出正确标签，而不必真正判断回答是否回应了目标问题，测试分数因此会高估模型在新采访上的表现，而且高估多少无法从单次分数中看出。所以自建的 train 与 val 按 url 分组、互不共享采访；官方 test 与 train 仍共享 {lk['train∩test']} 场、与 val 共享 {lk['val∩test']} 场，本文保留官方划分，并按该场采访是否出现在 train 中拆开报告。")
 r.fig(fig/'fig_leakage_split.png','按实际训练集是否出现同一采访分组',f"seen 定义为采访 url 出现在实际拟合的 2710 条 train 中，而不是 train+val。官方 test 中该组有 {seen} 条，其余 {308-seen} 条。两组问答对没有完全重复，但仍存在共享语境。分组得分差异是描述统计；缺少匹配或重新划分的控制实验，不能据此估计泄漏提高了多少分，也不能声称泄漏没有影响。")
 r.fig(fig/'fig_error_by_president.png','开发数据的发言人分组探索性分析','由于官方 test 的 president 全部缺失，本图在开发数据 train+val 上生成分组折外预测，每条样本的分类器未在同一折训练中见过其采访。超参数此前用固定 val 选择，未采用嵌套验证，因此这里只作探索性分析，不能作为无偏泛化估计。类别比例、样本量及话题差异均可能影响发言人排序。')
 r.h('四 逐条复核的典型误判',2)
 cases=pd.read_csv(run/'predictions/manual_reviewed_errors.csv');assert len(cases)>=10
 r.p(f"表 5 包含 {len(cases)} 条基础 RoBERTa seed42 的真实误判。每例均重读完整 question 与 interview_answer，表内只摘录支撑判断的原文，完整问答、sample_id、原始标签、预测、置信度和解释保存在 manual_reviewed_errors.csv。规则脚本生成的 error_type 只用于找候选；其计数不是人工标注分布。以下分析不修改任何测试金标。")
 rows=[]
 for x in cases.to_dict('records'):
  rows.append([f"test:{x['idx']}\n{x['type']}",x['text_a']+'\n答：'+x['excerpt'],SHORT[x['gold']]+'\n↓\n'+SHORT[x['pred']],x['analysis']])
 case_table=r.table('表 5  典型误判样本（逐条复核）',['样本与类型','问题与回答摘录','金标\n↓ 预测','错误解释或标注疑点'],rows,[2.2,5.1,2.1,5])
 for row in case_table.rows:
  for p in row.cells[2].paragraphs:p.alignment=1
 comments={167:'test:167 的 pig 回答没有提供期限信息，应分析为话题转移',281:'test:281 的 already has 从可见文字看是直接回应，但有 inaudible 转录缺失，需要保留标注不确定性',260:'test:260 表明拒绝透露投给谁并不否定已经回答是否投票'}
 detail='；'.join(text for idx,text in comments.items() if idx in set(cases['idx']))
 r.p((detail+'。' if detail else '')+'错误分析应先确定目标问题要求的信息，再判断拒绝、否定和代词的作用范围。表内的原因解释是基于文本的分析，并非已经通过干预实验确认的模型内部机制。')
 r.h('五 可检验的改进假设',2)
 r.p('假设一：按问题相关性选择回答片段，比简单头尾截断更能保留决定性证据。保持编码器、token 总预算、学习率、种子及 train/val 不变，将回答分句，用冻结编码器计算与问题的相似度，按原文顺序拼接最高相关句。在固定 val 比较 Macro-F1、明确回答召回，以及超过 300 词样本的 F1；随后冻结策略，在新增且未用于选择的测试样本上验证。若长回答 F1 不升或短回答明显下降，则当前证据不支持该假设。')
 r.p('假设二：显式区分目标信息与被拒绝的信息，能减少局部拒答导致的整段误判。仅用 train 构造最小对照样本，例如“是否投票”与“投给谁”配对相同回答，固定总训练步数，与同数量普通重采样作对照。在独立人工标记的 val 子集检查 Clear Reply 被误判为 Clear Non-Reply 的比例，并报告总体 Macro-F1。不能把表 5 的官方测试案例加入训练，也不能只报告所选案例是否被纠正。')
 r.h('跨场景迁移实验')
 r.h('一 迁移数据选择与字段适配',2)
 r.p('目标数据为 GLUE 的 QNLI，其问句与候选句配对任务由 SQuAD 派生。[4][5] 这里判断候选句是否含问题答案，和政治访谈中的回答清晰度不同。适配器将 question→text_a、sentence→text_b、label 0→Entailment、1→Not Entailment。官方 train 中以种子 42 分层抽取 3448 条，官方 validation 中抽取 308 条作为本实验测试子集；QNLI 隐藏标签的官方 test 没有被冒充为有标签测试集。')
 r.table('表 6  迁移字段与协议变化',['项目','QEvasion','QNLI'],[
 ['输入','目标问题 + 完整访谈回答','问题 + 候选句'],['输出','三类回答清晰度','二类答案包含关系'],['分组','按采访 url 分组','无采访元数据，按标签分层'],['实际 train/val/test','2710 / 646 / 308','2758 / 690 / 308'],['辅助标签','训练数据有九类 evasion','无辅助标签，关闭辅助头'],['适配训练初始化','通用 RoBERTa-base','重新从通用 RoBERTa-base 初始化二分类头']],[2.8,5.8,5.8])
 r.p('零样本迁移使用 QEvasion 组合改进 seed42 的检查点，不使用 QNLI 标签训练，概率按启发式投影聚合：p(Entailment)=p(Clear Reply)，p(Not Entailment)=p(Ambivalent Reply)+p(Clear Non-Reply)。这不是两套标签的严格语义等价。适配后训练则从通用 RoBERTa-base 重新初始化二分类头，开启类别加权与头尾截断，不加载源任务已微调参数。两者在初始化、输出头和目标监督上均不同，不能说只增加了目标数据训练。')
 names=[('原方法基线\nQEvasion TF-IDF + LR','tfidf_lr'),('迁移数据基线\nQNLI TF-IDF + LR','qnli_tfidf_lr'),('直接迁移\n源检查点零样本投影','transfer_zeroshot'),('适配后训练\nQNLI 重新训练 RoBERTa','transfer_finetuned')]
 qm7,qt7,zs7,ft7=(metric(n)['macro_f1'] for n in ('qnli_majority','qnli_tfidf_lr','transfer_zeroshot','transfer_finetuned'))
 concl={'tfidf_lr':'源任务三分类参照；标签与测试集都不同，不跨任务排名',
  'qnli_tfidf_lr':f'只用 QNLI 标签训练，高于 QNLI 多数类（{f(qm7)}），作为目标任务参照' if qt7>qm7 else f'未超过 QNLI 多数类（{f(qm7)}）',
  'transfer_zeroshot':f'低于 QNLI 多数类（{f(qm7)}），源任务决策边界不能直接判断答案包含' if zs7<qm7 else f'高于 QNLI 多数类（{f(qm7)}）但低于 QNLI TF-IDF，源任务决策边界不能直接判断答案包含' if zs7<qt7 else '超过 QNLI TF-IDF 基线',
  'transfer_finetuned':'三行 QNLI 结果中最高；复用同一适配器与训练评估代码' if ft7>max(qt7,zs7) else '未超过其他 QNLI 设置'}
 r.table('表 7  原任务与迁移任务对比',['实验设置','Accuracy','Macro-F1','主要结论'],[[label,f(metric(n)['accuracy']),f(metric(n)['macro_f1']),concl[n]] for label,n in names],[4.5,2,2,5.9])
 zs=metric('transfer_zeroshot');ft=metric('transfer_finetuned')
 r.p('表 7 的后三行使用同一份 QNLI 308 条实验测试子集，可以相互比较；第一行是原任务参照，不参与跨任务排名。两个问题的分析见下文“二 迁移分析问题”。')
 r.fig(fig/'fig_cm_transfer_finetuned.png','QNLI 适配模型混淆矩阵','QNLI 的标签与源任务不同，混淆矩阵使用 Entailment 和 Not Entailment。它用于检查二分类的误报与漏报是否平衡，而不是与 QEvasion 三分类的单个类别直接比较。目标样本以固定种子抽取，结果适用范围是这份 308 条子集。')
 r.h('二 迁移分析问题',2)
 qe_len=rep['raw_audit'][0]['len_b_mean_words'];qn_len=qnli['raw_audit'][0]['len_b_mean_words'];qmaj=metric('qnli_majority');qtf=metric('qnli_tfidf_lr')
 r.p(f"政治问答中的“回避”与迁移任务中的“相关/匹配/拒答”有哪些共同点和区别？就本文选择的 QNLI 而言，共同点在于二者都是“查询 + 回应”的文本对判断：输入都能映射为 text_a 和 text_b，都要看回应是否提供了查询所需的信息，也都不能只靠词面重叠，回应里出现问题中的词并不意味着回答了问题。区别有三点。其一，判断对象不同：QNLI 只问候选句在事实上是否包含答案，是信息蕴含关系；回避检测还要判断说话人是否在话语上回应、拒绝或转移，依赖语用和作用范围，例如表 5 中拒绝透露投给谁并不等于拒绝回答是否投票。其二，标签结构不同：QNLI 是二分类，回避检测是三分类，模糊回答介于两端之间，下面还有九类细粒度策略。其三，文本与元数据不同：QNLI 候选句平均 {qn_len} 词，QEvasion 完整回答平均 {qe_len} 词；QNLI 没有采访分组信息，只能按标签分层抽样。明确拒答在两种任务里都属于没有提供所需信息，但 QNLI 中并不存在拒答这种说话行为。")
 r.p(f"原模型直接迁移与重新训练的性能差异说明了什么？零样本投影的 Macro-F1 为 {f(zs['macro_f1'])}，高于 QNLI 多数类基线的 {f(qmaj['macro_f1'])}，却低于在同一子集上用目标标签训练的 TF-IDF 基线 {f(qtf['macro_f1'])}，而重新训练的 RoBERTa 达到 {f(ft['macro_f1'])}。这说明在 QEvasion 上学到的决策边界不能直接充当答案包含关系的判别依据：模型学的是政治访谈中的回应清晰度，把“明确回答”投影成“包含答案”只是启发式对应。能够复用的是流程：迁移只新增了字段映射与标签映射，数据清洗、训练、评估和作图代码都没有改动。但重新训练从通用 RoBERTa-base 初始化，零样本模型则带着源任务参数，两者在标签定义、初始化和目标监督上同时不同，这组对照不能单独说明源任务知识有害或无用；要回答继续迁移训练是否有益，需要再加一组“加载源任务编码器后在 QNLI 上训练”，并统一输出头、数据和训练预算。")
 r.h('结果核验与复现材料')
 v=load('verification')
 r.p(f"本次结果覆盖 {v['models']} 个模型组，共 {v['prediction_rows']} 条逐样本预测。独立核验脚本根据保存的金标、预测和概率重新计算评价指标，并检查测试样本顺序、数据分区哈希、训练样本数及三种子统计，全部通过。正文表格、混淆矩阵和误判分析均从同一运行目录读取，保证报告中的数值能够追溯到具体样本。")
 r.p('复现材料固定数据与模型 revision、训练和验证分区、依赖版本、超参数及随机种子，并保存各轮训练记录和最佳检查点信息。多种子实验用于呈现初始化与随机优化带来的波动，均值和总体标准差分别反映本次设置下的平均表现与离散程度。文件一致性核验不等于独立重复训练验证；MPS 环境不保证跨运行逐位相等，结果解释以统一协议和多种子统计为依据。')
 imp_rep,abl_rep='','在 seed42 上有升有降'
 repro_file=run/'final_audit/reproduction.json'
 if repro_file.exists():
  rp=json.loads(repro_file.read_text())
  assert rp['exit_code']==0 and rp['validation_passed'] and rp['independent_audit_passed'],'复现未通过，不能写成通过'
  hh,mm=divmod(round(rp['elapsed_seconds']/60),60)
  dur=f' {hh} 小时 {mm} 分钟' if hh else f'约 {mm} 分钟'
  det=[x for x in rp['rows'] if x['deterministic']];neu=[x for x in rp['rows'] if not x['deterministic']]
  same_det=all(x['predictions_identical'] for x in det)
  r.p(f"为落实“重新启动环境后，从头运行一次完整流程”，在{rp['platform']}上新建运行环境：{rp['environment_note']}，{rp['source_files']} 个训练源码文件与报告运行的哈希完全相同。于 {rp['started_at'][:10]} 用全新的空输出目录 {rp['output_dir'].split('/')[-1]} 从数据读取开始连续执行完整流程；数据与预训练模型按固定 revision 预先下载后离线读取，不复用任何旧实验的句向量、检查点或预测。流程耗时{dur}，退出码 0，完成后 {rp['models']} 个模型、{rp['prediction_rows']} 条预测全部通过同一套核验，并通过按官方数据逐行回溯金标的独立核验。{rp['precision_note']}")
  rv={x['model']:x for x in rp['rows']};msd=lambda s:tuple(float(v) for v in s.split('±'))
  (bm0,bs0),(im0,is0)=msd(rp['multiseed']['bert_base']['report']),msd(rp['multiseed']['bert_improved']['report'])
  (bm1,bs1),(im1,is1)=msd(rp['multiseed']['bert_base']['repro']),msd(rp['multiseed']['bert_improved']['repro'])
  d0,d1=im0-bm0,im1-bm1;gain0,gain1=d0>min(bs0,is0),d1>min(bs1,is1)
  imp_txt='两次运行都不支持组合改进带来稳定提升' if not(gain0 or gain1) else '两次运行中组合改进都高出基础版一个标准差以上，但仍缺少显著性检验' if gain0 and gain1 else '只有一次运行显示超过标准差的提升，这一结论不稳定'
  abl=[('bert_abl_cw','仅类别权重'),('bert_abl_ht','仅头尾截断'),('bert_abl_aux','仅细粒度辅助')]
  ups=lambda k:[l for n,l in abl if rv[n][k]>rv['bert_base'][k]];u0,u1=ups('report'),ups('repro')
  adesc=lambda u:'三项都低于基础版' if not u else '三项都高于基础版' if len(u)==len(abl) else '只有'+'、'.join(f'“{x}”' for x in u)+'高于基础版'
  cons=[]
  if all(m>max(rv['sbert_lr'][k],rv['tfidf_lr'][k]) for m,k in ((bm0,'report'),(bm1,'repro'))):cons.append('基础版 RoBERTa 的三种子均值都高于 SBERT 与 TF-IDF')
  if all(rv['transfer_finetuned'][k]>rv['qnli_tfidf_lr'][k]>rv['transfer_zeroshot'][k] for k in ('report','repro')):cons.append('QNLI 上重新训练的适配模型都明显高于 QNLI 的 TF-IDF 基线和零样本投影')
  imp_rep=f'；在另一平台从头复现时该差值为 {d1:+.4f}，{imp_txt}'
  if u0!=u1:abl_rep='只有一个种子，升降在两次运行间并不一致'
  r.p(f"表 8 对照两次运行：{'非神经模型（多数类、TF-IDF、SBERT 与 QNLI 基线）的逐样本预测完全相同' if same_det else '部分非神经模型的逐样本预测不同，见表 8'}；RoBERTa 各次运行的 Macro-F1 差值在 {min(x['diff'] for x in neu):+.4f} 至 {max(x['diff'] for x in neu):+.4f} 之间，基础版三种子均值由 {rp['multiseed']['bert_base']['report']} 变为 {rp['multiseed']['bert_base']['repro']}，组合改进由 {rp['multiseed']['bert_improved']['report']} 变为 {rp['multiseed']['bert_improved']['repro']}。组合改进相对基础版的均值差由报告运行的 {d0:+.4f} 变为复现运行的 {d1:+.4f}，{'方向相反' if d0*d1<0 else '方向相同'}，{imp_txt}。单项消融与同一次运行的基础版 seed42 相比，报告运行中{adesc(u0)}，复现运行中{adesc(u1)}，{'两次运行的升降并不一致，说明单种子差值不能作为某个因素有效的证据' if u0!=u1 else '两次运行的升降方向一致，但每项仍只有一个种子'}。"+(f"两次运行一致的是：{'；'.join(cons)}。" if cons else '')+'综上，代码能够在全新环境中从头完整运行；神经模型的结果随硬件、数值精度和随机性变化，并不逐位相等。正文表格与误判案例取自报告运行，涉及模型优劣的结论只采纳两次运行一致支持的部分。')
  r.table('表 8  报告运行与从头复现运行对照',['模型','报告运行 Macro-F1','复现运行 Macro-F1','差值','逐样本预测'],[[x['label'],f(x['report']),f(x['repro']),f"{x['diff']:+.4f}",'完全相同' if x['predictions_identical'] else '不同'] for x in rp['rows']],[4.4,2.6,2.6,2.0,2.8])
 r.fig(fig/'evidence_data.png','本次数据审计输出查看页','截图内容由本机实际运行的 evidence_summary.py 读取本次缓存审计报告后生成，展示数据版本、字段映射、实际划分与缺失数量。它是运行文件的查看页，不是交互式 shell 截图；对应 JSON、分区清单和完整日志均随代码提供，便于复核。')
 r.fig(fig/'evidence_results.png','本次模型指标与预测文件核验输出','该页读取本次模型指标与 verification.json，数值来源与主结果表一致，底部显示预测文件核验是否通过。截图保留实际文件来源及生成命令；图中的通过表示保存的预测、标签与指标一致，不表示跨设备逐位确定性，也不代表已完成课程平台提交。')
 r.p('提交目录中的 README.md 说明完整复现命令，requirements.txt 固定依赖，src/ 保存训练与分析实现；本次 runs/lab-20260920 中提供 metrics、predictions、figures、数据审计与分区清单及完整日志。大型预训练下载文件无需随报告提交，按固定 revision 重新获取。原始报告和旧结果另行保留，防止不同训练协议混入同一主表。')
 r.h('实验结论')
 conclusion=f'''本实验把回答清晰度识别视为依赖目标问题的语义判断。与情感分类相比，带有肯定词或相关话题并不意味着回答了问题，拒绝透露某个信息也不必然构成对目标问题的拒答。数据审计显示类别不平衡、完整回答较长、相同采访跨官方分区及测试元数据缺失会同时影响实验解释。因此，合理的字段映射、按采访划分验证集和保留逐样本证据，与选择模型本身同样必要。
在统一 train/val/test 后，TF-IDF 的 Macro-F1 为 {f(metrics['tfidf_lr']['macro_f1'])}，冻结 SBERT 为 {f(metrics['sbert_lr']['macro_f1'])}，基础 RoBERTa 的三种子均值为 {bs['macro_f1_mean']:.4f}。这些结果支持在本任务上比较语义表示和编码器微调的价值，但模型规模、特征组合与优化配置并非完全受控，不能把全部差异归因于单一因素。组合改进的三种子均值变化为 {delta:+.4f}，{'小于两组各自的标准差，不能视为稳定提升' if small else '超过两组各自的标准差，但仍缺少显著性检验'}{imp_rep}；单项消融{abl_rep}，说明凭直觉叠加机制必须经过消融和多次运行检验。
逐条分析补充了自动指标无法给出的原因：局部拒答的作用范围、代词指代、条件性承诺和转录缺失都可能决定标签边界。长度分层与采访分组只揭示相关现象，尚不足以证明因果。下一步更值得验证的是在固定 token 预算内挑选与问题相关的证据，以及使用最小对照样本学习拒答范围，而不是继续利用已观察的官方测试样本反复调参。
迁移到 QNLI 后，统一适配器和训练评估接口可以复用，但标签语义、输入长度和初始化方式仍需明确处理。目标任务适配模型的结果展示了流程可迁移性，零样本投影与重新训练之间的差异则提醒实验结论必须服从对照设计。本次配置记录及逐样本核验使结果能够追溯到具体输入、配置和预测，但这份有限测试集和三种子结果仍不能替代新的独立测试。'''
 repro_ok=(run/'final_audit/reproduction.json').exists()
 conclusion+=('\n实验中遇到的工程与分析困难主要有五个，分别这样处理。第一，任务书建议按 title 分组，但 The President’s News Conference 一个标题对应 89 场记者会，按标题分组会把不同采访混在一起，因此改用 url 分组。第二，训练集中有 16 组完全相同的问答对被标成不同类别，无法判断哪份标注正确，于是整组移除并在数据审计中记录，测试金标则一律保持不变。第三，官方测试集缺失 president、title、date 与 evasion_label，发言人分析只能在开发数据上用分组折外预测完成，并注明是非嵌套的探索性结果，也不报告九分类测试指标。第四，43.65% 的回答超过 256 个词，复核误判时用分词器确认关键句是否在截断预算之内，例如 test:48 的关键句位于截断之后，test:32 则没有被截断，避免把截断当作笼统的解释。第五，课件标签表把 Implicit 列在 Clear Reply 之下，与数据文件的实际标签不一致，本文以数据文件为准并单独说明；MPS 训练不能逐位复现，因此神经模型以三种子均值与标准差报告'
             +(f"，并在{json.loads((run/'final_audit/reproduction.json').read_text())['platform_short']}中从头完整复现了一次全部流程。" if repro_ok else '。'))
 assert len(conclusion)>300
 for p in conclusion.split('\n'):r.p(p)
 r.h('参考文献')
 refs=[
 '[1] Thomas, K., et al. “I Never Said That”: A dataset, taxonomy and baselines on response clarity classification. Findings of EMNLP, 2024: 5204–5233. https://aclanthology.org/2024.findings-emnlp.300/',
 '[2] Reimers, N., Gurevych, I. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP-IJCNLP, 2019: 3982–3992. https://aclanthology.org/D19-1410/',
 '[3] Sun, C., Qiu, X., Xu, Y., Huang, X. How to Fine-Tune BERT for Text Classification? CCL, 2019: 194–206. https://doi.org/10.1007/978-3-030-32381-3_16',
 '[4] Wang, A., et al. GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding. BlackboxNLP Workshop, 2018: 353–355. https://aclanthology.org/W18-5446/',
 '[5] Rajpurkar, P., Zhang, J., Lopyrev, K., Liang, P. SQuAD: 100,000+ Questions for Machine Comprehension of Text. EMNLP, 2016: 2383–2392. https://aclanthology.org/D16-1264/',
 '[6] Sentence Transformers. all-mpnet-base-v2 model card. Hugging Face, 访问日期：2026-09-20. https://huggingface.co/sentence-transformers/all-mpnet-base-v2'
 ]
 for ref in refs:r.p(ref)
