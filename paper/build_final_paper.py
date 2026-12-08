"""期末课程论文：在 Word 另存的期末模板副本上填写。

模板原文、表格与样式都不改：表头只填学号、姓名、专业年级，“自拟题目”换成论文题目；
正文写在“背景介绍包括”等五个标题下方；参考文献逐条填进文末方框。新写的段落只用直接格式，
表格用直接边框画成三线表，不新建、不修改任何样式。
全部数字从实验报告运行（只读）与期末正式运行的结果文件读取；同一份内容块导出为 JSON，供 HTML 说明使用。

用法：
python paper/build_final_paper.py --template 期末模板副本.docx --final results/final-hierarchy-20260929 \
    --lab results/lab-20260920 --annotator results/final-annotator-analysis-20261013 --commit <提交> --output 论文.docx
"""
from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parent.parent
TITLE = "问答回避检测的跨场景迁移与标签层级监督分析"
STUDENT = {"学号": "2023150001", "姓名": "李文俊", "专业年级": "计算机科学与技术（创新班）2023级"}
REPO = "https://github.com/WenjunLi2004/nlp-homework"
SHORT = {"Clear Reply": "明确回答", "Ambivalent Reply": "模糊回答", "Clear Non-Reply": "明确不回答"}
SHORT_ABBR = {"Clear Reply": "明确", "Ambivalent Reply": "模糊", "Clear Non-Reply": "不答"}
COARSE = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]
REFS = [
    "[1] Thomas K, Filandrianos G, Lymperaiou M, et al. “I Never Said That”: A dataset, taxonomy and baselines on response clarity classification[C]//Findings of the Association for Computational Linguistics: EMNLP 2024. 2024: 5204-5233.",
    "[2] Wang A, Singh A, Michael J, et al. GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding[C]//Proceedings of the 2018 EMNLP Workshop BlackboxNLP. 2018: 353-355.",
    "[3] Rajpurkar P, Zhang J, Lopyrev K, et al. SQuAD: 100,000+ Questions for Machine Comprehension of Text[C]//Proceedings of the 2016 Conference on Empirical Methods in Natural Language Processing (EMNLP 2016). 2016: 2383-2392.",
    "[4] Karl F, Scherp A. HYDRA: A Multi-Head Encoder-only Architecture for Hierarchical Text Classification[C]//Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP 2025). 2025: 9292-9303.",
    "[5] Reimers N, Gurevych I. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks[C]//Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP 2019). 2019: 3982-3992.",
    "[6] Devlin J, Chang M W, Lee K, et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding[C]//Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL-HLT 2019). 2019: 4171-4186.",
    "[7] Liu Y, Ott M, Goyal N, et al. RoBERTa: A Robustly Optimized BERT Pretraining Approach[EB/OL]. arXiv:1907.11692, 2019.",
    "[8] Sun C, Qiu X, Xu Y, et al. How to Fine-Tune BERT for Text Classification?[C]//Chinese Computational Linguistics (CCL 2019), LNCS 11856. 2019: 194-206.",
    "[9] Plaud R, Labeau M, Saillenfest A, et al. Revisiting Hierarchical Text Classification: Inference and Metrics[C]//Proceedings of the 28th Conference on Computational Natural Language Learning (CoNLL 2024). 2024: 231-242.",
    "[10] Song K, Tan X, Qin T, et al. MPNet: Masked and Permuted Pre-training for Language Understanding[C]//Advances in Neural Information Processing Systems 33 (NeurIPS 2020). 2020: 16857-16867.",
]
f4 = lambda v: f"{v:.4f}"
ms = lambda d: f"{d['mean']:.4f}±{d['std_ddof0']:.4f}"


def rel_path(p: Path) -> str:
    rp = p.resolve()
    try:
        return rp.relative_to(ROOT).as_posix()
    except ValueError:
        return str(rp)


# ---------------------------------------------------------------- 内容
def build_blocks(lab: Path, final: Path, commit: str, ann_dir: Path) -> dict:
    lm = lambda n: json.loads((lab/"metrics"/f"metrics_{n}_test.json").read_text())
    lms = lambda n: json.loads((lab/"metrics"/f"multiseed_{n}.json").read_text())
    eda = json.loads((lab/"metrics/eda_qevasion.json").read_text()); rep = eda["data_report"]
    qrep = json.loads((lab/"metrics/eda_qnli.json").read_text())["data_report"]
    repro = json.loads((lab/"final_audit/reproduction.json").read_text())
    S = json.loads((final/"hierarchy_summary.json").read_text()); G = S["groups"]
    cons = json.loads((final/"evaluation/consistency_B.json").read_text())
    dec = json.loads((final/"evaluation/decoding_C.json").read_text())["rows"]
    boot = json.loads((final/"evaluation/bootstrap_url.json").read_text())
    rules = json.loads((final/"evaluation/case_rules.json").read_text())
    sel = pd.read_csv(final/"evaluation/cases_selected.csv")
    env = json.loads((final/"environment.json").read_text())
    tax = json.loads((final/"taxonomy_check.json").read_text())
    proto = (final/"protocol.sha256").read_text().split()[0]
    notes = json.loads((ROOT/"paper/final_case_notes.json").read_text())["cases"]
    ann = json.loads((ann_dir/"annotator_analysis.json").read_text())
    an, ftest, lb = ann["annotators"], ann["fine_test"], ann["label_boundary"]

    def pc_f1(classes):   # B 辅助头与 C 九类头在这些类别上的测试 F1（三种子均值）的范围
        v = [ftest[g]["per_class_f1_mean"][c] for g in "BC" for c in classes]
        lo, hi = f"{min(v):.2f}", f"{max(v):.2f}"
        return lo if lo == hi else f"{lo}–{hi}"

    def rng_(vals, fmt="{:.2f}"):
        lo, hi = fmt.format(min(vals)), fmt.format(max(vals))
        return lo if lo == hi else f"{lo}–{hi}"
    seeds = G["A"]["seeds"]
    pred_cnt = {(g, s): pd.read_csv(final/"jobs"/f"{g}_seed{s}"/"test_predictions.csv").pred_coarse.value_counts().to_dict()
                for g in "ABC" for s in seeds}

    ld = rep["label_distribution"]; lk = rep["group_leakage_check"]; ls = eda["length_stat"]; gs = eda["group_stat"]
    n_tr = sum(ld["train"].values()); ar_share = ld["train"]["Ambivalent Reply"] / n_tr
    test_ar = ld["test"]["Ambivalent Reply"] / sum(ld["test"].values())
    over256 = f"{ls['answer_over_256_words_ratio'] * 100:.2f}"   # 开发数据中超过 256 个空白分隔词的回答比例
    assert lk["train∩val"] == 0
    lbl_len = ls["answer_words_by_label"]
    short_name = {"Donald J. Trump": "Trump", "Barack Obama": "Obama", "George W. Bush": "G. W. Bush", "Joseph R. Biden": "Biden"}
    pc = sorted(gs["president_counts"].items(), key=lambda kv: -kv[1])
    pres_txt = "、".join(short_name[k] for k, _ in pc) + " 的样本数分别为 " + "、".join(str(v) for _, v in pc)
    ar_by = {short_name[k]: v["Ambivalent Reply"] for k, v in gs["label_ratio_by_president"].items()}
    ar_lo, ar_hi = min(ar_by.items(), key=lambda kv: kv[1]), max(ar_by.items(), key=lambda kv: kv[1])
    shared_urls = lk["train∩test"] + lk["val∩test"]               # 训练集与验证集不共享采访，二者之和即开发数据与测试集共享的场次
    elen = pd.read_csv(lab/"metrics/error_by_length.csv"); lgc = pd.read_csv(lab/"metrics/length_group_class_counts.csv")
    tf_long = elen[(elen["模型"] == "TF-IDF + LR") & (elen["长度区间"] == "＞300 词")].iloc[0]
    long_cnt = lgc[lgc["长度区间"] == ">300"].iloc[0]
    assert int(tf_long["样本数"]) == int(long_cnt[COARSE].sum())
    ub = an["coarse_unanimous_by_gold"]
    dis_m = [lb["by_group"][g]["error_rate_disagree"]["mean"] for g in "ABC"]
    una_m = [lb["by_group"][g]["error_rate_unanimous"]["mean"] for g in "ABC"]
    match_m = [lb["errors_matching_an_annotator_parent"][g]["mean"] for g in "ABC"]
    maj, tf, sb, bb, bi = (lm(n) for n in ("majority", "tfidf_lr", "sbert_lr", "bert_base", "bert_improved"))
    bbs, bis = lms("bert_base"), lms("bert_improved")
    qmaj, qtf, zs, ft = (lm(n) for n in ("qnli_majority", "qnli_tfidf_lr", "transfer_zeroshot", "transfer_finetuned"))
    rv = {x["model"]: x for x in repro["rows"]}
    dcf = lambda m, lab_: m["per_class"][lab_]["f1"]
    fc = tax["train"]["fine_counts"]
    B = {}
    # ------------------------------------------------ 一、背景介绍与研究问题
    B["背景介绍包括"] = [
        ("h", "1.1 回答清晰度与回避策略"),
        ("p", "在新闻发布会、议会质询和媒体访谈中，回答者经常不直接回应提问，而是给出笼统表态、转移话题，或者以不了解情况为由拒绝回答。Thomas 等人[1]把这类现象整理为“回答清晰度”任务：给定一个目标子问题和完整回答，判断回答属于哪一类——明确给出了所需信息（Clear Reply），给出了看似回答、却可以有多种解读的内容（Ambivalent Reply），还是明确不提供信息（Clear Non-Reply）。第二层再细分为九种策略：Explicit、Implicit、General、Partial/half-answer、Dodging、Deflection、Declining to answer、Claims ignorance 和 Clarification。自动识别回答清晰度可以帮助事实核查者和媒体快速定位被回避的问题，而不必只凭回答是否流畅来判断。同样的结构也出现在其他对话场景：客服质检要区分“解决了问题”和“安抚性套话”，安全对话要区分合理拒答和过度拒答。这些任务的共同点是：判断的对象不是一句话本身的情感或主题，而是回答相对于问题提供了多少信息。"),
        ("h", "1.2 数据集与迁移任务"),
        ("p", f"QEvasion[1] 取自美国总统新闻发布会与访谈。每条样本由原始多重提问中拆出的一个子问题（question）与对应的完整回答（interview_answer）组成，并标有三类 clarity_label 与九类 evasion_label。本文使用固定 revision 的官方训练集 3448 条和测试集 308 条。训练集中有 76 组重复问答对，其中 16 组被标成了不同类别。本文把冲突组整组删除，其余重复只保留一条，得到 3356 条开发数据；再按采访 url 分组，划分为训练集 {n_tr} 条和验证集 {sum(ld['val'].values())} 条，官方测试集 308 条保持不变（表1，标签分布见图1）。按原论文的说明，测试集由三位非专家标注者重叠标注，金标按三人多数投票确定、无多数时由专家裁定；公开数据只给出了三类金标（evasion_label 为空），同时保留了三位标注者各自的九类标注。开发数据来自 {gs['n_groups_url']} 场采访，回答长度的中位数为 {ls['answer_words']['50%']:.0f} 个空白分隔词，{over256}% 的回答超过 256 词，而问题长度的中位数只有 {ls['question_words']['50%']:.0f} 词。回答长度还与类别相关：明确不回答的回答最短（中位数 {lbl_len['Clear Non-Reply']['median']:.0f} 词），模糊回答最长（中位数 {lbl_len['Ambivalent Reply']['median']:.1f} 词），明确回答居中（{lbl_len['Clear Reply']['median']:.0f} 词），模型可能借助“长回答更可能是模糊回答”这类表层线索。"),
        ("p", f"迁移任务选用 GLUE[2] 中的 QNLI。它由 SQuAD[3] 改造而来：每条样本是一个问题和维基百科中的一个候选句，标签表示候选句是否包含该问题的答案（Entailment / Not Entailment）。本文以固定种子从官方训练集分层抽取 3448 条，再分成训练集 {qrep['final_sizes']['train']} 条和验证集 {qrep['final_sizes']['val']} 条。官方测试集不公开标签，因此从官方验证集抽取 308 条作为实验测试子集。两项任务的输入结构相同，都是“查询 + 回应”的文本对：QEvasion 的问题与回答、QNLI 的问题与候选句，都可以映射为同一种句对输入。标签语义则不同：前者判断说话人在话语层面是否作出回应，后者判断候选句在事实层面是否包含答案；前者是带九类子标签的三分类，后者是二分类。"),
        ("table", "表1  两项任务的实际划分与类别分布",
         ["任务", "划分", "样本数", "类别分布"],
         [["QEvasion", k, str(sum(ld[k].values())), "；".join(f"{SHORT[c]} {ld[k][c]}" for c in COARSE)] for k in ("train", "val", "test")]
         + [["QNLI", k, str(qrep["final_sizes"][k]), "；".join(f"{c} {v}" for c, v in qrep["label_distribution"][k].items())]
            for k in ("train", "val", "test")],
         [2.2, 1.6, 1.6, 9.0]),
        ("fig", rel_path((lab/"report_figures/fig_label_distribution_qevasion.png") if (lab/"report_figures/fig_label_distribution_qevasion.png").exists() else (lab/"figures/fig_label_distribution_qevasion.png")), "图1  QEvasion 的三类与九类标签分布",
         "上半部分是实际训练集、验证集和测试集中三个类别的数量，下半部分是开发数据（训练集 + 验证集）中九种回避策略的数量。模糊回答在三个划分中都占多数；九类中 Explicit 最多，Partial/half-answer 最少。图中九类采用中文译名：显性回答即 Explicit，回避即 Dodging，隐性回答即 Implicit，转向其他对象即 Deflection，泛泛而谈即 General，拒绝回答即 Declining to answer，声称不知情即 Claims ignorance，请求澄清即 Clarification，部分回答即 Partial/half-answer。类别不平衡是后文以 Macro-F1 为主指标的原因之一。"),
        ("h", "1.3 与情感分类的区别、类别不均衡与来源泄漏"),
        ("p", "与普通情感分类相比，回答清晰度有三点不同。第一，标签依赖问题。同一句“我们会综合考虑各方面因素”，对“明年是否提高学费”是回避，对“决策时是否听取意见”却可能算回答；肯定的语气或相关的话题词都不等于回答了问题。第二，判断往往取决于局部证据的作用范围。一段回答可能明确拒绝了多重提问中的某一部分，对另一部分只给出笼统表态，模型需要判断拒绝针对的是不是目标子问题。第三，完整回答往往很长，决定性的句子可能落在模型的截断预算之外。"),
        ("p", f"数据层面，类别明显不平衡：训练集中模糊回答 {ld['train']['Ambivalent Reply']} 条，占 {ar_share*100:.1f}%，明确不回答只有 {ld['train']['Clear Non-Reply']} 条。官方测试集中模糊回答占 {test_ar*100:.2f}%，把所有样本都判为模糊回答就能得到 {f4(maj['accuracy'])} 的 Accuracy，但 Macro-F1 只有 {f4(maj['macro_f1'])}。因此本文以 Macro-F1 为主指标，同时报告逐类指标。另一个风险来自数据来源：同一场采访的多个子问题共享话题、人物和措辞，如果同时出现在训练集和测试集中，模型可能借助场次特有的线索得分，从而高估在新采访上的表现。仅 The President's News Conference 这一个标题就对应 {gs['worst_title_collision']['n_urls']} 场不同的采访，所以本文按采访 url 而不是 title 分组。不同发言人的类别构成也不同：开发数据中 {pres_txt}，模糊回答的比例从 {ar_lo[0]} 的 {ar_lo[1]*100:.2f}% 到 {ar_hi[0]} 的 {ar_hi[1]*100:.2f}% 不等，发言人本身就可能成为模型利用的线索。自建的训练集与验证集不共享采访，但官方测试集与训练集仍共享 {lk['train∩test']} 场、与验证集共享 {lk['val∩test']} 场（合计 {shared_urls}/{boot['n_groups']} 场，覆盖 118/308 条即 38.31% 的测试样本），这一重叠在分析中单独报告。"),
        ("h", "1.4 研究问题"),
        ("p", "围绕上述任务，本文提出三个研究问题。RQ1（基础模型表现）：在统一的训练、验证、测试划分下，稀疏词汇特征、冻结句向量和句对微调的 Macro-F1 与类别级表现有何差异，错误主要集中在哪些类别？RQ2（跨场景迁移边界）：QEvasion 与 QNLI 同为文本对任务，统一字段适配器能复用哪些流程？把源任务模型直接投影到目标标签，和在目标任务上重新训练相比，差异说明了什么？RQ3（标签层级扩展）：九类回避策略的监督能否改善三类清晰度判断？多任务模型两个输出头的预测是否一致，这种一致性能否作为预测可靠性的信号？"),
        ("p", "对 RQ3，本文在实验前不预设层级监督一定有益，因为已有证据的方向并不一致。Thomas 等人[1]报告，先预测九类再沿层级向上推断的做法对不同编码器效果不一：RoBERTa-base 的 F1 由直接三分类的 0.53 降至 0.495，DeBERTa-base 与 XLNet-base 则有所上升。HYDRA[4] 在四个主题分类基准上报告，共享编码器加每层独立分类头的训练稳定优于扁平模型。因此，本文把“层级监督有益”和“层级监督无益或有害”都视为可能结果，在同一协议下直接比较。判断时采用两条标准：如果九类监督确实提供了三类标签之外的有用信息，B 或 C 的三类 Macro-F1 应在三个种子上都高于 A，并且按采访分组的 bootstrap 区间不含 0；如果两个头的一致性能反映可靠性，一致子组的错误率应同时低于不一致子组和同等覆盖率的置信基线（这一方向在训练前写入分析计划，先在验证集上检查，测试集上不反转）。达不到标准时，结论写为“没有证据支持”，不根据测试结果调整设置。"),
    ]
    # ------------------------------------------------ 二、相关工作
    B["相关工作的优缺点总结"] = [
        ("h", "2.1 QEvasion 与已有基线"),
        ("p", "Thomas 等人[1]在发布数据集时比较了零样本、少样本和思维链提示，以及微调编码器，并对比了“直接预测三类”和“先预测九类再推断三类”两种方式。大语言模型在零样本设置中，ChatGPT 与 Falcon 在两步方式下受益，Llama 则相反；微调编码器的结果同样因模型而异。微调模型中，Llama-70b 的三类 F1 最高（直接分类 0.68，两步推断 0.682），明显高于 RoBERTa-base 的 0.53。原文还把测试集分为单一提问与多重提问两个子集，发现无论采用哪种方法，单一提问上的指标都明显更高（F 值最多高 0.16），说明多重提问拆分后的答案定位更难。这项工作提供了完整的两层标签体系、标注说明和基线，是本文的起点。此外，原文让三位非专家标注者在 317 条重叠样本上检验了标注一致性：三类标签的 Fleiss κ 为 0.644，九类只有 0.48；明确回答与明确不回答之间几乎没有分歧（κ=0.97），分歧主要出现在模糊回答与其他两类之间；九类中，跨父类的主要混淆出现在 General 与 Explicit（κ=0.58）、Partial 与 Explicit（κ=0.68），而模糊回答内部（如 General 与 Implicit κ=0.43、General 与 Deflection κ=0.56、General 与 Dodging κ=0.57）的分歧更大。可见两层标签本身带有相当的主观性，评价模型时需要考虑标注者分歧。它的不足在于：没有比较共享编码器的多任务训练，没有讨论两层预测之间的一致性；公开的测试集只保留三位标注者各自的九类标注，没有裁定后的九类金标，president 与 title 字段也为空，细粒度评估需要按原文的多数投票规则自行重建金标。"),
        ("h", "2.2 传统特征与预训练表示"),
        ("p", "TF-IDF 加逻辑回归训练快、特征可解释，能捕捉 “I'm not going to”“don't know” 这类拒答措辞。它的缺点是词袋表示无法判断“被拒绝的信息是否正是问题所问”，而且容易把回答长度和类别关联起来。Sentence-BERT[5] 用孪生网络得到可以直接比较的句向量，冻结编码器后只训练线性分类器，代价很低；但通用的语义相似度并不是针对“回答是否提供了所需信息”训练的。BERT[6]、RoBERTa[7] 等编码器的句对微调能联合编码问题与回答，是目前最强的一类基线；代价是需要标注数据、对随机种子敏感，并且受输入长度限制。Sun 等人[8]比较了长文本的截断方式，保留开头 128 个与结尾 382 个 token 的头尾截断在 IMDb 与 Sogou 数据集上效果最好；实验报告阶段的组合改进借用了这一思路（按回答的 token 预算取前 3/4 与后 1/4），与类别权重、九类辅助头一起使用，没有带来稳定收益（4.1 节）。"),
        ("p", "综合来看，几类方法的适用条件各不相同。TF-IDF 加逻辑回归适合标注较少、需要可解释特征的场景，但无法建模问题与回答之间的对应关系；冻结句向量适合算力受限时快速建立基线，但通用的语义相似度与“是否回答了问题”并不一致；句对微调适合有数千条标注、需要联合建模问答的场景，代价是对随机种子和输入长度敏感；跨场景迁移适合输入结构一致、标签语义可以对齐的任务，标签语义不同时只能复用流程，难以直接复用决策边界。"),
        ("h", "2.3 跨场景迁移"),
        ("p", "GLUE[2] 把多种句对理解任务统一成相同的输入接口，这正是统一字段适配器的出发点。迁移的优点是流程和代码可以复用、便于在新场景快速建立基线。不足在于不同任务的标签语义并不对齐：把“明确回答”投影成“包含答案”只是启发式对应，源任务学到的决策边界不一定适用于新任务。直接迁移与重新训练的比较，还常常混入初始化、输出头与监督信号的差异。"),
        ("h", "2.4 层级分类方法与本文针对的不足"),
        ("p", "层级文本分类通常利用标签树提升细粒度类别的表现。HYDRA[4] 采用“共享编码器 + 每个层级一个分类头”的多任务结构，不引入图编码器、标签语义或自回归解码器。它在 NYT、RCV1-V2、BGC、WOS 四个基准上相对扁平 RoBERTa-base 的 Macro-F1 提升 1.06–2.52 个百分点，优点是结构简单、容易复现；不过在默认多标签 BCE 设置下，与最强的层级基线相比，它在 BGC 与 WOS 上的 Macro-F1 分别低 0.60 与 1.28 个百分点；但当作者在 §6.1 针对每层单标签的 WOS 将局部头改为单标签分类器后，仅局部头与局部加全局头分别升至 85.79 与 86.53，反而超过最强基线 3.29 与 4.03 个百分点，说明任务结构与输出头形式会显著影响层级收益。其中最简单的设置只为每个层级接一个独立的局部分类头，在四个基准上都优于扁平 RoBERTa-base，但多标签默认设置下 Macro-F1 只提升 0.10–1.02 个百分点；再加上全局头或嵌套头，可以进一步提升部分数据集上的结果。本文 B 组对应的正是“仅局部头”这一设置。如果层级监督在 QEvasion 上的收益也在这一量级，只用三个种子的实验很难把它与种子波动区分开（见 4.3 节）。此外，HYDRA 的实验对象是新闻、图书和论文的主题层级，主实验每个头使用多标签 BCE 损失。Plaud 等人[9]构建了新的层级数据集 Hierarchical WikiVitals，并改用专门的层级评价指标重新比较已有方法，指出推理规则和评价指标的选择会显著影响结论，简单而强的基线常常与最新模型相当。现有工作很少讨论话语层面的回避策略层级，也很少检验两层预测之间的一致性是否反映可靠性。本文的扩展针对的正是这一不足：在 QEvasion 上用同一协议比较扁平三分类、共享编码器的粗细粒度多任务（HYDRA 思想的单标签适配）和九类预测后按父类聚合三种做法，并诊断多任务两个输出头的一致性。本文不复现 HYDRA 的完整模型。"),
    ]
    # ------------------------------------------------ 三、方法与扩展设计
    B["提出的模型方法的解读"] = [
        ("h", "3.1 统一字段适配器"),
        ("p", "所有任务都用同一种 TaskSpec 描述，内容包括：数据集与固定 revision，text_a、text_b 对应的原始字段，标签字段与标签映射，分组字段和划分规则。QEvasion 中，text_a 为 question（目标子问题），text_b 为 interview_answer（完整回答），label 为 clarity_label，其中原始值 Ambivalent 映射为 Ambivalent Reply，group 为 url。QNLI 中，text_a 为 question，text_b 为 sentence（候选句），label 由 0/1 映射为 Entailment/Not Entailment；QNLI 没有采访信息，因此改为按标签分层抽样。需要说明的是，模板中“text_a（源数据集）、text_b（迁移数据集）”的提示应理解为：text_a 与 text_b 是每个任务内部文本对的两端，并不分别指源数据集和迁移数据集。从 QEvasion 迁移到 QNLI 时，只需新增一份字段映射和标签映射，数据清洗、训练、评估和作图代码都不变。"),
        ("h", "3.2 统一划分、选模与评价"),
        ("p", "所有模型只在训练集上拟合参数。TF-IDF 与 SBERT 的分类器在固定验证集上按 Macro-F1 选择超参数，RoBERTa 在同一验证集上按 Macro-F1 选择检查点并早停；验证集不并回训练集。官方测试集只在模型冻结后评估。需要说明的是，这个测试集在历史实验中已经使用过，不能视为从未查看过的新测试集。评价以 Macro-F1 为主，正文同时报告 Accuracy 与逐类 F1，完整的逐类 Precision/Recall 与混淆矩阵保存于代码仓库的评估结果文件中。多种子结果给出均值与总体标准差（ddof=0）；标准差描述种子之间的离散程度，不是置信区间。"),
        ("h", "3.3 基线与迁移设置"),
        ("p", "原任务的基线有四个：多数类；TF-IDF 加逻辑回归（question 与 answer 以 [SEP] 拼接，比较 unigram 与 unigram+bigram、是否加类别权重以及三种正则化强度，共 12 个候选）；冻结的 all-mpnet-base-v2 句向量加逻辑回归，该编码器基于 MPNet[10]、以 Sentence-BERT[5] 的方式训练，比较三种问答组合表示，共 18 个候选；RoBERTa-base 句对微调（学习率 2×10⁻⁵，批大小 16，最多 4 轮，输入最长 256 个 token）。迁移实验比较四个设置：QNLI 上的多数类与 TF-IDF 基线；源任务组合改进检查点（bert_improved_qevasion.pt，seed42，含类别权重、头尾截断与九类辅助头）的零样本投影，即 p(Entailment) = p(Clear Reply)，p(Not Entailment) = p(Ambivalent Reply) + p(Clear Non-Reply)；以及从通用 RoBERTa-base 重新训练的二分类模型（单种子 seed42，延续类别权重与头尾截断开关，关闭九类辅助头）。以上结果来自实验报告阶段的运行，本文直接复用，并注明运行来源。"),
        ("h", "3.4 标签层级扩展：A/B/C 三组对照"),
        ("p", f"本文按 Thomas 等人[1]附录表 4 的官方层级固定九类输出空间：Clear Reply 包含 Explicit；Ambivalent Reply 包含 Implicit、General、Partial/half-answer、Dodging、Deflection；Clear Non-Reply 包含 Declining to answer、Claims ignorance、Clarification。训练集 {tax['train']['rows']} 条逐行核对后与该层级完全一致，九类样本数从 Explicit 的 {fc['Explicit']} 条到 Partial/half-answer 的 {fc['Partial/half-answer']} 条不等；未知标签或父子冲突都会直接报错，不按多数票改写。课程实验讲解课件（第 7 页）把 Implicit 列在 Clear Reply 之下，与论文和数据文件不一致，本文以论文和数据为准。"),
        ("p", "在此基础上比较三组设置（表2）。A 为扁平三分类，损失为 CE3。B 为粗细粒度多任务：在共享的 RoBERTa 编码器上接三类主头和九类辅助头，损失为 CE3+0.3·CE9，三类预测取主头。C 只训练九类头（CE9），把九类概率按父类求和，再取概率最大的父类作为三类预测。B 借鉴了 HYDRA[4]“共享编码器 + 每层独立分类头”的思想，取编码器首位置 <s> 经 dropout（0.1）后的表示并联接单层线性三类主头与九类辅助头；与 HYDRA 原文在编码器后引入线性嵌入扩展投影层、两层 MLP、等权损失并在全层级并集上评估（主实验为多标签 BCE，另在 WOS 上验证单标签局部头）不同，本文采用单标签 softmax 交叉熵、辅助权重 0.3，且只评估顶层三类，因此 B 是简化后的单标签适配，不是对原文的复现。三组共用同一份数据清单、同一个 RoBERTa-base 起点和同一套超参数（表3）。每一轮都按三类验证集 Macro-F1 选择检查点、决定早停：C 先聚合九类验证概率再评分，同分时保留较早的轮次。训练与选模阶段读入的测试集不含任何金标字段，测试金标只在模型冻结后的评估步骤读取。"),
        ("table", "表2  三组对照的训练目标与三类解码",
         ["组别", "训练目标", "三类预测方式", "输出的概率"],
         [["A 扁平三分类", "CE3", "三类 softmax 取最大值", "三类主头概率"],
          ["B 粗细粒度多任务", "CE3 + 0.3·CE9", "三类主头取最大值（九类辅助头只用于诊断）", "主头三类概率与辅助头九类概率"],
          ["C 九分类后聚合", "CE9", "九类概率按父类求和后取最大父类", "九类概率与聚合后的三类概率"]],
         [3.0, 2.5, 5.0, 4.9]),
        ("h", "3.5 一致性诊断与统计方法"),
        ("p", "对 B 的两个输出头定义两种一致性。硬路径一致：argmax(p_main3) = parent(argmax(p_aux9))。聚合一致：argmax(p_main3) = argmax(Σ_父类 p_aux9)。对每个种子分别统计一致率、两个子组的样本量、类别构成和错误率，并与“同等覆盖率的置信基线”比较：取主头最大概率最高的样本，数量与一致子组相同，计算其错误率。如果一致性确实反映可靠性，一致子组的错误率应低于不一致子组，也应低于置信基线。方向先在验证集上检查，测试集上不作反转。模型之间的差异另以测试集的采访 url 为单位做 2000 次成对 bootstrap，统计量为三个种子 Macro-F1 的均值；它只反映固定测试样本的抽样不确定性，种子间的波动单独报告。同一样本在不同种子下的预测相互依赖，因此不把 3×308 条预测当作独立样本。"),
        ("p", "论文成稿审核时补充了一组只读分析，使用官方测试集三位标注者的九类标注。九类金标按原文规则取至少两人相同的标签，三人各不相同的样本不参与九类指标；在此基础上计算 B 辅助头与 C 九类头的测试 Accuracy 与 Macro-F1，并统计预测与任一标注者相同的比例。另外，把三位标注者的标签映射到父类，比较各组在“三人父类一致”与“有分歧”两类样本上的三类错误率。这组分析在正式结果之后加入，只读取冻结模型的预测，不参与任何训练、选模或阈值选择，口径在计算前写入分析脚本。"),
        ("h", "3.6 训练参数与可复现性"),
        ("p", f"九次正式训练（三组 × 种子 42、2023、20240101）都从固定 revision 的 roberta-base 初始化，在同一台 {env['gpu']}（{env['gpu_memory_gib']:.0f} GB，驱动 {env['driver']}）上、同一软件环境（Python {env['python']}、PyTorch {env['torch']}、Transformers {env['transformers']}）下，以 bf16 混合精度完成。训练前冻结协议文件（SHA-256 前缀 {proto[:8]}），运行时核对协议摘要、源码哈希和数据划分哈希。15 项代码检查在本机和 GPU 服务器上都通过，检查内容包括九维输出、概率聚合、选模规则和测试金标隔离；冒烟运行单独存放，不计入结果。每个种子保存逐轮记录、最佳检查点（仓库仅保留其服务器侧 SHA-256，见第五节），以及验证集与测试集的全部概率：B 保存两个头的概率，C 保存九类概率和聚合后的三类概率。独立核验脚本从官方数据逐行回溯金标，并从预测文件重算全部指标。"),
        ("table", "表3  A/B/C 共用的训练参数",
         ["项目", "设置", "项目", "设置"],
         [["预训练模型", "roberta-base（固定 revision）", "输入与截断", "问题 + 完整回答句对，最长 256 token，longest_first"],
          ["优化器", "AdamW，学习率 2×10⁻⁵，weight decay 0.01", "批大小", "训练 16，评估 64"],
          ["学习率调度", "线性 warmup（10%）后线性衰减", "训练轮数", "最多 4 轮，patience 2"],
          ["正则化", "dropout 0.1，梯度裁剪 1.0", "类别权重/头尾截断", "均不使用"],
          ["选模", "三类验证集 Macro-F1，同分取较早轮次", "随机种子", "42、2023、20240101"],
          ["辅助权重", "0.3（仅 B）", "数值精度", "CUDA bf16 autocast"]],
         [2.2, 5.0, 3.1, 5.1]),
    ]
    # ------------------------------------------------ 四、实验结果与综合分析
    bcr = bb["confusion_matrix"][0]
    res = [
        ("h", "4.1 RQ1：原任务上的基础模型表现"),
        ("p", f"表4 汇总了实验报告阶段在统一划分下得到的原任务结果（运行目录 lab-20260920，Apple M4 MPS，fp32）。TF-IDF 的 Macro-F1 为 {f4(tf['macro_f1'])}，冻结 SBERT 为 {f4(sb['macro_f1'])}；RoBERTa 句对微调在 seed42 上为 {f4(bb['macro_f1'])}，三种子均值为 {bbs['macro_f1_mean']:.4f}±{bbs['macro_f1_std']:.4f}。多数类模型的 Accuracy 为 {f4(maj['accuracy'])}，Macro-F1 却只有 {f4(maj['macro_f1'])}，可见准确率会掩盖少数类的失败。RoBERTa 相对 TF-IDF 的提升分布在三个类别：明确回答 {dcf(bb, 'Clear Reply') - dcf(tf, 'Clear Reply'):+.4f}，模糊回答 {dcf(bb, 'Ambivalent Reply') - dcf(tf, 'Ambivalent Reply'):+.4f}，明确不回答 {dcf(bb, 'Clear Non-Reply') - dcf(tf, 'Clear Non-Reply'):+.4f}。SBERT 的提升则集中在明确回答（{dcf(sb, 'Clear Reply') - dcf(tf, 'Clear Reply'):+.4f}），明确不回答反而下降 {dcf(tf, 'Clear Non-Reply') - dcf(sb, 'Clear Non-Reply'):.4f}。最难的类别是明确回答：RoBERTa 基础版在 {sum(bcr)} 条中只识别出 {bcr[0]} 条，{bcr[1]} 条被判为模糊回答，主要困难在于它与模糊回答的边界。"),
        ("table", "表4  原任务结果（官方测试集 308 条；神经模型为 seed42，括号内为三种子均值±标准差）",
         ["模型", "Accuracy", "Macro-F1", "明确回答 F1", "模糊回答 F1", "明确不回答 F1"],
         [["多数类基线", f4(maj["accuracy"]), f4(maj["macro_f1"]), *[f4(dcf(maj, c)) for c in COARSE]],
          ["TF-IDF + LR", f4(tf["accuracy"]), f4(tf["macro_f1"]), *[f4(dcf(tf, c)) for c in COARSE]],
          ["SBERT + LR", f4(sb["accuracy"]), f4(sb["macro_f1"]), *[f4(dcf(sb, c)) for c in COARSE]],
          ["RoBERTa 基础版", f4(bb["accuracy"]), f"{f4(bb['macro_f1'])}（{bbs['macro_f1_mean']:.4f}±{bbs['macro_f1_std']:.4f}）", *[f4(dcf(bb, c)) for c in COARSE]],
          ["RoBERTa 组合改进", f4(bi["accuracy"]), f"{f4(bi['macro_f1'])}（{bis['macro_f1_mean']:.4f}±{bis['macro_f1_std']:.4f}）", *[f4(dcf(bi, c)) for c in COARSE]]],
         [3.0, 1.7, 3.6, 2.0, 2.0, 2.2]),
        ("p", f"实验报告阶段的组合改进同时叠加了类别权重、头尾截断和九类辅助头，三种子均值为 {bis['macro_f1_mean']:.4f}±{bis['macro_f1_std']:.4f}，比基础版高 {bis['macro_f1_mean'] - bbs['macro_f1_mean']:+.4f}，这个差值小于两组各自的标准差。在另一台 GPU 服务器上从头复现时，两者分别为 {repro['multiseed']['bert_base']['repro']} 和 {repro['multiseed']['bert_improved']['repro']}，差值方向反而相反。因此，RQ1 的结论是：句对微调稳定优于词汇特征和句向量基线；但同一配置在不同运行之间，三种子均值可以相差 0.03 以上，少量种子上的小幅差异不能当作改进的证据。这一点直接影响对 RQ3 的解读。"),
        ("h", "4.2 RQ2：跨场景迁移的边界"),
        ("table", "表5  QNLI 迁移结果（固定抽取的 308 条官方验证集子集）",
         ["实验设置", "Accuracy", "Macro-F1", "说明"],
         [["QNLI 多数类", f4(qmaj["accuracy"]), f4(qmaj["macro_f1"]), "简单参照"],
          ["QNLI TF-IDF + LR", f4(qtf["accuracy"]), f4(qtf["macro_f1"]), "只用 QNLI 标签训练"],
          ["源任务检查点零样本投影", f4(zs["accuracy"]), f4(zs["macro_f1"]), "不使用 QNLI 标签，按启发式映射聚合概率"],
          ["QNLI 上重新训练 RoBERTa", f4(ft["accuracy"]), f4(ft["macro_f1"]), "从通用 RoBERTa-base 初始化二分类头"]],
         [4.6, 1.8, 1.8, 6.6]),
        ("p", f"零样本投影的 Macro-F1 为 {f4(zs['macro_f1'])}，高于多数类的 {f4(qmaj['macro_f1'])}，但明显低于只用 QNLI 数据训练的 TF-IDF（{f4(qtf['macro_f1'])}）；在 QNLI 上重新训练的 RoBERTa 则达到 {f4(ft['macro_f1'])}（表5）。可见源任务学到的“回答清晰度”边界，不能直接充当“答案包含关系”的判据：模型学到的是政治访谈中的回应方式，把“明确回答”投影为“包含答案”只是启发式对应。能复用的是流程：迁移只新增了字段映射与标签映射，清洗、训练、评估和作图代码都没有改动。另一方面，重新训练从通用 RoBERTa-base 初始化，零样本投影则带着源任务参数，两者在初始化、输出头和监督信号上同时不同，所以这组对照不能说明源任务知识有害或无用。GPU 复现中，零样本投影与重新训练分别为 {f4(rv['transfer_zeroshot']['repro'])} 与 {f4(rv['transfer_finetuned']['repro'])}，排序不变。迁移结论只适用于这份 308 条的 QNLI 验证子集。"),
        ("h", "4.3 RQ3：标签层级监督的主结果"),
        ("p", f"九次训练的结果见表6 和图2。A 的测试 Macro-F1 三种子均值为 {ms(G['A']['test_macro_f1'])}，B 为 {ms(G['B']['test_macro_f1'])}，C 为 {ms(G['C']['test_macro_f1'])}。B 的均值比 A 高 {G['B']['test_macro_f1']['mean'] - G['A']['test_macro_f1']['mean']:.4f}，但这个差值小于任何一组的种子标准差，而且只在 2023 和 20240101 两个种子上成立：seed42 上 B 为 {f4(G['B']['test_macro_f1']['values'][0])}，低于 A 的 {f4(G['A']['test_macro_f1']['values'][0])}。按采访 url 的成对 bootstrap（{boot['n_groups']} 个采访组）中，B−A 的 95% 区间为 [{boot['results']['B-A']['ci95'][0]:.4f}, {boot['results']['B-A']['ci95'][1]:.4f}]，C−A 为 [{boot['results']['C-A']['ci95'][0]:.4f}, {boot['results']['C-A']['ci95'][1]:.4f}]，都包含 0。因此，当前证据不支持九类监督能稳定改善三类判断。"),
        ("table", "表6  A/B/C 三组在官方测试集上的结果（Macro-F1 与 Accuracy 为三种子均值±ddof=0 标准差，逐类 F1 为三种子均值；组别见表2）",
         ["组别", "seed\n42", "seed\n2023", "seed\n20240101", "Macro-F1\n均值±标准差", "Accuracy\n均值±标准差", "明确回答\nF1", "模糊回答\nF1", "明确不回答\nF1", "最佳\n轮次"],
         [[g, *[f4(v) for v in G[g]["test_macro_f1"]["values"]],
           ms(G[g]["test_macro_f1"]), ms(G[g]["test_accuracy"]),
           *[f"{G[g]['test_per_class_f1'][c]['mean']:.4f}" for c in COARSE], "/".join(map(str, G[g]["best_epoch"]))]
          for g in "ABC"],
         [0.9, 1.35, 1.35, 1.6, 2.3, 2.3, 1.55, 1.55, 1.9, 1.2]),
        ("fig", rel_path(final/"figures/final_abc_scores.png"), "图2  三组的逐种子测试 Macro-F1 与逐类 F1",
         "左图的点是每个种子的测试 Macro-F1，柱与误差线是三个种子的均值与总体标准差；右图是三个类别的测试 F1（三种子均值）。三组的种子波动与组间差距处在同一量级。B 的均值略高主要来自明确不回答，C 在模糊回答上最好、在明确不回答上最差。"),
        ("p", f"按类别看，B 的均值差异主要来自明确不回答：F1 为 {G['B']['test_per_class_f1']['Clear Non-Reply']['mean']:.4f}，A 为 {G['A']['test_per_class_f1']['Clear Non-Reply']['mean']:.4f}；明确回答反而下降，{G['B']['test_per_class_f1']['Clear Reply']['mean']:.4f} 对 {G['A']['test_per_class_f1']['Clear Reply']['mean']:.4f}。C 的 Accuracy 最高（{G['C']['test_accuracy']['mean']:.4f}），明确不回答的 F1 却最低（{G['C']['test_per_class_f1']['Clear Non-Reply']['mean']:.4f}）。从预测分布看，C 在 seed42 与 2023 上预测模糊回答的数量明显多于 A；模糊回答下有五个子类，按父类求和会累积更多概率。B 与 C 的预测分布在种子之间的变化也比 A 大，例如 B 的 seed42 只预测了 {pred_cnt[('B', 42)].get('Clear Reply', 0)} 条明确回答。验证集与测试集的排序并不一致：C 的三类验证 Macro-F1 均值最高（{G['C']['val_coarse_macro_f1']['mean']:.4f}），在测试集上却最低（图3）。验证集只有 646 条，依靠它挑选设置本身也有噪声。"),
        ("fig", rel_path(final/"figures/final_val_curves.png"), "图3  三类验证集 Macro-F1 的逐轮变化",
         "每条曲线对应一个种子，圆点标出按三类验证 Macro-F1 选出的检查点。三组都在第 3 或第 4 轮达到最佳，没有提前早停。C 的验证分数整体较高，但这一优势没有延续到测试集，说明 646 条验证样本上的差距不足以可靠地区分三组设置。"),
        ("p", f"作为对照，A 与实验报告中 RoBERTa 基础版的配置相同，只是运行设备和数值精度不同。它的三种子均值 {G['A']['test_macro_f1']['mean']:.4f}，介于报告运行的 {bbs['macro_f1_mean']:.4f} 与 GPU 复现的 {repro['multiseed']['bert_base']['repro'].split('±')[0]} 之间。同一配置在三次独立运行之间的差异，与 A、B 之间的差距处在同一量级，这也说明 0.02 左右的差距不足以判断层级监督是否有效。C 若改用硬路径解码（先取九类最大值，再映射到父类），三个种子中分别有 {'、'.join(f'{r['disagreement_rate']*100:.0f}%' for r in dec)} 的测试样本父类改变，Accuracy 由 {min(r['aggregated_accuracy'] for r in dec):.2f}–{max(r['aggregated_accuracy'] for r in dec):.2f} 降到 {min(r['hard_path_accuracy'] for r in dec):.2f}–{max(r['hard_path_accuracy'] for r in dec):.2f}，Macro-F1 在两个种子上下降、一个种子上略升。这与 Thomas 等人[1]中 RoBERTa-base 两步推断弱于直接分类的结果方向一致，也印证了 Plaud 等人[9]的观点：层级模型的推理规则会显著改变结论。"),
        ("p", f"九类头本身的判别能力有限。在 10 月 13 日的事后补充分析中，按三位标注者多数投票重建九类金标后，308 条测试样本中有 {an['fine_majority_n']} 条有确定的九类标签，它们的父类与官方三类金标全部一致（{an['fine_majority_parent_equals_gold']['n']}/{an['fine_majority_n']}）。在这些样本上，B 辅助头与 C 九类头的九类 Accuracy 分别为 {ms(ftest['B']['accuracy'])} 与 {ms(ftest['C']['accuracy'])}，Macro-F1 为 {ms(ftest['B']['macro_f1_present_classes'])} 与 {ms(ftest['C']['macro_f1_present_classes'])}，都低于两者在验证集上的 {G['B']['val_fine_macro_f1']['mean']:.4f} 与 {G['C']['val_fine_macro_f1']['mean']:.4f}（验证集同时用于选模，数值偏乐观）。在全部 308 条测试样本上，即使只要求预测与任一标注者相同，命中率也只有 {ftest['B']['any_annotator_match_all308']['mean']:.2f} 与 {ftest['C']['any_annotator_match_all308']['mean']:.2f}；作为参照，两位标注者之间九类标签相同的比例为 {an['pairwise_agreement_fine']:.2f}。逐类看，两个九类头识别得较好的是 Explicit（F1 约 {pc_f1(['Explicit'])}）和明确不回答下的三类（F1 为 {pc_f1(['Declining to answer', 'Claims ignorance', 'Clarification'])}）；模糊回答下除 Dodging（{pc_f1(['Dodging'])}）外，Implicit、General、Partial/half-answer 与 Deflection 几乎无法区分（F1 为 {pc_f1(['Implicit', 'General', 'Partial/half-answer', 'Deflection'])}）。原论文也指出，模糊回答内部（如 General 与 Implicit、Deflection、Dodging 之间）的标注分歧较大[1]。九类信号在模糊回答内部噪声很大，这是九类监督难以转化为三类收益的一个直接原因。"),
    ]
    th = lambda s, d: next(r for r in cons["rows"] if r["seed"] == s and r["split"] == "test" and r["definition"] == d)
    vg = cons["val_error_gap_by_seed"]
    res += [
        ("h", "4.4 RQ3：多任务两个输出头的一致性"),
        ("table", "表7  B 组两个输出头的一致性与错误率（官方测试集）",
         ["种子", "定义", "一致率", "一致子组错误率（n）", "不一致子组错误率（n）", "同覆盖率置信\n基线错误率"],
         [[str(s), {"hard": "硬路径", "aggregated": "聚合"}[d], f"{th(s, d)['consistency_rate']:.3f}",
           f"{th(s, d)['consistent']['error_rate']:.3f}（{th(s, d)['consistent']['n']}）",
           f"{th(s, d)['inconsistent']['error_rate']:.3f}（{th(s, d)['inconsistent']['n']}）",
           f"{th(s, d)['confidence_baseline_same_coverage']['error_rate']:.3f}"] for d in ("hard", "aggregated") for s in seeds],
         [1.8, 1.6, 1.6, 3.4, 3.6, 3.4]),
        ("p", f"B 两个头的一致性见表7 和图4。按硬路径定义，一致率在 {min(th(s, 'hard')['consistency_rate'] for s in seeds):.2f}–{max(th(s, 'hard')['consistency_rate'] for s in seeds):.2f} 之间。验证集上三个种子的不一致子组错误率都低于一致子组（差值 {'、'.join(f'{v:+.3f}' for v in vg['hard'])}）；测试集上有两个种子的一致子组错误率反而更高。方向与“越一致越可靠”相反，也与旧协议下 B 组 seed42 的历史探索结果相同（outputs/logs/run_hierarchy.log 记录一致率 0.4286，一致子组 Accuracy 0.4545，不一致子组 0.7614）。拆开类别构成后，原因比较清楚：不一致子组中，主头几乎全部预测模糊回答（三个种子分别为 {'、'.join(f'{th(s, 'hard')['inconsistent']['pred_composition']['Ambivalent Reply']}/{th(s, 'hard')['inconsistent']['n']}' for s in seeds)}），这些样本的金标也以模糊回答为主，于是错误率低；明确回答的预测全部、明确不回答的预测绝大多数（78%–88%）集中在一致子组。由于硬路径不一致子组中主头从未预测明确回答，在“硬路径不一致且金标为明确回答”的样本上，三个种子必然一律判错。这说明硬路径一致性主要反映“主头是否预测了多数类”，而不是可靠性。"),
        ("p", f"按聚合定义，一致率约为 0.95，不一致的 {min(th(s, 'aggregated')['inconsistent']['n'] for s in seeds)}–{max(th(s, 'aggregated')['inconsistent']['n'] for s in seeds)} 条测试样本错误率较高（{'、'.join(f'{th(s, 'aggregated')['inconsistent']['error_rate']:.3f}' for s in seeds)}，一致子组为 {'、'.join(f'{th(s, 'aggregated')['consistent']['error_rate']:.3f}' for s in seeds)}），方向与假设一致，验证集上也是如此。但在同等覆盖率下，直接取主头最大概率最高的样本，错误率为 {'、'.join(f'{th(s, 'aggregated')['confidence_baseline_same_coverage']['error_rate']:.3f}' for s in seeds)}，与一致子组几乎相同；可见聚合一致性并没有提供超出主头置信度的信息。综合两种定义，当前结果不支持直接把两个头的一致性当作置信信号。"),
        ("fig", rel_path(final/"figures/final_consistency.png"), "图4  B 组两种一致性定义下的测试集错误率",
         "蓝色是一致子组，红色是不一致子组，灰色是覆盖率与一致子组相同时、按主头最大概率挑出的样本。硬路径定义下，不一致子组的错误率在两个种子上更低；聚合定义下，一致子组与置信基线几乎重合。两种定义都没有优于简单的置信度筛选。"),
        ("h", "4.5 误判案例分析"),
        ("p", f"案例按测试集评估之前写定的规则挑选，保留样本编号以便回溯。规则 R1：九个模型全部判错时，每个金标类别取行号最小的一条；R2/R3：A 三个种子全对而 C 全错，或反之；R4：A 全错而 B 全对；R5：B 主头三个种子全错、且硬路径三个种子都不一致时，取主头置信度最高的一条。九个模型全部判错的测试样本有 {rules['candidate_counts']['all_nine_wrong']} 条（其中 {lb['all_nine_wrong']['disagree']} 条三位标注者的父类判断不一致）；A 全对而 C 全错的有 {rules['candidate_counts']['A_right_C_wrong']} 条，A 全错而 C 全对的有 {rules['candidate_counts']['A_wrong_C_right']} 条，A 全错而 B 全对的有 {rules['candidate_counts']['A_wrong_B_right']} 条。组间差异很少稳定地落在同一批样本上，多数差异来自种子层面的波动。选出的五条案例见表8，分析如下。"),
    ]
    rows8 = []
    texts = json.loads((final/"evaluation/cases_text.json").read_text())["cases"]
    ann_tab = pd.read_csv(ann_dir/"test_annotator_labels.csv").set_index("sample_id")
    head_col = {"B": "aux_pred_fine", "C": "pred_fine"}
    for k, note in enumerate(notes, 1):
        r = sel[sel.sample_id == note["sample_id"]].iloc[0]
        row = texts[note["sample_id"]]
        answer = row["interview_answer"]
        assert note["evidence"] in answer, ("证据句不是回答原文", note["sample_id"])
        # 案例分析中引用的标注者标签与九类头预测，逐条对照官方数据与预测文件
        assert ann_tab.loc[note["sample_id"], ["annotator1", "annotator2", "annotator3"]].tolist() == note["annotators"], note["sample_id"]
        for g, col in head_col.items():
            got = [pd.read_csv(final/"jobs"/f"{g}_seed{s}"/"test_predictions.csv").set_index("sample_id").loc[note["sample_id"], col]
                   for s in seeds]
            assert got == note["fine_heads_by_seed"][g], (note["sample_id"], g, got)
        pred = "\n".join(f"{g}：" + "/".join(SHORT_ABBR[r[f'{g}_{s}']] for s in seeds) for g in "ABC")
        rows8.append([f"{note['sample_id'].split(':', 1)[1]}（{r['rule']}）", row["question"].strip(), note["evidence"],
                      SHORT[r["gold"]], pred, note["type"]])
    res += [("table", "表8  按规则挑选的误判案例（预测按种子 42/2023/20240101 顺序；明确=明确回答，模糊=模糊回答，不答=明确不回答）",
             ["样本（规则）", "子问题", "回答中的证据句", "金标", "各组预测", "错误类型"], rows8,
             [2.15, 2.85, 3.75, 1.9, 3.3, 2.55], False)]
    for k, note in enumerate(notes, 1):
        res.append(("p", f"（{k}）{note['sample_id'].split(':', 1)[1]}，{note['type']}。{note['analysis']}"))
    res += [
        ("h", "4.6 性能变化的来源与结论的适用范围"),
        ("p", f"综合 RQ1–RQ3，性能变化主要来自四个方面。数据分布：类别不平衡与长回答使 Accuracy 偏向模糊回答。实验报告的长度分层显示，回答超过 300 词的 {int(tf_long['样本数'])} 条测试样本中模糊回答占 {int(long_cnt['Ambivalent Reply'])} 条，TF-IDF 在这一档的 Accuracy 升到 {tf_long['Accuracy']:.2f}，Macro-F1 却只有 {tf_long['Macro-F1']:.2f}，长回答上的高准确率主要来自多数类。"),
        ("p", f"标签边界：主要错误集中在明确回答与模糊回答之间，而这条边界本身也是人工标注分歧最大的地方。三位标注者在 {lb['n_disagree']} 条测试样本上的父类判断不一致；金标为明确回答的 {ub['Clear Reply']['n']} 条中，三人父类一致的只有 {ub['Clear Reply']['unanimous']} 条，比例低于模糊回答（{ub['Ambivalent Reply']['unanimous']}/{ub['Ambivalent Reply']['n']}）和明确不回答（{ub['Clear Non-Reply']['unanimous']}/{ub['Clear Non-Reply']['n']}）。三组模型在有分歧样本上的三类错误率为 {rng_(dis_m)}，约为标注者一致样本（{rng_(una_m)}）的两倍（表9）；九个模型全部判错的 {lb['all_nine_wrong']['n']} 条中有 {lb['all_nine_wrong']['disagree']} 条属于有分歧样本，而全部判对的 {lb['all_nine_right']['n']} 条中只有 {lb['all_nine_right']['disagree']} 条。模型的三类错误中，还有 {rng_([v * 100 for v in match_m], '{:.0f}')}% 的预测与至少一位标注者的父类判断相同。可见相当一部分“错误”落在人工判断本身也不统一的边界上，案例中的概括性表态（test:11）、局部“不知情”的作用范围（test:57）、明确拒答被话题转移稀释（test:32）和先直接回应后展开立场（test:30）均存在标注者父类分歧（仅省略问句的 test:299 三位标注者一致标为 Explicit）。作为参照，三位标注者两两之间父类判断相同的比例只有 {an['pairwise_agreement_coarse']:.2f}。"),
        ("table", "表9  标注者父类分歧与三类错误率（官方测试集，事后补充分析；三种子均值±标准差）",
         ["组别", f"标注者一致（{lb['n_unanimous']} 条）\n的错误率", f"有分歧（{lb['n_disagree']} 条）\n的错误率", "错误中与某位标注者\n父类相同的比例"],
         [[{"A": "A 扁平三分类", "B": "B 多任务", "C": "C 九类后聚合"}[g], ms(lb["by_group"][g]["error_rate_unanimous"]),
           ms(lb["by_group"][g]["error_rate_disagree"]), ms(lb["errors_matching_an_annotator_parent"][g])] for g in "ABC"],
         [3.0, 4.2, 4.2, 4.6]),
        ("p", f"来源群体：官方测试集与开发数据共享 {shared_urls}/{boot['n_groups']} 场采访（与训练集 {lk['train∩test']} 场、与验证集 {lk['val∩test']} 场，覆盖 118/308 条即 38.31% 的测试样本），不同发言人的类别构成也不同，分组结果只能作为描述统计，不能估计泄漏带来的具体分数。模型表示：句对微调明显优于词袋和冻结句向量，但九类监督的收益被种子与运行之间的差异淹没；九类头在模糊回答内部几乎无法区分子类，两个输出头的一致性也没有提供超出主头置信度的可靠性信息。"),
        ("p", f"这些结论的适用范围有限：英文的美国总统新闻发布会问答；固定 revision 的 QEvasion，以及这份已在历史实验中使用过的 308 条测试集；三个种子的 RoBERTa-base；QNLI 的 308 条验证子集。标注者分歧分析依赖公开的三份非专家标注，专家裁定的九类结果没有公开，{an['fine_no_majority_n']} 条没有多数票的样本无法做九类评估。更可靠的检验需要更多种子、独立的新测试样本，以及对九类辅助信息更有针对性的利用方式，例如只在验证集上确定、用辅助头修正明确回答的决策规则。本文没有在测试集上尝试这类规则，以免根据测试结果调整实验。"),
    ]
    B["实验结果展示"] = res
    B["将实现的代码和结果上传到Github"] = [
        ("pl", f"代码与结果仓库：{REPO}（默认分支 main，提交 {commit}）。其中，src/final_protocol.py 定义冻结协议与官方层级；src/final_hierarchy.py 与 src/run_final_hierarchy.py 负责 A/B/C 的训练与推理；src/final_evaluate.py 负责评估、一致性诊断、bootstrap 与案例挑选；src/final_annotator_analysis.py 负责基于标注者的补充分析；tools/check_final_hierarchy.py 与 tools/verify_final_hierarchy.py 分别是代码检查与独立核验。"),
        ("pl", "正式运行的逐轮记录、验证集与测试集预测、评估结果和图表位于 results/final-hierarchy-20260929/，补充分析的结果位于 results/final-annotator-analysis-20261013/。RQ1、RQ2 复用的实验报告阶段结果（指标文件及其 SHA-256 清单）位于 results/lab-20260920/，对应代码也在仓库主分支中。最佳检查点体积较大，没有放进仓库，仓库只记录其 SHA-256（results/final-hierarchy-20260929/server_checkpoint_sha256.txt）。本文与配套的 HTML 说明文档由 paper/build_final_paper.py 和 paper/build_html.py 从上述结果文件同源生成，文中数字都可以回溯到这些文件。"),
    ]
    return B


# ---------------------------------------------------------------- 写入 Word
def txt(el):
    return "".join(t.text or "" for t in el.iter(qn("w:t")))


def mk(tag, **attrs):
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn(k), str(v))
    return e


def run(text, bold=False, size=None, font_ascii=None, font_ea=None, color=None, underline=False):
    r = mk("w:r"); pr = mk("w:rPr")
    if font_ascii or font_ea:
        fa = {}
        if font_ascii:
            fa["w:ascii"] = font_ascii; fa["w:hAnsi"] = font_ascii; fa["w:cs"] = font_ascii
        if font_ea:
            fa["w:eastAsia"] = font_ea
        pr.append(mk("w:rFonts", **fa))
    if bold:
        pr.append(mk("w:b"))
    if color:
        pr.append(mk("w:color", **{"w:val": color}))
    if underline:
        pr.append(mk("w:u", **{"w:val": "single"}))
    if size:
        pr.append(mk("w:sz", **{"w:val": size})); pr.append(mk("w:szCs", **{"w:val": size}))
    if len(pr):
        r.append(pr)
    t = mk("w:t"); t.text = text; t.set(qn("xml:space"), "preserve"); r.append(t)
    return r


def para_with_links(text, doc_part, indent=True, left=False):
    p = para("", indent=indent, left=left)
    parts = re.split(r"(https://github\.com/[\w./-]+)", text)
    for seg in parts:
        if not seg:
            continue
        if seg.startswith("https://github.com/"):
            rid = doc_part.relate_to(seg, RT.HYPERLINK, is_external=True)
            hl = mk("w:hyperlink", **{"r:id": rid, "w:history": "1"})
            hl.append(run(seg, color="0563C1", underline=True))
            p.append(hl)
        else:
            p.append(run(seg))
    return p


def para(text="", indent=True, bold=False, center=False, keep=False, size=None, spacing=None, left=False):
    p = mk("w:p"); pp = mk("w:pPr")
    if keep:
        pp.append(mk("w:keepNext"))
    if spacing:
        pp.append(mk("w:spacing", **spacing))
    if indent:
        pp.append(mk("w:ind", **{"w:firstLineChars": 200, "w:firstLine": 420}))
    if center or left:
        pp.append(mk("w:jc", **{"w:val": "center" if center else "left"}))
    if len(pp):
        p.append(pp)
    if text:
        p.append(run(text, bold, size))
    return p


def table(headers, rows, widths, usable, keep=True):
    ws = [round(usable * w / sum(widths)) for w in widths]
    t = mk("w:tbl"); pr = mk("w:tblPr")
    pr.append(mk("w:tblW", **{"w:w": sum(ws), "w:type": "dxa"}))
    pr.append(mk("w:jc", **{"w:val": "center"}))
    b = mk("w:tblBorders")
    for edge, sz in (("top", 12), ("bottom", 12)):
        b.append(mk(f"w:{edge}", **{"w:val": "single", "w:sz": sz, "w:space": 0, "w:color": "000000"}))
    for edge in ("left", "right", "insideH", "insideV"):
        b.append(mk(f"w:{edge}", **{"w:val": "nil"}))
    pr.append(b); pr.append(mk("w:tblLayout", **{"w:type": "fixed"}))
    mar = mk("w:tblCellMar")
    for edge in ("left", "right"):
        mar.append(mk(f"w:{edge}", **{"w:w": 57, "w:type": "dxa"}))
    pr.append(mar)
    t.append(pr)
    g = mk("w:tblGrid")
    for w in ws:
        g.append(mk("w:gridCol", **{"w:w": w}))
    t.append(g)
    all_rows = [headers] + rows
    for i, vals in enumerate(all_rows):
        tr = mk("w:tr"); trp = mk("w:trPr"); trp.append(mk("w:cantSplit"))   # 单元格内容不拆到两页
        if i == 0:
            trp.append(mk("w:tblHeader"))
        tr.append(trp)
        keep_row = i == 0 or (keep and i < len(all_rows) - 1)                 # 小表整表与下一行同页
        for j, (v, w) in enumerate(zip(vals, ws)):
            tc = mk("w:tc"); tcp = mk("w:tcPr"); tcp.append(mk("w:tcW", **{"w:w": w, "w:type": "dxa"}))
            if i == 0:
                bd = mk("w:tcBorders"); bd.append(mk("w:bottom", **{"w:val": "single", "w:sz": 6, "w:space": 0, "w:color": "000000"}))
                tcp.append(bd)
            tcp.append(mk("w:vAlign", **{"w:val": "center"})); tc.append(tcp)
            for line in str(v).split("\n"):
                p = para(line, indent=False, bold=(i == 0), center=(j > 0 or i == 0), size=18, keep=keep_row,
                         spacing={"w:before": 20, "w:after": 20, "w:line": 260, "w:lineRule": "auto"})
                tc.append(p)
            tr.append(tc)
        t.append(tr)
    return t


def fill_cell_after(cells, label, value, size=None):
    for i, c in enumerate(cells):
        if txt(c._tc).strip().rstrip("：") == label:
            # 合并单元格在 row.cells 中会重复出现，取标签之后第一个不同的单元格，并确认它原本是空栏
            target = next(x for x in cells[i + 1:] if x._tc is not c._tc)
            assert not txt(target._tc).strip(), (label, txt(target._tc))
            p = target.paragraphs[0]
            src = next((r for r in c.paragraphs[0].runs), None)
            r = p.add_run(value)
            if src is not None and src._r.rPr is not None:
                rpr = copy.deepcopy(src._r.rPr)
                if size is not None:
                    for tag in ("w:sz", "w:szCs"):
                        old = rpr.find(qn(tag))
                        if old is not None:
                            old.set(qn("w:val"), str(size))
                        else:
                            rpr.append(mk(tag, **{"w:val": size}))
                r._r.insert(0, rpr)
            elif size is not None:
                rpr = mk("w:rPr")
                rpr.append(mk("w:sz", **{"w:val": size})); rpr.append(mk("w:szCs", **{"w:val": size}))
                r._r.insert(0, rpr)
            return True
    return False


def write_docx(template: Path, blocks: dict, out: Path):
    d = Document(template)
    body = d.element.body
    sec = d.sections[0]
    usable = int((sec.page_width - sec.left_margin - sec.right_margin) / 635)   # EMU → twip
    # 表头与题目
    head = next(t for t in d.tables if "课程编号" in txt(t._tbl))
    for row in head.rows:
        cells = row.cells
        for label in ("学号", "姓名", "专业年级"):
            if any(txt(c._tc).strip() == label for c in cells):
                sz = 18 if label in ("学号", "专业年级") else None
                assert fill_cell_after(cells, label, STUDENT[label], size=sz), label
    title_cells = [c for row in head.rows for c in row.cells if txt(c._tc).strip() == "自拟题目"]
    assert title_cells, "未找到题目占位"
    ts = list(title_cells[0]._tc.iter(qn("w:t")))
    ts[0].text = TITLE
    for t in ts[1:]:
        t.text = ""
    # 正文
    figno = 0
    for heading, items in blocks.items():
        hs = [p for p in body.findall(qn("w:p")) if txt(p).strip() == heading]
        assert len(hs) == 1, (heading, len(hs))
        anchor = hs[0]
        for it in items:
            kind = it[0]
            if kind == "h":
                els = [para(it[1], indent=False, bold=True, keep=True, spacing={"w:before": 120})]
            elif kind == "p":
                els = [para(it[1])]
            elif kind == "pl":   # 含长路径的段落左对齐，并将 GitHub 链接设为原生可点击超链接
                els = [para_with_links(it[1], d.part, indent=True, left=True)]
            elif kind == "table":
                cap, headers, rows, widths = it[1:5]
                keep = it[5] if len(it) > 5 else True
                els = [para(cap, indent=False, bold=True, center=True, keep=True, size=20, spacing={"w:before": 120}),
                       table(headers, rows, widths, usable, keep), para("", indent=False, size=10)]
            elif kind == "fig":
                _, path, cap, expl = it
                figno += 1
                assert cap.startswith(f"图{figno} "), cap
                img_path = Path(path) if Path(path).is_absolute() else (ROOT / path)
                pic = d.add_paragraph(); pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pic.paragraph_format.keep_with_next = True
                pic.add_run().add_picture(str(img_path), width=min(Cm(15.0), sec.page_width - sec.left_margin - sec.right_margin))
                pel = pic._p; pel.getparent().remove(pel)
                els = [pel, para(cap, indent=False, center=True, size=20), para(expl)]
            for e in els:
                anchor.addnext(e); anchor = e
    # 参考文献方框：保留方框表格属性与列宽，直接格式化段落并移除多余空段，避免双倍行距跨页腰斩
    ref_head = [p for p in body.findall(qn("w:p")) if txt(p).strip() == "参考文献"]
    assert len(ref_head) == 1
    box = ref_head[0].getnext()
    while box is not None and box.tag != qn("w:tbl"):
        box = box.getnext()
    assert box is not None, "未找到参考文献方框"
    cell = box.find(".//" + qn("w:tc"))
    for p in list(cell.findall(qn("w:p"))):
        cell.remove(p)
    for ref in REFS:
        p = mk("w:p"); pp = mk("w:pPr")
        pp.append(mk("w:snapToGrid", **{"w:val": "0"}))
        pp.append(mk("w:jc", **{"w:val": "left"}))
        pp.append(mk("w:spacing", **{"w:before": 0, "w:after": 36, "w:line": 230, "w:lineRule": "exact"}))
        pp.append(mk("w:ind", **{"w:left": 400, "w:hanging": 400}))
        p.append(pp)
        p.append(run(ref, size=18, font_ascii="Times New Roman", font_ea="宋体"))
        cell.append(p)
    d.core_properties.author = STUDENT["姓名"]
    d.core_properties.title = TITLE
    d.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True); ap.add_argument("--final", required=True)
    ap.add_argument("--lab", required=True); ap.add_argument("--commit", required=True)
    ap.add_argument("--output", required=True); ap.add_argument("--blocks-json")
    ap.add_argument("--annotator", required=True, help="final_annotator_analysis.py 的输出目录")
    a = ap.parse_args()
    blocks = build_blocks(Path(a.lab), Path(a.final).resolve(), a.commit, Path(a.annotator).resolve())
    if a.blocks_json:
        Path(a.blocks_json).write_text(json.dumps({"title": TITLE, "student": STUDENT, "blocks": blocks, "refs": REFS},
                                                  ensure_ascii=False, indent=1))
    write_docx(Path(a.template), blocks, Path(a.output))
    print(a.output)


if __name__ == "__main__":
    main()
