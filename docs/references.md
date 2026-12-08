# 参考文献（逐条核实，2026-09-19 访问 ACL Anthology / DBLP / 出版社页面）

## 核心

[1] Konstantinos Thomas, Giorgos Filandrianos, Maria Lymperaiou, Chrysoula Zerva,
    Giorgos Stamou. "I Never Said That": A dataset, taxonomy and baselines on
    response clarity classification. Findings of ACL: EMNLP 2024, pp. 5204–5233.
    DOI 10.18653/v1/2024.findings-emnlp.300
    → 本任务的数据集、两层标签体系与基线来源；论文页附代码与数据。

[2] Fabian Karl, Ansgar Scherp. HYDRA: A Multi-Head Encoder-only Architecture for
    Hierarchical Text Classification. EMNLP 2025, pp. 9292–9303.
    DOI 10.18653/v1/2025.emnlp-main.472
    → 把层级的每一层当成带独立标签空间的分类任务，共享编码器 + 层级专属参数，
      不引入图编码器或解码器。B 组借鉴这一结构思想，但原文 §4.3 使用各头 BCE
      和等权损失，本项目采用单标签 softmax CE3 + 0.3 CE9；应称作单标签适配，
      不称为同构或完整复现。原文：https://aclanthology.org/2025.emnlp-main.472.pdf

[3] Roman Plaud, Matthieu Labeau, Antoine Saillenfest, Thomas Bonald. Revisiting
    Hierarchical Text Classification: Inference and Metrics. CoNLL 2024, pp. 231–242.
    DOI 10.18653/v1/2024.conll-1.18
    → 指出层级分类常被当成普通多标签任务评估，推理方式与指标选择会显著改变结论，
      且理论上简单的基线常胜过复杂模型。是本文 C 组（层级解码）与
      "自洽性"分析的动机来源，不构成自洽性可用作置信信号的证据。

## 方法与资源

[4] Chi Sun, Xipeng Qiu, Yige Xu, Xuanjing Huang. How to Fine-Tune BERT for Text
    Classification? CCL 2019, LNCS 11856, pp. 194–206. arXiv:1905.05583
    → 原文 §5.3.1 的 head+tail 保留前 128 与后 382 个 token。
      本文按回答 token 预算取前 3/4 与后 1/4，是该思路的变体，并非复用原文比例。
      2026-09-24 复核：https://arxiv.org/pdf/1905.05583

[5] Nils Reimers, Iryna Gurevych. Sentence-BERT: Sentence Embeddings using Siamese
    BERT-Networks. EMNLP-IJCNLP 2019, pp. 3982–3992. DOI 10.18653/v1/D19-1410
    → 冻结句向量基线（all-mpnet-base-v2）的方法来源。

[6] Alex Wang, Amanpreet Singh, Julian Michael, Felix Hill, Omer Levy, Samuel R.
    Bowman. GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language
    Understanding. BlackboxNLP @ EMNLP 2018, pp. 353–355. DOI 10.18653/v1/W18-5446
    → 迁移任务 QNLI 的来源基准。

[7] Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, Percy Liang. SQuAD: 100,000+
    Questions for Machine Comprehension of Text. EMNLP 2016, pp. 2383–2392.
    DOI 10.18653/v1/D16-1264
    → QNLI 由 SQuAD 改造而来，句子级问答对转成"候选句是否包含答案"的二分类。

## 待核实（正文用到再补全页码）

- Liu et al. RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692, 2019.
- Song et al. MPNet: Masked and Permuted Pre-training for Language Understanding. NeurIPS 2020.
- Devlin et al. BERT: Pre-training of Deep Bidirectional Transformers. NAACL 2019.
