# 对话问答回避检测与跨场景迁移分析

深圳大学《自然语言处理》实验。作者：李文俊，2023150001。

采用 QEvasion 官方训练/测试数据，比较 TF-IDF + LR、冻结 SBERT + LR、RoBERTa 句对微调，并迁移到 GLUE QNLI。

本次实验采用统一固定划分：QEvasion train/val/test 为 **2710/646/308**；各模型只在 train 拟合、按同一 val 的 Macro-F1 选择配置或检查点，不合并验证集。完整协议与证据说明见 [docs/lab_reproduction.md](docs/lab_reproduction.md)。

## 从头运行

```bash
bash setup.sh
bash verify_repro.sh runs/reproduction-20260920
```

指定的输出目录必须不存在。默认配置使用 Apple MPS 或 CUDA，完整的多种子及消融实验需要数小时；不是只重算已有预测，也不会复用旧实验检查点或句向量缓存。保留已下载的固定 revision 原始数据与通用预训练模型。

随机种子：Python、NumPy 与 PyTorch 统一设种；RoBERTa 基础版与组合改进各用 42、2023、20240101 三个种子，单项消融与 QNLI 适配用 42；`PYTHONHASHSEED=42` 在解释器启动前设置。CUDA 上默认以 bf16 混合精度训练 RoBERTa，MPS 上为 fp32。

### 正式从头复现记录

2026-09-28 在另一台 Linux GPU 服务器（RTX 4080 SUPER 32 GB，驱动 595.71.05，CUDA 13）新建 Python 3.13.15 环境：除 PyTorch 换为 Linux 的 CUDA 13 构建并附带其 NVIDIA 运行库外，其余依赖按 `runs/lab-20260920/environment_freeze.txt` 逐版本安装；19 个训练源码文件与报告运行哈希一致。数据与预训练模型按固定 revision 预先下载，运行时离线读取：

```bash
env -i HOME=/root PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 HF_HOME=/root/autodl-tmp/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 bash verify_repro.sh runs/repro-gpu-20260928
```

空输出目录 19:45:16 开始、19:57:44 结束，退出码 0，`execution_mode=uninterrupted`；16 个模型、4928 条预测通过核验，并通过 `tools/independent_audit.py` 按官方数据逐行回溯金标的独立核验。与报告运行的逐模型对照见 `runs/lab-20260920/final_audit/reproduction.json`：非神经模型逐样本预测完全相同，RoBERTa 随硬件与数值精度变化（差值 -0.0441 至 +0.0554）。输出目录 `runs/repro-gpu-20260928/` 不含权重与句向量缓存（10 个文件的哈希记录在 `runs/repro-gpu-20260928.prep/remote_file_hashes.txt`）。本机另一次复现 `runs/repro-20260928` 在 GPU 运行确认正常后按用户决定停止，只作补充记录，见 `runs/repro-20260928.stopped.json`。详见 [docs/lab_reproduction.md](docs/lab_reproduction.md)。

只核对一次已完成运行的产物：

```bash
NLP_OUTPUT_DIR=runs/lab-20260920 .venv/bin/python tools/validate_run.py runs/lab-20260920
```

`run_status.json` 中完整流程退出码为 0，且 `metrics/verification.json` 的 `passed` 为 true，才表示该运行通过核验。核验会重算全部 16 个模型、4928 行预测的指标和概率，检查样本编号、标签顺序、数据清单哈希、实际训练行数与三种子统计；任何不符返回非零。

运行曾中断时，状态使用 `completed_resumed`，并在 `resume_execution.json` 保留各阶段记录；不得将其写成一次无中断执行。当前是否仍在训练请运行 `.venv/bin/python tools/lab_status.py runs/lab-20260920`，该命令检查实际进程和心跳，避免仅凭旧 `running` 字段判断。

## 文件组织

| 路径 | 内容 |
|---|---|
| `src/adapters.py`、`src/data.py` | 任务字段映射、清洗、版本固定、数据审计和划分清单 |
| `src/selection.py` | 固定 train/val 的超参数选择；探索性 OOF 辅助函数 |
| `src/model_tfidf.py`、`src/model_sbert.py` | 两组表示基线与验证集参数比较 |
| `src/model_bert.py`、`src/run_finetune.py` | RoBERTa 基础/组合改进、多种子与单项消融 |
| `src/transfer.py` | QNLI 基线、启发式标签投影及重新训练 |
| `src/error_analysis.py`、`src/summarize.py` | 描述性分组分析及统一指标表 |
| `src/run_clean.py` | 拒绝已有输出目录，记录完整流程时间/退出码/源码哈希 |
| `tools/validate_run.py` | 独立产物核验 |
| `tools/check_split_isolation.py` | 验证集独有词不得进入词表、选参不得访问 test 的回归检查 |
| `tools/independent_audit.py` | 从官方数据重建清洗与划分，逐行回溯金标并重算全部指标与三种子统计 |
| `tools/compare_reproduction.py` | 报告运行与从头复现运行的逐模型、逐样本对照 |
| `report/` | Word 报告、生成器与逐条分析案例说明；`fill_template.py` 把结果填进 `template_filled/` 下的课程原始模板副本 |
| `tools/verify_template_fill.py` | 核对模板原文、样式与表格未改，填写的数值、图号与字数符合要求 |
| `runs/lab-20260920/` | 本次修正后的完整实验输出，进度以 `run_status.json` 为准 |
| `runs/repro-gpu-20260928/` | 正式从头复现输出（不含权重与句向量缓存）及 `.exit`、`.console.log`、`.launch.json`、`.prep/` 记录 |
| `outputs/` | 历史实验与期末层级扩展，不能混入本次主对照 |

主评估标签顺序为 Clear Reply、Ambivalent Reply、Clear Non-Reply；原始 `Ambivalent` 映射到 `Ambivalent Reply`。主指标为 Macro-F1，同时保存 Accuracy、每类 P/R/F1、混淆矩阵和逐样本各类概率。

## 解释边界

官方测试集的 president、title、date、evasion_label 全部缺失；核心 question、interview_answer、clarity_label 无缺失。测试集与实际 train 仍共享部分采访 url，分组结果属于描述统计，不能估计泄漏的因果收益。发言人分析在开发数据上做探索性非嵌套 OOF，不作为无偏泛化估计。

QNLI 的实验测试集是从官方 validation 固定抽取的 308 条，非官方隐藏 test。源任务三类概率到 QNLI 两类的投影是启发式对应，不是严格语义等价；目标适配训练从通用 RoBERTa-base 开始，与直接加载源任务检查点的初始化不同。

MPS 不承诺跨运行逐位一致，CUDA bf16 与 MPS fp32 的神经模型结果也不相同。完整运行成功、预测与指标内部一致、跨运行数值一致是不同的核验对象；正式复现中组合改进相对基础版的三种子均值差为 -0.0572，报告运行为 +0.0103，两次运行都不支持组合改进带来稳定提升。

## 期末大作业：标签层级监督

研究问题：九类回避策略的监督能否改善三类回答清晰度判断？多任务两个输出头的一致性能否作为可靠性信号？

| 组别 | 训练目标 | 三类预测 |
|---|---|---|
| A 扁平三分类 | CE3 | 三类 softmax 取最大值 |
| B 粗细粒度多任务 | CE3 + 0.3·CE9 | 三类主头（九类辅助头只用于诊断） |
| C 九分类后聚合 | CE9 | 九类概率按父类求和后取最大父类 |

九类层级按 Thomas et al. (2024) 附录表 4 固定；三组共用数据清单、roberta-base 起点与超参数，都按三类验证集 Macro-F1 选检查点（C 先聚合九类验证概率），训练与选模阶段的测试集不带金标。

仓库已包含冻结好的 `protocol.json`、`protocol.sha256` 与三套正式结果目录（原始 `runs/` 目录与模型权重按 `.gitignore` 不入库）。注：`protocol.sha256` 是 `src/final_protocol.py` 中 `protocol_sha256()` 剔除 `source_sha256` 字段后按 `sort_keys=True` 序列化的规范 JSON 摘要，而非 `shasum -a 256 protocol.json` 的原始文件哈希。

```bash
# 仅当需要从本地实验报告运行目录重新冻结协议时运行（干净克隆直接使用仓库内 protocol.json）：
# python src/final_protocol.py --reference runs/lab-20260920/cache/data_report_qevasion.json

python tools/check_final_hierarchy.py runs/code_checks.json                                    # 15 项代码检查（自动创建输出目录）
PYTHONHASHSEED=42 python src/run_final_hierarchy.py --out runs/final-hierarchy-YYYYMMDD --protocol protocol.json
python src/final_evaluate.py runs/final-hierarchy-YYYYMMDD                                     # 读取测试金标，计算指标与诊断
python tools/verify_final_hierarchy.py runs/final-hierarchy-YYYYMMDD                           # 独立核验（可直接核验 results/final-hierarchy-20260929）
python src/final_figures.py results/final-hierarchy-20260929
```

正式运行 `final-hierarchy-20260929`：同一台 RTX 4080 SUPER（CUDA bf16），九次训练于 2026-09-29 02:04:48–02:14:10 完成，退出码 0；结果与核验记录见 `results/final-hierarchy-20260929/`（最佳检查点未入库，仅保留服务器侧 SHA-256：`results/final-hierarchy-20260929/server_checkpoint_sha256.txt`）。

| 组别 | 测试 Macro-F1（seed 42 / 2023 / 20240101） | 均值 ± 标准差（ddof=0） |
|---|---|---|
| A | 0.5536 / 0.5106 / 0.5630 | 0.5424 ± 0.0228 |
| B | 0.5181 / 0.5887 / 0.5828 | 0.5632 ± 0.0320 |
| C | 0.5529 / 0.5002 / 0.5415 | 0.5315 ± 0.0226 |

按采访 url 的成对 bootstrap：B−A 95% 区间 [−0.0146, 0.0607]，C−A [−0.0721, 0.0460]，均含 0。当前结果不支持九类监督稳定提升三类判断；两头一致性也没有优于同覆盖率的置信基线。

补充分析（2026-10-13，只读取冻结模型的预测，不训练、不选模）：官方测试集的 `evasion_label` 为空，但 `annotator1–3` 保留了三位标注者的九类标注。按原论文的多数投票规则重建九类金标（275 条），B 辅助头与 C 九类头的测试 Macro-F1 为 0.215 与 0.250；按标注者父类是否一致分组，三组模型在一致样本（224 条）上的三类错误率约 0.24–0.27，在有分歧样本（84 条）上约 0.51–0.52。结果见 `results/final-annotator-analysis-20261013/`。

课程论文在期末模板的 Word 另存副本上填写，说明文档从同一内容生成。`results/lab-20260920/` 是论文引用的实验报告结果副本（原 `runs/` 目录不入库），附 SHA-256 清单。

```bash
python src/final_annotator_analysis.py results/final-hierarchy-20260929 results/final-annotator-analysis-20261013
python paper/build_final_paper.py --template 期末模板副本.docx --final results/final-hierarchy-20260929 \
    --lab results/lab-20260920 --annotator results/final-annotator-analysis-20261013 \
    --commit <提交> --output 论文.docx --blocks-json docs/final/paper_blocks.json
python tools/verify_final_paper.py 期末模板副本.docx 论文.docx        # 只做了填写，模板原文与样式未改
python paper/build_html.py docs/final/paper_blocks.json docs/final/说明文档_标签层级监督分析.html
```

旧的 `src/hierarchy.py`、`src/run_hierarchy.py` 与 `outputs/` 中的 B 组结果属于旧协议下的历史探索，不进入上述对照。
