# 实验报告复现说明

本次修正将全部主对照统一为固定 train 拟合、固定 val 选择配置或检查点，官方 test 只用于汇总评估。运行名称为 `lab-20260920`；只有该目录存在 `metrics/verification.json` 且 `passed=true` 时，才能将它标记为完整核验通过。

本次首段执行在 2026-09-20 保存 9 个模型的结果后中断，未记录成功退出；2026-09-23 核查时训练进程已不存在。恢复前确认 19 个原始源码文件和全部 ML 依赖版本未变，并重算 2772 条已有预测。`tools/resume_lab_run.py` 从缺失阶段接续，`initial_attempt_status.json` 保留旧状态，`resume_execution.json` 记录复用文件的哈希、每一步时间与退出码。不得把中断续跑描述成一次无中断执行成功。最终状态与材料是否已通过检查，应读取实时状态和核验文件，不依据这段说明推断。

2026-09-28 复核：全部训练与分析已在 2026-09-24 10:48 完成，保存状态为 `completed_resumed`。全量核验重算 16 个模型、4928 条预测通过；原训练源码快照和保留阶段产物哈希一致。运行历史保留在原始日志、状态文件和内部核验清单，报告正文按用户要求聚焦方法、真实结果与核验范围；`uninterrupted_full_run_verified=false`、`bitwise_repeatability_tested=false` 保持原值。单次连续从头执行由下文的正式复现另行验证。最终文件与排版检查见 `docs/lab_acceptance.md`、`metrics/report_visual_verification.json` 和 `delivery_manifest.json`。

```bash
.venv/bin/python tools/lab_status.py runs/lab-20260920
```

该命令同时检查进程存活和心跳；仅有 `run_status.json` 中的 `running` 字样不代表训练仍在进行。

9 月 24 日复查发现上一段进程已消失。电源日志记录 9 月 23 日 21:38 合盖睡眠，后续多次维护睡眠，9 月 24 日 01:26 系统重新启动。该次续跑前已有 11 个模型、3388 条预测通过校验。新增 `tools/observe_lab_stage.py` 只记录 DataLoader 批次进展，不修改训练设置；两轮随机采样与最终随机数状态的一致性检查已通过。`stage_progress.json` 记录当前训练或评估批次，`lab_status.py` 同时显示该记录是否属于当前训练子进程。

## 正式从头复现（2026-09-28）

任务书要求“复现验证：重新启动环境后，从头运行一次完整流程”。报告运行 `lab-20260920` 是中断后续跑完成的，不满足单次连续执行的严格口径，因此另做一次正式复现。这次 GPU 运行在产生任何复现结果之前（2026-09-28 17:43:48）就登记为正式复现，没有按结果挑选，登记内容见 `runs/repro-gpu-20260928.launch.json`。

- 平台：另一台 Linux GPU 服务器，NVIDIA GeForce RTX 4080 SUPER 32 GB，驱动 595.71.05（nvidia-smi 显示 CUDA 13.2），Ubuntu 22.04.4，容器 CPU 配额 16 核。平台信息见 `runs/repro-gpu-20260928.prep/platform_evidence.txt`。
- 环境：新建 Python 3.13.15 虚拟环境。PyTorch 换为 Linux 的 2.14.0+cu130 构建，并附带 19 个平台包（cuda-*、nvidia-*、triton）；其余依赖与 `runs/lab-20260920/environment_freeze.txt` 逐版本一致。19 个训练源码文件与报告运行记录的 SHA-256 一致。
- 数据与模型：经 hf-mirror 按固定 revision 预先下载到 HF_HOME，运行时设 `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1` 离线读取，这一步不改变任何计算。
- 命令：见 README 的“正式从头复现记录”。输出目录 `runs/repro-gpu-20260928` 在运行前不存在。
- 结果：19:45:16 开始，19:57:44 结束，用时 748 秒，退出码 0。`metrics/verification.json` 的记录为 passed，16 个模型、4928 条预测，`execution_mode=uninterrupted`，`uninterrupted_full_run_verified=true`，`bitwise_repeatability_tested=false`。本机的独立核验 `runs/repro-gpu-20260928/final_audit/independent_audit.json` 通过，其中金标与文本不一致 0 条、指标差 0。
- 对照：见 `runs/lab-20260920/final_audit/reproduction.json`。
  - 多数类、TF-IDF、SBERT 和两个 QNLI 基线的逐样本预测完全相同。
  - RoBERTa 各次运行的 Macro-F1 差值在 -0.0441 至 +0.0554 之间。基础版三种子由 0.5293±0.0109 变为 0.5655±0.0218，组合改进由 0.5396±0.0162 变为 0.5083±0.0081；组合改进相对基础版的均值差由 +0.0103 变为 -0.0572。
  - QNLI 适配后训练由 0.8668 变为 0.8539，零样本投影由 0.4119 变为 0.3819。
  - 代码在 CUDA 上默认用 bf16 混合精度，而报告运行是 MPS fp32，因此神经模型不要求逐位一致。两次运行一致支持的结论写入报告，不一致的部分（组合改进的方向、单项消融的升降）在报告中如实说明。
- 取回：结果目录中 10 个 `.pt`/`.npy` 权重与句向量缓存（507 MiB）没有取回，它们的哈希见 `runs/repro-gpu-20260928.prep/remote_file_hashes.txt`；其余 103 个文件取回后逐一比对哈希，全部一致。环境准备日志也在 `runs/repro-gpu-20260928.prep/`。
- 本机复现 `runs/repro-20260928`：15:09:26 启动，期间 16:00:04–16:05:58 系统睡眠。确认 GPU 运行正常后，于 19:48:09 按用户决定停止，停止前完成 8 个模型。它只作补充记录，不作为无中断复现证据，见 `runs/repro-20260928.stopped.json`。

## 运行

在项目根目录执行：

```bash
bash setup.sh
bash verify_repro.sh runs/reproduction-20260920
```

输出目录必须尚不存在。脚本遇到缺少文件、运行失败或指标核对失败时返回非零。默认运行包括：

1. QEvasion 与 QNLI 数据读取、清洗、审计和 EDA。
2. 多数类与 12 组 TF-IDF 参数在固定验证集上比较。
3. 冻结句向量的 18 组 LR 参数在固定验证集上比较。
4. 基础/组合改进 RoBERTa 各 3 种子，3 组单种子消融。
5. QNLI 多数类与 TF-IDF 基线、源任务检查点零样本投影、目标任务重新训练。
6. 误差分析与结果汇总，独立核对全部 16 个模型的预测文件。

每一步由新 Python 进程执行。全新实验输出目录不复用旧的句向量、训练检查点或预测文件；允许读取 Hugging Face 已下载的不可变模型和原始数据快照。所有 revision 见 `src/common.py` 的 `REVISIONS`，实际依赖快照见运行目录中的 `environment_freeze.txt`。

## 固定协议

- QEvasion：清洗前 train=3448；清洗后开发数据=3356。按采访 url 分组得到 train=2710、val=646；官方 test=308。
- QNLI：从官方 train/validation 固定种子分层下采样 3448/308 条，前者再分 train=2758、val=690。这里的 test 是官方 validation 子集，不是隐藏测试标签。
- TF-IDF、SBERT 的词表/分类器拟合只用 train，超参只用 val，不合并 train+val 重训。
- RoBERTa 同样只用 train，通过 val Macro-F1 选检查点，保留最佳轮次与实际轮次。
- 固定标签顺序，预测文件保留 `sample_id`、原始行号、gold、pred、各类别概率。
- `PYTHONHASHSEED=42` 在解释器启动前设置；模型种子为 42、2023、20240101。
- MPS 不保证跨运行逐位一致。完整执行成功、文件内部一致性和跨运行数值一致性是不同的检查，本次不混写。

## 结果与证据

- `run_status.json`：开始/结束时间、完整流程退出码、运行期间源码是否改变及 SHA-256。
- `full_run.log`：完整标准输出与错误流。
- `resume_run.log`、`resume_execution.json`：中断后各次恢复的日志、阶段与退出状态。
- `cache/data_report_*.json`：全字段类型/缺失率、数据清理计数、标签分布与版本。
- `cache/split_manifest_*.json`：分区样本编号、金标及问答对 SHA-256。
- `metrics/metrics_*_test.json`：模型设置、指标、混淆矩阵及训练过程。
- `predictions/predictions_*.csv`：全部种子的逐样本预测。
- `metrics/verification.json`：16 个模型、4928 行预测的独立核验。
- `predictions/manual_reviewed_errors.csv`：完整阅读后的误判说明，保留原始金标。

误判分析表不会在新运行时凭规则自动重写。`report/manual_case_notes.json` 记录已阅读的案例，`tools/materialize_manual_cases.py` 会检查问题/回答一致性、引文是否为原文、样本是否仍被误判；若不足 10 例会报错，需重新人工阅读更多真实误判，不能用自动标签冒充逐条分析。

## 报告补充步骤

完整运行及核验成功后：

```bash
.venv/bin/python tools/materialize_manual_cases.py runs/reproduction-20260920
.venv/bin/python tools/report_plots.py runs/reproduction-20260920
.venv/bin/python tools/report_result_plots.py runs/reproduction-20260920
.venv/bin/python tools/evidence_summary.py runs/reproduction-20260920 > runs/reproduction-20260920/evidence_summary.txt
node tools/render_evidence.cjs runs/reproduction-20260920
```

文档生成器位于 `report/build_lab_report.py` 与 `report/report_results.py`。正式生成会要求核验通过，不会回退读取旧模型指标。生成后必须将 DOCX 渲染为逐页图片并检查排版。代码说明图与真实结果查看页均在图注中注明来源，不把绘制代码卡当作运行截图。

在具备 `python-docx`、Pillow、pandas 的文档 Python 环境中执行：

```bash
python report/build_lab_report.py --run runs/reproduction-20260920 --output report/实验报告_2023150001_李文俊.docx
python tools/verify_report.py report/实验报告_2023150001_李文俊.docx --run runs/reproduction-20260920
python report/export_walkthrough.py report/实验报告_2023150001_李文俊.docx report/说明文档.html --run runs/reproduction-20260920
node tools/verify_walkthrough.cjs report/说明文档.html report/实验报告_2023150001_李文俊.docx runs/reproduction-20260920/report_candidate/html_qa
```

提交用的 Word 报告按课程原始模板填写。先用 Microsoft Word 把任务书 `.doc` 另存为 `report/template_filled/template_word.docx`（LibreOffice 转换会改写模板字体名，不用），再执行：

```bash
python report/fill_template.py --run runs/reproduction-20260920 --template report/template_filled/template_word.docx --output runs/reproduction-20260920/report_template/实验报告_2023150001_李文俊.docx
python tools/verify_template_fill.py report/template_filled/template_word.docx runs/reproduction-20260920/report_template/实验报告_2023150001_李文俊.docx runs/reproduction-20260920 runs/reproduction-20260920/metrics/report_template_verification.json
```

`fill_template.py` 复用上述生成器产出的正文、表格与图片，只按模板位置摆放：老师方框内的要求与参考资料不动，内容写在方框和标题下方；表1–表5、表7 只填空白单元格，行数不够时照原行复制；“图1/图2/图3：____”只把下划线换成图题。`verify_template_fill.py` 检查样式、编号、主题等部件与模板完全一致，模板非空段落按原顺序逐字节保留，模板表格的属性、列宽与表头不变，并核对表内数值、图号与字数要求。

网页版说明文档由 `build_lab_report.py` 生成的同内容版本导出，带左侧目录；学校封面与教师评阅栏只在 Word 中。生成器的代码卡使用 macOS Menlo 字体；迁移到其他操作系统时需将字体路径替换为可用的等宽字体。`tools/render_evidence.cjs` 用本机独立的无头浏览器读取 `evidence_summary.txt` 并截图，浏览器和 Playwright 的路径可通过 `NLP_CHROME_PATH`、`NLP_PLAYWRIGHT_PATH` 指定。

`verify_report.py` 核对正文长度、各图解释长度、图号、主结果表、多种子表、消融表、迁移表、耗时记录和误判引用；`verify_walkthrough.cjs` 核对 Word 文件哈希、目录链接、内嵌图片以及桌面和手机视口的页面溢出。两者均不代替人工视觉检查。正式交付前还需逐页检查最新 DOCX 渲染图，并查看 HTML 检查生成的截图。

## 历史结果与大作业边界

原 `outputs/` 保存旧报告的历史实验与 Claude 正在研究的层级扩展；旧 TF-IDF/SBERT 曾在 train+val 训练池拟合，因此不与新主对照混合。`src/hierarchy.py`、`src/run_hierarchy.py` 属于期末扩展，未列入本实验报告完整运行流程。先完成实验报告核验，再开展层级方案的修改和训练。
