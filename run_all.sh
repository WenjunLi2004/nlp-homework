#!/usr/bin/env bash
# 对话问答回避检测与跨场景迁移分析 —— 一键复现
#
# 用法：  bash run_all.sh            默认配置，需要 CUDA 或 Apple MPS
#         LIGHT=1 bash run_all.sh    无 GPU 时的轻量配置（换小模型、单种子、不做消融）
# 前置：  bash setup.sh   （建虚拟环境并安装 requirements.txt）
#
# 全流程按依赖顺序串行执行，所有中间产物写入 outputs/。
set -euo pipefail
cd "$(dirname "$0")"
PY=./.venv/bin/python
export PYTHONHASHSEED=42
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "=============== [1/5] 探索性数据分析（原任务 + 迁移任务）==============="
$PY src/eda.py qevasion qnli

echo "=============== [2/5] 多数类基线 + TF-IDF + LR ==============="
$PY src/run_baselines.py qevasion

echo "=============== [3/5] 句向量表示 + LR ==============="
$PY src/model_sbert.py qevasion

echo "=============== [4/5] RoBERTa 句对微调：基础 / 改进 / 消融 ==============="
if [[ "${LIGHT:-0}" == "1" ]]; then
  $PY src/run_finetune.py --light
else
  $PY src/run_finetune.py
fi

echo "=============== [5/5] 跨场景迁移 + 错误分析 ==============="
$PY src/transfer.py
$PY src/error_analysis.py
$PY src/summarize.py

echo "全部完成。结果见 outputs/metrics、outputs/predictions、outputs/figures。"
