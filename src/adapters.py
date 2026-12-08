"""统一字段适配器。

跨场景迁移实验的核心：把任何"文本对分类"数据集折叠成同一张四列表
(``text_a`` / ``text_b`` / ``label`` / ``group``)，下游的 EDA、特征抽取、
训练、评估、错误分析全部只认这张表，不认原始数据集的字段名。

新增一个迁移数据集 = 新增一个 ``TaskSpec``，不需要改动任何模型代码。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

WS = re.compile(r"\s+")


def _clean(x) -> str:
    """统一空白字符：把换行、制表符、连续空格折叠成单个空格并去首尾空白。

    缺失值统一落成空串，避免 NaN 被 ``str()`` 变成字面量 ``"nan"``
    而在后续分组统计里被当成一个真实的组。
    """
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except (TypeError, ValueError):
        pass
    return WS.sub(" ", str(x)).strip()


@dataclass
class TaskSpec:
    """一个文本对分类任务的完整声明。"""

    name: str                       # 任务标识
    hf_path: str                    # HuggingFace 数据集路径
    hf_name: str | None             # 子配置名
    text_a: str                     # 映射到 text_a 的原始字段
    text_b: str                     # 映射到 text_b 的原始字段
    label_field: str                # 原始标签字段
    label_map: dict                 # 原始标签值 -> 规范标签名
    labels: list[str]               # 规范标签的固定顺序(决定混淆矩阵与索引)
    group_field: str | None         # 分组字段(泄漏检查)，None 表示样本独立
    split_map: dict[str, str]       # 规范划分名 -> 原始 split 名
    keep_fields: list[str] = field(default_factory=list)   # 需要保留的分析字段
    subsample: dict[str, int] | None = None                # 各划分下采样上限
    post: Callable[[pd.DataFrame], pd.DataFrame] | None = None
    text_a_desc: str = ""
    text_b_desc: str = ""
    desc: str = ""


# ---------------------------------------------------------------- 原任务

QEVASION = TaskSpec(
    name="qevasion",
    hf_path="ailsntua/QEvasion",
    hf_name=None,
    text_a="question",
    text_b="interview_answer",
    label_field="clarity_label",
    # 数据文件中的实际取值是 Ambivalent，任务书写作 Ambivalent Reply，此处显式记录映射
    label_map={
        "Clear Reply": "Clear Reply",
        "Ambivalent": "Ambivalent Reply",
        "Ambivalent Reply": "Ambivalent Reply",
        "Clear Non-Reply": "Clear Non-Reply",
    },
    labels=["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"],
    # 分组字段用 url 而不是 title：title 会撞车——"The President's News Conference"
    # 这一个标题就覆盖了 89 场不同的记者会，按 title 分组会把 46% 的训练样本
    # 并成一个巨型组，既让分组交叉验证的折严重失衡，也谈不上真正的采访级隔离。
    # url 与 (title, date) 一一对应，才是真正的采访标识。
    group_field="url",
    split_map={"train": "train", "test": "test"},
    keep_fields=["evasion_label", "president", "title", "date", "url",
                 "interview_question", "question_order"],
    text_a_desc="目标子问题 question",
    text_b_desc="完整回答 interview_answer",
    desc="美国总统新闻发布会问答的回答清晰度三分类(QEvasion, Thomas et al. 2024)",
)

# ---------------------------------------------------------------- 迁移任务

QNLI = TaskSpec(
    name="qnli",
    hf_path="nyu-mll/glue",
    hf_name="qnli",
    text_a="question",
    text_b="sentence",
    label_field="label",
    label_map={0: "Entailment", 1: "Not Entailment"},
    labels=["Entailment", "Not Entailment"],
    group_field=None,
    # QNLI 官方 test 标签为 -1(不公开)，因此用 validation 充当带标签测试集
    split_map={"train": "train", "test": "validation"},
    keep_fields=["idx"],
    # 下采样到与 QEvasion 同量级，保证"迁移的是流程而非算力"这一实验意图
    subsample={"train": 3448, "test": 308},
    text_a_desc="问题 question",
    text_b_desc="候选句 sentence",
    desc="问题-候选句是否包含答案的二分类(GLUE QNLI)",
)

REGISTRY: dict[str, TaskSpec] = {t.name: t for t in (QEVASION, QNLI)}

# 原任务标签 -> 迁移任务标签的投影，用于"直接迁移"零样本评估。
# 语义依据：只有"明确回答"才等价于"候选句确实包含答案"，
# 模糊回答与明确不回答都落入"未提供所需信息"。
CROSS_TASK_LABEL_PROJECTION = {
    ("qevasion", "qnli"): {
        "Clear Reply": "Entailment",
        "Ambivalent Reply": "Not Entailment",
        "Clear Non-Reply": "Not Entailment",
    }
}


def get_spec(name: str) -> TaskSpec:
    if name not in REGISTRY:
        raise KeyError(f"未注册的任务 {name!r}，可选：{list(REGISTRY)}")
    return REGISTRY[name]
