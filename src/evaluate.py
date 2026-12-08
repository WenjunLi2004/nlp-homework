"""统一评估：主指标 Macro-F1，辅助 Accuracy 与类别级 P/R/F1，外加混淆矩阵。

所有模型(稀疏基线、句向量、微调编码器、迁移模型)共用本模块，
保证"同一测试集、同一标签顺序、同一指标口径"。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from common import METRIC_DIR, PRED_DIR, dump_json, save_fig, setup_matplotlib


def compute_metrics(y_true, y_pred, labels: list[str]) -> dict:
    ids = list(range(len(labels)))
    acc = accuracy_score(y_true, y_pred)
    mp, mr, mf, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=ids, average="macro", zero_division=0
    )
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=ids, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=ids)
    return {
        "accuracy": float(acc),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {
            labels[i]: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            }
            for i in ids
        },
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "report_text": classification_report(
            y_true, y_pred, labels=ids, target_names=labels, zero_division=0, digits=4
        ),
    }


def plot_confusion(cm, labels, title: str, fname: str, normalize: bool = True):
    plt = setup_matplotlib()
    import seaborn as sns

    cm = np.asarray(cm, dtype=float)
    fig, axes = plt.subplots(1, 2 if normalize else 1, figsize=(9.0 if normalize else 4.8, 4.2))
    axes = np.atleast_1d(axes)

    sns.heatmap(
        cm.astype(int), annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=labels, yticklabels=labels, ax=axes[0], annot_kws={"size": 11},
    )
    axes[0].set_title("绝对计数")
    if normalize:
        row = cm.sum(axis=1, keepdims=True)
        row[row == 0] = 1
        sns.heatmap(
            cm / row, annot=True, fmt=".2f", cmap="Oranges", cbar=False, vmin=0, vmax=1,
            xticklabels=labels, yticklabels=labels, ax=axes[1], annot_kws={"size": 11},
        )
        axes[1].set_title("按真实类别归一化(行召回)")
    for ax in axes:
        ax.set_xlabel("预测标签")
        ax.set_ylabel("真实标签")
        ax.tick_params(axis="x", rotation=18)
        ax.tick_params(axis="y", rotation=0)
        ax.grid(False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return save_fig(fig, fname)


def save_predictions(df: pd.DataFrame, y_pred, proba, labels, name: str) -> Path:
    """逐样本落盘 gold / prediction / 各类别概率，供错误分析复用。"""
    out = pd.DataFrame(
        {
            "idx": np.arange(len(df)),
            "text_a": df.text_a.to_numpy(),
            "text_b": df.text_b.to_numpy(),
            "gold_id": df.label_id.to_numpy(),
            "gold": df.label.to_numpy(),
            "pred_id": np.asarray(y_pred),
            "pred": [labels[i] for i in np.asarray(y_pred)],
        }
    )
    out["correct"] = out.gold_id == out.pred_id
    if proba is not None:
        proba = np.asarray(proba)
        for i, lab in enumerate(labels):
            out[f"p_{lab.replace(' ', '_')}"] = proba[:, i]
    for extra in ("sample_id", "source_row", "group", "evasion_label", "president", "title"):
        if extra in df.columns:
            out[extra] = df[extra].to_numpy()
    path = PRED_DIR / f"predictions_{name}.csv"
    out.to_csv(path, index=False)
    return path


def record(name: str, split: str, metrics: dict, extra: dict | None = None) -> Path:
    payload = {"model": name, "split": split, **metrics}
    if extra:
        payload["meta"] = extra
    return dump_json(payload, METRIC_DIR / f"metrics_{name}_{split}.json")
