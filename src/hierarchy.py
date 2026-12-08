"""大作业扩展：粗粒度—细粒度标签层级分析。

QEvasion 同时给了 3 类 clarity_label（粗）与 9 类 evasion_label（细）。
本模块回答三个问题：

  1. 这个层级在数据上到底是不是一棵严格的树？（build_taxonomy）
  2. 先预测细粒度再按层级映射回粗粒度，比直接预测粗粒度好还是差？（map_up）
  3. 多任务模型的主头与辅助头是否自洽？不自洽的样本是不是更容易错？（consistency）

约束：官方测试集的 evasion_label 为空，细粒度金标签只存在于训练池。
因此细粒度指标在验证集上报告，粗粒度指标仍在官方测试集上报告——
后者对所有对照组都是同一批 308 条，横向可比。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import METRIC_DIR, dump_json, get_logger
from evaluate import compute_metrics

log = get_logger("hierarchy")

# 细粒度标签的固定顺序（按训练池频次降序，决定混淆矩阵的行列顺序）
FINE_LABELS = ["Explicit", "Dodging", "Implicit", "Deflection", "General",
               "Declining to answer", "Claims ignorance", "Clarification",
               "Partial/half-answer"]


class FineSpec:
    """喂给 train_one 的最小 spec：只需要 name 与 labels。"""

    name = "qevasion_fine"
    labels = FINE_LABELS


def build_taxonomy(pool: pd.DataFrame, coarse_labels: list[str]) -> dict:
    """从数据里实测细类到粗类的映射，而不是照搬论文里的描述。

    返回映射表与纯度报告；纯度 < 1 说明该细类在标注中跨了粗类。
    """
    fine = pool.evasion_label.astype(str).str.strip()
    ct = pd.crosstab(fine, pool.label).reindex(columns=coarse_labels, fill_value=0)
    mapping, rows = {}, []
    for f in ct.index:
        counts = ct.loc[f]
        top = counts.idxmax()
        purity = float(counts.max() / counts.sum())
        mapping[f] = top
        rows.append({"fine": f, "coarse": top, "n": int(counts.sum()),
                     "purity": round(purity, 4),
                     "counts": {c: int(counts[c]) for c in coarse_labels}})
    rows.sort(key=lambda r: -r["n"])
    overall = float(ct.max(axis=1).sum() / ct.to_numpy().sum())
    report = {"mapping": mapping, "per_fine": rows,
              "n_fine": len(ct), "n_deterministic": sum(1 for r in rows if r["purity"] == 1.0),
              "overall_purity": round(overall, 6), "n_rows": int(len(pool))}
    log.info("层级实测：%d/%d 个细类映射完全确定，整体纯度 %.4f",
             report["n_deterministic"], report["n_fine"], overall)
    return report


def fine_splits(splits: dict, mapping: dict) -> dict:
    """在不改动切分的前提下，把标签列换成细粒度。

    train / val 用真实的 evasion_label；官方 test 没有细粒度金标签，
    这里放验证集进去，让 train_one 的内部评估落在细粒度验证集上，
    官方测试集的预测由调用方另行完成。
    """
    idx = {l: i for i, l in enumerate(FINE_LABELS)}
    out = {}
    for k in ("train", "val"):
        df = splits[k].copy()
        f = df.evasion_label.astype(str).str.strip()
        keep = f.isin(idx)
        if (~keep).any():
            log.info("  %s 丢弃细粒度标签缺失/越界样本 %d 条", k, int((~keep).sum()))
        df = df[keep].copy()
        df["label"] = f[keep].to_numpy()
        df["label_id"] = df["label"].map(idx).to_numpy()
        out[k] = df.reset_index(drop=True)
    out["test"] = out["val"].copy()        # 细粒度指标只能在验证集上报
    return out


def map_up(fine_pred: np.ndarray, mapping: dict, coarse_labels: list[str]) -> np.ndarray:
    """细粒度预测按实测层级映射回粗粒度。"""
    c_idx = {l: i for i, l in enumerate(coarse_labels)}
    lut = np.array([c_idx[mapping[f]] for f in FINE_LABELS])
    return lut[fine_pred]


def map_up_proba(fine_proba: np.ndarray, mapping: dict, coarse_labels: list[str]) -> np.ndarray:
    """细粒度概率按层级求和聚合成粗粒度概率——比先 argmax 再映射更充分地用了分布。"""
    out = np.zeros((len(fine_proba), len(coarse_labels)))
    c_idx = {l: i for i, l in enumerate(coarse_labels)}
    for j, f in enumerate(FINE_LABELS):
        out[:, c_idx[mapping[f]]] += fine_proba[:, j]
    return out


def align_aux(aux_proba: np.ndarray, aux_labels: list[str]) -> np.ndarray:
    """把辅助头的输出列对齐到 FINE_LABELS 的固定顺序。

    辅助头的类别集合由训练集里实际出现的标签决定，不保证等于全部 9 类，
    所以按名字对齐、缺失的类补零列，而不是按位置硬索引。
    """
    out = np.zeros((len(aux_proba), len(FINE_LABELS)))
    for j, f in enumerate(FINE_LABELS):
        if f in aux_labels:
            out[:, j] = aux_proba[:, aux_labels.index(f)]
    return out


@torch.no_grad()
def predict_both(model, loader, device, amp=(False, torch.float32)):
    """同时取出主头与辅助头的概率，用于自洽性分析。"""
    model.eval()
    use_amp, dtype = amp
    M, A = [], []
    for input_ids, mask, _, _ in loader:
        with torch.autocast("cuda", dtype=dtype, enabled=use_amp):
            logits, aux_logits = model(input_ids.to(device), mask.to(device))
        M.append(torch.softmax(logits.float(), -1).cpu().numpy())
        A.append(None if aux_logits is None
                 else torch.softmax(aux_logits.float(), -1).cpu().numpy())
    main = np.vstack(M)
    aux = None if A[0] is None else np.vstack(A)
    return main, aux


def consistency(main_pred: np.ndarray, aux_up_pred: np.ndarray,
                gold: np.ndarray, coarse_labels: list[str]) -> dict:
    """多任务模型主头与辅助头是否自洽，以及自洽性能不能当置信信号用。"""
    agree = main_pred == aux_up_pred
    n = len(gold)
    out = {
        "n": int(n),
        "consistency_rate": round(float(agree.mean()), 4),
        "n_consistent": int(agree.sum()),
        "n_inconsistent": int((~agree).sum()),
        "acc_overall": round(float((main_pred == gold).mean()), 4),
    }
    for tag, m in (("consistent", agree), ("inconsistent", ~agree)):
        if m.sum() == 0:
            continue
        out[f"acc_{tag}"] = round(float((main_pred[m] == gold[m]).mean()), 4)
        out[f"macro_f1_{tag}"] = round(
            compute_metrics(gold[m], main_pred[m], coarse_labels)["macro_f1"], 4)
    if out.get("acc_consistent") is not None and out.get("acc_inconsistent") is not None:
        out["acc_gap"] = round(out["acc_consistent"] - out["acc_inconsistent"], 4)
    return out


def save(report: dict, name: str):
    return dump_json(report, METRIC_DIR / f"{name}.json")
