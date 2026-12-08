"""固定训练集与验证集选参；分组交叉验证函数仅用于探索性 OOF 分析。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold

from common import SEED, get_logger
from evaluate import compute_metrics

log = get_logger("selection")


def validation_search(fit_predict, grid_rows, splits, spec):
    """固定 train 拟合，固定 val 按 Macro-F1 选参；测试集不参与。"""
    trials = []
    for cfg in grid_rows:
        pred = fit_predict(cfg, splits["train"], splits["val"])
        m = compute_metrics(splits["val"].label_id.to_numpy(), pred, spec.labels)
        row = dict(cfg, val_macro_f1=m["macro_f1"], val_accuracy=m["accuracy"])
        trials.append(row)
        log.info("固定验证集选参 %s", row)
    trials.sort(key=lambda row: row["val_macro_f1"], reverse=True)
    return trials, "fixed_train_val_macro_f1"

N_FOLDS = 5


def make_pool(splits) -> pd.DataFrame:
    """训练池 = train + val，顺序固定，保证每次运行的折划分一致。"""
    return pd.concat([splits["train"], splits["val"]], ignore_index=True)


def folds(pool: pd.DataFrame, n_splits: int = N_FOLDS, seed: int = SEED):
    y = pool.label_id.to_numpy()
    if (pool.group != "").all():
        gk = GroupKFold(n_splits=n_splits)
        return list(gk.split(pool, y, groups=pool.group.to_numpy())), "GroupKFold(by group)"
    sk = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(sk.split(pool, y)), "StratifiedKFold"


def cv_search(fit_predict, grid_rows, pool, spec, n_splits: int = N_FOLDS):
    """对 grid_rows 中的每个配置做一次 K 折交叉验证，返回按均值排序的结果。

    ``fit_predict(cfg, tr_df, va_df) -> 预测的类别下标数组``
    """
    fold_idx, mode = folds(pool, n_splits)
    log.info("超参选择协议：%s，%d 折，训练池 %d 条", mode, n_splits, len(pool))
    trials = []
    for cfg in grid_rows:
        scores, accs = [], []
        for tr_i, va_i in fold_idx:
            tr, va = pool.iloc[tr_i], pool.iloc[va_i]
            pred = fit_predict(cfg, tr, va)
            m = compute_metrics(va.label_id.to_numpy(), pred, spec.labels)
            scores.append(m["macro_f1"])
            accs.append(m["accuracy"])
        row = dict(cfg)
        row.update(
            cv_macro_f1_mean=round(float(np.mean(scores)), 4),
            cv_macro_f1_std=round(float(np.std(scores)), 4),
            cv_accuracy_mean=round(float(np.mean(accs)), 4),
            cv_fold_scores=[round(s, 4) for s in scores],
        )
        trials.append(row)
        log.info("  %s", {k: v for k, v in row.items() if k != "cv_fold_scores"})
    trials.sort(key=lambda r: r["cv_macro_f1_mean"], reverse=True)
    return trials, mode
