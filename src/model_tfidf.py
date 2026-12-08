"""TF-IDF + LR：所有配置只在固定 train 拟合，在固定 val 按 Macro-F1 选择。
比较 unigram 与 unigram+bigram，记录 class_weight。最终不合并验证集。"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from common import METRIC_DIR, SEED, Timer, dump_json, get_logger, set_seed
from data import joined_text
from evaluate import compute_metrics, plot_confusion, record, save_predictions
from selection import validation_search

log = get_logger("tfidf")

SEP = " [SEP] "

GRID = [
    {"ngram_range": ng, "class_weight": cw, "C": C}
    for ng, cw, C in itertools.product([(1, 1), (1, 2)], [None, "balanced"], [0.5, 1.0, 4.0])
]


def build(cfg, seed=SEED) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=cfg["ngram_range"],
                    lowercase=True,
                    sublinear_tf=True,
                    min_df=2,
                    max_df=0.9,
                    strip_accents="unicode",
                    max_features=200_000,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=cfg["C"],
                    class_weight=cfg["class_weight"],
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=seed,
                ),
            ),
        ]
    )


def run_majority(splits, spec, tag: str = ""):
    """多数类基线：Macro-F1 的简单参照，说明准确率在这个任务上有多不可信。"""
    pool = splits["train"]
    dummy = DummyClassifier(strategy="most_frequent").fit(
        joined_text(pool, SEP), pool.label_id.to_numpy()
    )
    name = f"{tag}majority"
    d = splits["test"]
    X = joined_text(d, SEP)
    pred = dummy.predict(X)
    m = compute_metrics(d.label_id.to_numpy(), pred, spec.labels)
    record(name, "test", m, {"strategy": "most_frequent"})
    save_predictions(d, pred, dummy.predict_proba(X), spec.labels, name)
    log.info("[多数类基线] test Macro-F1=%.4f Acc=%.4f", m["macro_f1"], m["accuracy"])
    return m


def top_features(pipe: Pipeline, labels, k: int = 15) -> dict:
    """导出每类权重最大的表面特征，支撑'基线依赖哪些表面词汇'的分析。"""
    vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    coef = pipe.named_steps["clf"].coef_
    out = {}
    for i, lab in enumerate(labels):
        w = coef[i] if coef.shape[0] > 1 else coef[0] * (1 if i == 1 else -1)
        idx = np.argsort(w)[::-1][:k]
        out[lab] = [{"feature": vocab[j], "weight": round(float(w[j]), 4)} for j in idx]
    return out


def run(splits, spec, tag: str = "", grid=None):
    set_seed()
    grid = grid or GRID
    pool = splits["train"]

    def fit_predict(cfg, tr, va):
        return build(cfg).fit(joined_text(tr, SEP), tr.label_id.to_numpy()).predict(joined_text(va, SEP))

    with Timer("TF-IDF 固定验证集网格搜索", log) as t_search:
        trials, selection_mode = validation_search(fit_predict, grid, splits, spec)
    best = trials[0]
    log.info("最佳配置 %s", {k: v for k, v in best.items() if k != "cv_fold_scores"})

    with Timer("TF-IDF 训练集拟合", log) as t_fit:
        final = build(best).fit(joined_text(pool, SEP), pool.label_id.to_numpy())

    name = f"{tag}tfidf_lr"
    d = splits["test"]
    proba = final.predict_proba(joined_text(d, SEP))
    pred = proba.argmax(1)
    m = compute_metrics(d.label_id.to_numpy(), pred, spec.labels)
    dim = len(final.named_steps["tfidf"].vocabulary_)
    record(
        name, "test", m,
        {"config": {k: str(v) for k, v in best.items() if not k.startswith("val_")},
         "selection_protocol": selection_mode,
         "val_macro_f1": best["val_macro_f1"],
         "fit_rows": len(pool), "validation_rows": len(splits["val"]),
         "vector_dim": dim,
         "search_seconds": round(t_search.seconds, 2),
         "fit_seconds": round(t_fit.seconds, 2)},
    )
    save_predictions(d, pred, proba, spec.labels, name)
    plot_confusion(m["confusion_matrix"], spec.labels,
                   f"TF-IDF + LR 在 {spec.name} 测试集上的混淆矩阵", f"fig_cm_{name}.png")
    log.info("[TF-IDF+LR] test Macro-F1=%.4f Acc=%.4f  (val %.4f)",
             m["macro_f1"], m["accuracy"], best["val_macro_f1"])

    dump_json({"selection_protocol": selection_mode, "trials": trials, "best": best,
               "vector_dim": dim, "top_features": top_features(final, spec.labels)},
              METRIC_DIR / f"search_{name}.json")
    pd.DataFrame([{k: str(v) for k, v in r.items()} for r in trials]).to_csv(
        METRIC_DIR / f"search_{name}.csv", index=False)
    return m, final, best
