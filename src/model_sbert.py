"""冻结 SBERT + LR：固定 train 拟合，固定 val 选择特征组合、C 和类别权重。
分类器家族与 TF-IDF 相同，但各自选参；结果差异不能仅归因于表示。"""
from __future__ import annotations

import hashlib
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import CACHE_DIR, METRIC_DIR, SEED, Timer, dump_json, get_logger, pick_device, set_seed, pinned_revision
from evaluate import compute_metrics, plot_confusion, record, save_predictions
from selection import validation_search

log = get_logger("sbert")

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
SEP = " [SEP] "
GRID = [
    {"variant": v, "C": C, "class_weight": cw}
    for v, C, cw in itertools.product(["pair", "concat", "joint"], [0.5, 1.0, 4.0], [None, "balanced"])
]


def _cache_key(texts, model_name) -> str:
    payload = [model_name, pinned_revision(model_name), list(texts)]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()[:24]


def encode(texts, model, model_name=MODEL_NAME) -> np.ndarray:
    """带磁盘缓存的编码，重复运行时不必反复推理。"""
    texts = list(texts)
    path = CACHE_DIR / f"emb_{_cache_key(texts, model_name)}.npy"
    if path.exists():
        return np.load(path)
    vec = model.encode(texts, batch_size=32, convert_to_numpy=True,
                       normalize_embeddings=True, show_progress_bar=False)
    np.save(path, vec)
    return vec


def build_features(splits, model_name=MODEL_NAME):
    """一次性编码所有文本，把三种组合方式作为列块挂回 DataFrame 的行号上。"""
    from sentence_transformers import SentenceTransformer

    device = pick_device()
    log.info("加载句向量模型 %s (device=%s)", model_name, device)
    with Timer("句向量模型加载", log):
        st = SentenceTransformer(model_name, device=device, revision=pinned_revision(model_name))
    emb = {}
    with Timer("全部文本编码", log) as t_enc:
        for sp, d in splits.items():
            a = encode(d.text_a, st, model_name)
            b = encode(d.text_b, st, model_name)
            j = encode(d.text_a + SEP + d.text_b, st, model_name)
            emb[sp] = {
                "pair": np.hstack([a, b, np.abs(a - b), a * b]),
                "concat": np.hstack([a, b]),
                "joint": j,
            }
    return emb, int(emb["train"]["joint"].shape[1]), t_enc.seconds


def run(splits, spec, tag: str = "", model_name: str = MODEL_NAME):
    set_seed()
    emb, dim, enc_seconds = build_features(splits, model_name)
    log.info("句向量维度 %d", dim)

    # 编码器冻结；索引可覆盖 train/val，但 LR 拟合严格只接收 train 行。
    pool = splits["train"]
    pool_feat = {v: np.vstack([emb["train"][v], emb["val"][v]]) for v in ("pair", "concat", "joint")}
    indexed_splits = dict(splits)
    indexed_splits["train"] = pool.assign(_row=np.arange(len(pool)))
    indexed_splits["val"] = splits["val"].assign(_row=np.arange(len(pool), len(pool) + len(splits["val"])))

    def fit_predict(cfg, tr, va):
        X = pool_feat[cfg["variant"]]
        clf = LogisticRegression(C=cfg["C"], class_weight=cfg["class_weight"],
                                 max_iter=3000, random_state=SEED)
        clf.fit(X[tr._row.to_numpy()], tr.label_id.to_numpy())
        return clf.predict(X[va._row.to_numpy()])

    with Timer("句向量+LR 固定验证集网格搜索", log) as t_search:
        trials, selection_mode = validation_search(fit_predict, GRID, indexed_splits, spec)
    best = trials[0]
    log.info("最佳配置 %s", {k: v for k, v in best.items() if k != "cv_fold_scores"})

    variant = best["variant"]
    final = LogisticRegression(C=best["C"], class_weight=best["class_weight"],
                               max_iter=3000, random_state=SEED)
    final.fit(emb["train"][variant], pool.label_id.to_numpy())

    name = f"{tag}sbert_lr"
    d = splits["test"]
    proba = final.predict_proba(emb["test"][variant])
    pred = proba.argmax(1)
    m = compute_metrics(d.label_id.to_numpy(), pred, spec.labels)
    record(name, "test", m,
           {"encoder": model_name, "revision": pinned_revision(model_name),
            "config": {k: str(v) for k, v in best.items() if not k.startswith("val_")},
            "selection_protocol": selection_mode,
            "val_macro_f1": best["val_macro_f1"],
            "fit_rows": len(pool), "validation_rows": len(splits["val"]),
            "embedding_dim": dim,
            "feature_dim": int(pool_feat[variant].shape[1]),
            "encode_seconds": round(enc_seconds, 2),
            "search_seconds": round(t_search.seconds, 2)})
    save_predictions(d, pred, proba, spec.labels, name)
    plot_confusion(m["confusion_matrix"], spec.labels,
                   f"句向量({model_name.split('/')[-1]}) + LR 在 {spec.name} 测试集上的混淆矩阵",
                   f"fig_cm_{name}.png")
    log.info("[SBERT+LR] test Macro-F1=%.4f Acc=%.4f  (val %.4f)",
             m["macro_f1"], m["accuracy"], best["val_macro_f1"])
    dump_json({"selection_protocol": selection_mode, "trials": trials, "best": best,
               "encoder": model_name, "revision": pinned_revision(model_name), "embedding_dim": dim},
              METRIC_DIR / f"search_{name}.json")
    pd.DataFrame([{k: str(v) for k, v in r.items()} for r in trials]).to_csv(
        METRIC_DIR / f"search_{name}.csv", index=False)
    return m, best


if __name__ == "__main__":
    import sys

    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from data import load_task

    task = sys.argv[1] if len(sys.argv) > 1 else "qevasion"
    splits, spec, _ = load_task(task)
    run(splits, spec, "" if task == "qevasion" else f"{task}_")
