"""错误分析。

回答任务书"数据处理分析"的四个问题：
  1. 哪个类别最难；
  2. TF-IDF 基线依赖了哪些表面线索；
  3. 预训练模型的提升来自哪个类别；
  4. 模型在不同发言人、不同采访、不同回答长度上是否有系统性差异。

第 4 问不能在官方测试集上做——测试集的 president / title 字段是空的。
因此按发言人与采访的分层分析改用训练池上的**折外预测**（GroupKFold，
每条样本的预测都来自没有见过它所在采访的那一折），既有分组字段又没有
信息泄漏。回答长度分层则在测试集上完成。
"""
from __future__ import annotations

import sys
import ast

sys.path.insert(0, __file__.rsplit("/", 1)[0])

import numpy as np
import pandas as pd

from common import METRIC_DIR, PRED_DIR, dump_json, get_logger, load_json, save_fig, setup_matplotlib
from data import load_task
from evaluate import compute_metrics, plot_confusion
from selection import folds, make_pool

log = get_logger("erroranalysis")

MODEL_ORDER = ["majority", "tfidf_lr", "sbert_lr", "bert_base", "bert_improved"]
MODEL_CN = {
    "majority": "多数类基线",
    "tfidf_lr": "TF-IDF + LR",
    "sbert_lr": "句向量 + LR",
    "bert_base": "RoBERTa 基础微调",
    "bert_improved": "RoBERTa 改进微调",
}


# ------------------------------------------------------------ 模型横向对比


def _as_tuple(v):
    """json 往返后 ngram_range 可能是 "(1, 2)" 也可能是 [1, 2]，统一成 tuple。"""
    if isinstance(v, str):
        v = ast.literal_eval(v)
    return tuple(v)


def load_metrics(names=MODEL_ORDER) -> dict:
    out = {}
    for n in names:
        p = METRIC_DIR / f"metrics_{n}_test.json"
        if p.exists():
            out[n] = load_json(p)
    return out


def plot_model_comparison(mts: dict):
    plt = setup_matplotlib()
    import seaborn as sns

    names = [n for n in MODEL_ORDER if n in mts]
    df = pd.DataFrame(
        [{"模型": MODEL_CN[n], "指标": k_cn, "数值": mts[n][k]}
         for n in names
         for k, k_cn in [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")]]
    )
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 8.0))
    sns.barplot(df, x="模型", y="数值", hue="指标", ax=axes[0],
                palette=["#9EC9E2", "#1f77b4"])
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="%.3f", fontsize=8, padding=2)
    axes[0].set_title("测试集总体表现：准确率与 Macro-F1 的背离")
    axes[0].set_ylim(0, 0.85)
    axes[0].tick_params(axis="x", rotation=12)
    axes[0].set_xlabel("")

    rows = []
    for n in names:
        for lab, v in mts[n]["per_class"].items():
            rows.append({"模型": MODEL_CN[n], "类别": lab, "F1": v["f1"]})
    sns.barplot(pd.DataFrame(rows), x="类别", y="F1", hue="模型", ax=axes[1])
    for c in axes[1].containers:
        axes[1].bar_label(c, fmt="%.2f", fontsize=7, padding=1)
    axes[1].set_title("测试集类别级 F1：提升集中在哪些类别")
    axes[1].set_ylim(0, 0.9)
    axes[1].tick_params(axis="x", rotation=10)
    axes[1].set_xlabel("")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return save_fig(fig, "fig_model_comparison.png")


# ------------------------------------------------------------ 按回答长度分层


def length_analysis(mts: dict, splits, spec):
    plt = setup_matplotlib()
    import seaborn as sns

    test = splits["test"].copy()
    test["ans_words"] = test.text_b.str.split().map(len)
    bins = [0, 50, 150, 300, 10**9]
    tags = ["≤50 词", "51-150 词", "151-300 词", "＞300 词"]
    test["长度区间"] = pd.cut(test.ans_words, bins=bins, labels=tags)

    rows, detail = [], {}
    for n in [m for m in MODEL_ORDER if m in mts and m != "majority"]:
        pred = pd.read_csv(PRED_DIR / f"predictions_{n}.csv")
        assert len(pred) == len(test)
        for tag in tags:
            mask = (test["长度区间"] == tag).to_numpy()
            if mask.sum() == 0:
                continue
            m = compute_metrics(pred.gold_id.to_numpy()[mask], pred.pred_id.to_numpy()[mask], spec.labels)
            rows.append({"模型": MODEL_CN[n], "长度区间": tag, "样本数": int(mask.sum()),
                         "Accuracy": round(m["accuracy"], 4), "Macro-F1": round(m["macro_f1"], 4)})
        detail[n] = rows[-len(tags):]

    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    sns.barplot(d, x="长度区间", y="Accuracy", hue="模型", ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=7, padding=1)
    counts = test["长度区间"].value_counts().reindex(tags)
    ax.set_xticks(range(len(tags)))
    ax.set_xticklabels([f"{t}\n(n={counts[t]})" for t in tags])
    ax.set_title("测试集按回答长度分层的准确率")
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("")
    fig.tight_layout()
    path = save_fig(fig, "fig_error_by_length.png")
    d.to_csv(METRIC_DIR / "error_by_length.csv", index=False)
    return path, d


# ------------------------------------------------------------ 折外预测：按发言人


def oof_predictions(splits, spec):
    """训练池上的折外预测：每条样本都由没见过它所在采访的模型预测。"""
    from sklearn.linear_model import LogisticRegression

    from model_sbert import build_features
    from model_tfidf import SEP, build
    from data import joined_text

    pool = make_pool(splits).assign(_row=lambda d: np.arange(len(d)))
    fold_idx, mode = folds(pool)
    log.info("折外预测协议：%s", mode)

    best_tfidf = load_json(METRIC_DIR / "search_tfidf_lr.json")["best"]
    cfg_tfidf = {"ngram_range": _as_tuple(best_tfidf["ngram_range"]),
                 "class_weight": best_tfidf["class_weight"], "C": best_tfidf["C"]}

    emb, _, _ = build_features(splits)
    best_sbert = load_json(METRIC_DIR / "search_sbert_lr.json")["best"]
    variant = best_sbert["variant"]
    Xs = np.vstack([emb["train"][variant], emb["val"][variant]])

    oof = {"tfidf_lr": np.zeros(len(pool), dtype=int), "sbert_lr": np.zeros(len(pool), dtype=int)}
    Xt = joined_text(pool, SEP)
    y = pool.label_id.to_numpy()
    for tr_i, va_i in fold_idx:
        oof["tfidf_lr"][va_i] = build(cfg_tfidf).fit(Xt[tr_i], y[tr_i]).predict(Xt[va_i])
        clf = LogisticRegression(C=best_sbert["C"], class_weight=best_sbert["class_weight"],
                                 max_iter=3000, random_state=42).fit(Xs[tr_i], y[tr_i])
        oof["sbert_lr"][va_i] = clf.predict(Xs[va_i])

    out = pool[["text_a", "text_b", "label", "label_id", "group", "title",
                "president", "evasion_label"]].copy()
    for k, v in oof.items():
        out[f"pred_{k}"] = v
        out[f"pred_{k}_label"] = [spec.labels[i] for i in v]
    out.to_csv(PRED_DIR / "oof_pool.csv", index=False)
    return out, mode


def president_analysis(oof: pd.DataFrame, spec):
    plt = setup_matplotlib()
    import seaborn as sns

    rows = []
    for pres, g in oof.groupby(oof.president.astype(str).str.strip()):
        if len(g) < 50:
            continue
        for k in ("tfidf_lr", "sbert_lr"):
            m = compute_metrics(g.label_id.to_numpy(), g[f"pred_{k}"].to_numpy(), spec.labels)
            rows.append({"发言人": pres, "模型": MODEL_CN[k], "样本数": len(g),
                         "Accuracy": round(m["accuracy"], 4), "Macro-F1": round(m["macro_f1"], 4),
                         "Ambivalent占比": round(float((g.label == "Ambivalent Reply").mean()), 4)})
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    sns.barplot(d, x="发言人", y="Macro-F1", hue="模型", ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=8, padding=2)
    ax.set_title("训练池折外预测：按发言人分层的 Macro-F1")
    ax.set_ylim(0, 0.75)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=8)
    fig.tight_layout()
    path = save_fig(fig, "fig_error_by_president.png")
    d.to_csv(METRIC_DIR / "error_by_president.csv", index=False)

    # 按记者会(url)统计：暴露"同源采访"带来的难度差异
    per_title = []
    for t, g in oof.groupby("group"):
        if len(g) < 15:
            continue
        m = compute_metrics(g.label_id.to_numpy(), g["pred_sbert_lr"].to_numpy(), spec.labels)
        per_title.append({"title": t, "n": len(g), "accuracy": round(m["accuracy"], 4)})
    pd.DataFrame(per_title).sort_values("accuracy").to_csv(
        METRIC_DIR / "error_by_title.csv", index=False)
    return path, d, pd.DataFrame(per_title)


# ------------------------------------------------------------ 官方划分的同源采访泄漏


def leakage_analysis(mts: dict, splits, spec):
    """官方 test 里有 38% 的样本来自训练集出现过的记者会。

    这些样本的问答对本身没有重复（逐对核对过），但同一场记者会的语境、
    话题、发言人风格模型都见过。把测试集按"这场记者会训练时见没见过"
    拆成两半分别评估，可作描述性比较；类别、长度和话题可能混杂，不能估计泄漏的因果收益。
    """
    plt = setup_matplotlib()
    import seaborn as sns

    pool_groups = set(splits["train"].group) - {""}
    test = splits["test"]
    seen = test.group.isin(pool_groups).to_numpy()
    log.info("测试集中来自实际训练集已见记者会的样本：%d / %d", seen.sum(), len(test))

    rows = []
    for n in [m for m in MODEL_ORDER if m in mts and m != "majority"]:
        pred = pd.read_csv(PRED_DIR / f"predictions_{n}.csv")
        for tag, mask in [("训练时见过该场记者会", seen), ("完全未见过", ~seen)]:
            m = compute_metrics(pred.gold_id.to_numpy()[mask], pred.pred_id.to_numpy()[mask],
                                spec.labels)
            rows.append({"模型": MODEL_CN[n], "测试子集": tag, "样本数": int(mask.sum()),
                         "Accuracy": round(m["accuracy"], 4), "Macro-F1": round(m["macro_f1"], 4)})
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    sns.barplot(d, x="模型", y="Macro-F1", hue="测试子集", ax=ax,
                palette=["#E8684A", "#5B8FF9"])
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=8, padding=2)
    ax.set_title("官方测试集按「记者会是否在训练中出现过」拆分后的 Macro-F1"
                 f"（{int(seen.sum())} vs {int((~seen).sum())} 条）")
    ax.set_ylim(0, 0.75)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=8)
    fig.tight_layout()
    path = save_fig(fig, "fig_leakage_split.png")
    d.to_csv(METRIC_DIR / "leakage_split.csv", index=False)
    return path, d, int(seen.sum())


# ------------------------------------------------------------ 表5 典型误判


REFUSAL_CUES = ("i'm not going to", "i am not going to", "i won't", "i will not",
                "no comment", "i can't", "i cannot", "not going to comment",
                "i don't want to", "i'm not gonna")
IGNORANCE_CUES = ("i don't know", "i do not know", "i have no idea", "i haven't seen",
                  "i'm not aware", "i am not aware")


def _overlap(a: str, b: str) -> float:
    """问题与回答的内容词重叠率，用来识别答非所问 / 主题转移。"""
    stop = set("""a an the is are was were be been do does did of to in on for with that this and or
                  it its as at by from you i we they he she what how why when who will would can could
                  about your my our their not no yes so if there here""".split())
    A = {w for w in a.lower().split() if w.isalpha() and w not in stop}
    B = {w for w in b.lower().split() if w.isalpha() and w not in stop}
    return len(A & B) / max(len(A), 1)


def typical_errors(model: str, spec, k: int = 12) -> pd.DataFrame:
    """按可解释的误差类型挑典型误判样本，供表5人工确认。"""
    p = pd.read_csv(PRED_DIR / f"predictions_{model}.csv")
    err = p[~p.correct].copy()
    err["ans_words"] = err.text_b.str.split().map(len)
    err["overlap"] = [_overlap(a, b) for a, b in zip(err.text_a, err.text_b)]
    low = err.text_b.str.lower()
    err["has_refusal_cue"] = low.apply(lambda s: any(c in s for c in REFUSAL_CUES))
    err["has_ignorance_cue"] = low.apply(lambda s: any(c in s for c in IGNORANCE_CUES))
    prob_cols = [c for c in err.columns if c.startswith("p_")]
    err["confidence"] = err[prob_cols].max(axis=1)

    def kind(r):
        if r.gold == "Ambivalent Reply" and r.pred == "Clear Reply" and r.ans_words > 250:
            return "长而空泛"
        if r.gold == "Clear Reply" and r.pred == "Ambivalent Reply" and r.overlap < 0.25:
            return "隐式回答"
        if r.gold == "Clear Non-Reply" and r.pred != "Clear Non-Reply" and (r.has_refusal_cue or r.has_ignorance_cue):
            return "明确拒答被漏判"
        if r.gold == "Ambivalent Reply" and r.pred == "Clear Non-Reply":
            return "部分回答被判为完全不回答"
        if r.overlap < 0.15 and r.gold != "Clear Reply" and r.pred == "Clear Reply":
            return "主题转移"
        if r.confidence > 0.8:
            return "高置信误判/标签边界模糊"
        return "其他"

    err["error_type"] = err.apply(kind, axis=1)
    err = err.sort_values(["error_type", "confidence"], ascending=[True, False])
    keep = ["idx", "gold", "pred", "error_type", "confidence", "ans_words", "overlap",
            "has_refusal_cue", "has_ignorance_cue", "text_a", "text_b"]
    picked = err.groupby("error_type", group_keys=False).head(3)[keep]
    picked.to_csv(METRIC_DIR / f"table5_candidates_{model}.csv", index=False)
    # 全部误判样本上的类型分布——表5 只挑了每类前 3 条，不能拿来当分布看
    dist = err.error_type.value_counts().to_dict()
    dump_json({"n_errors": int(len(err)), "n_test": int(len(p)), "distribution": dist},
              METRIC_DIR / f"error_type_distribution_{model}.json")
    return picked


# ------------------------------------------------------------ TF-IDF 学到了什么


def tfidf_top_features(splits, spec, top_k: int = 12) -> dict:
    """导出 TF-IDF + LR 每个类别权重最大的特征词。

    任务书问「TF-IDF 基线可能依赖哪些表面词汇或回答长度特征」，
    最直接的回答方式是把逻辑回归的系数按类别排序看一眼。
    """
    from model_tfidf import SEP, build

    # 复用测试集指标里记录下来的最优配置，保证与表3 中那一行是同一个模型
    saved = load_json(METRIC_DIR / "metrics_tfidf_lr_test.json")["meta"]["config"]
    cfg = {"ngram_range": _as_tuple(saved["ngram_range"]),
           "class_weight": None if saved["class_weight"] in ("None", None) else saved["class_weight"],
           "C": float(saved["C"])}
    pool = splits["train"]
    pipe = build(cfg)
    pipe.fit(pool.text_a + SEP + pool.text_b, pool.label_id.to_numpy())
    vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    coef = pipe.named_steps["clf"].coef_
    out = {}
    for i, lab in enumerate(spec.labels):
        idx = np.argsort(coef[i])[::-1][:top_k]
        out[lab] = [str(vocab[j]) for j in idx]
    dump_json(out, METRIC_DIR / "tfidf_top_features.json")
    log.info("TF-IDF 类别特征词已导出")
    return out


TITLE_CN = dict(MODEL_CN, transfer_zeroshot="直接迁移（零样本）",
                transfer_finetuned="适配后训练（QNLI）", qnli_tfidf_lr="迁移数据 TF-IDF + LR")


def replot_confusions():
    """统一重绘所有混淆矩阵。

    各模型的混淆矩阵是在各自训练结束时画的，图幅设置可能前后不一致；
    这里直接用 metrics json 里保存的矩阵重画一遍，保证报告里所有混淆矩阵
    的尺寸与配色完全一致。
    """
    for p in sorted(METRIC_DIR.glob("metrics_*_test.json")):
        m = load_json(p)
        name = m["model"]
        if name.endswith("majority"):
            continue
        plot_confusion(m["confusion_matrix"], m["labels"],
                       f"{TITLE_CN.get(name, name)} 的混淆矩阵", f"fig_cm_{name}.png")


def main():
    splits, spec, rep = load_task("qevasion")
    replot_confusions()
    mts = load_metrics()
    log.info("已找到模型结果：%s", list(mts))

    plot_model_comparison(mts)
    _, len_df = length_analysis(mts, splits, spec)
    _, leak_df, n_seen = leakage_analysis(mts, splits, spec)
    oof, oof_mode = oof_predictions(splits, spec)
    _, pres_df, title_df = president_analysis(oof, spec)

    best_model = max(mts, key=lambda n: mts[n]["macro_f1"])
    log.info("最佳模型 = %s (Macro-F1=%.4f)", best_model, mts[best_model]["macro_f1"])
    cand = typical_errors(best_model, spec)
    top_feats = tfidf_top_features(splits, spec)

    summary = {
        "best_model": best_model,
        "per_class_best": mts[best_model]["per_class"],
        "confusion_best": mts[best_model]["confusion_matrix"],
        "macro_f1_all": {n: round(mts[n]["macro_f1"], 4) for n in mts},
        "accuracy_all": {n: round(mts[n]["accuracy"], 4) for n in mts},
        "per_class_f1_all": {n: {k: round(v["f1"], 4) for k, v in mts[n]["per_class"].items()} for n in mts},
        "length_analysis": len_df.to_dict(orient="records"),
        "leakage_test_seen_interviews": n_seen,
        "leakage_split": leak_df.to_dict(orient="records"),
        "oof_protocol": oof_mode,
        "oof_limitation": "探索性非嵌套 OOF，超参数曾用固定验证集选择；不能作为无偏泛化估计或因果结论。",
        "president_analysis": pres_df.to_dict(orient="records"),
        "hardest_titles": title_df.sort_values("accuracy").head(5).to_dict(orient="records"),
        "error_type_counts_sampled": cand.error_type.value_counts().to_dict(),
        "error_type_distribution": load_json(
            METRIC_DIR / f"error_type_distribution_{best_model}.json"),
        "tfidf_top_features": top_feats,
    }
    dump_json(summary, METRIC_DIR / "error_analysis.json")
    log.info("错误分析完成")


if __name__ == "__main__":
    main()
