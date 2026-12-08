"""探索性数据分析：分布、长度、分组泄漏风险。

产出 outputs/figures/*.png 与 outputs/metrics/eda_*.json/csv，
所有结论均直接来自数据本身，不做任何人工修饰。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import METRIC_DIR, dump_json, get_logger, save_fig, setup_matplotlib
from data import load_task

log = get_logger("eda")

PALETTE = {"Clear Reply": "#2E7D32", "Ambivalent Reply": "#F9A825", "Clear Non-Reply": "#C62828"}


def _wc(s: pd.Series) -> pd.Series:
    return s.str.split().map(len)


def table1_rows(reports: dict) -> pd.DataFrame:
    """表1 数据统计记录：样本数 / 缺失样本 / 平均问题长度 / 平均回答长度。"""
    rows = []
    for tag, rep in reports.items():
        for aud in rep["raw_audit"]:
            rows.append(
                {
                    "数据划分": f"{tag}-{aud['split']}",
                    "样本数": aud["n_raw"],
                    "缺失样本": aud["empty_text_a"] + aud["empty_text_b"] + aud["null_label"],
                    "标签冲突重复对": aud["dup_groups_label_conflict"],
                    "平均问题长度(词)": aud["len_a_mean_words"],
                    "平均回答长度(词)": aud["len_b_mean_words"],
                    "清洗后样本数": None,
                }
            )
        sizes = rep["final_sizes"]
        for r in rows[-len(rep["raw_audit"]):]:
            key = r["数据划分"].split("-")[-1]
            r["清洗后样本数"] = sizes["train"] + sizes["val"] if key == "train" else sizes["test"]
    return pd.DataFrame(rows)


def plot_label_distribution(splits, spec, evasion_col: str | None = "evasion_label", pool=None):
    plt = setup_matplotlib()
    src = splits["train"] if pool is None else pool
    have_evasion = (
        evasion_col
        and evasion_col in src.columns
        and src[evasion_col].astype(str).str.strip().ne("").any()
    )
    ncol = 2 if have_evasion else 1
    fig, axes = plt.subplots(ncol, 1, figsize=(9.6, 4.0 * ncol))
    axes = np.atleast_1d(axes)

    order = spec.labels
    frames = []
    for sp in ("train", "val", "test"):
        c = splits[sp].label.value_counts().reindex(order).fillna(0)
        frames.append(pd.DataFrame({"划分": sp, "标签": order, "样本数": c.to_numpy()}))
    d = pd.concat(frames)
    import seaborn as sns

    sns.barplot(d, x="标签", y="样本数", hue="划分", ax=axes[0],
                palette=["#1f77b4", "#8fbcd4", "#d95f02"])
    for cont in axes[0].containers:
        axes[0].bar_label(cont, fontsize=8, padding=1)
    axes[0].set_title(f"{spec.name}：主标签（{spec.label_field}）在各划分上的分布")
    axes[0].tick_params(axis="x", rotation=12)

    if have_evasion:
        ev = src[evasion_col].astype(str).str.strip()
        ev = ev[ev != ""].value_counts()
        sns.barplot(x=ev.to_numpy(), y=ev.index.to_numpy(), ax=axes[1], color="#5B8FF9")
        axes[1].bar_label(axes[1].containers[0], fontsize=8, padding=2)
        axes[1].set_title("训练集：细粒度回避标签 evasion_label 分布")
        axes[1].set_xlabel("样本数")
        axes[1].set_ylabel("")
    fig.tight_layout()
    return save_fig(fig, f"fig_label_distribution_{spec.name}.png")


def plot_length_distribution(splits, spec):
    plt = setup_matplotlib()
    import seaborn as sns

    tr = splits["train"].copy()
    tr["问题长度"] = _wc(tr.text_a)
    tr["回答长度"] = _wc(tr.text_b)

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2))
    axes = axes.ravel()
    sns.histplot(tr["问题长度"], bins=40, ax=axes[0], color="#5B8FF9")
    axes[0].set_title(f"问题长度分布（中位数 {tr['问题长度'].median():.0f} 词）")
    axes[0].set_xlabel("词数")

    sns.histplot(tr["回答长度"], bins=60, ax=axes[1], color="#E8684A")
    axes[1].axvline(256, ls="--", c="k", lw=1)
    axes[1].text(256, axes[1].get_ylim()[1] * 0.9, "  max_length=256", fontsize=8)
    axes[1].set_title(f"回答长度分布（中位数 {tr['回答长度'].median():.0f} 词）")
    axes[1].set_xlabel("词数")

    pal = [PALETTE.get(l, None) for l in spec.labels]
    sns.boxplot(tr, x="label", y="回答长度", order=spec.labels, ax=axes[2],
                palette=pal if all(pal) else None, hue="label", legend=False, showfliers=False)
    med = tr.groupby("label")["回答长度"].median().reindex(spec.labels)
    for i, v in enumerate(med):
        axes[2].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    axes[2].set_title("按主标签比较回答长度")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("回答词数")
    axes[2].tick_params(axis="x", rotation=12)
    axes[3].axis("off")
    over = (tr["回答长度"] > 256).mean()
    axes[3].text(0.02, 0.92, "回答长度关键统计", fontsize=12, weight="bold", va="top")
    lines = [f"问题长度：中位数 {tr['问题长度'].median():.0f} 词，75 分位 {tr['问题长度'].quantile(.75):.0f} 词",
             f"回答长度：中位数 {tr['回答长度'].median():.0f} 词，均值 {tr['回答长度'].mean():.0f} 词，"
             f"最长 {tr['回答长度'].max():.0f} 词",
             f"超过 256 词的回答占比：{over*100:.1f}%",
             ""] + [f"{lab}：中位数 {tr[tr.label == lab]['回答长度'].median():.0f} 词，"
                    f"n={int((tr.label == lab).sum())}" for lab in spec.labels]
    for i, t in enumerate(lines):
        axes[3].text(0.02, 0.76 - i * 0.11, t, fontsize=10.5, va="top")
    fig.tight_layout()
    stat = {
        "question_words": tr["问题长度"].describe().round(2).to_dict(),
        "answer_words": tr["回答长度"].describe().round(2).to_dict(),
        "answer_words_by_label": tr.groupby("label")["回答长度"]
        .agg(["count", "mean", "median"]).round(2).to_dict(orient="index"),
        "answer_over_256_words_ratio": round(float((tr["回答长度"] > 256).mean()), 4),
    }
    return save_fig(fig, f"fig_length_distribution_{spec.name}.png"), stat


def plot_group_distribution(splits, spec):
    """按 president / title 统计样本量，暴露同源采访的泄漏风险。"""
    tr = splits["train"]
    if "president" not in tr.columns or (tr.group == "").all():
        return None, {}
    plt = setup_matplotlib()
    import seaborn as sns

    fig, axes = plt.subplots(2, 1, figsize=(9.0, 7.0))
    pres = tr.president.astype(str).str.strip().value_counts()
    sns.barplot(x=pres.to_numpy(), y=pres.index.to_numpy(), ax=axes[0], color="#5AD8A6")
    axes[0].bar_label(axes[0].containers[0], fontsize=9, padding=2)
    axes[0].set_title("训练集按 president 的样本量")
    axes[0].set_xlabel("样本数")

    per_group = tr.group.value_counts()
    sns.histplot(per_group.to_numpy(), bins=30, ax=axes[1], color="#F6BD16")
    axes[1].set_title(
        f"每场记者会(url)贡献的样本数：{len(per_group)} 场，"
        f"最大 {per_group.max()}，中位数 {per_group.median():.0f}"
    )
    axes[1].set_xlabel("同一场记者会内的问答对数量")
    fig.tight_layout()

    # 类别构成随发言人变化的程度：说明按 president 分层分析的必要性
    comp = (
        tr.groupby(tr.president.astype(str).str.strip())["label"]
        .value_counts(normalize=True)
        .unstack()
        .reindex(columns=spec.labels)
        .round(4)
    )
    title_collision = tr.groupby("title")["group"].nunique().sort_values(ascending=False)
    stat = {
        "n_groups_url": int(len(per_group)),
        "max_samples_per_group": int(per_group.max()),
        "median_samples_per_group": float(per_group.median()),
        "n_distinct_titles": int(tr.title.nunique()),
        "worst_title_collision": {"title": str(title_collision.index[0]),
                                  "n_urls": int(title_collision.iloc[0]),
                                  "n_samples": int((tr.title == title_collision.index[0]).sum())},
        "president_counts": pres.to_dict(),
        "label_ratio_by_president": comp.to_dict(orient="index"),
    }
    return save_fig(fig, f"fig_group_distribution_{spec.name}.png"), stat


def run(task: str = "qevasion"):
    splits, spec, rep = load_task(task)
    log.info("EDA on %s: %s", task, rep["final_sizes"])
    # 长度 / 分组 / 细粒度标签这些统计描述的是"可用于训练的那批数据"，
    # 因此在 train + val 合成的训练池上计算，与超参搜索用的池子保持一致；
    # 主标签分布仍然按 train / val / test 三个划分分别画，用来确认切分没有破坏分布。
    pooled = dict(splits)
    pooled["train"] = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    f1 = plot_label_distribution(splits, spec, pool=pooled["train"])
    f2, lenstat = plot_length_distribution(pooled, spec)
    f3, grpstat = plot_group_distribution(pooled, spec)
    out = {
        "task": task,
        "data_report": rep,
        "length_stat": lenstat,
        "group_stat": grpstat,
        "figures": [str(x) for x in (f1, f2, f3) if x],
    }
    dump_json(out, METRIC_DIR / f"eda_{task}.json")
    return splits, spec, rep, out


if __name__ == "__main__":
    import sys

    reports = {}
    for t in (sys.argv[1:] or ["qevasion", "qnli"]):
        _, _, rep, _ = run(t)
        reports[t] = rep
    tab = table1_rows(reports)
    tab.to_csv(METRIC_DIR / "table1_data_stats.csv", index=False)
    print(tab.to_string(index=False))
