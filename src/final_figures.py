"""期末论文用图：全部从正式运行目录的记录与评估结果生成，便于回溯。

用法：python src/final_figures.py runs/final-hierarchy-20260929
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _setup_plt():
    plt.rcParams.update({
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.edgecolor": "#cccccc",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#cccccc",
        "grid.linestyle": "--",
        "grid.alpha": 0.4,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial Unicode MS", "PingFang SC", "Heiti TC", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 160,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "font.size": 10,
    })
    return plt


def main(run: Path):
    sys.path.insert(0, str(ROOT/"src"))
    from final_protocol import COARSE
    fig_dir = run / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _setup_plt()

    def save_fig(fig, name: str):
        path = fig_dir / name
        fig.savefig(path)
        plt.close(fig)
        print(f"  [figure] {path}")
        return path

    summ = json.loads((run/"hierarchy_summary.json").read_text())
    seeds = summ["groups"]["A"]["seeds"]
    names = {"A": "A 扁平三分类", "B": "B 多任务", "C": "C 九类后聚合"}
    colors = {"A": "#4C72B0", "B": "#DD8452", "C": "#55A868"}
    short = {"Clear Reply": "明确回答", "Ambivalent Reply": "模糊回答", "Clear Non-Reply": "明确不回答"}

    # 图 1：逐种子测试 Macro-F1 与逐类 F1
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.08, 1.42]})
    for k, g in enumerate("ABC"):
        v = summ["groups"][g]["test_macro_f1"]
        ax[0].bar(k, v["mean"], yerr=v["std_ddof0"], color=colors[g], alpha=0.35, capsize=5, width=0.56)
        ax[0].scatter([k] * len(v["values"]), v["values"], color=colors[g], zorder=3, s=28)
        for s, y in zip(seeds, v["values"]):
            dy = 2 if (g == "B" and s == 2023) else (-7 if (g == "B" and s == 20240101) else -3)
            ax[0].annotate(str(s), (k, y), xytext=(6, dy), textcoords="offset points", fontsize=7, color="#555")
    ax[0].set_xlim(-0.5, 2.88)
    ax[0].set_xticks(range(3), [names[g] for g in "ABC"]); ax[0].set_ylim(0.45, 0.62)
    ax[0].set_ylabel("测试集三类 Macro-F1"); ax[0].set_title("三个种子的结果（柱为均值 ± ddof=0 标准差）")
    w = 0.26
    for k, g in enumerate("ABC"):
        pc = summ["groups"][g]["test_per_class_f1"]
        ax[1].bar(np.arange(3) + (k - 1) * w, [pc[c]["mean"] for c in COARSE], width=w, color=colors[g],
                  yerr=[pc[c]["std_ddof0"] for c in COARSE], capsize=3, label=names[g])
    ax[1].set_xticks(range(3), [short[c] for c in COARSE]); ax[1].set_ylim(0, 0.9)
    ax[1].set_ylabel("测试集类别 F1（三种子均值）"); ax[1].set_title("逐类 F1"); ax[1].legend(fontsize=8, loc="upper left")
    save_fig(fig, "final_abc_scores.png")

    # 图 2：三类验证 Macro-F1 的逐轮曲线与所选轮次
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    for k, g in enumerate("ABC"):
        for s, ls in zip(seeds, ["-", "--", ":"]):
            rec = json.loads((run/"jobs"/f"{g}_seed{s}"/"record.json").read_text())
            ep = [h["epoch"] for h in rec["history"]]; f1 = [h["val_coarse_macro_f1"] for h in rec["history"]]
            ax[k].plot(ep, f1, ls, color=colors[g], label=f"seed {s}")
            b = rec["best_epoch"]; ax[k].scatter([b], [f1[ep.index(b)]], color=colors[g], s=36, zorder=3)
        ax[k].set_title(names[g]); ax[k].set_xlabel("训练轮次"); ax[k].set_xticks([1, 2, 3, 4])
    ax[0].set_ylabel("验证集三类 Macro-F1"); ax[0].legend(fontsize=7)
    save_fig(fig, "final_val_curves.png")

    # 图 3：B 的两种一致性与同覆盖率置信基线的错误率（测试集）
    cons = json.loads((run/"evaluation/consistency_B.json").read_text())["rows"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.85), sharey=True)
    for k, (d, title) in enumerate((("hard", "硬路径一致性"), ("aggregated", "聚合一致性"))):
        rows = [r for r in cons if r["definition"] == d and r["split"] == "test"]
        x = np.arange(len(rows))
        vals = [("一致子组", [r["consistent"]["error_rate"] for r in rows], "#4C72B0"),
                ("不一致子组", [r["inconsistent"]["error_rate"] for r in rows], "#C44E52"),
                ("同覆盖率置信基线", [r["confidence_baseline_same_coverage"]["error_rate"] for r in rows], "#8C8C8C")]
        for j, (lab, v, c) in enumerate(vals):
            ax[k].bar(x + (j - 1) * 0.26, v, width=0.26, color=c, label=lab)
        for i, r in enumerate(rows):
            ax[k].annotate(f"一致率 {r['consistency_rate']:.2f}\n不一致 n={r['inconsistent']['n']}", (i, 0.56),
                           ha="center", fontsize=7, color="#333")
        ax[k].set_xticks(x, [f"seed {r['seed']}" for r in rows]); ax[k].set_ylim(0, 0.67); ax[k].set_title(title, pad=8)
    ax[0].set_ylabel("测试集错误率")
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    save_fig(fig, "final_consistency.png")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
