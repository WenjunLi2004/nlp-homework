"""期末层级实验评估：模型冻结后读取测试金标，计算指标与诊断。

输入：run_final_hierarchy.py 的输出目录（九个 jobs 与运行内生成的划分清单）。
输出：<run>/evaluation/*.json、案例候选表，以及 <run>/hierarchy_summary.json。

约定：
- 标准差为三个种子的总体标准差（ddof=0），描述种子间离散程度，不是置信区间；
- 官方测试集没有 evasion_label，九类指标只在验证集上报告，而该验证集同时用于选模；
- B 的两种一致性：硬路径 argmax(p_main3) == parent(argmax(p_aux9))；聚合 argmax(p_main3) == argmax(sum_by_parent(p_aux9))；
- 置信基线：在与一致子组相同的覆盖率下，取主头最大概率最高的同等数量样本比较错误率；
- 每个样本在不同种子下的预测相互依赖，不把 3×308 行当作 924 个独立样本；
- 成对 bootstrap 按测试集采访 url 重抽样，只反映固定测试样本的不确定性，三种子波动另行报告。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GROUPS = ("A", "B", "C")
CASE_RULES = [
    ("R1", "九个模型全部判错；每个金标类别取样本行号最小的一条"),
    ("R2", "A 三个种子全对、C 三个种子全错；取样本行号最小的一条"),
    ("R3", "A 三个种子全错、C 三个种子全对；取样本行号最小的一条"),
    ("R4", "A 三个种子全错、B 三个种子全对；取样本行号最小的一条"),
    ("R5", "B 主头三个种子全错且硬路径三个种子都不一致；取主头最大概率三种子均值最高的一条"),
]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    run = Path(a.run).resolve()
    os.environ["NLP_OUTPUT_DIR"] = str(run)
    sys.path.insert(0, str(ROOT/"src"))
    from evaluate import compute_metrics
    from final_protocol import COARSE, FINE
    from sklearn.metrics import f1_score

    protocol = json.loads((run/"protocol.json").read_text())
    status = json.loads((run/"run_status.json").read_text())
    assert status["status"] == "completed" and not status["smoke"], "只评估已完成的正式运行"
    seeds = protocol["seeds"]
    manifest = json.loads((run/"cache/split_manifest_qevasion.json").read_text())
    test_gold = {r["sample_id"]: r["label_id"] for r in manifest["test"]}
    cid = {c: i for i, c in enumerate(COARSE)}; fid = {f: i for i, f in enumerate(FINE)}
    ev = run/"evaluation"; ev.mkdir(exist_ok=False)

    jobs = {}
    for g in GROUPS:
        for s in seeds:
            jd = run/"jobs"/f"{g}_seed{s}"
            jobs[(g, s)] = {"record": json.loads((jd/"record.json").read_text()),
                            "val": pd.read_csv(jd/"val_predictions.csv"), "test": pd.read_csv(jd/"test_predictions.csv")}
    order = jobs[("A", seeds[0])]["test"]["sample_id"].tolist()
    assert len(order) == len(set(order)) == len(test_gold) == 308
    for k, j in jobs.items():
        assert j["test"]["sample_id"].tolist() == order, k
    y_test = np.array([test_gold[i] for i in order])
    urls = jobs[("A", seeds[0])]["test"]["url"].to_numpy()

    # ------------------------------------------------ 逐次与汇总指标
    per_run, preds = [], {}
    for (g, s), j in jobs.items():
        r = j["record"]; pt = j["test"]["pred_coarse"].map(cid).to_numpy(); preds[(g, s)] = pt
        mt = compute_metrics(y_test, pt, COARSE)
        v = j["val"]; mv = compute_metrics(v["gold_coarse"].map(cid).to_numpy(), v["pred_coarse"].map(cid).to_numpy(), COARSE)
        row = {"group": g, "seed": s, "test": {k: mt[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1",
                                                                "per_class", "confusion_matrix")},
               "val_coarse": {"accuracy": mv["accuracy"], "macro_f1": mv["macro_f1"]},
               "best_epoch": r["best_epoch"], "stopped_epoch": r["stopped_epoch"],
               "best_val_coarse_macro_f1_recorded": r["best_val_coarse_macro_f1"],
               "train_seconds": r["train_seconds"], "peak_vram_gib": r["peak_vram_gib"]}
        fine_col = {"B": "aux_pred_fine", "C": "pred_fine"}.get(g)
        if fine_col:
            mf = compute_metrics(v["gold_fine"].map(fid).to_numpy(), v[fine_col].map(fid).to_numpy(), FINE)
            row["val_fine"] = {"accuracy": mf["accuracy"], "macro_f1": mf["macro_f1"],
                               "per_class_f1": {f: mf["per_class"][f]["f1"] for f in FINE},
                               "note": "验证集同时用于选模，九类结果不是独立测试成绩"}
        per_run.append(row)
    (ev/"per_run_metrics.json").write_text(json.dumps(per_run, ensure_ascii=False, indent=2))

    def agg(rows, get):
        v = np.array([get(r) for r in rows]); return {"values": [round(float(x), 6) for x in v],
                                                     "mean": round(float(v.mean()), 6), "std_ddof0": round(float(v.std(ddof=0)), 6)}
    summary_groups = {}
    for g in GROUPS:
        rows = [r for r in per_run if r["group"] == g]
        summary_groups[g] = {
            "name": protocol["groups"][g]["name"], "loss": protocol["groups"][g]["loss"],
            "seeds": seeds,
            "test_macro_f1": agg(rows, lambda r: r["test"]["macro_f1"]),
            "test_accuracy": agg(rows, lambda r: r["test"]["accuracy"]),
            "test_macro_precision": agg(rows, lambda r: r["test"]["macro_precision"]),
            "test_macro_recall": agg(rows, lambda r: r["test"]["macro_recall"]),
            "test_per_class_f1": {c: agg(rows, lambda r, c=c: r["test"]["per_class"][c]["f1"]) for c in COARSE},
            "val_coarse_macro_f1": agg(rows, lambda r: r["val_coarse"]["macro_f1"]),
            "best_epoch": [r["best_epoch"] for r in rows], "stopped_epoch": [r["stopped_epoch"] for r in rows],
            "train_seconds": agg(rows, lambda r: r["train_seconds"]),
        }
        if g in ("B", "C"):
            summary_groups[g]["val_fine_macro_f1"] = agg(rows, lambda r: r["val_fine"]["macro_f1"])

    # ------------------------------------------------ B：两头一致性与置信基线
    def subgroup(y, p, mask):
        n = int(mask.sum())
        if n == 0:
            return {"n": 0}
        comp = {c: int((y[mask] == i).sum()) for i, c in enumerate(COARSE)}
        per = {c: {"n": comp[c], "accuracy": (round(float((p[mask & (y == i)] == i).mean()), 6) if comp[c] else None)}
               for i, c in enumerate(COARSE)}
        return {"n": n, "gold_composition": comp, "pred_composition": {c: int((p[mask] == i).sum()) for i, c in enumerate(COARSE)},
                "accuracy": round(float((p[mask] == y[mask]).mean()), 6), "error_rate": round(float((p[mask] != y[mask]).mean()), 6),
                "per_gold_class": per}

    cons = []
    for s in seeds:
        for split in ("val", "test"):
            d = jobs[("B", s)][split]
            y = d["gold_coarse"].map(cid).to_numpy() if split == "val" else np.array([test_gold[i] for i in d["sample_id"]])
            pm = d[[f"pm_{c}" for c in COARSE]].to_numpy(); p = pm.argmax(1)
            conf = pm.max(1)
            for name, col in (("hard", "aux_hard_parent"), ("aggregated", "aux_agg_parent")):
                agree = p == d[col].map(cid).to_numpy()
                k = int(agree.sum())
                top = np.zeros(len(d), bool); top[np.argsort(-conf, kind="stable")[:k]] = True
                sa, sd, sc = subgroup(y, p, agree), subgroup(y, p, ~agree), subgroup(y, p, top)
                cons.append({"seed": s, "split": split, "definition": name, "n": len(d),
                             "consistency_rate": round(k / len(d), 6), "consistent": sa, "inconsistent": sd,
                             "confidence_baseline_same_coverage": sc,
                             "error_gap_inconsistent_minus_consistent": (round(sd["error_rate"] - sa["error_rate"], 6)
                                                                         if sa["n"] and sd["n"] else None),
                             "error_gap_consistent_minus_confidence": (round(sa["error_rate"] - sc["error_rate"], 6)
                                                                       if sa["n"] else None)})
    val_direction = {d: [c["error_gap_inconsistent_minus_consistent"] for c in cons
                         if c["split"] == "val" and c["definition"] == d] for d in ("hard", "aggregated")}
    (ev/"consistency_B.json").write_text(json.dumps({
        "definitions": {"hard": "argmax(p_main3) == parent(argmax(p_aux9))",
                        "aggregated": "argmax(p_main3) == argmax(sum_by_parent(p_aux9))"},
        "prespecified_direction": "一致子组错误率更低（一致性作为可靠性信号）；方向在验证集上检查，测试集不反转",
        "val_error_gap_by_seed": val_direction, "rows": cons}, ensure_ascii=False, indent=2))

    # ------------------------------------------------ C：硬路径与聚合解码的差异（诊断，不改变选模）
    cdec = []
    for s in seeds:
        d = jobs[("C", s)]["test"]
        hp = d["hard_parent"].map(cid).to_numpy(); ag = d["pred_coarse"].map(cid).to_numpy()
        mh, ma = compute_metrics(y_test, hp, COARSE), compute_metrics(y_test, ag, COARSE)
        cdec.append({"seed": s, "disagreement_rate": round(float((hp != ag).mean()), 6),
                     "aggregated_macro_f1": ma["macro_f1"], "hard_path_macro_f1": mh["macro_f1"],
                     "aggregated_accuracy": ma["accuracy"], "hard_path_accuracy": mh["accuracy"]})
    (ev/"decoding_C.json").write_text(json.dumps({"note": "选模与正式结果都用聚合解码；硬路径只作诊断", "rows": cdec},
                                                  ensure_ascii=False, indent=2))

    # ------------------------------------------------ 按采访 url 的成对 bootstrap
    groups_u = pd.Series(np.arange(len(order))).groupby(urls).apply(list)
    idx_lists = list(groups_u.values)
    rng = np.random.default_rng(20260929)
    mf = lambda yt, yp: f1_score(yt, yp, labels=[0, 1, 2], average="macro", zero_division=0)
    stats = {k: [] for k in ("A", "B", "C", "B-A", "C-A")}
    for _ in range(a.bootstrap):
        pick = rng.integers(0, len(idx_lists), len(idx_lists))
        ix = np.concatenate([idx_lists[i] for i in pick])
        m = {g: np.mean([mf(y_test[ix], preds[(g, s)][ix]) for s in seeds]) for g in GROUPS}
        for g in GROUPS:
            stats[g].append(m[g])
        stats["B-A"].append(m["B"] - m["A"]); stats["C-A"].append(m["C"] - m["A"])
    point = {g: float(np.mean([mf(y_test, preds[(g, s)]) for s in seeds])) for g in GROUPS}
    point.update({"B-A": point["B"] - point["A"], "C-A": point["C"] - point["A"]})
    boot = {"resamples": a.bootstrap, "unit": "测试集采访 url", "n_groups": len(idx_lists), "n_samples": len(order),
            "statistic": "三种子测试 Macro-F1 的均值", "seed": 20260929,
            "results": {k: {"point": round(point[k], 6), "ci95": [round(float(np.percentile(v, 2.5)), 6),
                                                              round(float(np.percentile(v, 97.5)), 6)],
                            "share_above_zero": (round(float(np.mean(np.array(v) > 0)), 4) if "-" in k else None)}
                        for k, v in stats.items()}}
    (ev/"bootstrap_url.json").write_text(json.dumps(boot, ensure_ascii=False, indent=2))

    # ------------------------------------------------ 按预先写定的规则挑选误判案例
    correct = {k: preds[k] == y_test for k in preds}
    allg = lambda g, want: np.all([correct[(g, s)] == want for s in seeds], axis=0)
    rowno = np.array([int(i.split(":")[-1]) for i in order])
    picks = []
    all_wrong = np.all([~c for c in correct.values()], axis=0)
    for i, c in enumerate(COARSE):
        cand = np.where(all_wrong & (y_test == i))[0]
        if len(cand):
            picks.append(("R1", cand[np.argmin(rowno[cand])]))
    for rule, mask in (("R2", allg("A", True) & allg("C", False)), ("R3", allg("A", False) & allg("C", True)),
                       ("R4", allg("A", False) & allg("B", True))):
        cand = np.where(mask)[0]
        if len(cand):
            picks.append((rule, cand[np.argmin(rowno[cand])]))
    bconf = np.mean([jobs[("B", s)]["test"][[f"pm_{c}" for c in COARSE]].to_numpy().max(1) for s in seeds], axis=0)
    binc = np.all([jobs[("B", s)]["test"]["aux_hard_parent"].map(cid).to_numpy() != preds[("B", s)] for s in seeds], axis=0)
    cand = np.where(allg("B", False) & binc)[0]
    if len(cand):
        picks.append(("R5", cand[np.argmax(bconf[cand])]))
    rows = []
    for rule, i in picks:
        r = {"rule": rule, "sample_id": order[i], "url": urls[i], "gold": COARSE[y_test[i]]}
        for (g, s), p in preds.items():
            r[f"{g}_{s}"] = COARSE[p[i]]
        r["B_aux_fine_seed42"] = jobs[("B", seeds[0])]["test"]["aux_pred_fine"].iloc[i]
        r["C_fine_seed42"] = jobs[("C", seeds[0])]["test"]["pred_fine"].iloc[i]
        rows.append(r)
    pd.DataFrame(rows).to_csv(ev/"cases_selected.csv", index=False)
    counts = {"all_nine_wrong": int(all_wrong.sum()), "A_right_C_wrong": int((allg("A", True) & allg("C", False)).sum()),
              "A_wrong_C_right": int((allg("A", False) & allg("C", True)).sum()),
              "A_wrong_B_right": int((allg("A", False) & allg("B", True)).sum()),
              "B_right_A_wrong": int((allg("B", True) & allg("A", False)).sum())}
    (ev/"case_rules.json").write_text(json.dumps({"rules": dict(CASE_RULES), "candidate_counts": counts,
                                                   "selected": [{"rule": r, "sample_id": order[i]} for r, i in picks]},
                                                  ensure_ascii=False, indent=2))

    summary = {"run": str(run), "protocol_sha256": status["protocol_sha256"], "groups": summary_groups,
               "B_consistency_file": "evaluation/consistency_B.json", "C_decoding_file": "evaluation/decoding_C.json",
               "bootstrap": boot["results"], "bootstrap_n_groups": boot["n_groups"],
               "notes": ["标准差为三个种子的总体标准差（ddof=0）", "测试集在历史实验中已被使用，不是从未查看过的新测试集",
                         "九类指标只在验证集上报告，该验证集同时用于选模"]}
    (run/"hierarchy_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    for g in GROUPS:
        t = summary_groups[g]["test_macro_f1"]
        print(g, summary_groups[g]["name"], "test Macro-F1", t["values"], f"{t['mean']:.4f}±{t['std_ddof0']:.4f}",
              "best_epoch", summary_groups[g]["best_epoch"])
    print("bootstrap", {k: v["ci95"] for k, v in boot["results"].items()})


if __name__ == "__main__":
    main()
