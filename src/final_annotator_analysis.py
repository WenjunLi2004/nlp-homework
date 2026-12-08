"""期末层级实验的补充分析：用官方测试集三位标注者的九类标注评估冻结模型（不训练、不选模）。

背景：官方测试集的 evasion_label 为空，但 annotator1–3 保留了三位非专家标注者各自的九类标签。
Thomas 等人（2024）§4 说明测试集金标由三人多数投票决定、无多数时由专家裁定；专家裁定结果没有发布。

口径（在查看本分析结果之前写定，只读取正式运行的预测文件）：
- 九类金标：三位标注者中至少两人相同的标签；三人各不相同的样本不参与九类指标；
- 九类指标：在有多数票的样本上计算 Accuracy 与 Macro-F1。主口径的 Macro-F1 只覆盖多数票金标中出现过的类别，
  另存九类全算的版本（与验证集口径相同）；另在全部 308 条上计算“与任一标注者相同”的宽松命中率；
- 标注者父类一致性：把三个九类标签映射到父类，三人父类相同为“一致”，否则为“有分歧”；
- 三类错误按标注者是否一致分组统计，并统计模型错误中与至少一位标注者的父类相同的比例；
- 三个种子的结果给出均值与总体标准差（ddof=0）；同一样本在不同种子下的预测相互依赖。

用法：python src/final_annotator_analysis.py results/final-hierarchy-20260929 results/final-annotator-analysis-<日期>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GROUPS = ("A", "B", "C")
FINE_COL = {"B": "aux_pred_fine", "C": "pred_fine"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def agg(values) -> dict:
    v = np.array(values, dtype=float)
    return {"values": [round(float(x), 6) for x in v], "mean": round(float(v.mean()), 6),
            "std_ddof0": round(float(v.std(ddof=0)), 6)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("out")
    a = ap.parse_args()
    run, out = Path(a.run).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ["NLP_OUTPUT_DIR"] = str(run)
    sys.path.insert(0, str(ROOT/"src"))
    from datasets import load_dataset
    from sklearn.metrics import accuracy_score, f1_score
    from final_protocol import COARSE, FINE, PARENT

    protocol = json.loads((run/"protocol.json").read_text())
    status = json.loads((run/"run_status.json").read_text())
    assert status["status"] == "completed" and not status["smoke"], "只分析已完成的正式运行"
    seeds, revision = protocol["seeds"], protocol["data"]["revision"]
    manifest = json.loads((run/"cache/split_manifest_qevasion.json").read_text())
    gold = {r["sample_id"]: r["label_id"] for r in manifest["test"]}

    jobs, files = {}, {}
    for g in GROUPS:
        for s in seeds:
            f = run/"jobs"/f"{g}_seed{s}"/"test_predictions.csv"
            jobs[(g, s)] = pd.read_csv(f); files[f"{g}_seed{s}"] = sha256(f)
    order = jobs[("A", seeds[0])]["sample_id"].tolist()
    assert len(order) == len(set(order)) == len(gold) == 308
    for k, df in jobs.items():
        assert df["sample_id"].tolist() == order, k

    # ------------------------------------------------ 官方标注（固定 revision，按样本编号逐行取）
    test = load_dataset("ailsntua/QEvasion", revision=revision)["test"]
    label_map = {"Clear Reply": "Clear Reply", "Ambivalent": "Ambivalent Reply", "Clear Non-Reply": "Clear Non-Reply"}
    rows = []
    for sid in order:
        split, row = sid.split(":")[1], int(sid.split(":")[2])
        assert split == "test"
        r = test[row]
        assert COARSE.index(label_map[r["clarity_label"]]) == gold[sid], ("金标与官方数据不符", sid)
        ann = [r["annotator1"], r["annotator2"], r["annotator3"]]
        assert all(x in FINE for x in ann), ("未知的九类标签", sid, ann)
        top, cnt = Counter(ann).most_common(1)[0]
        parents = [PARENT[x] for x in ann]
        rows.append({"sample_id": sid, "gold_coarse": COARSE[gold[sid]], "annotator1": ann[0], "annotator2": ann[1],
                     "annotator3": ann[2], "fine_majority": top if cnt >= 2 else "",
                     "parents": "|".join(parents), "coarse_unanimous": len(set(parents)) == 1})
    ann_df = pd.DataFrame(rows)
    ann_df.to_csv(out/"test_annotator_labels.csv", index=False)
    has_major = ann_df.fine_majority != ""
    major = ann_df[has_major]
    agree_gold = (major.fine_majority.map(PARENT) == major.gold_coarse)
    pair = [(0, 1), (0, 2), (1, 2)]
    A3 = ann_df[["annotator1", "annotator2", "annotator3"]].to_numpy()
    P3 = np.vectorize(PARENT.get)(A3)
    annot = {
        "n": len(ann_df),
        "fine_majority_n": int(has_major.sum()), "fine_no_majority_n": int((~has_major).sum()),
        "fine_majority_parent_equals_gold": {"n": int(agree_gold.sum()), "rate": round(float(agree_gold.mean()), 6)},
        "fine_majority_distribution": {f: int((major.fine_majority == f).sum()) for f in FINE},
        "pairwise_agreement_fine": round(float(np.mean([(A3[:, i] == A3[:, j]).mean() for i, j in pair])), 6),
        "pairwise_agreement_coarse": round(float(np.mean([(P3[:, i] == P3[:, j]).mean() for i, j in pair])), 6),
        "coarse_unanimous_n": int(ann_df.coarse_unanimous.sum()),
        "coarse_unanimous_by_gold": {c: {"n": int((ann_df.gold_coarse == c).sum()),
                                         "unanimous": int(((ann_df.gold_coarse == c) & ann_df.coarse_unanimous).sum())}
                                     for c in COARSE},
    }

    # ------------------------------------------------ 九类头在测试集上的表现
    fid = {f: i for i, f in enumerate(FINE)}
    present = sorted({fid[f] for f in major.fine_majority})
    idx = np.flatnonzero(has_major.to_numpy())
    y9 = major.fine_majority.map(fid).to_numpy()
    fine_test = {}
    for g in ("B", "C"):
        acc, mf_present, mf_all, anymatch, per = [], [], [], [], []
        for s in seeds:
            p = jobs[(g, s)][FINE_COL[g]]
            assert p.isin(FINE).all()
            pm = p.iloc[idx].map(fid).to_numpy()
            acc.append(accuracy_score(y9, pm))
            mf_present.append(f1_score(y9, pm, labels=present, average="macro", zero_division=0))
            mf_all.append(f1_score(y9, pm, labels=list(range(len(FINE))), average="macro", zero_division=0))
            anymatch.append(float(np.mean([pv in (r1, r2, r3) for pv, r1, r2, r3 in
                                           zip(p, ann_df.annotator1, ann_df.annotator2, ann_df.annotator3)])))
            per.append(f1_score(y9, pm, labels=list(range(len(FINE))), average=None, zero_division=0))
        per = np.array(per)
        fine_test[g] = {"accuracy": agg(acc), "macro_f1_present_classes": agg(mf_present),
                        "macro_f1_all9": agg(mf_all), "any_annotator_match_all308": agg(anymatch),
                        "per_class_f1_mean": {FINE[i]: round(float(per[:, i].mean()), 6) for i in range(len(FINE))}}

    # ------------------------------------------------ 三类错误与标注者分歧
    cid = {c: i for i, c in enumerate(COARSE)}
    y3 = np.array([gold[i] for i in order])
    una = ann_df.coarse_unanimous.to_numpy()
    wrong = {k: (df.pred_coarse.map(cid).to_numpy() != y3) for k, df in jobs.items()}
    by_agree, err_match = {}, {}
    for g in GROUPS:
        eu = [wrong[(g, s)][una].mean() for s in seeds]
        ed = [wrong[(g, s)][~una].mean() for s in seeds]
        by_agree[g] = {"error_rate_unanimous": agg(eu), "error_rate_disagree": agg(ed)}
        m = []
        for s in seeds:
            pred = jobs[(g, s)].pred_coarse.to_numpy(); w = wrong[(g, s)]
            m.append(float(np.mean([pred[i] in P3[i] for i in np.flatnonzero(w)])))
        err_match[g] = agg(m)
    all_wrong = np.all(np.stack(list(wrong.values())), axis=0)
    all_right = np.all(~np.stack(list(wrong.values())), axis=0)
    boundary = {
        "n_unanimous": int(una.sum()), "n_disagree": int((~una).sum()),
        "by_group": by_agree,
        "all_nine_wrong": {"n": int(all_wrong.sum()), "disagree": int((all_wrong & ~una).sum()),
                           "gold_composition": {c: int((all_wrong & (y3 == cid[c])).sum()) for c in COARSE}},
        "all_nine_right": {"n": int(all_right.sum()), "disagree": int((all_right & ~una).sum())},
        "errors_matching_an_annotator_parent": err_match,
    }

    result = {
        "protocol": {
            "fine_gold": "三位标注者中至少两人相同的九类标签；无多数的样本不参与九类指标（原文由专家裁定，结果未发布）",
            "fine_macro_f1_main": "只覆盖多数票金标中出现过的类别；macro_f1_all9 为九类全算（与验证集口径相同）",
            "any_annotator_match": "全部 308 条上，预测的九类标签与任一标注者相同的比例",
            "coarse_unanimous": "三位标注者的九类标签映射到父类后完全相同",
            "errors_matching_an_annotator_parent": "模型三类预测错误的样本中，预测类别等于至少一位标注者父类的比例",
            "std": "三个种子的总体标准差（ddof=0）",
            "note": "补充分析在正式结果之后加入，只读取冻结模型的预测，不用于任何训练、选模或阈值选择",
        },
        "source": {"run": run.name, "dataset": "ailsntua/QEvasion", "revision": revision,
                   "protocol_sha256": (run/"protocol.sha256").read_text().split()[0], "prediction_sha256": files,
                   "annotator_table": "test_annotator_labels.csv"},
        "annotators": annot, "fine_test": fine_test, "label_boundary": boundary,
    }
    (out/"annotator_analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({"annotators": annot, "fine_test": {g: {k: v["mean"] if isinstance(v, dict) and "mean" in v else None
                                                            for k, v in d.items()} for g, d in fine_test.items()},
                      "label_boundary": {k: v for k, v in boundary.items() if k != "by_group"}}, ensure_ascii=False, indent=1))
    for g in GROUPS:
        print(g, "error unanimous / disagree:", by_agree[g]["error_rate_unanimous"]["mean"], by_agree[g]["error_rate_disagree"]["mean"])


if __name__ == "__main__":
    main()
