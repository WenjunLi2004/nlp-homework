"""终审用独立核验：不复用流水线的清单与指标，直接从官方数据和原始预测重算。

检查项
  1. 每个预测文件逐行回溯官方数据（HF 同一 revision）：金标、问题、回答/候选句一致；
  2. 概率合法（非负、和为 1、argmax = 预测）；
  3. 用 sklearn 从预测重算 Accuracy / Macro-P/R/F1 / 逐类 P/R/F1 / 混淆矩阵，与 metrics JSON 比对；
  4. 三种子均值与 ddof=0 标准差从单种子指标重算；
  5. 按报告陈述的规则从原始数据重算清洗：标签一致的重复只留一条，标签冲突的整组删除；
  6. 切分：train / val / test 互斥，train 与 val 的记者会（url）互不相交，规模 2710 / 646 / 308。

用法：python tools/independent_audit.py runs/lab-20260920 [输出 json]
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

RUN = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RUN / "final_audit" / "independent_audit.json"
WS = re.compile(r"\s+")
norm = lambda s: WS.sub(" ", "" if s is None else str(s)).strip()

QE_LABELS = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]
QE_MAP = {"Clear Reply": "Clear Reply", "Ambivalent": "Ambivalent Reply",
          "Ambivalent Reply": "Ambivalent Reply", "Clear Non-Reply": "Clear Non-Reply"}
QN_LABELS = ["Entailment", "Not Entailment"]

rep = json.loads((RUN / "cache/data_report_qevasion.json").read_text())
qe = load_dataset("ailsntua/QEvasion", revision=rep["revision"])
qn = load_dataset("nyu-mll/glue", "qnli")
official = {"qevasion": {"train": qe["train"], "test": qe["test"]},
            "qnli": {"train": qn["train"], "validation": qn["validation"]}}

result = {"run": str(RUN), "hf_revision_qevasion": rep["revision"], "models": {}, "problems": []}
problem = lambda msg: result["problems"].append(msg)


def check_predictions(name, task):
    p = pd.read_csv(RUN / f"predictions/predictions_{name}.csv")
    labels = QE_LABELS if task == "qevasion" else QN_LABELS
    n_bad_gold = n_bad_text = 0
    for sid, gold, ta, tb in zip(p.sample_id, p.gold, p.text_a, p.text_b):
        _, split, row = sid.split(":")
        ex = official[task][split][int(row)]
        if task == "qevasion":
            want_gold = QE_MAP[ex["clarity_label"]]
            want_a, want_b = norm(ex["question"]), norm(ex["interview_answer"])
        else:
            want_gold = QN_LABELS[ex["label"]]
            want_a, want_b = norm(ex["question"]), norm(ex["sentence"])
        n_bad_gold += gold != want_gold
        n_bad_text += (norm(ta) != want_a) or (norm(tb) != want_b)
    probs = p[[c for c in p.columns if c.startswith("p_")]].to_numpy()
    y, yhat = p.gold_id.to_numpy(), p.pred_id.to_numpy()
    prob_ok = bool(np.isfinite(probs).all() and (probs >= 0).all()
                   and np.allclose(probs.sum(1), 1, atol=1e-6) and (probs.argmax(1) == yhat).all())
    gold_map_ok = all(labels[i] == g for i, g in zip(y, p.gold))
    P, R, F, S = precision_recall_fscore_support(y, yhat, labels=range(len(labels)), zero_division=0)
    mine = {"accuracy": accuracy_score(y, yhat), "macro_precision": P.mean(),
            "macro_recall": R.mean(), "macro_f1": F.mean(),
            "confusion_matrix": confusion_matrix(y, yhat, labels=range(len(labels))).tolist()}
    m = json.loads((RUN / f"metrics/metrics_{name}_test.json").read_text())
    diffs = {k: abs(mine[k] - m[k]) for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}
    per_class_ok = all(abs(P[i] - m["per_class"][l]["precision"]) < 1e-9 and
                       abs(R[i] - m["per_class"][l]["recall"]) < 1e-9 and
                       abs(F[i] - m["per_class"][l]["f1"]) < 1e-9 and S[i] == m["per_class"][l]["support"]
                       for i, l in enumerate(labels))
    ok = (len(p) == 308 and p.sample_id.is_unique and n_bad_gold == 0 and n_bad_text == 0 and prob_ok
          and gold_map_ok and max(diffs.values()) < 1e-9 and per_class_ok
          and mine["confusion_matrix"] == m["confusion_matrix"])
    result["models"][name] = {"task": task, "rows": len(p), "gold_mismatch": int(n_bad_gold),
                              "text_mismatch": int(n_bad_text), "prob_ok": prob_ok,
                              "max_metric_diff": max(diffs.values()), "per_class_ok": per_class_ok,
                              "macro_f1": mine["macro_f1"], "accuracy": mine["accuracy"], "ok": ok}
    if not ok:
        problem(f"{name}: 独立核验不一致 {result['models'][name]}")
    return mine


QE_MODELS = ["majority", "tfidf_lr", "sbert_lr", "bert_base", "bert_base_seed2023",
             "bert_base_seed20240101", "bert_improved", "bert_improved_seed2023",
             "bert_improved_seed20240101", "bert_abl_cw", "bert_abl_ht", "bert_abl_aux"]
QN_MODELS = ["qnli_majority", "qnli_tfidf_lr", "transfer_zeroshot", "transfer_finetuned"]
for n in QE_MODELS:
    check_predictions(n, "qevasion")
for n in QN_MODELS:
    check_predictions(n, "qnli")

# ---------------- 三种子聚合
for base in ("bert_base", "bert_improved"):
    ms = json.loads((RUN / f"metrics/multiseed_{base}.json").read_text())
    runs = [base, f"{base}_seed2023", f"{base}_seed20240101"]
    for key in ("macro_f1", "accuracy"):
        v = np.array([result["models"][r][key] for r in runs])
        mean, std = round(float(v.mean()), 4), round(float(v.std(ddof=0)), 4)
        ok = mean == ms[f"{key}_mean"] and std == ms[f"{key}_std"]
        result.setdefault("multiseed", {})[f"{base}.{key}"] = {"values": v.round(6).tolist(),
                                                              "mean": mean, "std_ddof0": std, "ok": ok}
        if not ok:
            problem(f"{base} {key} 三种子聚合不一致：独立 {mean}±{std}，文件 {ms[key+'_mean']}±{ms[key+'_std']}")

# ---------------- 清洗与切分（按报告陈述的规则独立重算）
tr = qe["train"].to_pandas()
tr["a"], tr["b"] = tr.question.map(norm), tr.interview_answer.map(norm)
tr["y"] = tr.clarity_label.map(QE_MAP)
assert tr.y.notna().all(), "出现映射表外的标签"
groups = tr.groupby(["a", "b"]).y.agg(["size", "nunique"])
conflict = set(groups[groups["nunique"] > 1].index)
keep, seen = [], set()
for i, r in tr.iterrows():
    k = (r.a, r.b)
    if k in conflict or k in seen:
        continue
    seen.add(k)
    keep.append(i)
man = json.loads((RUN / "cache/split_manifest_qevasion.json").read_text())
ids = {k: [s["sample_id"] for s in man[k]] for k in man}
pool_rows = sorted(int(s.split(":")[2]) for s in ids["train"] + ids["val"])
clean = {"raw_train": len(tr), "dup_rows": int((groups["size"] - 1).clip(lower=0).sum()),
         "conflict_groups": len(conflict), "kept": len(keep),
         "kept_rows_equal_manifest_pool": sorted(keep) == pool_rows}
if not clean["kept_rows_equal_manifest_pool"]:
    problem(f"清洗结果与清单训练池不一致：独立保留 {len(keep)}，清单 {len(pool_rows)}")
url = lambda sid: qe[sid.split(":")[1]][int(sid.split(":")[2])]["url"]
tr_urls, va_urls = {url(s) for s in ids["train"]}, {url(s) for s in ids["val"]}
te_urls = {url(s) for s in ids["test"]}
split = {"sizes": {k: len(v) for k, v in ids.items()},
         "id_overlap": {"train∩val": len(set(ids["train"]) & set(ids["val"])),
                        "train∩test": len(set(ids["train"]) & set(ids["test"])),
                        "val∩test": len(set(ids["val"]) & set(ids["test"]))},
         "url_overlap": {"train∩val": len(tr_urls & va_urls), "pool∩test": len((tr_urls | va_urls) & te_urls)},
         "test_rows_are_official_test": sorted(int(s.split(":")[2]) for s in ids["test"]) == list(range(308))}
if split["sizes"] != {"train": 2710, "val": 646, "test": 308} or any(split["id_overlap"].values()) \
        or split["url_overlap"]["train∩val"] or not split["test_rows_are_official_test"]:
    problem(f"切分核验不通过 {split}")
result["cleaning"], result["split"] = clean, split
result["passed"] = not result["problems"]
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(json.dumps({k: result[k] for k in ("passed", "problems", "cleaning", "split")}, ensure_ascii=False, indent=1))
print("模型:", {n: (v["rows"], v["gold_mismatch"], v["text_mismatch"], round(v["max_metric_diff"], 12), v["ok"])
               for n, v in result["models"].items()})
print("三种子:", {k: (v["mean"], v["std_ddof0"], v["ok"]) for k, v in result["multiseed"].items()})
