"""把散落的 metrics/*.json 汇总成报告里的表1~表7。

报告正文里的每一个数字都必须能追溯到这里的某个 json，不允许手写。
"""
from __future__ import annotations

import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])

import pandas as pd

from common import METRIC_DIR, dump_json, env_info, get_logger, load_json

log = get_logger("summarize")


def _m(name: str):
    p = METRIC_DIR / f"metrics_{name}_test.json"
    return load_json(p) if p.exists() else None


def table1() -> pd.DataFrame:
    rows = []
    for task, tag in (("qevasion", "原任务 QEvasion"), ("qnli", "迁移数据 QNLI")):
        e = load_json(METRIC_DIR / f"eda_{task}.json")
        rep = e["data_report"]
        for aud in rep["raw_audit"]:
            split = aud["split"]
            after = rep["final_sizes"]["train"] + rep["final_sizes"]["val"] if split == "train" \
                else rep["final_sizes"]["test"]
            rows.append({
                "数据划分": f"{tag}-{split}",
                "样本数": aud["n_raw"],
                "缺失样本": aud["missing_core_rows"],
                "平均问题长度(词/字符)": f"{aud['len_a_mean_words']} / {aud['len_a_mean_chars']}",
                "平均回答长度(词/字符)": f"{aud['len_b_mean_words']} / {aud['len_b_mean_chars']}",
                "清洗后可用": after,
            })
    return pd.DataFrame(rows)


def table2() -> pd.DataFrame:
    t = load_json(METRIC_DIR / "metrics_tfidf_lr_test.json")["meta"]
    s = load_json(METRIC_DIR / "metrics_sbert_lr_test.json")["meta"]
    b0 = load_json(METRIC_DIR / "metrics_bert_base_test.json")["meta"]
    b = load_json(METRIC_DIR / "metrics_bert_improved_test.json")["meta"]
    tr = load_json(METRIC_DIR / "metrics_transfer_finetuned_test.json")["meta"]
    rows = [
        {"模型": "TF-IDF + LR", "文本表示向量长度": f"{t['vector_dim']}（稀疏）",
         "文字最大长度": "不截断", "学习率": "—（lbfgs 数值迭代）",
         "训练轮数": "max_iter=2000", "随机种子": 42},
        {"模型": "句向量(all-mpnet-base-v2) + LR",
         "文本表示向量长度": f"{s['feature_dim']}（组合 {s['config']['variant']}）",
         "文字最大长度": "384（编码器上限）", "学习率": "—（lbfgs 数值迭代）",
         "训练轮数": "max_iter=3000", "随机种子": 42},
        {"模型": "RoBERTa-base 句对微调（基础版）",
         "文本表示向量长度": "768（CLS）",
         "文字最大长度": f"{b0['config']['max_length']}（longest_first）", "学习率": f"{b0['config']['lr']:g}",
         "训练轮数": f"{b0['config']['epochs']}（验证集最佳为第 {b0['best_epoch']} 轮）",
         "随机种子": "42 / 2023 / 20240101"},
        {"模型": "RoBERTa-base 句对微调（改进版）",
         "文本表示向量长度": "768（CLS）",
         "文字最大长度": f"{b['config']['max_length']}（回答头尾截断）", "学习率": f"{b['config']['lr']:g}",
         "训练轮数": f"{b['config']['epochs']}（验证集最佳为第 {b['best_epoch']} 轮）",
         "随机种子": "42 / 2023 / 20240101"},
        {"模型": "迁移模型 RoBERTa-base（QNLI）",
         "文本表示向量长度": "768（CLS）",
         "文字最大长度": tr["config"]["max_length"], "学习率": f"{tr['config']['lr']:g}",
         "训练轮数": f"{tr['config']['epochs']}（验证集最佳为第 {tr['best_epoch']} 轮）",
         "随机种子": 42},
    ]
    return pd.DataFrame(rows)


MODEL_CN = {"majority": "多数类基线", "tfidf_lr": "TF-IDF + LR",
            "sbert_lr": "预训练表示（句向量 + LR）",
            "bert_base": "预训练模型（RoBERTa 句对微调）",
            "bert_improved": "预训练模型 + 改进"}

MODEL_ROWS = [
    ("majority", "多数类基线"),
    ("tfidf_lr", "TF-IDF + LR"),
    ("sbert_lr", "预训练表示（句向量 + LR）"),
    ("bert_base", "预训练模型（RoBERTa 句对微调）"),
    ("bert_improved", "预训练模型 + 改进"),
    ("transfer_finetuned", "迁移数据模型（QNLI）"),
]


def table3() -> pd.DataFrame:
    ms = load_json(METRIC_DIR / "multiseed_bert_base.json") if (METRIC_DIR / "multiseed_bert_base.json").exists() else None
    mi = load_json(METRIC_DIR / "multiseed_bert_improved.json") if (METRIC_DIR / "multiseed_bert_improved.json").exists() else None
    notes = {
        "majority": "全部预测为 Ambivalent Reply，简单参照值",
        "tfidf_lr": "",
        "sbert_lr": "冻结编码器，仅训练线性分类器",
        "bert_base": "",
        "bert_improved": "类别加权 + 回答头尾截断 + 细粒度多任务",
        "transfer_finetuned": "任务不同，仅作流程可复用性的佐证，不与上面几行直接比大小",
    }
    rows = []
    for key, cn in MODEL_ROWS:
        m = _m(key)
        if m is None:
            continue
        note = notes[key]
        if key == "tfidf_lr":
            meta = m["meta"]
            note = (f"ngram={meta['config']['ngram_range']}，"
                    f"class_weight={meta['config']['class_weight']}，C={meta['config']['C']}；"
                    f"固定验证集 Macro-F1 {meta['val_macro_f1']:.4f}")
        if key == "sbert_lr":
            meta = m["meta"]
            note += f"，固定验证集 Macro-F1 {meta['val_macro_f1']:.4f}"
        if key == "bert_base" and ms:
            note = f"三种子 Macro-F1 {ms['macro_f1_mean']}±{ms['macro_f1_std']}"
        if key == "bert_improved" and mi:
            note += f"；三种子 Macro-F1 {mi['macro_f1_mean']}±{mi['macro_f1_std']}"
        rows.append({
            "模型": cn,
            "Accuracy": round(m["accuracy"], 4),
            "Macro-P": round(m["macro_precision"], 4),
            "Macro-R": round(m["macro_recall"], 4),
            "Macro-F1": round(m["macro_f1"], 4),
            "备注": note,
        })
    return pd.DataFrame(rows)


def best_model_name() -> str:
    cands = [k for k, _ in MODEL_ROWS if k not in ("transfer_finetuned",) and _m(k)]
    return max(cands, key=lambda k: _m(k)["macro_f1"])


def table4() -> pd.DataFrame:
    name = best_model_name()
    m = _m(name)
    rows = []
    for lab, v in m["per_class"].items():
        rows.append({"类别": lab, "样本数": v["support"],
                     "Precision": round(v["precision"], 4),
                     "Recall": round(v["recall"], 4), "F1": round(v["f1"], 4)})
    rows.append({"类别": "Macro Average", "样本数": sum(r["样本数"] for r in rows),
                 "Precision": round(m["macro_precision"], 4),
                 "Recall": round(m["macro_recall"], 4), "F1": round(m["macro_f1"], 4)})
    return pd.DataFrame(rows)


def table7() -> pd.DataFrame:
    orig = _m("tfidf_lr")
    tr_base = _m("qnli_tfidf_lr")
    zs = _m("transfer_zeroshot")
    ft = _m("transfer_finetuned")
    best = _m(best_model_name())
    rows = [
        {"实验设置": "原方法基线（QEvasion，TF-IDF + LR）",
         "Accuracy": round(orig["accuracy"], 4), "Macro-F1": round(orig["macro_f1"], 4),
         "主要结论": f"原任务参照系；本次测试观察最高分模型为 {MODEL_CN[best_model_name()]}，"
                     f"Macro-F1 {round(best['macro_f1'], 4)}"},
        {"实验设置": "迁移数据基线（QNLI，同一份 TF-IDF + LR 代码）",
         "Accuracy": round(tr_base["accuracy"], 4), "Macro-F1": round(tr_base["macro_f1"], 4),
         "主要结论": "适配器换一个 TaskSpec 即可跑通，特征与训练代码零改动"},
        {"实验设置": "直接迁移（QEvasion 微调模型零样本 + 标签投影）",
         "Accuracy": round(zs["accuracy"], 4), "Macro-F1": round(zs["macro_f1"], 4),
         "主要结论": "启发式标签投影的零样本结果，不能单独归因于领域差异"},
        {"实验设置": "适配后训练（同一套微调流程在 QNLI 上重训）",
         "Accuracy": round(ft["accuracy"], 4), "Macro-F1": round(ft["macro_f1"], 4),
         "主要结论": "流程复用，参数不复用"},
    ]
    return pd.DataFrame(rows)


def main():
    out = {}
    for name, fn in [("表1_数据统计", table1), ("表2_训练配置", table2),
                     ("表3_模型总体性能", table3), ("表4_最佳模型类别级", table4),
                     ("表7_迁移对比", table7)]:
        df = fn()
        df.to_csv(METRIC_DIR / f"{name}.csv", index=False)
        out[name] = df.to_dict(orient="records")
        log.info("%s\n%s", name, df.to_string(index=False))
    out["best_model"] = best_model_name()
    out["env"] = env_info()
    dump_json(out, METRIC_DIR / "report_tables.json")


if __name__ == "__main__":
    main()
