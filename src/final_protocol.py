"""期末大作业：标签层级 A/B/C 对照的冻结协议。

三组共用同一数据清单、同一预训练起点与同一套超参数，只在训练目标与三类解码方式上不同：

  A 扁平三分类      CE3                 三类 softmax 取最大值
  B 粗细粒度多任务  CE3 + 0.3 × CE9     三类主头输出（九类辅助头只用于诊断）
  C 九分类后聚合    CE9                 九类概率按父类求和，再取最大父类

所有组每轮都按三类验证集 Macro-F1 选检查点、决定早停；同分保留先出现的轮次。
官方测试集只在模型冻结后做推理，训练与选模阶段看不到测试金标。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

COARSE = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]

# 九类细粒度标签与父类：按 Thomas et al. (2024) 附录表 4 的官方层级固定，
# 顺序为父类顺序、父类内按原表顺序。输出空间恒为九维，不随训练子集缺类而改变。
FINE = ["Explicit",
        "Implicit", "General", "Partial/half-answer", "Dodging", "Deflection",
        "Declining to answer", "Claims ignorance", "Clarification"]
PARENT = {"Explicit": "Clear Reply",
          "Implicit": "Ambivalent Reply", "General": "Ambivalent Reply",
          "Partial/half-answer": "Ambivalent Reply", "Dodging": "Ambivalent Reply",
          "Deflection": "Ambivalent Reply",
          "Declining to answer": "Clear Non-Reply", "Claims ignorance": "Clear Non-Reply",
          "Clarification": "Clear Non-Reply"}
PARENT_INDEX = [COARSE.index(PARENT[f]) for f in FINE]
TAXONOMY_SOURCE = ("Thomas et al., 2024, Findings of EMNLP, Appendix Table 4 "
                   "(Clear Reply: Explicit; Ambivalent Reply: Implicit, General, Partial, Dodging, "
                   "Deflection; Clear Non-Reply: Declining to answer, Claims ignorance, Clarification)")

GROUPS = {
    "A": {"name": "扁平三分类", "loss": "CE3", "main_labels": "coarse", "aux_labels": None,
          "coarse_decoding": "argmax softmax(main3)"},
    "B": {"name": "粗细粒度多任务", "loss": "CE3 + 0.3*CE9", "main_labels": "coarse", "aux_labels": "fine",
          "coarse_decoding": "argmax softmax(main3)；九类辅助头只用于诊断"},
    "C": {"name": "九分类后聚合", "loss": "CE9", "main_labels": "fine", "aux_labels": None,
          "coarse_decoding": "argmax sum_by_parent(softmax(main9))"},
}
SEEDS = [42, 2023, 20240101]

HYPER = {
    "model_name": "roberta-base",
    "model_revision": "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
    "tokenizer_revision": "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
    "input": "<s> question </s></s> interview_answer </s>（句对）",
    "max_length": 256,
    "truncation": "longest_first",
    "lowercase": False,
    "class_weighted": False,
    "head_tail": False,
    "optimizer": "AdamW",
    "lr": 2e-5,
    "batch_size": 16,
    "eval_batch_size": 64,
    "max_epochs": 4,
    "patience": 2,
    "warmup_ratio": 0.1,
    "scheduler": "linear warmup + linear decay",
    "weight_decay": 0.01,
    "no_decay_params": "bias 与名字含 LayerNorm 的参数",
    "dropout": 0.1,
    "max_grad_norm": 1.0,
    "aux_weight": 0.3,
    "pooling": "首位置（<s>）表示 → dropout → 线性头",
    "precision": "CUDA 上以 bf16 autocast 训练与推理（设备不支持 bf16 时退回 fp16 + GradScaler）；非 CUDA 设备为 fp32",
    "train_shuffle": "DataLoader shuffle，随机源由 set_seed 固定",
    "pythonhashseed": 42,
}
SELECTION = {
    "metric": "三类验证集 Macro-F1（C 先把九类验证概率按父类聚合再评分）",
    "tie_break": "严格大于才更新，同分保留先出现的轮次",
    "early_stopping": "当前轮次与最佳轮次之差 ≥ patience 时停止",
    "test_usage": "模型冻结后只做推理；训练与选模阶段的测试集不带任何金标字段",
}
DATA = {
    "dataset": "ailsntua/QEvasion",
    "revision": "3afc18f0b582b3cfdb927822cff57ddc6e871f9c",
    "sizes": {"train": 2710, "val": 646, "test": 308},
    # 期望的划分哈希在生成 protocol.json 时从实验报告运行的数据审计文件读取，运行时再与实际划分比对
    "reference_report": "runs/lab-20260920/cache/data_report_qevasion.json",
}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


SOURCE_FILES = ["src/final_protocol.py", "src/final_hierarchy.py", "src/run_final_hierarchy.py",
                "src/model_bert.py", "src/data.py", "src/adapters.py", "src/common.py", "src/evaluate.py"]


def build_protocol(split_sha256: dict) -> dict:
    return {
        "title": "问答回避检测的标签层级监督：A/B/C 三组对照",
        "groups": GROUPS, "seeds": SEEDS, "hyperparameters": HYPER, "selection": SELECTION,
        "coarse_labels": COARSE, "fine_labels": FINE, "parent": PARENT, "parent_index": PARENT_INDEX,
        "taxonomy_source": TAXONOMY_SOURCE,
        "data": {"dataset": DATA["dataset"], "revision": DATA["revision"], "sizes": DATA["sizes"],
                 "split_sha256": split_sha256,
                 "note": "官方测试集没有 evasion_label，九类指标只能在验证集上报告，而该验证集同时用于选模"},
        "outputs": {
            "per_run": ["record.json（配置、逐轮记录、最佳轮次、耗时）", "checkpoint.pt（最佳检查点）",
                        "val_predictions.csv / test_predictions.csv（样本 ID、url、预测与全部概率）"],
            "B_extra": "两个头的全部概率：p_main3 与 p_aux9",
            "C_extra": "九类概率 p_fine9 与按父类聚合的 p_agg3",
        },
        "source_sha256": {f: file_sha256(ROOT/f) for f in SOURCE_FILES if (ROOT/f).exists()},
    }


def protocol_sha256(protocol: dict) -> str:
    """协议内容（不含源码哈希）的摘要，用来确认运行时读取的协议没有被改动。"""
    core = {k: v for k, v in protocol.items() if k != "source_sha256"}
    return hashlib.sha256(json.dumps(core, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def main():
    import argparse
    ap = argparse.ArgumentParser(description="生成并冻结 protocol.json（同时写出 protocol.sha256）")
    ap.add_argument("--reference", required=True, help="实验报告运行的数据审计文件 data_report_qevasion.json")
    ap.add_argument("--write", default=str(ROOT/"protocol.json"))
    a = ap.parse_args()
    ref = json.loads(Path(a.reference).read_text())
    assert ref["revision"] == DATA["revision"] and ref["final_sizes"] == DATA["sizes"], "参考审计文件与协议数据不符"
    protocol = build_protocol(ref["split_sha256"])
    protocol["data"]["reference_report_sha256"] = file_sha256(Path(a.reference))
    Path(a.write).write_text(json.dumps(protocol, ensure_ascii=False, indent=2))
    digest = protocol_sha256(protocol)
    Path(a.write).with_suffix(".sha256").write_text(digest + "\n")
    print(a.write, digest)


if __name__ == "__main__":
    main()
