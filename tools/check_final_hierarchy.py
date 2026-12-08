"""期末层级实验的代码检查（不计入正式训练）。

覆盖方案第 3 节要求：
1. 九类输出空间固定为九维，训练子集缺某个细类时维度与列不变；
2. 聚合后的三类概率和为 1；
3. 硬路径与概率聚合可能得到不同父类；
4. 选模只看三类验证 Macro-F1：人为构造“九类最优轮次 ≠ 三类最优轮次”，确认选择后者；同分保留先出现的轮次；
5. 细类标签缺失、未知或与父类冲突时明确报错；
6. 训练阶段的测试集带金标会被拒绝；改变测试金标不改变逐轮记录、最佳检查点与测试概率；
7. A/B/C 的样本身份、顺序与标签序一致。

用法：NLP_OUTPUT_DIR=<临时目录> HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python tools/check_final_hierarchy.py <输出 json>
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("NLP_OUTPUT_DIR", tempfile.mkdtemp(prefix="final-check-"))
sys.path.insert(0, str(ROOT/"src"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from final_hierarchy import (FINE, COARSE, PARENT_MATRIX, TaxonomyError, aggregate, check_taxonomy,
                             hard_parent, hide_gold, replay_selection, train_group)
from final_protocol import HYPER

results = {}


def check(name, cond, detail=""):
    results[name] = {"passed": bool(cond), "detail": detail}
    print(("PASS " if cond else "FAIL ") + name + (f"：{detail}" if detail else ""))


class TinyPair(nn.Module):
    """只用于检查的小型随机 RoBERTa，结构与正式模型相同（编码器 + dropout + 主头/辅助头）。"""

    def __init__(self, n_main, n_aux):
        super().__init__()
        from transformers import RobertaConfig, RobertaModel
        conf = RobertaConfig(vocab_size=50265, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                             intermediate_size=64, max_position_embeddings=130, type_vocab_size=1, pad_token_id=1)
        self.encoder = RobertaModel(conf); self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(32, n_main); self.aux_head = nn.Linear(32, n_aux) if n_aux else None

    def forward(self, input_ids, attention_mask):
        cls = self.dropout(self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0])
        return self.head(cls), (self.aux_head(cls) if self.aux_head is not None else None)


def tiny_factory(group, hyper):
    return TinyPair(len(FINE) if group == "C" else len(COARSE), len(FINE) if group == "B" else 0)


def main(out_json):
    from data import load_task
    splits, spec, _ = load_task("qevasion", write_report=False)
    assert spec.labels == COARSE

    # 1 & 2 & 3：九维、聚合、硬路径与聚合的差异
    check("parent_matrix_one_hot", (PARENT_MATRIX.sum(1) == 1).all() and PARENT_MATRIX.shape == (9, 3))
    rng = np.random.default_rng(0)
    p9 = rng.dirichlet(np.ones(9), size=1000)
    check("aggregate_sums_to_one", np.allclose(aggregate(p9).sum(1), 1.0), f"最大偏差 {abs(aggregate(p9).sum(1)-1).max():.2e}")
    demo = np.array([[0.30, 0.25, 0.20, 0.05, 0.05, 0.05, 0.04, 0.03, 0.03]])
    hp, ap = hard_parent(demo)[0], aggregate(demo).argmax(1)[0]
    check("hard_path_vs_aggregate_can_differ", hp != ap, f"硬路径 {COARSE[hp]}，聚合 {COARSE[ap]}")
    diff = (hard_parent(p9) != aggregate(p9).argmax(1)).mean()
    check("random_disagreement_exists", diff > 0, f"随机概率下两种父类不同的比例 {diff:.3f}")

    # 4：选模规则
    hist = [{"epoch": 1, "val_coarse_macro_f1": 0.50, "val_fine_macro_f1": 0.40},
            {"epoch": 2, "val_coarse_macro_f1": 0.55, "val_fine_macro_f1": 0.30},
            {"epoch": 3, "val_coarse_macro_f1": 0.52, "val_fine_macro_f1": 0.35},
            {"epoch": 4, "val_coarse_macro_f1": 0.51, "val_fine_macro_f1": 0.36}]
    check("selection_uses_coarse_not_fine",
          replay_selection(hist, 2)[0] == 2 and replay_selection(hist, 2, "val_fine_macro_f1")[0] == 1,
          "九类最优为第 1 轮，三类最优为第 2 轮，规则选择第 2 轮")
    tie = [{"epoch": 1, "val_coarse_macro_f1": 0.5}, {"epoch": 2, "val_coarse_macro_f1": 0.5},
           {"epoch": 3, "val_coarse_macro_f1": 0.49}]
    check("tie_keeps_first_epoch_and_stops", replay_selection(tie, 2) == (1, 3))

    # 5：标签核对
    tr = splits["train"]
    ok = check_taxonomy(tr, "train")
    check("train_taxonomy_consistent", ok["rows"] == 2710 and not ok["absent_fine_labels"], json.dumps(ok["fine_counts"], ensure_ascii=False))
    raised = []
    for tag, mutate in [("unknown", lambda d: d.assign(evasion_label=["Mystery"] + d.evasion_label.tolist()[1:])),
                        ("conflict", lambda d: d.assign(label=["Clear Non-Reply" if d.evasion_label.iloc[0].strip() == "Explicit" else "Clear Reply"] + d.label.tolist()[1:])),
                        ("missing", lambda d: d.assign(evasion_label=[None] + d.evasion_label.tolist()[1:]))]:
        try:
            check_taxonomy(mutate(tr.head(50).copy()), tag); raised.append(False)
        except TaxonomyError:
            raised.append(True)
    check("taxonomy_errors_raise", all(raised), "未知、冲突、缺失三种情况均报错")

    # 6 & 7：用小模型在 CPU 上训练，检查九维输出、测试金标隔离与样本顺序
    small = {"train": splits["train"].iloc[:64].reset_index(drop=True),
             "val": splits["val"].iloc[:32].reset_index(drop=True)}
    no_clar = small["train"][small["train"].evasion_label.str.strip() != "Clarification"].reset_index(drop=True)
    test_a = splits["test"].iloc[:32].reset_index(drop=True)
    test_b = test_a.copy()
    test_b["label_id"] = (test_b["label_id"] + 1) % 3
    test_b["label"] = [COARSE[i] for i in test_b["label_id"]]
    hyper = {**HYPER, "batch_size": 8, "eval_batch_size": 16}
    tmp = Path(tempfile.mkdtemp(prefix="final-check-runs-"))
    try:
        train_group("A", 42, {**small, "test": test_a}, tmp/"leak", hyper, device="cpu",
                    model_factory=tiny_factory, max_epochs=1, max_length=64, save_checkpoint=False)
        check("test_gold_rejected_in_training", False, "带金标的测试集未被拒绝")
    except AssertionError:
        check("test_gold_rejected_in_training", True, "带金标字段的测试集在训练前被拒绝")
    recs, preds = {}, {}
    for tag, test in [("gold_a", test_a), ("gold_b", test_b)]:
        r = train_group("C", 7, {**small, "test": hide_gold(test)}, tmp/f"C_{tag}", hyper, device="cpu",
                        model_factory=tiny_factory, max_epochs=3, max_length=64, save_checkpoint=False)
        recs[tag] = r; preds[tag] = pd.read_csv(tmp/f"C_{tag}"/"test_predictions.csv")
    strip = lambda h: [{k: v for k, v in e.items() if k != "elapsed_s"} for e in h]
    same = (strip(recs["gold_a"]["history"]) == strip(recs["gold_b"]["history"])
            and recs["gold_a"]["best_state_digest"] == recs["gold_b"]["best_state_digest"]
            and preds["gold_a"].equals(preds["gold_b"]))
    check("changing_test_gold_changes_nothing", same,
          f"最佳轮次 {recs['gold_a']['best_epoch']}，检查点摘要相同={recs['gold_a']['best_state_digest'] == recs['gold_b']['best_state_digest']}")
    check("C_best_epoch_follows_coarse_rule",
          recs["gold_a"]["best_epoch"] == replay_selection(recs["gold_a"]["history"], hyper["patience"])[0])
    outs = {}
    for g in ("A", "B", "C"):
        r = train_group(g, 11, {"train": no_clar, "val": small["val"], "test": hide_gold(test_a)}, tmp/f"{g}_noclar",
                        hyper, device="cpu", model_factory=tiny_factory, max_epochs=1, max_length=64, save_checkpoint=False)
        outs[g] = {"val": pd.read_csv(tmp/f"{g}_noclar"/"val_predictions.csv"),
                   "test": pd.read_csv(tmp/f"{g}_noclar"/"test_predictions.csv"), "rec": r}
    b_cols = [c for c in outs["B"]["test"].columns if c.startswith("pa_")]
    c_cols = [c for c in outs["C"]["test"].columns if c.startswith("pf_")]
    check("nine_dim_output_without_a_train_class",
          len(b_cols) == 9 and len(c_cols) == 9 and "Clarification" not in set(no_clar.evasion_label.str.strip()),
          "训练子集不含 Clarification，B 辅助头与 C 主头仍输出九列")
    sums = [np.allclose(outs["C"]["test"][[f"pg_{c}" for c in COARSE]].sum(axis=1), 1, atol=1e-5),
            np.allclose(outs["B"]["test"][[f"pag_{c}" for c in COARSE]].sum(axis=1), 1, atol=1e-5),
            np.allclose(outs["A"]["test"][[f"pm_{c}" for c in COARSE]].sum(axis=1), 1, atol=1e-5)]
    check("saved_probabilities_sum_to_one", all(sums))
    same_ids = all(outs[g][s]["sample_id"].tolist() == outs["A"][s]["sample_id"].tolist()
                   for g in ("B", "C") for s in ("val", "test"))
    check("abc_same_sample_identity_and_order", same_ids and outs["A"]["test"]["sample_id"].is_unique)
    check("no_gold_columns_in_test_outputs",
          all(not {"gold_coarse", "gold_fine"} & set(outs[g]["test"].columns) for g in outs))
    passed = all(v["passed"] for v in results.values())
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps({"passed": passed, "checks": results}, ensure_ascii=False, indent=2))
    print("ALL PASSED" if passed else "SOME CHECKS FAILED")
    return passed


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
