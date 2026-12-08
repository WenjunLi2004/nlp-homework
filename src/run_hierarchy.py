"""大作业扩展的实验入口：粗粒度—细粒度标签层级三组对照。

  A 扁平三分类      : 直接预测 clarity_label（复用实验阶段的 bert_base）
  B 多任务          : 主头 3 类 + 辅助头 9 类，共享编码器
  C 层级解码        : 主任务改成 9 类细粒度，再按实测层级映射回 3 类

三组用同一份切分、同一个主指标，粗粒度结果都在官方测试集（308 条）上报告。
另外统计 B 的主头与辅助头是否自洽，检验自洽性能否当作置信信号。

用法： python src/run_hierarchy.py [--seeds 42,2023,20240101]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import CACHE_DIR, METRIC_DIR, dump_json, get_logger, load_json, pick_device
from data import load_task
from evaluate import compute_metrics, plot_confusion, save_predictions
from hierarchy import (FINE_LABELS, FineSpec, align_aux, build_taxonomy, consistency,
                       fine_splits, map_up, map_up_proba, predict_both)
from model_bert import (BertConfig, PairDataset, amp_setting, collate, predict, train_one)

log = get_logger("run_hierarchy")
DEFAULT_SEEDS = (42, 2023, 20240101)


def test_loader(splits, tok, cfg):
    ds = PairDataset(splits["test"], tok, cfg, None)
    return DataLoader(ds, batch_size=cfg.eval_batch_size, shuffle=False,
                      collate_fn=lambda b: collate(b, tok.pad_token_id))


def agg(runs, key="macro_f1"):
    v = np.array([r[key] for r in runs])
    return {f"{key}_mean": round(float(v.mean()), 4), f"{key}_std": round(float(v.std(ddof=0)), 4)}


def main(seeds):
    device = pick_device()
    splits, spec, _ = load_task("qevasion")
    pool = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    gold = splits["test"].label_id.to_numpy()

    # ---------------- 0. 层级本身 ----------------
    tax = build_taxonomy(pool, spec.labels)
    mapping = tax["mapping"]

    # ---------------- A. 扁平三分类（复用实验阶段结果） ----------------
    flat = load_json(METRIC_DIR / "multiseed_bert_base.json")
    log.info("A 扁平三分类（已有）Macro-F1 %.4f±%.4f", flat["macro_f1_mean"], flat["macro_f1_std"])

    # ---------------- B. 多任务：主头 3 类 + 辅助头 9 类 ----------------
    log.info("=== B 多任务（%d 颗种子）===", len(seeds))
    mtl_runs, mtl_cons = [], None
    for i, sd in enumerate(seeds):
        cfg = BertConfig(model_name="roberta-base", max_length=256, lr=2e-5, epochs=4,
                         batch_size=16, aux_taxonomy=True, seed=sd)
        name = "hier_mtl" + ("" if i == 0 else f"_seed{sd}")
        m, _, ep, secs, model, tok = train_one(splits, spec, cfg, name)
        mtl_runs.append({"seed": sd, "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                         "best_epoch": ep, "train_seconds": round(secs, 1)})
        if i == 0:      # 代表种子：做主头 / 辅助头自洽性分析
            dl = test_loader(splits, tok, cfg)
            main_p, aux_p = predict_both(model, dl, device, amp_setting(cfg, device))
            assert aux_p is not None and aux_p.shape[1] == len(cfg.aux_labels)
            # 辅助头的类别顺序由 train_one 按字母序建立，需对齐到 FINE_LABELS
            aux_p = align_aux(aux_p, cfg.aux_labels)
            aux_up = map_up(aux_p.argmax(1), mapping, spec.labels)
            mtl_cons = consistency(main_p.argmax(1), aux_up, gold, spec.labels)
            mtl_cons["aux_label_order"] = FINE_LABELS
            log.info("B 自洽率 %.4f；自洽子集准确率 %.4f vs 不自洽 %.4f",
                     mtl_cons["consistency_rate"], mtl_cons.get("acc_consistent", float("nan")),
                     mtl_cons.get("acc_inconsistent", float("nan")))
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "config": cfg.__dict__, "labels": spec.labels},
                       CACHE_DIR / "hier_mtl_qevasion.pt")
        del model

    # ---------------- C. 层级解码：9 类细粒度 → 映射回 3 类 ----------------
    log.info("=== C 层级解码（%d 颗种子）===", len(seeds))
    fsp = fine_splits(splits, mapping)
    fine_runs, coarse_runs = [], []
    for i, sd in enumerate(seeds):
        cfg = BertConfig(model_name="roberta-base", max_length=256, lr=2e-5, epochs=4,
                         batch_size=16, aux_taxonomy=False, seed=sd)
        name = "hier_fine9" + ("" if i == 0 else f"_seed{sd}")
        # train_one 内部的 test 就是细粒度验证集；官方测试集单独推理
        mf, _, ep, secs, model, tok = train_one(fsp, FineSpec, cfg, name, save_artifacts=False)
        fine_runs.append({"seed": sd, "fine_macro_f1_val": round(mf["macro_f1"], 4),
                          "fine_accuracy_val": round(mf["accuracy"], 4),
                          "best_epoch": ep, "train_seconds": round(secs, 1)})
        dl = test_loader(splits, tok, cfg)
        fp = predict(model, dl, device, amp_setting(cfg, device))
        cp = map_up_proba(fp, mapping, spec.labels)
        pred = cp.argmax(1)
        mc = compute_metrics(gold, pred, spec.labels)
        coarse_runs.append({"seed": sd, "macro_f1": mc["macro_f1"], "accuracy": mc["accuracy"]})
        log.info("C seed=%s 细粒度(val) Macro-F1=%.4f → 映射回粗粒度(test) Macro-F1=%.4f",
                 sd, mf["macro_f1"], mc["macro_f1"])
        if i == 0:
            save_predictions(splits["test"], pred, cp, spec.labels, "hier_fine9_mapped")
            plot_confusion(mc["confusion_matrix"], spec.labels,
                           "层级解码（9 类细粒度映射回 3 类）在官方测试集上的混淆矩阵",
                           "fig_cm_hier_fine9_mapped.png")
            dump_json({"model": "hier_fine9", "split": "test", **mc,
                       "meta": {"note": "细粒度预测按实测层级聚合后的粗粒度指标"}},
                      METRIC_DIR / "metrics_hier_fine9_mapped_test.json")
        del model

    out = {
        "taxonomy": tax,
        "seeds": list(seeds),
        "A_flat3": {"macro_f1_mean": flat["macro_f1_mean"], "macro_f1_std": flat["macro_f1_std"],
                    "accuracy_mean": flat["accuracy_mean"], "source": "multiseed_bert_base.json"},
        "B_mtl": {"runs": mtl_runs, **agg(mtl_runs), **agg(mtl_runs, "accuracy"),
                  "consistency": mtl_cons},
        "C_hier": {"fine_runs": fine_runs, "coarse_runs": coarse_runs,
                   **agg(coarse_runs), **agg(coarse_runs, "accuracy"),
                   "fine_macro_f1_val_mean": round(
                       float(np.mean([r["fine_macro_f1_val"] for r in fine_runs])), 4),
                   "note": "细粒度指标在验证集上报告（该集合同时用于早停，数值偏乐观）；"
                           "粗粒度指标在官方测试集上报告，与 A、B 完全可比"},
    }
    dump_json(out, METRIC_DIR / "hierarchy_summary.json")
    log.info("扩展实验完成：A %.4f | B %.4f | C %.4f (粗粒度 Macro-F1 三种子均值)",
             flat["macro_f1_mean"], out["B_mtl"]["macro_f1_mean"], out["C_hier"]["macro_f1_mean"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    a = ap.parse_args()
    main(tuple(int(s) for s in a.seeds.split(",")))
