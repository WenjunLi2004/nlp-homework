"""跨场景迁移实验：QEvasion → GLUE QNLI。

迁移的重点不是分数，而是验证"统一字段适配器 + 同一套训练/评估流程"
到底能复用多少。四组设置对应任务书表7：

  原方法基线   : 原任务上的 TF-IDF + LR
  迁移数据基线 : 同一份 TF-IDF + LR 代码原样跑在迁移数据上
  直接迁移     : 原任务微调出的 RoBERTa 零样本作用于迁移数据，
                 用标签投影把三分类压成二分类
  适配后训练   : 同一套微调流程在迁移数据上重新训练

标签投影的语义依据：启发式地将"明确回答"对应到"候选句包含答案"，
"模糊回答"与"明确不回答"合并。两套标签并不严格等价，且适配训练从通用预训练权重开始；该对照包含初始化、标签头和监督数据差异。
"""
from __future__ import annotations

import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])

import numpy as np
import torch
from torch.utils.data import DataLoader

from adapters import CROSS_TASK_LABEL_PROJECTION, get_spec
from common import CACHE_DIR, METRIC_DIR, Timer, dump_json, get_logger, pick_device, pinned_revision
from data import load_task
from evaluate import compute_metrics, plot_confusion, record, save_predictions
from model_bert import (BertConfig, PairClassifier, PairDataset, amp_setting, collate,
                        predict, train_one)
from model_tfidf import run as run_tfidf
from model_tfidf import run_majority

log = get_logger("transfer")

SRC, DST = "qevasion", "qnli"


def zero_shot(src_ckpt, dst_splits, dst_spec, src_spec, name="transfer_zeroshot"):
    """把原任务模型直接作用于迁移数据：不训练、不看迁移数据的任何标签。"""
    from transformers import AutoTokenizer

    ck = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    cfg = BertConfig(**{k: v for k, v in ck["config"].items() if k in BertConfig.__dataclass_fields__})
    device = pick_device()
    n_aux = len(cfg.aux_labels)
    model = PairClassifier(cfg.model_name, len(src_spec.labels), n_aux, cfg.dropout)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()

    tok = AutoTokenizer.from_pretrained(cfg.model_name, revision=pinned_revision(cfg.model_name))
    d = dst_splits["test"]
    ds = PairDataset(d, tok, cfg, None)
    dl = DataLoader(ds, batch_size=cfg.eval_batch_size, shuffle=False,
                    collate_fn=lambda b: collate(b, tok.pad_token_id))
    with Timer("零样本推理", log) as t:
        proba_src = predict(model, dl, device, amp_setting(cfg, device))

    # 三分类概率按投影表聚合成迁移任务的二分类概率
    proj = CROSS_TASK_LABEL_PROJECTION[(src_spec.name, dst_spec.name)]
    proba = np.zeros((len(d), len(dst_spec.labels)))
    for i, lab in enumerate(src_spec.labels):
        proba[:, dst_spec.labels.index(proj[lab])] += proba_src[:, i]
    pred = proba.argmax(1)

    m = compute_metrics(d.label_id.to_numpy(), pred, dst_spec.labels)
    record(name, "test", m,
           {"source_task": src_spec.name, "source_checkpoint": str(src_ckpt),
            "label_projection": proj, "trained_on_target": False,
            "inference_seconds": round(t.seconds, 2)})
    save_predictions(d, pred, proba, dst_spec.labels, name)
    plot_confusion(m["confusion_matrix"], dst_spec.labels,
                   "直接迁移（QEvasion 微调模型零样本作用于 QNLI）的混淆矩阵",
                   f"fig_cm_{name}.png")
    log.info("[直接迁移] test Macro-F1=%.4f Acc=%.4f", m["macro_f1"], m["accuracy"])
    del model
    return m, proj


def main():
    src_spec = get_spec(SRC)
    dst_splits, dst_spec, dst_rep = load_task(DST)

    log.info("=== 迁移数据基线：多数类 + TF-IDF + LR（代码零改动）===")
    m_major = run_majority(dst_splits, dst_spec, "qnli_")
    m_tfidf, _, best_tfidf = run_tfidf(dst_splits, dst_spec, "qnli_")

    log.info("=== 直接迁移：零样本 ===")
    ckpt = CACHE_DIR / "bert_improved_qevasion.pt"
    m_zs, proj = zero_shot(ckpt, dst_splits, dst_spec, src_spec)

    log.info("=== 适配后训练：同一套微调流程在迁移数据上重训 ===")
    cfg = BertConfig(model_name="roberta-base", max_length=256, lr=2e-5, epochs=4,
                     batch_size=16, class_weighted=True, head_tail=True,
                     aux_taxonomy=False)  # QNLI 没有细粒度分类体系，辅助头自然关闭
    m_ft, hist, ep, secs, model, tok = train_one(dst_splits, dst_spec, cfg, "transfer_finetuned")
    del model

    dump_json(
        {"source": SRC, "target": DST, "label_projection": proj,
         "target_data_report": dst_rep,
         "results": {
             "迁移数据-多数类基线": {"accuracy": m_major["accuracy"], "macro_f1": m_major["macro_f1"]},
             "迁移数据-TFIDF+LR": {"accuracy": m_tfidf["accuracy"], "macro_f1": m_tfidf["macro_f1"],
                                   "config": {k: str(v) for k, v in best_tfidf.items() if not k.startswith("val_")}},
             "直接迁移-零样本": {"accuracy": m_zs["accuracy"], "macro_f1": m_zs["macro_f1"]},
             "适配后训练-RoBERTa": {"accuracy": m_ft["accuracy"], "macro_f1": m_ft["macro_f1"],
                                    "best_epoch": ep, "train_seconds": round(secs, 1)},
         }},
        METRIC_DIR / "transfer_summary.json")
    log.info("迁移实验完成")


if __name__ == "__main__":
    main()
