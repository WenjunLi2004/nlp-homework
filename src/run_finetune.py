"""原任务上的 RoBERTa 句对微调：基础版、改进版（三种子）与消融（单种子）。

用法：
    python src/run_finetune.py            默认配置，需要 CUDA 或 Apple MPS
    python src/run_finetune.py --light    无 GPU 时的轻量配置（见下）

轻量配置把编码器换成 distilroberta-base（6 层）、最大长度降到 192、
只跑基础版与改进版各一颗种子、不做单项消融。纯 CPU 上单次训练约
2.5 小时，两次约 5 小时；默认配置在 CPU 上单次就要 5 小时以上，不现实。
两种配置产出的文件名与指标口径完全一致，报告脚本无需改动。
"""
from __future__ import annotations

import argparse
import copy
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from common import CACHE_DIR, METRIC_DIR, dump_json, get_logger, pick_device
from data import load_task
from model_bert import BertConfig, run_multi_seed, train_one

log = get_logger("run_finetune")

SEEDS = (42, 2023, 20240101)

ABLATIONS = {
    "bert_abl_cw": dict(class_weighted=True),
    "bert_abl_ht": dict(head_tail=True),
    "bert_abl_aux": dict(aux_taxonomy=True),
}


def make_configs(light: bool, amp: bool = True):
    base = BertConfig(model_name="distilroberta-base" if light else "roberta-base",
                      max_length=192 if light else 256,
                      lr=2e-5, epochs=4, batch_size=16, amp=amp)
    improved = copy.deepcopy(base)
    improved.class_weighted = True
    improved.head_tail = True
    improved.aux_taxonomy = True
    return base, improved


def main(light: bool, amp: bool = True):
    device = pick_device()
    if device == "cpu" and not light:
        log.warning("当前没有可用的 GPU/MPS，默认配置在纯 CPU 上单次训练约 5 小时；"
                    "如需在 CPU 上完成，请改用 --light")
    log.info("计算设备 %s，配置 %s", device, "light" if light else "default")

    splits, spec, rep = load_task("qevasion")
    seeds = SEEDS[:1] if light else SEEDS
    base, improved = make_configs(light, amp)

    log.info("=== 基础微调（%d 颗种子）===", len(seeds))
    s_base, _ = run_multi_seed(splits, spec, base, "bert_base", seeds=seeds)

    log.info("=== 改进微调（%d 颗种子）===", len(seeds))
    # 代表种子的权重顺带导出，供跨场景"直接迁移"零样本复用
    s_imp, _ = run_multi_seed(splits, spec, improved, "bert_improved", seeds=seeds,
                              save_state_path=CACHE_DIR / "bert_improved_qevasion.pt")

    abl = {}
    if light:
        log.info("=== 轻量配置：跳过单项改进消融 ===")
    else:
        log.info("=== 单项改进消融（单种子）===")
        for name, flags in ABLATIONS.items():
            cfg = copy.deepcopy(base)
            for k, v in flags.items():
                setattr(cfg, k, v)
            m, hist, ep, secs, model, tok = train_one(splits, spec, cfg, name)
            abl[name] = {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                         "best_epoch": ep, "train_seconds": round(secs, 1), "flags": flags}
            del model

    dump_json({"preset": "light" if light else "default", "device": device,
               "seeds": list(seeds), "base": s_base, "improved": s_imp, "ablation": abl},
              METRIC_DIR / "finetune_summary.json")
    log.info("全部微调实验完成")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--light", action="store_true",
                    help="无 GPU 时的轻量配置：distilroberta-base / max_length=192 / 单种子 / 不做消融")
    ap.add_argument("--no-amp", action="store_true",
                    help="关闭 CUDA 混合精度，改用 fp32（更慢更吃显存，但与 mps/cpu 的数值口径一致）")
    a = ap.parse_args()
    main(a.light, amp=not a.no_amp)
