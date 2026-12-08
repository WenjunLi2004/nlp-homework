"""期末层级实验的独立核验：不复用流水线清单，直接回溯官方数据并从预测文件重算。

检查
1. 运行状态：正式运行（非冒烟）、九个任务全部完成、协议摘要与冻结值一致；
2. 每个种子 test 恰有 308 个无重复样本，样本集合等于官方测试集；val 646 条且等于运行清单；
3. 金标：从 HF 同一 revision 的官方数据按行号取 clarity_label（Ambivalent → Ambivalent Reply），与评估使用的金标一致；
   验证集的细类金标与官方 evasion_label 一致；
4. 概率合法：非负、每行和为 1，预测等于对应概率的 argmax；B 的聚合概率等于九类按父类求和；
5. 选模：按逐轮记录重演“三类验证 Macro-F1 严格变大”规则，得到的最佳轮次与记录一致；
6. 指标：从预测重算每个种子的测试指标，并重算三种子均值与 ddof=0 标准差，与 hierarchy_summary.json 比对；
7. 文件哈希与 record.json 中登记的一致。

用法：python tools/verify_final_hierarchy.py runs/final-hierarchy-20260929 [输出 json]
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/"src"))
from final_protocol import COARSE, FINE, PARENT_INDEX  # noqa: E402

RUN = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RUN/"final_verification.json"
LABEL_MAP = {"Clear Reply": "Clear Reply", "Ambivalent": "Ambivalent Reply", "Ambivalent Reply": "Ambivalent Reply",
             "Clear Non-Reply": "Clear Non-Reply"}
problems = []
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def need(cond, msg):
    if not cond:
        problems.append(msg)


protocol = json.loads((RUN/"protocol.json").read_text())
status = json.loads((RUN/"run_status.json").read_text())
summary = json.loads((RUN/"hierarchy_summary.json").read_text())
need(status["status"] == "completed" and status.get("exit_code") == 0 and not status["smoke"], "运行状态不是已完成的正式运行")
need((RUN/"protocol.sha256").read_text().split()[0] == status["protocol_sha256"] == summary["protocol_sha256"], "协议摘要不一致")
seeds = protocol["seeds"]
need(len([j for j in status["jobs"] if j["status"] == "completed"]) == 9, "完成的任务不是 9 个")

# 官方数据（HF 同一 revision），逐行取金标
ds = load_dataset("ailsntua/QEvasion", revision=protocol["data"]["revision"])
official_test = {f"qevasion:test:{i}": LABEL_MAP[r["clarity_label"].strip()] for i, r in enumerate(ds["test"])}
official_train = {f"qevasion:train:{i}": (LABEL_MAP[r["clarity_label"].strip()], (r["evasion_label"] or "").strip())
                  for i, r in enumerate(ds["train"])}
manifest = json.loads((RUN/"cache/split_manifest_qevasion.json").read_text())
man_test = {r["sample_id"]: COARSE[r["label_id"]] for r in manifest["test"]}
man_val_ids = [r["sample_id"] for r in manifest["val"]]
need(set(man_test) == set(official_test) and len(official_test) == 308, "测试清单与官方测试集样本不一致")
need(all(man_test[i] == official_test[i] for i in man_test), "评估使用的测试金标与官方数据不一致")


def metrics(y, p):
    ids = [0, 1, 2]
    mp, mr, mf, _ = precision_recall_fscore_support(y, p, labels=ids, average="macro", zero_division=0)
    _, _, f, _ = precision_recall_fscore_support(y, p, labels=ids, zero_division=0)
    return {"accuracy": accuracy_score(y, p), "macro_precision": mp, "macro_recall": mr, "macro_f1": mf,
            "per_class_f1": dict(zip(COARSE, f))}


def rows_sum_one(df, cols, tag):
    arr = df[cols].to_numpy()
    need((arr >= -1e-7).all() and np.allclose(arr.sum(1), 1.0, atol=2e-5), f"{tag} 概率非法：{cols[0][:3]}…")
    return arr


cid = {c: i for i, c in enumerate(COARSE)}
recomputed = {g: [] for g in "ABC"}
server_ckpt, ckpt_source = {}, {}
if (RUN/"server_checkpoint_sha256.txt").exists():
    for line in (RUN/"server_checkpoint_sha256.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[1] == "OK":
            server_ckpt[parts[0]] = parts[3]
checked = 0
for g in "ABC":
    for s in seeds:
        jd = RUN/"jobs"/f"{g}_seed{s}"; tag = f"{g}_seed{s}"
        rec = json.loads((jd/"record.json").read_text())
        for f, h in rec["files"].items():
            if f == "checkpoint.pt" and not (jd/f).exists():
                need(server_ckpt.get(f"{g}_seed{s}") == h, f"{tag} 检查点既不在本机，也没有一致的服务器侧哈希")
                ckpt_source[tag] = "服务器侧 sha256（本机未下载）"
                continue
            need(sha(jd/f) == h, f"{tag} 文件哈希不符：{f}")
            if f == "checkpoint.pt":
                ckpt_source[tag] = "本机文件 sha256"
        test = pd.read_csv(jd/"test_predictions.csv"); val = pd.read_csv(jd/"val_predictions.csv")
        need(len(test) == 308 and test.sample_id.is_unique and set(test.sample_id) == set(official_test), f"{tag} 测试样本不符")
        need(not {"gold_coarse", "gold_fine"} & set(test.columns), f"{tag} 测试预测含金标列")
        need(val.sample_id.tolist() == man_val_ids and len(val) == 646, f"{tag} 验证样本或顺序不符")
        need(all(official_train[i][0] == gc for i, gc in zip(val.sample_id, val.gold_coarse)), f"{tag} 验证三类金标与官方不符")
        need(all(official_train[i][1] == gf for i, gf in zip(val.sample_id, val.gold_fine)), f"{tag} 验证九类金标与官方不符")
        for d, sp in ((test, "test"), (val, "val")):
            if g in ("A", "B"):
                pm = rows_sum_one(d, [f"pm_{c}" for c in COARSE], f"{tag}/{sp}")
                need((d.pred_coarse.map(cid).to_numpy() == pm.argmax(1)).all(), f"{tag}/{sp} 预测与主头概率不符")
            if g == "B":
                pa = rows_sum_one(d, [f"pa_{f}" for f in FINE], f"{tag}/{sp}")
                pag = rows_sum_one(d, [f"pag_{c}" for c in COARSE], f"{tag}/{sp}")
                need(np.allclose(pag, np.stack([pa[:, [j for j in range(9) if PARENT_INDEX[j] == k]].sum(1) for k in range(3)], 1), atol=2e-5),
                     f"{tag}/{sp} 聚合概率不等于九类按父类求和")
                need((d.aux_hard_parent.map(cid).to_numpy() == np.array(PARENT_INDEX)[pa.argmax(1)]).all(), f"{tag}/{sp} 硬路径父类不符")
                need((d.aux_agg_parent.map(cid).to_numpy() == pag.argmax(1)).all(), f"{tag}/{sp} 聚合父类不符")
            if g == "C":
                pf = rows_sum_one(d, [f"pf_{f}" for f in FINE], f"{tag}/{sp}")
                pg = rows_sum_one(d, [f"pg_{c}" for c in COARSE], f"{tag}/{sp}")
                need(np.allclose(pg, np.stack([pf[:, [j for j in range(9) if PARENT_INDEX[j] == k]].sum(1) for k in range(3)], 1), atol=2e-5),
                     f"{tag}/{sp} 聚合概率不等于九类按父类求和")
                need((d.pred_coarse.map(cid).to_numpy() == pg.argmax(1)).all(), f"{tag}/{sp} C 的三类预测不是聚合概率的 argmax")
        # 选模重演
        best, bf = -1, -1.0
        for h in rec["history"]:
            if h["val_coarse_macro_f1"] > bf:
                bf, best = h["val_coarse_macro_f1"], h["epoch"]
            elif h["epoch"] - best >= protocol["hyperparameters"]["patience"]:
                break
        need(best == rec["best_epoch"], f"{tag} 重演选模得到第 {best} 轮，记录为第 {rec['best_epoch']} 轮")
        vm = metrics(val.gold_coarse.map(cid).to_numpy(), val.pred_coarse.map(cid).to_numpy())["macro_f1"]
        need(abs(vm - rec["best_val_coarse_macro_f1"]) < 1e-5, f"{tag} 最佳检查点重新推理的验证 Macro-F1 与记录不符")
        y = np.array([cid[official_test[i]] for i in test.sample_id])
        recomputed[g].append(metrics(y, test.pred_coarse.map(cid).to_numpy()))
        checked += 1

for g in "ABC":
    sg = summary["groups"][g]
    for key in ("macro_f1", "accuracy", "macro_precision", "macro_recall"):
        v = np.array([m[key] for m in recomputed[g]])
        rec_v = sg[f"test_{key}"]
        need(np.allclose(v, rec_v["values"], atol=1e-6) and abs(v.mean() - rec_v["mean"]) < 1e-6
             and abs(v.std(ddof=0) - rec_v["std_ddof0"]) < 1e-6, f"{g} 的 {key} 汇总与逐种子重算不符")
    for c in COARSE:
        v = np.array([m["per_class_f1"][c] for m in recomputed[g]])
        need(np.allclose(v, sg["test_per_class_f1"][c]["values"], atol=1e-6), f"{g} 的 {c} F1 汇总不符")

result = {"passed": not problems, "run": str(RUN), "jobs_checked": checked, "problems": problems,
          "checkpoint_hash_source": ckpt_source,
          "recomputed_test_macro_f1": {g: [round(m["macro_f1"], 6) for m in recomputed[g]] for g in "ABC"},
          "official_revision": protocol["data"]["revision"]}
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(json.dumps(result, ensure_ascii=False, indent=1))
sys.exit(0 if not problems else 1)
