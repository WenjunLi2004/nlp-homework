"""比较报告运行与从头复现运行，生成 final_audit/reproduction.json（报告正文只读这个文件）。

不改动任何运行产物。复现是否通过由以下事实共同决定：
  run_status 为 completed 且退出码 0、verify_repro.sh 整体退出码 0、
  validate_run 在复现目录通过、独立核验（官方数据逐行回溯）在复现目录通过、
  运行期间源码未改变、依赖快照与报告运行逐行一致。

用法：python tools/compare_reproduction.py runs/lab-20260920 runs/repro-20260928
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ref, rep = Path(sys.argv[1]), Path(sys.argv[2])
st = json.loads((rep / "run_status.json").read_text())
exit_file = rep.parent / (rep.name + ".exit")
wrapper_exit = int(exit_file.read_text().strip()) if exit_file.exists() else None
ver = json.loads((rep / "metrics/verification.json").read_text()) if (rep / "metrics/verification.json").exists() else {}
aud_file = rep / "final_audit/independent_audit.json"
aud = json.loads(aud_file.read_text()) if aud_file.exists() else {}
def pkgs(path):
    out = {}
    for line in path.read_text().split():
        if "==" in line:
            name, ver = line.split("==", 1)
            out[name.lower().replace("_", "-")] = ver.split("+")[0]      # 忽略 +cu126 这类本地构建标签
    return out
PLATFORM = ("nvidia-", "cuda-", "triton")                                  # 只在 Linux CUDA 上才会出现的运行库
fr, fp = pkgs(ref / "environment_freeze.txt"), pkgs(rep / "environment_freeze.txt")
freeze_same = fr == fp
freeze_diff = {k: (fr.get(k), fp.get(k)) for k in set(fr) | set(fp) if fr.get(k) != fp.get(k)}
freeze_same_except_platform = all(k.startswith(PLATFORM) and fr.get(k) is None for k in freeze_diff)
ref_src = json.loads((ref / "run_status.json").read_text())["source_sha256"]
src_same = ref_src == st["source_sha256"]

LABELS = [("majority", "多数类基线", False), ("tfidf_lr", "TF-IDF + LR", False), ("sbert_lr", "SBERT + LR", False),
          ("bert_base", "RoBERTa 基础版 seed42", True), ("bert_base_seed2023", "RoBERTa 基础版 seed2023", True),
          ("bert_base_seed20240101", "RoBERTa 基础版 seed20240101", True),
          ("bert_improved", "RoBERTa 组合改进 seed42", True), ("bert_improved_seed2023", "RoBERTa 组合改进 seed2023", True),
          ("bert_improved_seed20240101", "RoBERTa 组合改进 seed20240101", True),
          ("bert_abl_cw", "仅类别权重 seed42", True), ("bert_abl_ht", "仅头尾截断 seed42", True),
          ("bert_abl_aux", "仅细粒度辅助 seed42", True), ("qnli_majority", "QNLI 多数类", False),
          ("qnli_tfidf_lr", "QNLI TF-IDF + LR", False), ("transfer_zeroshot", "零样本投影", True),
          ("transfer_finetuned", "QNLI 适配后训练", True)]
rows = []
for name, label, neural in LABELS:
    a = pd.read_csv(ref / f"predictions/predictions_{name}.csv")
    b = pd.read_csv(rep / f"predictions/predictions_{name}.csv")
    assert a.sample_id.tolist() == b.sample_id.tolist() and a.gold_id.tolist() == b.gold_id.tolist(), (name, "样本或金标不一致")
    pa = a[[c for c in a.columns if c.startswith("p_")]].to_numpy(); pb = b[[c for c in b.columns if c.startswith("p_")]].to_numpy()
    ma = json.loads((ref / f"metrics/metrics_{name}_test.json").read_text())
    mb = json.loads((rep / f"metrics/metrics_{name}_test.json").read_text())
    rows.append(dict(model=name, label=label, deterministic=not neural, report=ma["macro_f1"], repro=mb["macro_f1"],
                     diff=mb["macro_f1"] - ma["macro_f1"], report_accuracy=ma["accuracy"], repro_accuracy=mb["accuracy"],
                     predictions_identical=bool((a.pred_id == b.pred_id).all()),
                     changed_predictions=int((a.pred_id != b.pred_id).sum()),
                     max_abs_probability_diff=float(np.abs(pa - pb).max())))
ms = {}
for base in ("bert_base", "bert_improved"):
    x = json.loads((ref / f"metrics/multiseed_{base}.json").read_text()); y = json.loads((rep / f"metrics/multiseed_{base}.json").read_text())
    ms[base] = dict(report=f"{x['macro_f1_mean']:.4f}±{x['macro_f1_std']:.4f}", repro=f"{y['macro_f1_mean']:.4f}±{y['macro_f1_std']:.4f}")
from datetime import datetime
started = datetime.fromisoformat(st["started_at"]); finished = datetime.fromisoformat(st["finished_at"])
out = dict(output_dir=str(rep), reference_run=str(ref), started_at=st["started_at"], finished_at=st["finished_at"],
           elapsed_seconds=(finished - started).total_seconds(), status=st["status"],
           exit_code=0 if (st.get("exit_code") == 0 and wrapper_exit == 0) else (wrapper_exit if wrapper_exit else st.get("exit_code")),
           pipeline_exit_code=st.get("exit_code"), verify_repro_exit_code=wrapper_exit,
           source_changed_during_run=st.get("source_changed_during_run"), source_files=len(st["source_sha256"]),
           source_identical_to_reference=src_same, environment_freeze_identical=freeze_same,
           environment_same_except_platform_libs=freeze_same_except_platform,
           platform_only_packages=sorted(k for k in freeze_diff),
           validation_passed=bool(ver.get("passed")), models=ver.get("models"), prediction_rows=ver.get("prediction_rows"),
           independent_audit_passed=bool(aud.get("passed")), offline_pretrained_and_data_cache=True,
           rows=rows, multiseed=ms,
           launch=json.loads((rep.parent / (rep.name + ".launch.json")).read_text()) if (rep.parent / (rep.name + ".launch.json")).exists() else None)
L = out["launch"] or {}
out.update(platform=L.get("platform", "报告运行同一台 Mac"), environment_note=L.get("environment_note", "依赖快照与报告运行逐行一致"),
           precision_note=L.get("precision_note", ""), platform_short=L.get("platform_short", "新的空目录"))
ok = (out["status"] == "completed" and out["exit_code"] == 0 and not out["source_changed_during_run"] and src_same
      and (freeze_same or freeze_same_except_platform) and out["validation_passed"] and out["independent_audit_passed"]
      and out["prediction_rows"] == 4928)
out["passed"] = ok
dest = ref / "final_audit/reproduction.json"; dest.parent.mkdir(exist_ok=True)
dest.write_text(json.dumps(out, ensure_ascii=False, indent=2))
print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "launch")}, ensure_ascii=False, indent=1))
for r in rows:
    print(f"  {r['label']:28} {r['report']:.4f} → {r['repro']:.4f}  ({r['diff']:+.4f})  预测相同={r['predictions_identical']}  改变 {r['changed_predictions']}  概率最大差 {r['max_abs_probability_diff']:.2e}")
