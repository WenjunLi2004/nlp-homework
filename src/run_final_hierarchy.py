"""期末大作业：A/B/C 三组 × 三个种子的正式训练入口。

用法（正式，九次训练；输出目录必须不存在）：
  PYTHONHASHSEED=42 python src/run_final_hierarchy.py --out runs/final-hierarchy-20260929 --protocol protocol.json
冒烟（少量样本、单轮，目录名必须以 smoke 开头，不计入正式结果）：
  PYTHONHASHSEED=42 python src/run_final_hierarchy.py --out runs/smoke-xxx --protocol protocol.json --smoke

本入口只负责训练与推理：训练、选模及推理阶段的测试集不带金标；测试指标由 final_evaluate.py 另行计算。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def now():
    return dt.datetime.now().astimezone().isoformat()


def environment() -> dict:
    import datasets, numpy, sklearn, torch, transformers
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "hostname": platform.node(),
           "cpu_count": os.cpu_count(), "torch": torch.__version__, "cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
           "transformers": transformers.__version__, "datasets": datasets.__version__,
           "numpy": numpy.__version__, "scikit_learn": sklearn.__version__,
           "cuda_available": torch.cuda.is_available(),
           "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
           "hf_offline": os.environ.get("HF_HUB_OFFLINE"), "omp_threads": os.environ.get("OMP_NUM_THREADS")}
    if torch.cuda.is_available():
        env.update(gpu=torch.cuda.get_device_name(0), bf16_supported=torch.cuda.is_bf16_supported(),
                   gpu_memory_gib=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
        try:
            env["driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
        except Exception:
            env["driver"] = None
    return env


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--jobs", default="", help="例如 A:42,B:42；缺省为全部九次，按种子依次运行 A、B、C")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    out = Path(a.out).resolve()
    if out.exists():
        sys.exit(f"输出目录已存在，拒绝覆盖：{out}")
    if a.smoke != out.name.startswith("smoke"):
        sys.exit("冒烟运行的目录名须以 smoke 开头，正式运行不得以 smoke 开头")
    os.environ["NLP_OUTPUT_DIR"] = str(out)          # 必须在导入 common 之前设置
    out.mkdir(parents=True)
    sys.path.insert(0, str(HERE))

    import final_protocol as FP
    protocol = json.loads(Path(a.protocol).read_text())
    expected = (Path(a.protocol).with_suffix(".sha256")).read_text().split()[0]
    actual = FP.protocol_sha256(protocol)
    if actual != expected:
        sys.exit(f"协议内容与冻结摘要不一致：{actual} != {expected}")
    changed = {f: h for f, h in protocol["source_sha256"].items() if FP.file_sha256(ROOT/f) != h}
    if changed:
        sys.exit(f"源码自冻结后被改动：{sorted(changed)}")
    (out/"protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2))
    (out/"protocol.sha256").write_text(expected + "\n")

    status = {"status": "running", "started_at": now(), "smoke": a.smoke, "protocol_sha256": expected,
              "out": str(out), "jobs": []}
    save = lambda: (out/"run_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2))
    save()
    env = environment()
    (out/"environment.json").write_text(json.dumps(env, ensure_ascii=False, indent=2))
    (out/"environment_freeze.txt").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True))

    from common import get_logger
    from data import load_task
    from final_hierarchy import check_taxonomy, hide_gold, train_group
    log = get_logger("run_final")
    log.info("环境：%s", env)

    splits, spec, report = load_task("qevasion")
    sizes = {k: int(len(v)) for k, v in splits.items()}
    if sizes != protocol["data"]["sizes"] or report["split_sha256"] != protocol["data"]["split_sha256"]:
        sys.exit(f"数据划分与协议不一致：{sizes} {report['split_sha256']}")
    assert list(spec.labels) == protocol["coarse_labels"]
    tax = {k: check_taxonomy(splits[k], k) for k in ("train", "val")}
    (out/"taxonomy_check.json").write_text(json.dumps(tax, ensure_ascii=False, indent=2))
    run_splits = {"train": splits["train"], "val": splits["val"], "test": hide_gold(splits["test"])}
    del splits
    opts = {}
    if a.smoke:
        run_splits["train"] = run_splits["train"].iloc[:96].reset_index(drop=True)
        run_splits["val"] = run_splits["val"].iloc[:48].reset_index(drop=True)
        opts = {"max_epochs": 2, "max_length": 64, "save_checkpoint": False}

    jobs = ([(j.split(":")[0], int(j.split(":")[1])) for j in a.jobs.split(",")] if a.jobs
            else [(g, s) for s in protocol["seeds"] for g in ("A", "B", "C")])
    status["planned_jobs"] = [f"{g}:{s}" for g, s in jobs]; save()
    for i, (g, s) in enumerate(jobs):
        jd = out/"jobs"/f"{g}_seed{s}"
        t0 = time.perf_counter()
        try:
            rec = train_group(g, s, run_splits, jd, protocol["hyperparameters"], device=a.device, **opts)
        except Exception:
            jd.mkdir(parents=True, exist_ok=True)
            (jd/"failure.log").write_text(traceback.format_exc())
            status["jobs"].append({"group": g, "seed": s, "status": "failed", "failed_at": now()})
            status.update(status="failed", finished_at=now()); save()
            log.error("%s seed=%s 训练失败，已保留日志：%s", g, s, jd/"failure.log")
            sys.exit(1)
        wall = round(time.perf_counter() - t0, 1)
        status["jobs"].append({"group": g, "seed": s, "status": "completed", "finished_at": now(),
                               "best_epoch": rec["best_epoch"], "train_seconds": rec["train_seconds"],
                               "wall_seconds": wall})
        done = [j["wall_seconds"] for j in status["jobs"]]
        status["eta_seconds_remaining"] = round(sum(done) / len(done) * (len(jobs) - len(done)), 1)
        save()
        log.info("完成 %d/%d：%s seed=%s，用时 %.1f 秒；按已完成平均估计剩余约 %.1f 分钟",
                 i + 1, len(jobs), g, s, wall, status["eta_seconds_remaining"] / 60)
    status.update(status="completed", finished_at=now(), exit_code=0); save()
    log.info("全部 %d 次训练完成：%s", len(jobs), out)


if __name__ == "__main__":
    main()
