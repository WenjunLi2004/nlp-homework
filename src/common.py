"""公共工具：路径、随机种子、日志、JSON 读写与绘图样式。

本模块被所有实验脚本共享，保证不同模型使用完全一致的目录约定、
随机种子设置方式与图表风格，从而满足报告中"可重复运行"的要求。
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- 路径

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("NLP_OUTPUT_DIR", ROOT / "outputs")).expanduser().resolve()
FIG_DIR = OUT / "figures"
METRIC_DIR = OUT / "metrics"
PRED_DIR = OUT / "predictions"
LOG_DIR = OUT / "logs"
CACHE_DIR = OUT / "cache"

for _d in (FIG_DIR, METRIC_DIR, PRED_DIR, LOG_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 随机种子

SEED = 42

# 已下载快照的不可变 commit；更改版本需要重新运行完整实验。
REVISIONS = {
    "distilroberta-base": "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b",
    "ailsntua/QEvasion": "3afc18f0b582b3cfdb927822cff57ddc6e871f9c",
    "nyu-mll/glue": "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c",
    "roberta-base": "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
    "sentence-transformers/all-mpnet-base-v2": "e8c3b32edf5434bc2275fc9bab85f82640a19130",
}

def pinned_revision(name):
    return REVISIONS.get(name)


def set_seed(seed: int = SEED) -> None:
    """固定 Python / NumPy / PyTorch(CPU+MPS+CUDA) 三层随机源。"""
    # PYTHONHASHSEED 必须在解释器启动前设置；见 run_all.sh。
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
    except ImportError:  # 纯 sklearn 流程下不强制依赖 torch
        pass


# ---------------------------------------------------------------- 日志


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s | %(message)s", "%H:%M:%S")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    # 追加而不是覆盖：另一个进程（比如并行跑的冒烟测试）同名 logger
    # 用 mode="w" 打开会把正在写入的日志直接截断。
    fh = logging.FileHandler(LOG_DIR / f"{name}.log", mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.info("=== 新一次运行 %s ===", _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    return logger


class Timer:
    """with 语句计时器，用于在报告中记录各阶段真实耗时。"""

    def __init__(self, label: str, logger: logging.Logger | None = None):
        self.label = label
        self.logger = logger
        self.seconds = 0.0

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._t0
        msg = f"{self.label} 耗时 {self.seconds:.2f} s"
        if self.logger:
            self.logger.info(msg)
        else:
            print(msg)
        return False


# ---------------------------------------------------------------- JSON


def dump_json(obj, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_default), encoding="utf-8")
    return path


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


# ---------------------------------------------------------------- 运行环境


def env_info() -> dict:
    info = {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "seed": SEED,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["device"] = pick_device()
    except ImportError:
        pass
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except ImportError:
        pass
    try:
        info["cpu"] = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    except Exception:
        info["cpu"] = platform.processor()
    return info


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------- 绘图


def setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    # 先让 seaborn 铺主题，再覆盖字体族——顺序反了会被 seaborn 的默认字体覆盖，
    # 图里的中文就会变成缺字方框。
    sns.set_style("whitegrid", {"grid.linestyle": "--", "grid.alpha": 0.4})
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti TC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 160
    plt.rcParams["savefig.dpi"] = 160
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["font.size"] = 10
    return plt


def save_fig(fig, name: str) -> Path:
    path = FIG_DIR / name
    fig.savefig(path)
    import matplotlib.pyplot as plt

    plt.close(fig)
    print(f"  [figure] {path}")
    return path
