#!/usr/bin/env bash
# 建立运行环境。自动识别 NVIDIA GPU 并装对应的 CUDA 版 PyTorch。
#
#   bash setup.sh                    用 python3 建 venv
#   PYBIN=python3.13 bash setup.sh   指定解释器（报告用的是 3.13.15）
#   CUDA=cu124 bash setup.sh         指定 CUDA 轮子版本（默认 cu126）
set -euo pipefail
cd "$(dirname "$0")"
PYBIN="${PYBIN:-python3}"
CUDA="${CUDA:-cu126}"

"$PYBIN" -m venv .venv
PY=./.venv/bin/python
[ -x "$PY" ] || PY=./.venv/Scripts/python.exe      # Windows / Git Bash
$PY -m pip install --upgrade pip

if command -v nvidia-smi >/dev/null 2>&1; then
    echo ">>> 检测到 NVIDIA GPU，从 PyTorch 官方 $CUDA 源安装 torch"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
    $PY -m pip install "torch==2.14.0" --index-url "https://download.pytorch.org/whl/$CUDA"
fi

$PY -m pip install -r requirements.txt

$PY - <<'PYEOF'
import torch
dev = ("cuda" if torch.cuda.is_available()
       else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
       else "cpu")
print(f"\ntorch {torch.__version__}  ->  计算设备: {dev}")
if dev == "cuda":
    p = torch.cuda.get_device_properties(0)
    print(f"  {p.name}  {p.total_memory / 2**30:.1f} GiB  bf16={torch.cuda.is_bf16_supported()}")
elif dev == "cpu":
    print("  没有可用 GPU：完整流程请用 LIGHT=1 bash run_all.sh，见 README「算力需求」一节")
PYEOF
