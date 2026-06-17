#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-UAVD-CBRA}"
CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -f "$CONDA_SH" ]]; then
  echo "Could not find conda activation script: $CONDA_SH" >&2
  echo "Set CONDA_SH=/path/to/conda.sh and rerun." >&2
  exit 1
fi

source "$CONDA_SH"

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -n "$ENV_NAME" python=3.10 pip -y
fi

if ! conda run -n "$ENV_NAME" python --version >/dev/null 2>&1; then
  conda install -n "$ENV_NAME" python=3.10 pip -y
fi

conda activate "$ENV_NAME"

# Keep this env isolated from ~/.local/lib/python*/site-packages.
conda env config vars set PYTHONNOUSERSITE=1 >/dev/null
export PYTHONNOUSERSITE=1

python -m pip install --upgrade pip "setuptools<82" wheel packaging
python -m pip install -r "$PROJECT_ROOT/requirements-uavd-cbra.txt"

# Detectron2 needs torch to be importable at build time.
unset CUDA_HOME
python -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'

if [[ ! -d "$PROJECT_ROOT/yolov5" ]]; then
  git clone https://github.com/ultralytics/yolov5 "$PROJECT_ROOT/yolov5"
fi

python -m pip install -r "$PROJECT_ROOT/yolov5/requirements.txt"

python - <<'PY'
import detectron2
import torch
import torchvision
from ultralytics import YOLO

print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("torchvision", torchvision.__version__)
print("detectron2", detectron2.__version__)
print("ultralytics import ok")
PY

echo
echo "Environment ready. Open a new shell or run:"
echo "source \"$CONDA_SH\""
echo "conda activate \"$ENV_NAME\""
