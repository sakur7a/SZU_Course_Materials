#!/bin/bash
set -eu
cd /mnt/d/2026_2/ai/lab/end/a100/pages_v2
cache="$HOME/.local/share/szu-page-defense"
mkdir -p "$cache/ultra"
venv="$PWD/../../runtime_env"
if [ -e "$cache/runtime/.ready" ]; then venv="$cache/runtime"; fi
lib="$venv/lib/python3.10/site-packages/nvidia"
export LD_LIBRARY_PATH="$(find "$lib" -mindepth 2 -maxdepth 2 -name lib -type d | paste -sd:):/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 FLAGS_allocator_strategy=auto_growth NO_ALBUMENTATIONS_UPDATE=1 YOLO_OFFLINE=True YOLO_CONFIG_DIR="$cache/ultra" MKL_NUM_THREADS=2
exec "$venv/bin/python" -u "defense/$@"
