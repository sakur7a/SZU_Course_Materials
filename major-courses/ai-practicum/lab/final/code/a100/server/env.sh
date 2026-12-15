source /data1/course/anaconda3/etc/profile.d/conda.sh
conda activate runner
export WORK=/home/course/course/runner/ai_loop
cd "$WORK"
export PIP_CACHE_DIR="$WORK/cache/pip" TMPDIR="$WORK/tmp" XDG_CACHE_HOME="$WORK/cache" YOLO_CONFIG_DIR="$WORK/cache/yolo" PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PIP_INDEX_URL=https://pypi.org/simple
export PIP_CONFIG_FILE=/dev/null
ulimit -c 0
