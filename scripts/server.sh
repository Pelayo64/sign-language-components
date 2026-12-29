#!/usr/bin/env bash
# Runs the whole project on a Linux GPU server, without administrator permissions.
# Every step can be stopped and launched again: finished work is skipped.
#
#   bash scripts/server.sh setup       Install everything and check the GPU
#   bash scripts/server.sh data        Download LSA64 and extract keypoints and clips
#   bash scripts/server.sh pose        Train the 135 keypoint models
#   bash scripts/server.sh time-video  Train one video model to measure its time
#   bash scripts/server.sh video       Train the 45 video models
#   bash scripts/server.sh report      Tables and figures

set -euo pipefail
cd "$(dirname "$0")/.."

FOLDS="0 1 2 3 4"
SEEDS="0 1 2"
LIBS="$PWD/.libs"
PATH="$HOME/.local/bin:$PATH"

# Folder with the libraries that MediaPipe and OpenCV need, if the server lacks them
if [ -d "$LIBS/root" ]; then
    export LD_LIBRARY_PATH="$LIBS/root/usr/lib/x86_64-linux-gnu:$LIBS/root/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

main() { uv run --no-sync python -m src.main "$@"; }

libraries_work() {
    uv run --no-sync python - <<'PYTHON'
import ctypes
import pathlib
import cv2
import mediapipe
for path in pathlib.Path(mediapipe.__file__).parent.rglob("libmediapipe*.so"):
    ctypes.CDLL(str(path))
PYTHON
}

# "apt-get download" works without root when its indexes are in our own folder
install_libraries() {
    echo "Downloading the graphics libraries to $LIBS"
    mkdir -p "$LIBS"/{state/lists/partial,cache/archives/partial,debs,root}
    local options=(-o "Dir::State=$LIBS/state" -o "Dir::Cache=$LIBS/cache"
        -o "Dir::State::status=/var/lib/dpkg/status" -o "APT::Sandbox::User=$(id -un)")
    apt-get "${options[@]}" update
    local glib=libglib2.0-0
    if apt-cache "${options[@]}" show libglib2.0-0t64 >/dev/null 2>&1; then
        glib=libglib2.0-0t64
    fi
    (cd "$LIBS/debs" && apt-get "${options[@]}" download libegl1 libgles2 \
        libglvnd0 libgl1 libglx0 libx11-6 libxcb1 libxau6 libxdmcp6 libbsd0 libmd0 \
        "$glib")
    for package in "$LIBS"/debs/*.deb; do dpkg -x "$package" "$LIBS/root"; done
    export LD_LIBRARY_PATH="$LIBS/root/usr/lib/x86_64-linux-gnu:$LIBS/root/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}

setup() {
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    uv sync
    libraries_work 2>/dev/null || { install_libraries && libraries_work; }
    echo "MediaPipe and OpenCV: OK"
    uv run --no-sync python - <<'PYTHON'
import torch
from src.models.factory import build_video_network
print("PyTorch", torch.__version__, "with CUDA", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot use the GPU.")
network = build_video_network(64, pretrained=True).cuda()  # downloads the weights
network(torch.randn(2, 3, 16, 112, 112, device="cuda")).sum().backward()
print("GPU:", torch.cuda.get_device_name(0), "OK")
PYTHON
}

data() {
    main download
    main extract --workers "$(nproc)"
    # Clips to check by eye that every ablation removes what it should
    for clip in 001_001_001 020_004_002 030_006_003 050_010_001; do
        main preview --clip "$clip"
    done
}

pose() {
    export OMP_NUM_THREADS=1 # three processes share the CPU cores
    mkdir -p results/logs
    for fold in $FOLDS; do # complete folds first, so partial results are balanced
        echo "Keypoints, fold $fold"
        local jobs=()
        for seed in $SEEDS; do
            main run --modality pose --folds "$fold" --seeds "$seed" \
                2>"results/logs/pose_fold${fold}_seed${seed}.log" &
            jobs+=($!)
        done
        for job in "${jobs[@]}"; do
            wait "$job" || { tail -n 15 results/logs/pose_*.log; exit 1; }
        done
    done
}

time-video() { time main run --modality video --conditions HLM --folds 0; }

video() { for fold in $FOLDS; do main run --modality video --folds "$fold"; done; }

report() { main report; }

case "${1:-}" in
    setup | data | pose | time-video | video | report) "$1" ;;
    *) sed -n '2,11p' "$0" && exit 1 ;;
esac
