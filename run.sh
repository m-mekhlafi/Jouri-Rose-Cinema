#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [[ "$1" == "--terminal" || "$1" == "-t" ]]; then
    exec python3 jouri_rose.py
fi

if command -v nvidia-smi >/dev/null 2>&1; then
    export __NV_PRIME_RENDER_OFFLOAD=1
    export __GLX_VENDOR_LIBRARY_NAME=nvidia
fi

export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-glx}"
export SDL_VIDEODRIVER="${SDL_VIDEODRIVER:-x11}"

exec python3 jouri_gpu_cinema.py
