#!/usr/bin/env bash
# Run the toolkit-comparison subset with a newer CUDA inside the official
# nvidia/cuda devel container; the host keeps its stock DGX OS toolkit.
# The host driver (580.x) serves the newer runtime via minor-version
# compatibility.
#   ./container.sh <config-label> [image]
set -u
cd "$(dirname "$0")"
CFG=${1:?config label}
IMG=${2:-nvidia/cuda:13.5.0-devel-ubuntu24.04}
sudo docker run --rm --name salmon-engine-bench --gpus all --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -v "$PWD":/bench -w /bench "$IMG" \
  bash -c 'make -s -j8 TK=$(ls -d /usr/local/cuda-13.* | head -1 | sed "s#.*/cuda-##") >/dev/null; ./run.sh '"$CFG"' codegen'
