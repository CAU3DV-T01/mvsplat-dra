#!/usr/bin/env bash
# Build the "mvsplat" conda environment for evaluating the released MVSplat checkpoints.
#
# Versions follow the MVSplat README (Python 3.10, PyTorch 2.1.2 + CUDA 11.8) and
# requirements_w_version.txt. The system nvcc on this machine is CUDA 13.0, which
# PyTorch 2.1.2 refuses to use for building extensions (major version mismatch), so a
# CUDA 11.8 compiler is installed inside the environment and used through CUDA_HOME.
set -euo pipefail

# conda sets CONDA_EXE to its own binary in every shell it initialised; override it to use another install.
CONDA=${CONDA_EXE:-conda}
ENV_NAME=mvsplat
REPO=$(cd "$(dirname "$0")/../MVSplat" && pwd)
RASTERIZER=git+https://github.com/dcharatan/diff-gaussian-rasterization-modified@1250c420ebb945f0dce9945086e22faab9157c92

"$CONDA" create -y -n "$ENV_NAME" python=3.10
PREFIX=$("$CONDA" run -n "$ENV_NAME" python -c 'import sys; print(sys.prefix)')
PIP=("$PREFIX/bin/python" -m pip)

# CUDA 11.8 compiler, runtime headers and CUB (the only CUDA parts the rasterizer includes).
"$CONDA" install -y -n "$ENV_NAME" --override-channels -c nvidia/label/cuda-11.8.0 \
  cuda-nvcc cuda-cudart-dev cuda-cccl

"${PIP[@]}" install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 \
  --index-url https://download.pytorch.org/whl/cu118

# numpy is unpinned upstream; PyTorch 2.1.2 and opencv 4.6 need numpy 1.x.
grep -v diff-gaussian-rasterization "$REPO/requirements_w_version.txt" > "$PREFIX/mvsplat_requirements.txt"
"${PIP[@]}" install -r "$PREFIX/mvsplat_requirements.txt" numpy==1.26.4

# torch 2.1.2's cpp_extension does `from pkg_resources import packaging`, which
# setuptools 70 and later no longer provide.
"${PIP[@]}" install setuptools==69.5.1

# Build the rasterizer against the environment's CUDA 11.8 for the RTX 4060 (sm_89).
# --no-build-isolation lets setup.py import the torch installed above.
CUDA_HOME="$PREFIX" TORCH_CUDA_ARCH_LIST=8.9 \
  "${PIP[@]}" install --no-build-isolation "$RASTERIZER"

"$PREFIX/bin/python" - <<'EOF'
import torch, numpy, diff_gaussian_rasterization
print("torch", torch.__version__, "cuda", torch.version.cuda, "numpy", numpy.__version__)
print("gpu", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
EOF
