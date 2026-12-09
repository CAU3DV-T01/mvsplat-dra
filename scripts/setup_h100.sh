#!/usr/bin/env bash
# Offline environment for the H100 server (no internet). Everything comes from ~/nl_final/bundle, uploaded from a
# machine with internet: pip wheels (cp312, manylinux), the CUDA 12.6 redistributables (nvcc, cudart, cccl), the
# MVSplat source at commit 01f9a28, diff-gaussian-rasterization-modified (commit 1250c42) and the VGG16 weights of LPIPS.
# torch 2.10.0+cu126 and torchvision are reused from an existing venv through a .pth file (TORCH_SITE).
# Usage: bash setup_h100.sh            (once; ~10 min, most of it compiling the rasterizer on one core)
#        source ~/nl_final/activate.sh (every shell)
set -euo pipefail
R=$HOME/nl_final
B=$R/bundle
TORCH_SITE=${TORCH_SITE:-$HOME/dwm/envs/dwm/lib/python3.12/site-packages}
BASE_PY=${BASE_PY:-$HOME/dwm/envs/python312/bin/python}

# 1. CUDA 12.6 compiler in user space (matches torch's cu126)
if [ ! -x $R/cuda/bin/nvcc ]; then
  mkdir -p $R/cuda
  for f in $B/cuda_redist/*.tar.xz; do tar -xJf "$f" -C $R/cuda --strip-components=1; done
  [ -e $R/cuda/lib64 ] || ln -s lib $R/cuda/lib64
fi
$R/cuda/bin/nvcc --version | tail -1

# 2. venv: own packages first, then torch from TORCH_SITE
if [ ! -x $R/venv/bin/python ]; then
  $BASE_PY -m venv $R/venv
  SP=$($R/venv/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
  echo "$TORCH_SITE" > "$SP/zz_torch_site.pth"
fi

cat > $R/activate.sh <<EOF
source $R/venv/bin/activate
export CUDA_HOME=$R/cuda
export PATH=$R/cuda/bin:\$PATH
export TORCH_CUDA_ARCH_LIST=9.0
export TORCH_HOME=$R/torch_home
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export WANDB_MODE=disabled
export HF_HUB_OFFLINE=1
export CPATH=$(ls -d $TORCH_SITE/nvidia/*/include | tr '\n' ':')$R/cuda/include
export LD_LIBRARY_PATH=$R/cuda/lib:\${LD_LIBRARY_PATH:-}
EOF
source $R/activate.sh

# 3. packages (numpy, torch, hydra, einops, omegaconf come from TORCH_SITE)
pip install -q --no-index --find-links $B/wheels lightning pytorch_lightning jaxtyping beartype colorama scikit-image \
  colorspacious matplotlib imageio timm dacite lpips e3nn plyfile tabulate svg.py opencv-python-headless scipy ninja tqdm wandb moviepy
python -c "import torch, numpy, lpips, jaxtyping, beartype, lightning; print('torch', torch.__version__, torch.cuda.is_available(), 'numpy', numpy.__version__)"

# 4. rasterizer (MVSplat's modified fork, with depth output)
if ! python -c "import diff_gaussian_rasterization" 2>/dev/null; then
  cd $B/dgr && MAX_JOBS=4 pip install -v --no-build-isolation --no-index . 2>&1 | tail -n 5
fi
python -c "import diff_gaussian_rasterization; print('rasterizer ok')"

# 5. LPIPS backbone
mkdir -p $R/torch_home/hub/checkpoints
cp -n $B/torch_hub/checkpoints/vgg16-397923af.pth $R/torch_home/hub/checkpoints/ 2>/dev/null || true
echo "setup done; source $R/activate.sh"
