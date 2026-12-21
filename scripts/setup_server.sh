#!/usr/bin/env bash
# Install everything into the ACTIVE Python 3.10 environment of a Linux GPU server.
set -euo pipefail
cd "$(dirname "$0")/.."

LITEPT_COMMIT=436d04801c8151faebe66a1b2d368a9711e7e6aa
die() { echo "error: $*" >&2; exit 1; }

[ "$(uname -s)" = Linux ] || die "training needs Linux with an NVIDIA GPU"
[ "$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')" = 3.10 ] || die "activate a Python 3.10 environment first (see README)"
command -v nvidia-smi >/dev/null || die "no NVIDIA driver found"
command -v nvcc >/dev/null || die "nvcc not found: install CUDA toolkit 12.4 (see README)"
command -v g++ >/dev/null || die "g++ not found: sudo apt install build-essential"
nvcc --version | grep -q "release 12\." || die "nvcc must be CUDA 12.x to match PyTorch"

if [ ! -d third_party/LitePT/.git ]; then
  mkdir -p third_party
  git clone https://github.com/prs-eth/LitePT.git third_party/LitePT
fi
git -C third_party/LitePT checkout -q "$LITEPT_COMMIT"

pip install "setuptools<80" wheel ninja packaging psutil "numpy<2"
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
pip install torch-scatter==2.1.2 torch-cluster==1.6.3 torch-sparse==0.6.18 -f https://data.pyg.org/whl/torch-2.4.1+cu124.html
pip install spconv-cu124==2.3.8
pip install flash-attn==2.7.4.post1 --no-build-isolation
pip install -r third_party/LitePT/requirements.txt "numpy<2"
pip install -e ".[test]" "numpy<2"

# LitePT hardcodes the H100 architecture for PointROPE; build for the GPUs in this machine.
ARCHS=$(python - <<'PY'
import torch
print(" ".join(sorted({"%d%d" % torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())})))
PY
)
[ -n "$ARCHS" ] || die "PyTorch sees no GPU"
for arch in $ARCHS; do
  [ "$arch" -ge 80 ] || die "GPU architecture $arch is too old: FlashAttention needs Ampere (RTX 30xx, A100) or newer"
  [ "$arch" -le 90 ] || die "GPU architecture $arch (e.g. RTX 50xx) is too new for PyTorch 2.4.1 / CUDA 12.4"
done
export TORCH_CUDA_ARCH_LIST=$(echo "$ARCHS" | sed -E 's/([0-9])([0-9])/\1.\2/g; s/ /;/g')

BUILD=$(mktemp -d)
trap 'rm -rf "$BUILD"' EXIT
cp -r third_party/LitePT/libs/pointrope third_party/LitePT/libs/pointops "$BUILD"
ARCHS="$ARCHS" python - "$BUILD/pointrope/setup.py" <<'PY'
import os, re, sys
path = sys.argv[1]
flags = [f for a in os.environ["ARCHS"].split() for f in ("-gencode", f"arch=compute_{a},code=sm_{a}")]
text, n = re.subn(r"all_cuda_archs = \[.*?\]", f"all_cuda_archs = {flags!r}", open(path).read(), flags=re.S)
assert n == 1, "PointROPE setup.py changed"
open(path, "w").write(text)
PY
pip install --no-build-isolation "$BUILD/pointrope"
pip install --no-build-isolation "$BUILD/pointops"

python tools/check_gpu.py --batch 1 --points 50000 --steps 4
echo "Setup complete."
