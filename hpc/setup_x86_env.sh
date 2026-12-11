#!/usr/bin/env bash
# Build the x86_64 environment for the H200 (llm), L40S, V100S, T4 and L4 nodes.
# Run inside a session on such a node, from the repository root (node_env.sh calls it automatically):
#   bash hpc/setup_x86_env.sh
# Safe to rerun: an existing environment is reused and packages already installed are skipped by pip.
# PyTorch is pinned to the EPITO version (official CUDA 12.6 wheels) so other packages cannot pull a newer one.
set -euo pipefail
deactivate 2>/dev/null || true
unset PYTHONPATH

PROJECT_DIR=${PROJECT_DIR:-/beegfs/home/mrashid/repos/DistriMuSe/advis_distrimuse_unito_SR}
ADVIS_ENV=${ADVIS_ENV:-/beegfs/home/mrashid/pt_312_x86}
TORCH_VERSION=${TORCH_VERSION:-2.7.1}
TORCHVISION_VERSION=${TORCHVISION_VERSION:-0.22.1}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}

echo "Host $(hostname), $(uname -m); environment $ADVIS_ENV"
[[ $(uname -m) == x86_64 ]] || { echo 'This script is for x86_64 nodes; EPITO and gracehopper use pt_312' >&2; exit 1; }

[[ -x $ADVIS_ENV/bin/python ]] || python3.12 -m venv "$ADVIS_ENV"
# shellcheck disable=SC1091
source "$ADVIS_ENV/bin/activate"

python -m pip install --upgrade pip setuptools wheel Cython
want="$TORCH_VERSION+${TORCH_INDEX##*/}"
have=$(python -c 'import torch; print(torch.__version__)' 2>/dev/null || true)
if [[ $have != "$want" ]]; then
  echo "Replacing torch '${have:-none}' with $want"
  python -m pip uninstall -y torch torchvision torchaudio triton || true
  python -m pip freeze | grep -E '^nvidia-' | cut -d= -f1 | xargs -r python -m pip uninstall -y
  python -m pip install "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$TORCH_INDEX"
fi
# Every later install must keep this torch.
CONSTRAINTS="$ADVIS_ENV/torch-constraints.txt"
python -m pip freeze | grep -E '^(torch|torchvision|triton|nvidia-[^=]+)==' > "$CONSTRAINTS"
PIP=(python -m pip install -c "$CONSTRAINTS")

cd "$PROJECT_DIR"
"${PIP[@]}" -r requirments.txt -r requirements-extra.txt -r requirements-mcap.txt
python scripts/setup_taas_cython.py build_ext --inplace   # x86_64 .so next to EPITO's aarch64 one

python - <<'PY'
import numpy, torch, cv2, yaml, pandas, sklearn, matplotlib, tqdm, mcap, mcap_ros2
print("numpy", numpy.__version__, "| torch", torch.__version__, torch.__file__)
assert torch.cuda.is_available(), "torch cannot use the GPU"
print("GPU:", torch.cuda.get_device_name(0), "x", torch.cuda.device_count())
print("CUDA calculation:", (torch.ones(4, device="cuda") + 1).cpu())
PY
echo "Done. Later sessions: source hpc/node_env.sh"
