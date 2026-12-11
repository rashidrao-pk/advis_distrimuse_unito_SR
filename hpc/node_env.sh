#!/usr/bin/env bash
# Set up and activate the right Python environment on whatever node this shell is on.
# Run inside the node's shell (after srun ... --pty bash), from the repository root:
#
#   source hpc/node_env.sh            # detect hardware, build the environment if missing, activate, check
#   source hpc/node_env.sh --setup    # also rerun the installation (x86_64 nodes), e.g. after new requirements
#   bash hpc/node_env.sh              # same checks, but the activation does not stay in your shell
#
# aarch64 (epito A100, gracehopper GH200) -> /beegfs/home/mrashid/pt_312 (+ /opt/pytorch-v2.7.1 if present)
# x86_64  (llm H200, L40S, V100S, T4, L4) -> /beegfs/home/mrashid/pt_312_x86, built by hpc/setup_x86_env.sh
# Set ADVIS_ENV beforehand to force another environment.

_node_env_main() {
  local setup=0 arg
  for arg in "$@"; do
    case $arg in
      --setup) setup=1 ;;
      -h|--help) sed -n '2,11p' "${BASH_SOURCE[0]}"; return 0 ;;
      *) echo "Unknown option $arg" >&2; return 2 ;;
    esac
  done

  export PROJECT_DIR=${PROJECT_DIR:-/beegfs/home/mrashid/repos/DistriMuSe/advis_distrimuse_unito_SR}
  local arch host gpu env opt_torch=/opt/pytorch-v2.7.1/lib/python3.12/site-packages
  arch=$(uname -m)
  host=$(hostname -s)
  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | sort | uniq -c | sed 's/^ *//' | paste -sd, -)

  if [[ -n ${ADVIS_ENV:-} ]]; then
    env=$ADVIS_ENV
  elif [[ $arch == aarch64 ]]; then
    env=/beegfs/home/mrashid/pt_312
  elif [[ $arch == x86_64 ]]; then
    env=/beegfs/home/mrashid/pt_312_x86
  else
    echo "Unknown CPU architecture $arch" >&2; return 1
  fi
  echo "Node $host | CPU $arch | GPU ${gpu:-none} | environment $env"
  [[ -z $gpu ]] && echo 'No GPU on this node: fine for previews and checks, not for training.'

  deactivate 2>/dev/null || true
  unset PYTHONPATH

  if [[ ! -x $env/bin/python || $setup == 1 ]]; then
    if [[ $arch == x86_64 ]]; then
      [[ -z $gpu ]] && { echo "Build $env on a GPU node (the installation check needs CUDA)." >&2; return 1; }
      echo "Building $env with hpc/setup_x86_env.sh (about 10 minutes the first time) ..."
      ADVIS_ENV=$env PROJECT_DIR=$PROJECT_DIR bash "$PROJECT_DIR/hpc/setup_x86_env.sh" || return 1
    elif [[ ! -x $env/bin/python ]]; then
      echo "$env is missing. Create it on EPITO (python3.12 -m venv $env; pip install -r requirments.txt)." >&2
      return 1
    else
      echo '--setup only rebuilds the x86_64 environment; on aarch64 the TAAS extension is rebuilt below if needed.'
    fi
  fi

  # shellcheck disable=SC1091
  source "$env/bin/activate"
  # The aarch64 venv uses the system PyTorch build on EPITO.
  [[ $arch == aarch64 && -d $opt_torch ]] && export PYTHONPATH=$opt_torch
  cd "$PROJECT_DIR" || return 1
  echo "Activated $(command -v python)${PYTHONPATH:+ (PYTHONPATH=$PYTHONPATH)}"

  echo 'Importing torch (the first import on a node can take a minute) ...'
  if ! python -c 'import torch' 2>/dev/null; then
    echo "torch does not import with $env on $host." >&2
    python -c 'import torch' 2>&1 | tail -3 >&2
    return 1
  fi

  # Optional Cython TAAS used by the ADVIS baseline; infer_offline.py falls back to NumPy without it.
  if ! (cd scripts && python -c 'import tass_cython_distance' 2>/dev/null); then
    echo 'TAAS Cython extension missing for this CPU type; compiling it (optional) ...'
    python scripts/setup_taas_cython.py build_ext --inplace >/dev/null 2>&1 \
      || echo 'TAAS Cython build failed; ADVIS will use --taas_backend numpy.' >&2
  fi

  echo 'Checking GPU and project packages ...'
  NODE_GPU=$gpu python - <<'PY' || { echo "The check failed; see the message above. Try: source hpc/node_env.sh --setup" >&2; return 1; }
import os, numpy, torch
import cv2, yaml, pandas, sklearn, matplotlib, tqdm, scipy
print("numpy", numpy.__version__, "| torch", torch.__version__, "| CUDA", torch.version.cuda, "| cv2", cv2.__version__)
if torch.cuda.is_available():
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print("GPU:", ", ".join(names), "| capability", torch.cuda.get_device_capability(0),
          "| bf16", torch.cuda.is_bf16_supported())
    print("CUDA calculation:", (torch.ones(4, device="cuda") + 1).cpu().tolist())
else:
    print("CUDA not available (CPU only)")
    if os.environ.get("NODE_GPU"):
        raise SystemExit(f"This node has a GPU ({os.environ['NODE_GPU']}) but torch {torch.__version__} cannot use it.")
try:
    import mcap, mcap_ros2  # only needed for rosbag extraction
    print("mcap packages import OK")
except ImportError:
    print("mcap packages missing (only needed for process_rosbags_to_frames_rrad.py)")
PY
  echo "Ready on $host. For sbatch jobs on this hardware: --export=ALL,ADVIS_ENV=$env"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  _node_env_main "$@" || exit 1
  echo '(Run with "source" to keep the environment active in your shell.)'
else
  _node_env_main "$@"
fi
