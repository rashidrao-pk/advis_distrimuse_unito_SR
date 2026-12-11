# Startup file for the interactive shell that hpc/gpu.sh opens on the GPU node (bash --rcfile).
# Loads the user's usual settings, then activates and checks the environment for this node's hardware.
[[ -f ~/.bashrc ]] && source ~/.bashrc
cd "${PROJECT_DIR:-/beegfs/home/mrashid/repos/DistriMuSe/advis_distrimuse_unito_SR}" || return
source hpc/node_env.sh
echo "GPU session ready on $(hostname -s). Exit with: exit (ends the allocation)"
