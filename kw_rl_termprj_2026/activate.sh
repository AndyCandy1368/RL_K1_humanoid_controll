# Activate the project environment:   source activate.sh
#
# - leaves any active conda env so its packages do not leak in
# - clears PYTHONPATH (e.g. ROS puts Python 3.12 packages there)
# - selects EGL for headless MuJoCo rendering
# - moves to mission/, where the course scripts live
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -x "$PROJECT_ROOT/.venv/bin/python" ]; then
  echo "[activate] .venv not found. Run ./setup.sh first." >&2
  return 1 2>/dev/null || exit 1
fi
if [ -n "${CONDA_PREFIX:-}" ] && command -v conda >/dev/null 2>&1; then
  while [ -n "${CONDA_PREFIX:-}" ]; do conda deactivate 2>/dev/null || break; done
fi
unset PYTHONPATH
export MUJOCO_GL="${MUJOCO_GL:-egl}"
source "$PROJECT_ROOT/.venv/bin/activate"
cd "$PROJECT_ROOT/mission"
echo "[activate] $(python --version) at $VIRTUAL_ENV"
