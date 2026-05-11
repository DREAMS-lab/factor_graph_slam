# One-shot environment for trike_ws. Use:
#   source env.sh
# Sources ROS2 Jazzy + the local venv + the workspace's install/setup.bash.
# After this, `colcon build` works and the venv's gtsam / kiss-icp / ultralytics
# are importable from inside ROS nodes.
# Renamed from setup.bash to avoid the name collision with install/setup.bash.

# Wipe any stale colcon prefix chains from previous workspaces. Prevents
# `not found:` warnings (from dead aquatic-mapping/lunar_ws prefixes) and
# stops colcon from re-chaining them into trike_ws/install/setup.bash on
# the next build.
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH AMENT_CURRENT_PREFIX
unset ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION

source /opt/ros/jazzy/setup.bash

WS_DIR="$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
if [ -d "${WS_DIR}/.venv" ]; then
  # Don't source the activate script (it overrides PYTHONPATH); just prepend
  # the venv's site-packages so ROS Python keeps working.
  VENV_SITE=$(${WS_DIR}/.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')
  export PYTHONPATH="${VENV_SITE}:${PYTHONPATH}"
  export PATH="${WS_DIR}/.venv/bin:${PATH}"
fi

if [ -f "${WS_DIR}/install/setup.bash" ]; then
  source "${WS_DIR}/install/setup.bash"
fi
