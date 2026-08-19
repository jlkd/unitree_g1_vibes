#!/usr/bin/env bash
# Launch only the passive fused collision-guard shadow probe in the same
# localhost ROS domain as the navigation dashboard. This script does not start
# sensors, mapping, locomotion, a Unitree client, or a command publisher.
set -euo pipefail

REPOSITORY="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROS_SETUP="/opt/ros/humble/setup.bash"
WORKSPACE_SETUP="/home/jykd/g1_nav2_ws/install/setup.bash"
VENV_PYTHON="/home/jykd/.venvs/g1_vibes/bin/python3"

if [[ ! -r "$ROS_SETUP" ]]; then
  echo "Missing ROS setup: $ROS_SETUP" >&2
  exit 2
fi
if [[ ! -r "$WORKSPACE_SETUP" ]]; then
  echo "Missing navigation workspace setup: $WORKSPACE_SETUP" >&2
  exit 2
fi
if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "Missing G1 Python environment: $VENV_PYTHON" >&2
  exit 2
fi

# shellcheck disable=SC1091
set +u
source "$ROS_SETUP"
# shellcheck disable=SC1091
source "$WORKSPACE_SETUP"
set -u

export ROS_LOCALHOST_ONLY=1
export ROS_DOMAIN_ID=99
export ROS2_DISABLE_DAEMON=1
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp

exec "$VENV_PYTHON" "$REPOSITORY/g1_collision_guard_probe.py" "$@"
