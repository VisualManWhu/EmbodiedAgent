#!/usr/bin/env bash
# Raspberry Pi: activate the ROS environment and launch the robot nodes.
#
#   ./scripts/pi_launch.sh                      # with the semantic-map node
#   ./scripts/pi_launch.sh target_class:=chair  # any extra launch arguments
#
# Copy this file to the Pi (or run it from a checkout there). Ctrl+C stops
# every node.
set -e

WS="${EMBODIED_WS:-$HOME/embodied_ws}"
ENV_NAME="${ROS_CONDA_ENV:-ros_env}"

if ! command -v conda >/dev/null 2>&1; then
    echo "conda not found on PATH" >&2
    exit 1
fi
# `conda activate` only works in a shell that has loaded conda's functions
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

if [ ! -f "$WS/install/setup.bash" ]; then
    echo "$WS/install/setup.bash missing: build the workspace first" >&2
    echo "  cd $WS && colcon build --packages-select embodied_mvp" >&2
    exit 1
fi
source "$WS/install/setup.bash"

echo "robot address(es): $(hostname -I)"
exec ros2 launch embodied_mvp mvp.launch.py enable_semantic_map:=true "$@"
