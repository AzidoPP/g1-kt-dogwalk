#!/usr/bin/env bash
g1_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/humble/setup.bash || return
source "$g1_dir/src/unitree_ros2/cyclonedds_ws/install/local_setup.bash" || return
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export ROS_LOCALHOST_ONLY=0
export CYCLONEDDS_URI="file://$g1_dir/config/cyclonedds-eth0.xml"
unset g1_dir
