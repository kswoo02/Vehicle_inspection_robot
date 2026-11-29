#!/usr/bin/env bash
set -e
[[ -f /opt/ros/jazzy/setup.bash ]] || { echo 'Install ROS2 Jazzy first: https://docs.ros.org/en/jazzy/Installation.html' >&2; exit 1; }
sudo apt update
sudo apt install -y ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-nav2-dwb-controller ros-jazzy-slam-toolbox ros-jazzy-nav2-map-server ros-jazzy-nav2-rviz-plugins ros-jazzy-rviz2 ros-jazzy-teleop-twist-keyboard ros-jazzy-rmw-fastrtps-cpp python3-yaml
