#!/usr/bin/env bash
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
readonly REPO_DIR
readonly CONTAINER=uav
readonly ROS_ENV='source /opt/ros/jazzy/setup.bash && source ~/uav_ws/install/setup.bash'

readonly PX4_MSGS_REPO=https://github.com/PX4/px4_msgs.git
readonly PX4_MSGS_COMMIT=392e831c1f659429ca83902e66820d7094591410
readonly PX4_ROS_COM_REPO=https://github.com/PX4/px4_ros_com.git
readonly PX4_ROS_COM_COMMIT=86e9aeb20e55a4673fa8a9f1c29ea06a6c5ad1af

fail() {
    echo "build.sh: $*" >&2
    exit 1
}

step() {
    echo
    echo "== $*"
}

compose() {
    docker compose --file "$REPO_DIR/docker-compose.yml" "$@"
}

in_container() {
    docker exec "$CONTAINER" bash -c "$1"
}

create_mounted_folders() {
    mkdir -p "$REPO_DIR"/{ws/src,gz_cache,src,flight_logs,datasets,results}
}

build_image() {
    compose build "$@"
}

start_container() {
    compose up --detach
}

check_out_pinned() {
    local package=$1 repo=$2 commit=$3
    in_container "
        set -e
        cd ~/uav_ws/src
        [[ -d $package/.git ]] || git clone $repo $package
        git -C $package cat-file -e $commit^{commit} 2>/dev/null || git -C $package fetch origin
        git -C $package checkout --quiet --detach $commit
    "
    echo "$package at ${commit:0:7}"
}

build_ros_workspace() {
    in_container "source /opt/ros/jazzy/setup.bash && cd ~/uav_ws && colcon build --symlink-install"
}

confirm_ros_packages() {
    local package
    for package in px4_msgs px4_ros_com; do
        in_container "$ROS_ENV && ros2 pkg prefix $package >/dev/null" || fail "ROS 2 cannot find $package"
        echo "ROS 2 sees $package"
    done
}

main() {
    step "Creating mounted folders"
    create_mounted_folders

    step "Building the image (a first build takes 20 to 40 minutes)"
    build_image "$@"

    step "Starting the container"
    start_container

    step "Checking out pinned upstream packages"
    check_out_pinned px4_msgs "$PX4_MSGS_REPO" "$PX4_MSGS_COMMIT"
    check_out_pinned px4_ros_com "$PX4_ROS_COM_REPO" "$PX4_ROS_COM_COMMIT"

    step "Building the ROS 2 workspace"
    build_ros_workspace

    step "Confirming ROS 2 sees the packages"
    confirm_ros_packages

    echo
    echo "Build complete. Start a session with: scripts/session.sh start"
}

main "$@"
