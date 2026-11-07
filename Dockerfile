# Pinned by digest: the tag moves upstream
FROM osrf/ros:jazzy-desktop-full@sha256:ae7ad3ac243da1dfd8bd402a2fa08e149ffbf7a385013bd8ef798d0800accdc8

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

# --- System + ROS packages ---------------------------------------------
RUN apt-get update && apt-get install -y \
      sudo git wget curl nano tmux \
      python3-pip python3-opencv \
      ros-jazzy-ros-gz \
      ros-jazzy-cv-bridge \
      ros-jazzy-image-transport \
      ros-jazzy-rqt-image-view \
      mesa-utils \
    && rm -rf /var/lib/apt/lists/*

# Passwordless sudo for the default 'ubuntu' user (UID 1000)
RUN echo "ubuntu ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/ubuntu && \
    chmod 0440 /etc/sudoers.d/ubuntu

USER ubuntu
WORKDIR /home/ubuntu

# Parallel compile jobs for PX4 and the XRCE-DDS Agent (capped to fit host RAM)
ARG BUILD_JOBS=8

# --- PX4 Autopilot (pinned release for reproducibility) ----------------
ARG PX4_VERSION=v1.16.2
RUN git clone --recursive --branch ${PX4_VERSION} \
      https://github.com/PX4/PX4-Autopilot.git && \
    bash PX4-Autopilot/Tools/setup/ubuntu.sh --no-nuttx && \
    sudo rm -rf /var/lib/apt/lists/*

# Pre-build SITL + Gazebo plugins (not launched during build).
# gz_* targets always launch the simulator and ignore DONT_RUN, so build the default target.
RUN cd PX4-Autopilot && make j=${BUILD_JOBS} px4_sitl

# --- Micro XRCE-DDS Agent (PX4 <-> ROS 2) ------------------------------
RUN git clone -b v2.4.3 https://github.com/eProsima/Micro-XRCE-DDS-Agent.git && \
    cd Micro-XRCE-DDS-Agent && mkdir build && cd build && \
    cmake .. && make -j${BUILD_JOBS} && sudo make install && sudo ldconfig /usr/local/lib/

# --- Disable PX4's GStreamer video-stream plugin -----------------------
# It queues every camera frame without dropping any, so Gazebo's RAM grows
# ~110 MB/s with camera models until the host freezes (PX4 issue #27296).
# Camera images still publish on Gazebo topics; only the UDP 5600 stream is lost.
RUN cfg=PX4-Autopilot/src/modules/simulation/gz_bridge/server.config && \
    sed -i '/GstCameraSystem/d' $cfg && \
    ! grep -q GstCameraSystem $cfg

# --- Log flights only while armed --------------------------------------
# PX4 SITL logs from boot until the first disarm (SDLOG_MODE 1), so an idle
# simulator writes about 1 GB per hour. Mode 0 logs from arm to disarm.
# Starting PX4 with PX4_PARAM_SDLOG_MODE=0 was tried and had no effect.
RUN rcs="PX4-Autopilot/ROMFS/px4fmu_common/init.d-posix/rcS PX4-Autopilot/build/px4_sitl_default/etc/init.d-posix/rcS" && \
    sed -i 's/param set-default SDLOG_MODE 1/param set-default SDLOG_MODE 0/' $rcs && \
    [ "$(grep -l 'param set-default SDLOG_MODE 0' $rcs | wc -l)" = 2 ]

# --- Python tools ------------------------------------------------------
# Pinned exactly. Must stay below v4: v4 replaced the gRPC API that PX4 docs and our code use
RUN pip3 install --user --break-system-packages 'mavsdk==3.17.4'

# --- ORB-SLAM3 build libraries -----------------------------------------
# OpenGL and window headers for the Pangolin viewer. Boost serialization and
# OpenSSL for ORB-SLAM3's map files.
RUN sudo apt-get update && sudo apt-get install -y \
      libgl1-mesa-dev libegl1-mesa-dev libepoxy-dev libglew-dev \
      libwayland-dev libxkbcommon-dev wayland-protocols \
      libboost-serialization-dev libssl-dev \
    && sudo rm -rf /var/lib/apt/lists/*

# Parallel compile jobs for Pangolin and ORB-SLAM3. Kept low: two jobs
# peaked near 4 GB of RAM on the heavy ORB-SLAM3 files.
ARG SLAM_BUILD_JOBS=2

# --- Pangolin (viewer library for ORB-SLAM3, pinned tag) ---------------
ARG PANGOLIN_VERSION=v0.9.6
RUN git clone --depth 1 --branch ${PANGOLIN_VERSION} \
      https://github.com/stevenlovegrove/Pangolin.git && \
    cmake -S Pangolin -B Pangolin/build -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_EXAMPLES=OFF -DBUILD_TOOLS=OFF -DBUILD_PANGOLIN_PYTHON=OFF -DBUILD_TESTS=OFF && \
    cmake --build Pangolin/build -j${SLAM_BUILD_JOBS} && \
    sudo cmake --install Pangolin/build && sudo ldconfig && \
    rm -rf Pangolin/build

# --- ORB-SLAM3 (pinned commit, D-13) -----------------------------------
# Two changes from upstream, each checked so the build fails if the line is gone:
#   1. C++14 instead of C++11. Pangolin's headers do not compile as C++11.
#   2. The stereo-inertial EuRoC example opens the viewer. Upstream runs it without one.
# DBoW2 and g2o are built as C++14 too. Left at the compiler default (C++17) they
# free memory that ORB-SLAM3 allocated a different way, and the first run aborts
# with "double free or corruption" right after the first map is created.
# Only the four EuRoC examples are built. The code is compiled with -march=native
# (upstream default), so the binaries are tied to the CPU that built the image.
ARG ORB_SLAM3_COMMIT=4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4
RUN mkdir ORB_SLAM3 && cd ORB_SLAM3 && git init --quiet && \
    git remote add origin https://github.com/UZ-SLAMLab/ORB_SLAM3.git && \
    git fetch --quiet --depth 1 origin ${ORB_SLAM3_COMMIT} && \
    git checkout --quiet --detach FETCH_HEAD && \
    sed -i 's/++11/++14/g' CMakeLists.txt && \
    grep -q 'std=c++14' CMakeLists.txt && \
    viewer_example=Examples/Stereo-Inertial/stereo_inertial_euroc.cc && \
    sed -i 's/System::IMU_STEREO, false)/System::IMU_STEREO, true)/' $viewer_example && \
    grep -q 'System::IMU_STEREO, true)' $viewer_example && \
    tar -xf Vocabulary/ORBvoc.txt.tar.gz -C Vocabulary && \
    for library in DBoW2 g2o; do \
      cmake -S Thirdparty/$library -B Thirdparty/$library/build \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=14 && \
      cmake --build Thirdparty/$library/build -j${SLAM_BUILD_JOBS} || exit 1; \
    done && \
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && \
    cmake --build build -j${SLAM_BUILD_JOBS} \
      --target stereo_inertial_euroc stereo_euroc mono_inertial_euroc mono_euroc

# --- Experiment tools (D-14) -------------------------------------------
# evo scores an estimated path against the true path. rosbags reads VIODE's ROS 1 bags.
RUN pip3 install --user --break-system-packages 'evo==1.37.1' 'rosbags==0.11.6'

# --- Notebooks (D-28) --------------------------------------------------
# JupyterLab steps through our method one picture at a time. session.sh notebook starts it.
# matplotlib-inline stays at 0.1.7: later versions need a newer matplotlib than the system's 3.6.3.
RUN pip3 install --user --break-system-packages 'jupyterlab==4.6.4' 'ipykernel==7.4.0' 'matplotlib-inline==0.1.7'

# --- Shell environment -------------------------------------------------
RUN echo 'source /opt/ros/jazzy/setup.bash' >> ~/.bashrc && \
    echo '[ -f ~/uav_ws/install/setup.bash ] && source ~/uav_ws/install/setup.bash' >> ~/.bashrc && \
    echo 'export PATH=$HOME/.local/bin:$PATH' >> ~/.bashrc

WORKDIR /home/ubuntu/uav_ws
CMD ["bash"]
