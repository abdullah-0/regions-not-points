# The rival's own image: DynaVINS on ROS 1, apart from the bench image (D-51)
# DynaVINS's tested setup is ROS Melodic on Ubuntu 18.04. Pinned by digest: the tag moves upstream
FROM ros:melodic-perception-bionic@sha256:3b7f84af20714319a212c825025e2e42da1a4a2c387feed2db5188e8bab57fd9

ENV DEBIAN_FRONTEND=noninteractive

# --- Ceres -------------------------------------------------------------
# 1.14.0, the version DynaVINS was tested with. Built from source: Ubuntu 18.04 ships 1.13.
ARG CERES_VERSION=1.14.0
RUN apt-get update && apt-get install -y --no-install-recommends \
      git cmake build-essential \
      libgoogle-glog-dev libgflags-dev libatlas-base-dev libeigen3-dev libsuitesparse-dev \
    && rm -rf /var/lib/apt/lists/* \
    && git clone --depth 1 --branch ${CERES_VERSION} https://github.com/ceres-solver/ceres-solver /tmp/ceres \
    && mkdir /tmp/ceres/build && cd /tmp/ceres/build \
    && cmake .. -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF \
    && make -j"$(nproc)" install \
    && rm -rf /tmp/ceres

# --- DynaVINS ----------------------------------------------------------
# DynaVINS needs VINS-Fusion's camera_models package and two support files (its README).
ARG DYNAVINS_COMMIT=0b4f492aeeb1a3752507a9b9a50124e10bfcf091
ARG VINS_FUSION_COMMIT=be55a937a57436548ddfb1bd324bc1e9a9e828e0
RUN mkdir -p /catkin_ws/src && cd /tmp \
    && git clone https://github.com/HKUST-Aerial-Robotics/VINS-Fusion vins_fusion \
    && git -C vins_fusion checkout ${VINS_FUSION_COMMIT} \
    && git clone https://github.com/url-kaist/dynaVINS /catkin_ws/src/dynaVINS \
    && git -C /catkin_ws/src/dynaVINS checkout ${DYNAVINS_COMMIT} \
    && cp -r vins_fusion/camera_models /catkin_ws/src/ \
    && cp vins_fusion/support_files/brief_k10L6.bin vins_fusion/support_files/brief_pattern.yml \
          /catkin_ws/src/dynaVINS/support_files/ \
    && rm -rf vins_fusion
RUN . /opt/ros/melodic/setup.sh && cd /catkin_ws && catkin_make -DCMAKE_BUILD_TYPE=Release -j"$(nproc)"

# --- VINS-Fusion alone (D-53) ------------------------------------------
# Its own workspace: its node and DynaVINS's share target names. global_fusion (GPS) is not used.
RUN mkdir -p /vins_ws/src \
    && git clone https://github.com/HKUST-Aerial-Robotics/VINS-Fusion /vins_ws/src/VINS-Fusion \
    && git -C /vins_ws/src/VINS-Fusion checkout ${VINS_FUSION_COMMIT} \
    && . /opt/ros/melodic/setup.sh && cd /vins_ws \
    && catkin_make -DCMAKE_BUILD_TYPE=Release -DCATKIN_BLACKLIST_PACKAGES=global_fusion -j"$(nproc)"

WORKDIR /catkin_ws
