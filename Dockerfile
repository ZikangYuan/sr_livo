# SR-LIVO (RA-L 2024) - LiDAR-Inertial-Visual Odometry and Mapping with Sweep Reconstruction.
# ROS 1 Noetic (Ubuntu 20.04, the tested platform in the README: GCC 9.4, PCL 1.10, OpenCV 4.2,
# Ceres 1.14), CPU only, headless (no rviz). Builds a message-only livox_ros_driver stand-in and
# sr_livo with catkin_make (-j3).
#
# Build:
#   docker build --progress=plain -t osrr/zikangyuan__sr_livo:demo .
#
# Data: NTU-VIRAL eee_03 (one of the paper's NTU-VIRAL benchmark sequences, launch/livo_ntu.launch;
# 2.0 GB zip -> 4.0 GB bag with Leica ground truth, Hugging Face mirror, no account). Fetch it once:
#   mkdir -p ntu && docker run --rm -e NVIDIA_VISIBLE_DEVICES=void --user $(id -u):$(id -g) -v $PWD/ntu:/data \
#       osrr/zikangyuan__sr_livo:demo /catkin_ws/src/sr_livo/docker/fetch_ntu_viral.sh /data eee_03
#
# Demo (roscore on a private port -> livo_node with config/ntu.yaml (LIO + VIO) -> rosbag play ->
# pose.txt written by SR-LIVO vs Leica ground truth, ATE after SE(3) alignment; also saves the
# colored map rgb_map.pcd; prints "[demo] RESULT: PASS|FAIL"):
#   docker run --rm --name osrr_srlivo --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void --user $(id -u):$(id -g) \
#       -e ROS_DOMAIN_ID=96 -v $PWD/ntu:/data osrr/zikangyuan__sr_livo:demo
#
# Knobs (env): SEQ (default eee_03), PLAY_RATE (default 1.0, real time), MAX_SEC (bag seconds to play, 0 = all),
# ATE_THRESH (m, default 0.5), MIN_LEN (m of GT trajectory, default 20), OUT (default /data/out_<SEQ>), ROS_MASTER_URI (default http://localhost:11396).

FROM ros:noetic-ros-base-focal

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git curl ca-certificates unzip \
        libeigen3-dev libpcl-dev libopencv-dev libceres-dev libgoogle-glog-dev \
        ros-noetic-pcl-ros ros-noetic-pcl-conversions ros-noetic-cv-bridge ros-noetic-tf \
        ros-noetic-eigen-conversions ros-noetic-image-transport ros-noetic-rosbag \
        ros-noetic-nav-msgs ros-noetic-message-generation \
        python3-numpy python3-yaml \
    && rm -rf /var/lib/apt/lists/*

COPY . /catkin_ws/src/sr_livo
RUN cp -r /catkin_ws/src/sr_livo/docker/livox_ros_driver /catkin_ws/src/livox_ros_driver \
    && touch /catkin_ws/src/sr_livo/docker/CATKIN_IGNORE

RUN source /opt/ros/noetic/setup.bash && cd /catkin_ws \
    && catkin_make -DCMAKE_BUILD_TYPE=Release -j3 \
    && test -x devel/lib/sr_livo/livo_node

RUN useradd -m -u 1000 demo && chown -R demo:demo /catkin_ws \
    && echo "source /catkin_ws/devel/setup.bash" >> /home/demo/.bashrc
ENV ROS_MASTER_URI=http://localhost:11396
WORKDIR /catkin_ws
USER demo
CMD ["/catkin_ws/src/sr_livo/docker/run_demo.sh"]
