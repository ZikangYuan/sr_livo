---
venue: RAL
year: 2024
repo: ZikangYuan__sr_livo
url: https://github.com/ZikangYuan/sr_livo
commit: 97a2666
paper: "SR-LIVO: LiDAR-Inertial-Visual Odometry and Mapping With Sweep Reconstruction"
languages: C++
ros: ROS 1 Noetic
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/livo_ntu_headless.launch, docker/extract_gt.py, docker/eval_ate.py, docker/fetch_ntu_viral.sh, docker/livox_ros_driver/
base_image: ros:noetic-ros-base-focal
gpu_required: "no"
data: downloaded NTU-VIRAL eee_03 (2.0 GB zip from the Hugging Face mirror, 4.0 GB bag, includes Leica ground truth; local copy from the FAST-LIVO replication reused)
demo: livo_node (LIO + VIO with sweep reconstruction, config/ntu.yaml) headless on the whole NTU-VIRAL eee_03 bag at 1x, pose.txt compared with Leica GT (ATE after SE(3) alignment), colored map saved
run_command: docker build --progress=plain -t osrr/zikangyuan__sr_livo:demo . && docker run --rm --name osrr_srlivo --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e ROS_DOMAIN_ID=96 --user $(id -u):$(id -g) -v $PWD/ntu:/data osrr/zikangyuan__sr_livo:demo
result: success
result_detail: "NTU-VIRAL eee_03 full sequence at 1x real time on 3 CPUs: 3563 poses over 127.8 m of GT; ATE RMSE 0.220 m (plain SE3, paper Table I: 0.22 m), 0.095 m with prism lever arm estimated; 1.75 M-point colored map; identical at 0.5x; RESULT: PASS"
fixes: message-only livox_ros_driver stand-in (CustomMsg only); headless launch without rviz and with an output_path argument (upstream writes to $(find sr_livo)/output, which must exist); no source changes needed
image_size: 4.25 GB
build_minutes: 3
work_minutes: 35
date: "2026-12-15"
---

## Summary

SR-LIVO builds cleanly on ROS 1 Noetic (Ubuntu 20.04, the README's tested platform, with apt PCL 1.10,
OpenCV 4.2 and Ceres 1.14) with no source changes; only a message-only `livox_ros_driver` stand-in is needed.
The demo runs the paper's NTU-VIRAL configuration (`config/ntu.yaml`: Ouster OS1-16, VN100 IMU, left camera)
headless on the whole `eee_03` sequence, one of the nine sequences in the paper's Table I. The trajectory that
SR-LIVO writes itself (`pose.txt`, one pose per reconstructed sweep) is compared with the Leica ground truth.
ATE RMSE after SE(3) alignment is **0.220 m**, matching the paper's **0.22 m** for eee_03. Also estimating the
Leica prism lever arm gives 0.095 m. The run keeps up with 1x real-time playback on 3 CPU cores, and the
0.5x run gives exactly the same numbers. It also saves the 1.75 M-point colored map (`rgb_map.pcd`).

## Repository

- Catkin package `sr_livo` (C++14), a single node `livo_node` (`src/lioOptimization.cpp` has `main`).
  It is based on R3LIVE, CT-ICP, FAST-LIO and OpenVINS. robin_map is vendored in `thirdLibrary/tessil-src`.
- Configs and launch files for NTU-VIRAL (`livo_ntu.launch`) and the R3LIVE dataset (raw/compressed images).
- Outputs: `pose.txt` / `velocity.txt` / `bias.txt` in `output_path`, and `rgb_map.pcd` on shutdown.
- No Dockerfile, tests or evaluation scripts upstream. GT for NTU-VIRAL in TUM format is linked on Google Drive
  (not used: the Leica GT inside the bag is used instead).

## Steps

1. Read README, CMakeLists, configs and node. `pose.txt` is written at `time_sweep_end` (image timestamps
   after sweep reconstruction) in TUM format, so no extra recorder node is needed.
2. Reused the NTU-VIRAL tooling of the FAST-LIVO replication (IROS 2022) of this campaign: the message-only
   `livox_ros_driver`, `fetch_ntu_viral.sh` (Hugging Face mirror `Yuan-Shenghai/NTU-VIRAL-DATASET`) and
   `eval_ate.py` (Umeyama SE(3), plus an optional constant prism lever arm). I also reused its local eee_03 bag.
3. `Dockerfile`: `ros:noetic-ros-base-focal` + apt `libpcl-dev libopencv-dev libceres-dev` + ROS packages;
   `catkin_make -j3` built it on the first try (about 1 min compile, 3 min total including apt). The final image
   runs as non-root `USER demo`.
4. `docker/livo_ntu_headless.launch`: `livo_ntu.launch` without rviz, with `output_path` passed in, and the
   node `required`. `docker/run_demo.sh` starts roscore on a private port (11396). It then runs the node, plays
   LiDAR/IMU/left image, stops the node with SIGINT so it saves `rgb_map.pcd`, and evaluates.
5. A 30 s smoke test (0.5x) worked, but its ATE was meaningless because the drone sits still at the start (24 GT
   matches, 0 m). I added a `MIN_LEN` (20 m of GT trajectory) condition for PASS.
6. Full sequence at 0.5x (368 s): PASS, ATE 0.2203 m SE3 / 0.0950 m lever-arm. Full sequence at 1x (187 s) as
   the non-root image user with output in the container's /tmp: identical numbers. Made 1x the default.
   All runs used `--cpus=3`, `-e NVIDIA_VISIBLE_DEVICES=void`, `-e ROS_DOMAIN_ID=96`, and builds used `-j3`.

## Result

```
[demo] bag: /data/eee_03/eee_03.bag
[demo] ground truth poses: 2990
[demo] rosbag play -r 1.0
[demo] playback finished in 187 s
[demo] poses written to pose.txt: 3563
[demo] colored map: POINTS 1746169 (27M)
[demo] final position: -0.617 -6.180 -0.023
poses: estimated 3563, ground truth 2990, associated 3015 (GT interpolated, gaps < 0.25s)
trajectory length (GT, associated part): 127.8 m, duration 150.7 s
estimated prism lever arm in body frame: [-0.210, -0.073, -0.103] m
ATE_RMSE_SE3 0.2203
ATE_RMSE_LEVER 0.0950
ATE max (lever-corrected) 0.2404
[demo] RESULT: PASS (eee_03, ATE RMSE 0.0950 m < 0.5 m over 127.8 m, 3563 poses; paper Table I: 0.22 m on eee_03)
```

Paper Table I (RMSE of ATE, m) for eee_03: R3LIVE 0.64, FAST-LIVO 0.26, SR-LIVO 0.22. Here SR-LIVO gives
0.220 m with the plain SE(3) alignment. For comparison, the FAST-LIVO replication on the same bag with the same
evaluation script gave 0.267 m (plain SE3) and 0.185 m (lever arm).

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ZikangYuan__sr_livo.git
cd ZikangYuan__sr_livo
docker build --progress=plain -t osrr/zikangyuan__sr_livo:demo .
mkdir -p ntu
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void --user $(id -u):$(id -g) -v $PWD/ntu:/data \
    osrr/zikangyuan__sr_livo:demo /catkin_ws/src/sr_livo/docker/fetch_ntu_viral.sh /data eee_03   # ~2 GB
docker run --rm --name osrr_srlivo --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e ROS_DOMAIN_ID=96 \
    --user $(id -u):$(id -g) -v $PWD/ntu:/data osrr/zikangyuan__sr_livo:demo
# outputs: ntu/out_eee_03/{srlivo/pose.txt, srlivo/rgb_map.pcd, gt.txt, ate.txt, srlivo.log}
```

## Limitations / notes

- One of the nine NTU-VIRAL sequences was run. The R3LIVE-dataset end-to-end drift (Table II) and the timing
  table (Table IV) were not reproduced. Real-time capability was checked only qualitatively: 1x playback on
  3 cores gave the same result as 0.5x.
- The paper does not say how it aligned the trajectories. Plain SE(3) Umeyama on positions (IMU vs. Leica prism)
  matches its number; the lever-arm variant is an extra diagnostic.
- `--user $(id -u):$(id -g)` is needed only so the non-root container user can write to the bind-mounted data
  folder. Alternatively, set `OUT` to a writable path.
- CPU only; SR-LIVO has no GPU code.

## Reviewer note (2026-12-15)
Success kept. The unmodified code ran the full NTU-VIRAL eee_03 sequence in real time on 3 CPUs, and its ATE (0.220 m, plain SE(3) alignment) equals the paper's Table I value (0.22 m). Only 1 of the 9 Table I sequences was run, and Table II (R3LIVE drift) and Table IV (timing) were not reproduced. The paper does not state its alignment method.
