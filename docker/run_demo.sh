#!/bin/bash
# Headless SR-LIVO demo on an NTU-VIRAL sequence (LIO + VIO with sweep reconstruction, config/ntu.yaml).
# roscore (private port) -> livo_node -> rosbag play -> pose.txt (written by SR-LIVO) vs Leica GT (ATE).
# Env: SEQ (eee_03), DATA (/data), OUT (/data/out_<SEQ>), PLAY_RATE (1.0), MAX_SEC (0 = whole bag),
#      ATE_THRESH (0.5 m), MIN_LEN (20 m of ground-truth trajectory required for PASS), ROS_MASTER_URI (http://localhost:11396)
set -u
SEQ=${SEQ:-eee_03}; DATA=${DATA:-/data}; OUT=${OUT:-$DATA/out_$SEQ}
PLAY_RATE=${PLAY_RATE:-1.0}; MAX_SEC=${MAX_SEC:-0}; ATE_THRESH=${ATE_THRESH:-0.5}; MIN_LEN=${MIN_LEN:-20}
export ROS_MASTER_URI=${ROS_MASTER_URI:-http://localhost:11396}
export ROS_HOME=${ROS_HOME:-$OUT/ros_home}
PORT=${ROS_MASTER_URI##*:}
source /catkin_ws/devel/setup.bash
D=/catkin_ws/src/sr_livo/docker

BAG=$(find "$DATA" -name "${SEQ}*.bag" 2>/dev/null | head -1)
if [ -z "$BAG" ]; then
  "$D/fetch_ntu_viral.sh" "$DATA" "$SEQ" || { echo "[demo] RESULT: FAIL (download)"; exit 1; }
  BAG=$(find "$DATA" -name "${SEQ}*.bag" | head -1)
fi
echo "[demo] bag: $BAG"
mkdir -p "$OUT/srlivo" "$ROS_HOME"
rm -f "$OUT"/srlivo/*.txt "$OUT"/srlivo/*.pcd

# ground truth: Leica prism position
python3 "$D/extract_gt.py" "$BAG" "$OUT/gt.txt"

roscore -p "$PORT" > "$OUT/roscore.log" 2>&1 &
CPID=$!
for _ in $(seq 30); do rostopic list >/dev/null 2>&1 && break; sleep 1; done
rosparam set use_sim_time true

roslaunch --wait "$D/livo_ntu_headless.launch" output_path:="$OUT/srlivo" > "$OUT/srlivo.log" 2>&1 &
LPID=$!
sleep 5

DUR=""; [ "$MAX_SEC" != "0" ] && DUR="-u $MAX_SEC"
echo "[demo] rosbag play -r $PLAY_RATE $DUR"
T0=$(date +%s)
# shellcheck disable=SC2086
rosbag play --clock -q -r "$PLAY_RATE" $DUR "$BAG" \
  --topics /os1_cloud_node1/points /os1_cloud_node1/imu /left/image_raw
sleep 5
echo "[demo] playback finished in $(( $(date +%s) - T0 )) s"

kill -INT "$LPID" 2>/dev/null
for _ in $(seq 60); do kill -0 "$LPID" 2>/dev/null || break; sleep 1; done
kill -INT "$CPID" 2>/dev/null; wait "$CPID" 2>/dev/null

echo "[demo] srlivo log excerpt:"
grep -v -E "Failed to find match for field|^\s*$" "$OUT/srlivo.log" | tail -n 5
NPOSE=$(wc -l < "$OUT/srlivo/pose.txt" 2>/dev/null || echo 0)
echo "[demo] poses written to pose.txt: $NPOSE"
if [ -f "$OUT/srlivo/rgb_map.pcd" ]; then
  echo "[demo] colored map: $(grep -a -m1 '^POINTS' "$OUT/srlivo/rgb_map.pcd") ($(du -h "$OUT/srlivo/rgb_map.pcd" | cut -f1))"
fi
tail -n 1 "$OUT/srlivo/pose.txt" 2>/dev/null | awk '{printf "[demo] final position: %.3f %.3f %.3f\n", $2, $3, $4}'

python3 "$D/eval_ate.py" "$OUT/srlivo/pose.txt" "$OUT/gt.txt" | tee "$OUT/ate.txt"
ATE=$(awk '/ATE_RMSE_LEVER/{print $2}' "$OUT/ate.txt")
LEN=$(awk '/GT_LENGTH/{print $2}' "$OUT/ate.txt")
# PASS needs the ATE below the threshold over a real trajectory (>= MIN_LEN m of ground truth)
if [ -n "$ATE" ] && [ "$ATE" != "nan" ] && python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) and float(sys.argv[3]) >= float(sys.argv[4]) else 1)" "$ATE" "$ATE_THRESH" "${LEN:-0}" "$MIN_LEN"; then
  echo "[demo] RESULT: PASS ($SEQ, ATE RMSE ${ATE} m < ${ATE_THRESH} m over ${LEN} m, $NPOSE poses; paper Table I: 0.22 m on eee_03)"
else
  echo "[demo] RESULT: FAIL ($SEQ, ATE RMSE ${ATE:-nan} m over ${LEN:-0} m, threshold ${ATE_THRESH} m, $NPOSE poses)"; exit 1
fi
