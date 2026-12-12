#!/usr/bin/env bash
# Static global localization: 5 start points x 5 particle counts. The robot never moves.
# For each point: start Gazebo once, turn the robot to its heading, then for each particle count
# run the particle filter + error logger for SECS seconds (time 0 = filter start).
#
# Usage (Gazebo closed, workspace sourced):   ./static_grid.sh
# Options:  SEED=2 ./static_grid.sh     NS="5000 50000" ./static_grid.sh     SECS=60     VIEW=0 (no RViz)
#           POINTS="P1:-1.5:0:0"  (name:x:y:yaw_deg)
# Results:  experiments/results/testG/<point>_emp-1f_N<n>_Lall_s<seed>.csv    then:  python3 summarize.py <results>

set -u
set -m
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export TURTLEBOT3_MODEL=${TURTLEBOT3_MODEL:-waffle_pi}

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$HOME/ros2_ws/src/EEMEE6911_ProbabilisticRoboticsLabs}
OUT=${OUT:-$REPO/experiments/results/testG}
LUT=${LUT:-$REPO/prob_rob_labs/config/empirical_lut.npz}
RVIZ_CFG=${RVIZ_CFG:-$REPO/experiments/record_view.rviz}
SECS=${SECS:-15}
SEED=${SEED:-1}
VIEW=${VIEW:-1}
NS=${NS:-5000 10000 20000 30000 50000}
# name:x:y:yaw_deg    landmarks the PF can use (in view, 1-15 m, not red)
POINTS=${POINTS:-P1:-1.5:0:0 P2:-3:0:15 P3:0:-6:75 P4:0:3:-165 P5:2:0:180}
#   P1 cyan 1.5 m + green 11.2 m       P2 cyan 3.0 m + green 12.5 m      P3 cyan 6.0 m + green 13.9 m
#   P4 yellow 11.7 m + magenta 14.0 m  P5 cyan 2.0 m + yellow 14.4 m + magenta 14.4 m

GROUPS_=()
bg() { local log=$1; shift; "$@" > "$log" 2>&1 & GROUPS_+=($!); }    # start in its own process group
stop() {   # stop process groups: Ctrl-C, wait up to 10 s, then force
  local p
  for p in "$@"; do kill -INT -- "-$p" 2>/dev/null; done
  for _ in $(seq 20); do
    local alive=0; for p in "$@"; do kill -0 -- "-$p" 2>/dev/null && alive=1; done
    [ $alive = 0 ] && break; sleep 0.5
  done
  for p in "$@"; do kill -KILL -- "-$p" 2>/dev/null; done
}
wait_gt() {   # wait (max 120 s) until Gazebo publishes the true pose. The message type must be given:
             # without it, "ros2 topic echo" gives up at once if the topic does not exist yet.
  timeout 120 ros2 topic echo --once /tb3/ground_truth/pose geometry_msgs/msg/PoseStamped > /dev/null 2>&1
}
stop_sim() {
  stop "${GROUPS_[@]}"; GROUPS_=()
  pkill -KILL -f "gz sim" 2>/dev/null; sleep 2     # no Gazebo was running before this script started
}
trap 'echo; echo stopping; [ -n "${PF:-}" ] && stop $PF $EV; stop_sim; exit 130' INT TERM

if pgrep -f "gz sim" > /dev/null; then echo "Gazebo is running: close it first."; exit 1; fi
if [ -n "$(ros2 node list 2>/dev/null)" ]; then echo "Other ROS nodes are running:"; ros2 node list; exit 1; fi
mkdir -p "$OUT"
np=$(echo $POINTS | wc -w); nn=$(echo $NS | wc -w)
echo "$np points x $nn particle counts = $((np * nn)) runs, about $(( np * (40 + nn * (SECS + 8)) / 60 )) min"

for point in $POINTS; do
  IFS=: read -r name x y yaw <<< "$point"
  todo=""
  for n in $NS; do
    csv="$OUT/${name}_emp-1f_N${n}_Lall_s${SEED}.csv"
    [ -s "$csv" ] && [ "$(wc -l < "$csv")" -gt 10 ] || todo="$todo $n"
  done
  [ -z "$todo" ] && { echo "=== $name done already"; continue; }

  echo "=== $name  ($x, $y)  heading $yaw deg   $(date +%H:%M:%S)"
  bg "$OUT/${name}_s${SEED}.world.log" ros2 launch prob_rob_labs turtlebot3_world_launch.py \
      world:=landmarks.world x_pose:="$x" y_pose:="$y" cmd_noise:=0.005
  bg "$OUT/${name}_s${SEED}.vision.log" ros2 launch prob_rob_labs landmark_vision_launch.py
  bg /dev/null ros2 run tf2_ros static_transform_publisher --frame-id world --child-frame-id map
  if ! wait_gt; then
    echo "    Gazebo did not start, see $OUT/${name}_s${SEED}.world.log"; stop_sim; continue
  fi
  sleep 3
  python3 "$HERE/drive.py" turn "$yaw" | sed 's/^/    /'
  sleep 2
  [ "$VIEW" = 1 ] && bg /dev/null rviz2 -d "$RVIZ_CFG" --ros-args -p use_sim_time:=true

  for n in $todo; do
    csv="$OUT/${name}_emp-1f_N${n}_Lall_s${SEED}.csv"
    ros2 run prob_rob_labs particle_filtering --ros-args -p use_sim_time:=true \
        -p particle_count:=$n -p random_seed:=$SEED -p landmarks_used:=green,yellow,magenta,cyan \
        -p likelihood_model:=empirical -p lut_file:="$LUT" -p initialization_delay:=0.0 \
        > "${csv%.csv}.pf.log" 2>&1 &
    PF=$!
    ros2 run prob_rob_labs localization_evaluator --ros-args -p use_sim_time:=true \
        -p estimate_topic:=/particle_filter/pose -p output_csv:="$csv" > "${csv%.csv}.eval.log" 2>&1 &
    EV=$!
    sleep "$SECS"
    stop $PF $EV; wait $PF $EV 2>/dev/null; PF=
    # print: final error, first time the error got below 0.3 m / 10 deg, mean update time
    awk -F, -v n=$n 'NR>1 { if (conv=="" && $8<0.3 && ($9<0.1745 && $9>-0.1745)) conv=$1;
                            if ($10!="") {u+=$10; k++}; last=$8 }
         END { printf "    N=%-6s final error %5.2f m   first < 0.3 m at %s s   update %s ms\n",
               n, last, (conv==""?"never":conv), (k?sprintf("%.0f",u/k):"?") }' "$csv"
  done
  stop_sim
done
echo "done.  Summary:  python3 $HERE/summarize.py $(dirname "$OUT")"
