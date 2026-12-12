#!/usr/bin/env bash
# Bag experiments while the robot moves, with the repository code as it is (no local changes).
# Each bag is played from 30 s to 180 s (robot starts moving at about 31-36 s in A, 41 s in B, 17 s in C).
# Run list per bag and seed (model label : particle count):
#   lab5-0f:50000   Lab5 covariance, no sigma floor          \
#   lab5-1f:50000   Lab5 covariance + floor 0.2 m / 0.05 rad  > measurement models, all at N=50000
#   emp-1f:50000    empirical LUT (the floor is only used     /
#                   beyond the LUT range, as in the repo code)
#   emp-1f:20000    \ particle count, empirical model only
#   emp-1f:5000     /  (with emp-1f:50000 above)
# Every run is started the same way:
#   1. start the particle filter and the error logger (they wait: no clock until the bag plays)
#   2. wait 8 s so both are ready
#   3. play the bag piece with its own clock
#   4. wait 2 s, stop both, print the result
# Usage (Gazebo closed, workspace sourced):   SEEDS=1 ./bag_runs.sh      (one seed per computer)
# Options:  RUNS="lab5-1f:50000 emp-1f:50000"   PIECES="A:30"   SECS=0 (to the end of the bag)   RATE=1
# Results:  experiments/results/testB/<bag><offset>_<label>_N<n>_Lall_s<seed>.csv
#           then:  python3 summarize.py experiments/results
# Re-running skips runs that already have a CSV, so an interrupted list can be resumed.

set -u
set -m                                       # every background program gets its own process group
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST

REPO=${REPO:-$HOME/ros2_ws/src/EEMEE6911_ProbabilisticRoboticsLabs}
BAG_DIR=${BAG_DIR:-$REPO/experiments/bags}
OUT=${OUT:-$REPO/experiments/results/testB}
LUT=${LUT:-$REPO/prob_rob_labs/config/empirical_lut.npz}
SEEDS=${SEEDS:-1 42 2026}
PIECES=${PIECES:-A:30 B:30 C:30}             # bag:start offset (s)
RUNS=${RUNS:-lab5-0f:50000 lab5-1f:50000 emp-1f:50000 emp-1f:20000 emp-1f:5000}
SECS=${SECS:-150}                            # seconds played from the offset (0 = to the end)
RATE=${RATE:-1}

model_args() {
  case $1 in
    lab5-0f) echo "-p likelihood_model:=gaussian -p sigma_range_floor:=0.0 -p sigma_bearing_floor:=0.0" ;;
    lab5-1f) echo "-p likelihood_model:=gaussian -p sigma_range_floor:=0.2 -p sigma_bearing_floor:=0.05" ;;
    emp-1f)  echo "-p likelihood_model:=empirical -p lut_file:=$LUT -p sigma_range_floor:=0.2 -p sigma_bearing_floor:=0.05" ;;
    *)       echo "unknown model label $1" >&2; exit 1 ;;
  esac
}
model_name() { case $1 in lab5*) echo gaussian ;; emp*) echo empirical ;; esac; }
bag_len() { case $1 in A) echo 349 ;; B) echo 303 ;; C) echo 335 ;; *) echo 340 ;; esac; }   # for the time estimate

stop() {   # Ctrl-C one process group, force after 10 s
  kill -INT -- "-$1" 2>/dev/null
  for _ in $(seq 20); do kill -0 -- "-$1" 2>/dev/null || return 0; sleep 0.5; done
  kill -KILL -- "-$1" 2>/dev/null
}

# ---- checks before starting ----
if pgrep -f "gz sim" > /dev/null; then echo "Gazebo is running: close it first."; exit 1; fi
others=$(ros2 node list 2>/dev/null | grep -v '^$')
if [ -n "$others" ]; then echo "Other ROS nodes are running, stop them first:"; echo "$others"; exit 1; fi
for p in $PIECES; do b=${p%%:*}; [ -d "$BAG_DIR/bag_$b" ] || { echo "missing $BAG_DIR/bag_$b"; exit 1; }; done
[ -f "$LUT" ] || { echo "missing $LUT"; exit 1; }
for run in $RUNS; do model_args "${run%%:*}" > /dev/null || exit 1; done
mkdir -p "$OUT"
trap 'echo; echo "stopped"; [ -n "${PF:-}" ] && stop $PF; [ -n "${EV:-}" ] && stop $EV; exit 130' INT TERM

nruns=$(echo $RUNS | wc -w); total=0; secs=0
for seed in $SEEDS; do for p in $PIECES; do
  b=${p%%:*}; off=${p##*:}; len=$(( $(bag_len $b) - off )); [ "$SECS" != 0 ] && [ "$SECS" -lt "$len" ] && len=$SECS
  total=$((total + nruns)); secs=$((secs + nruns * (len / RATE + 12)))
done; done
echo "$total runs, about $((secs / 60)) min"

k=0
for seed in $SEEDS; do
  for p in $PIECES; do
    bag=${p%%:*}; off=${p##*:}
    play="--clock --rate $RATE --start-offset $off"
    [ "$SECS" != 0 ] && play="$play --playback-duration $SECS"
    for run in $RUNS; do
      m=${run%%:*}; n=${run##*:}
      k=$((k + 1))
      csv="$OUT/${bag}${off}_${m}_N${n}_Lall_s${seed}.csv"
      if [ -s "$csv" ] && [ "$(wc -l < "$csv")" -gt 10 ]; then echo "[$k/$total] skip (done) $csv"; continue; fi
      echo "[$k/$total] bag $bag from ${off} s   $m   N=$n   seed $seed   $(date +%H:%M:%S)"

      ros2 run prob_rob_labs particle_filtering --ros-args -p use_sim_time:=true \
          -p particle_count:=$n -p random_seed:=$seed -p landmarks_used:=green,yellow,magenta,cyan \
          -p initialization_delay:=0.0 $(model_args $m) > "${csv%.csv}.pf.log" 2>&1 &
      PF=$!
      ros2 run prob_rob_labs localization_evaluator --ros-args -p use_sim_time:=true \
          -p estimate_topic:=/particle_filter/pose -p output_csv:="$csv" > "${csv%.csv}.eval.log" 2>&1 &
      EV=$!
      sleep 8
      ros2 bag play "$BAG_DIR/bag_$bag" $play > "${csv%.csv}.bag.log" 2>&1
      sleep 2
      stop $PF; stop $EV; wait $PF $EV 2>/dev/null; PF=; EV=

      rows=$(( $(wc -l < "$csv" 2>/dev/null || echo 1) - 1 ))
      [ "$rows" -gt 0 ] || { echo "        no data, see ${csv%.csv}.pf.log"; continue; }
      # final error, first time below 0.3 m / 10 deg (s after the piece starts), mean update time
      awk -F, 'NR>1 { if (conv=="" && $8<0.3 && $9<0.1745 && $9>-0.1745) conv=$1;
                      if ($10!="") {u+=$10; k++}; last=$8 }
               END { printf "        rows %d   final error %.2f m   first < 0.3 m at %s s   update %s ms\n",
                     NR-1, last, (conv==""?"never":conv), (k?sprintf("%.0f",u/k):"?") }' "$csv"
      grep -q "Likelihood model: $(model_name $m)" "${csv%.csv}.pf.log" \
          || echo "        WARNING: no 'Likelihood model: $(model_name $m)' in the PF log"
    done
  done
done
echo "done. Summary:  python3 $(dirname "$0")/summarize.py $(dirname "$OUT")"
