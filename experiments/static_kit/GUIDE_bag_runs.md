# bag_runs.sh: measurement models and particle count (bags A/B/C, 30–180 s)

## 1. What runs

All runs use the repository code as it is. Each bag is played from 30 s to 180 s (150 s).

| Label | Measurement model | N |
|---|---|---|
| `lab5-0f` | Lab5 covariance (Gaussian), no sigma floor | 50000 |
| `lab5-1f` | Lab5 covariance + floor 0.2 m / 0.05 rad | 50000 |
| `emp-1f` | Empirical LUT (floor only beyond the LUT range, as in the repo) | 50000 |
| `emp-1f` | Empirical LUT | 20000 |
| `emp-1f` | Empirical LUT | 5000 |

- **Model comparison:** the three models at N = 50000.
- **Particle count:** the empirical model at 5000 / 20000 / 50000.
- **One seed per computer.** Each computer runs all 15 runs (3 bags × 5 settings) for its seed. This pairs the models on the same bag, seed and CPU, so update times are comparable too.

## 2. Time

Each computer runs 15 runs × (150 s + 12 s overhead), about **40 min**. The three computers run in parallel, so the whole experiment takes **about 45–50 min** including setup.

## 3. Setup (on every computer)

1. Get the same code on all three computers. All three must print the same commit, and `git status` must show no modified files under `prob_rob_labs/src/`.

```bash
cd ~/ros2_ws/src/EEMEE6911_ProbabilisticRoboticsLabs && git pull origin FinalProject && git log --oneline -1 && git status --short
```

2. Build and source:

```bash
cd ~/ros2_ws && colcon build --symlink-install --packages-select prob_rob_labs && source install/setup.bash
```

3. Close Gazebo and RViz. Then check that `ros2 node list` prints nothing.

If the repository is not at `~/ros2_ws/src/EEMEE6911_ProbabilisticRoboticsLabs`, put `REPO=<path>` in front of the run command.

## 4. Run

Run from `experiments/static_kit/`, with one command per computer.

Computer 1:

```bash
SEEDS=1 ./bag_runs.sh
```

Computer 2:

```bash
SEEDS=42 ./bag_runs.sh
```

Computer 3:

```bash
SEEDS=2026 ./bag_runs.sh
```

- **Start:** the script first prints `15 runs, about 40 min`.
- **After each run:** it prints the final error, the first time the error dropped below 0.3 m, and the mean update time.
- **Warnings:** a `WARNING: no 'Likelihood model: …'` line means the filter did not run with the intended model. Check that run's `.pf.log`.
- **Interrupting:** Ctrl-C is safe. Running the same command again skips the finished runs.
- **During the runs:** keep the computer otherwise idle.
- **Results:** each run writes `experiments/results/testB/<bag>30_<label>_N<n>_Lall_s<seed>.csv`.
- **Summary:** when all three computers are done, collect the CSVs on one computer and run:

```bash
python3 summarize.py ~/ros2_ws/src/EEMEE6911_ProbabilisticRoboticsLabs/experiments/results
```
