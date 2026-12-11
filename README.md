# Global Robot Localization Using Particle Filtering and Visual Landmarks

**EEME E6911 – Probabilistic Robotics | Fall 2026**  
**Lab Group 4:** Ryan Chen, Jinglin Liao, Susan Zhang

## 1. Overview

This project implements Monte Carlo Localization (MCL) for a TurtleBot3 in ROS2 and Gazebo. The robot estimates its global position and orientation without a known initial pose by combining wheel odometry with camera-based observations of five colored landmarks.

- Uniform particle initialization and odometry-based motion prediction.
- Landmark range and bearing estimation.
- Gaussian and empirical measurement likelihood models.
- Weight normalization, systematic resampling, and particle jitter.
- RViz2 visualization and localization performance evaluation.

## 2. Running the Simulation

### Requirements

ROS2, Gazebo, TurtleBot3 simulation packages, RViz2, Python 3, NumPy, and the course-provided ROS2 environment.

### Build the workspace

```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
git clone -b FinalProject https://github.com/20szha/EEMEE6911_ProbabilisticRoboticsLabs.git
cd ~/ros2_ws
colcon build --symlink-install
source install/setup.bash
```

If the repository already exists in the workspace, switch to `FinalProject` instead of cloning a second copy. Source the workspace in every new terminal:

```bash
source ~/ros2_ws/install/setup.bash
```

### Terminal 1: Start Gazebo and landmark detection

```bash
ros2 launch prob_rob_labs turtlebot3_among_landmarks_launch.py
```

### Terminal 2: Start the particle filter

**Gaussian model:**

```bash
ros2 launch prob_rob_labs particle_filtering_launch.py \
    likelihood_model:=gaussian \
    particle_count:=5000 \
    use_sim_time:=true
```

**Empirical model (alternative):**

```bash
ros2 launch prob_rob_labs particle_filtering_launch.py \
    likelihood_model:=empirical \
    lut_file:=config/empirical_lut.npz \
    particle_count:=5000 \
    use_sim_time:=true
```

Run only one particle filter at a time.

### Terminal 3: Visualize in RViz2

```bash
rviz2 --ros-args -p use_sim_time:=true
```

Set **Fixed Frame** to `map` and add these displays:

| Display | Topic |
| --- | --- |
| PoseArray | `/particle_filter/particles` |
| MarkerArray | `/particle_filter/landmarks` |
| PoseWithCovariance | `/particle_filter/pose` |

### Terminal 4: Control the robot

```bash
ros2 run turtlebot3_teleop teleop_keyboard
```

Move and rotate the robot in the simulation to observe different landmarks and monitor particle convergence.

### Terminal 5: Record localization performance (optional)

```bash
ros2 launch prob_rob_labs localization_evaluator_launch.py \
    estimate_topic:=/particle_filter/pose \
    output_csv:=localization_error.csv
```

Plot localization errors:

```bash
ros2 run rqt_plot rqt_plot \
    /localization_error/position/data \
    /localization_error/orientation/data
```

### Other configurations

Use fewer particles and selected landmarks:

```bash
ros2 launch prob_rob_labs particle_filtering_launch.py \
    particle_count:=1000 \
    landmarks_used:=cyan,red \
    likelihood_model:=gaussian
```

Visualize initialization without running the filter updates:

```bash
ros2 launch prob_rob_labs particle_filtering_launch.py \
    initialization_only:=true \
    use_sim_time:=false
```

## 3. Particle Filter Algorithm

### 3.1 Initialization

Each particle represents a possible robot pose. Positions and headings are sampled uniformly within the configured map boundaries, excluding landmark collision regions.

```math
\begin{aligned}
x_i &\sim U(x_{\min},x_{\max}),\\
y_i &\sim U(y_{\min},y_{\max}),\\
\theta_i &\sim U(-\pi,\pi),\\
w_i &= \frac{1}{N}.
\end{aligned}
```

### 3.2 Motion model

Odometry motion is decomposed into an initial rotation, translation, and final rotation. Gaussian noise is added to the motion components before propagating each particle.

```math
\begin{aligned}
x_i' &= x_i+\hat\delta_{\mathrm{trans}}\cos(\theta_i+\hat\delta_{\mathrm{rot1}}),\\
y_i' &= y_i+\hat\delta_{\mathrm{trans}}\sin(\theta_i+\hat\delta_{\mathrm{rot1}}),\\
\theta_i' &= \operatorname{wrap}(\theta_i+\hat\delta_{\mathrm{rot1}}+\hat\delta_{\mathrm{rot2}}).
\end{aligned}
```

### 3.3 Landmark measurement model

Range and bearing are estimated from landmark image features and camera intrinsics. For a landmark at `(x_L, y_L)` and a particle's predicted camera pose `(x_c, y_c, theta_c)`, the predicted measurements are:

```math
\begin{aligned}
\hat r_i &= \sqrt{(x_L-x_{c,i})^2+(y_L-y_{c,i})^2},\\
\hat\phi_i &= \operatorname{wrap}\big(\operatorname{atan2}(y_L-y_{c,i},x_L-x_{c,i})-\theta_{c,i}\big).
\end{aligned}
```

The residuals compare the observed and predicted measurements:

```math
\begin{aligned}
e_{r,i} &= r-\hat r_i,\\
e_{\phi,i} &= \operatorname{wrap}(\phi-\hat\phi_i).
\end{aligned}
```

### 3.4 Gaussian likelihood

The Gaussian model approximates the range and bearing errors as independent normal distributions. Measurement noise depends on distance, with variance floors to limit overconfidence.

```math
L_i=\frac{1}{2\pi\sigma_r\sigma_\phi}\exp\left[-\frac12\left(\frac{e_{r,i}^2}{\sigma_r^2}+\frac{e_{\phi,i}^2}{\sigma_\phi^2}\right)\right]
```

The following histograms show the collected measurement error distributions across distance bins.

| Range errors | Bearing errors |
| --- | --- |
| ![Range error histograms](data/calibration/results_all/range_error_histograms.png) | ![Bearing error histograms](data/calibration/results_all/bearing_error_histograms.png) |

### 3.5 Empirical likelihood

The empirical model uses probability density lookup tables generated from calibration measurements. The tables are conditioned on predicted landmark range rather than assuming a Gaussian distribution for the residuals.

```math
L_i=p_r(e_{r,i}\mid\hat r_i)\,p_\phi(e_{\phi,i}\mid\hat r_i)
```

The lookup tables are stored in `empirical_lut.npz` and cover calibrated distance bins from 1 to 9 meters. The Gaussian model is used outside the calibrated range. An outlier mixture reduces sensitivity to inconsistent observations.

| Empirical range likelihood | Empirical bearing likelihood |
| --- | --- |
| ![Range likelihood heatmap](data/calibration/empirical_lut_diagnostics/range_lut_heatmap.png) | ![Bearing likelihood heatmap](data/calibration/empirical_lut_diagnostics/bearing_lut_heatmap.png) |

### 3.6 Weight update and resampling

Particle weights are updated using the observation likelihood and normalized. The implementation uses log-space calculations for numerical stability.

```math
w_i'=\frac{w_i\,p(z_t\mid x_i)}{\sum_{j=1}^{N}w_j\,p(z_t\mid x_j)}
```

Effective sample size (ESS) measures weight degeneracy:

```math
N_{\mathrm{eff}}=\frac{1}{\sum_{i=1}^{N}w_i^2}
```

When ESS falls below half the particle count, systematic resampling is performed. Weights are reset to `1/N`, and small random perturbations maintain particle diversity.

### 3.7 Pose estimation

Position is estimated using the weighted mean and heading using the weighted circular mean.

```math
\begin{aligned}
\hat x &= \sum_{i=1}^{N} w_ix_i,\\
\hat y &= \sum_{i=1}^{N} w_iy_i,\\
\hat\theta &= \operatorname{atan2}\left(\sum_{i=1}^{N}w_i\sin\theta_i,\sum_{i=1}^{N}w_i\cos\theta_i\right).
\end{aligned}
```

## 4. Configuration

| Parameter | Default | Description |
| --- | --- | --- |
| `particle_count` | `5000` | Number of particles |
| `likelihood_model` | `gaussian` | Gaussian or empirical likelihood |
| `lut_file` | `config/empirical_lut.npz` | Empirical lookup table |
| `landmarks_used` | `all` | Landmark colors to use |
| `random_seed` | `2026` | Random seed |
| `publish_rate` | `2.0` | Visualization rate (Hz) |
| `min_update_interval` | `0.2` | Minimum measurement update interval (s) |
| `sigma_range_floor` | `0.2` | Gaussian range standard deviation floor (m) |
| `sigma_bearing_floor` | `0.05` | Gaussian bearing standard deviation floor (rad) |
| `jitter_xy` | `0.03` | Position jitter (m) |
| `jitter_yaw` | `0.01` | Heading jitter (rad) |

## 5. Performance Evaluation

Ground-truth poses from Gazebo are used for evaluation rather than particle filter updates.

```math
\begin{aligned}
e_{\mathrm{pos}} &= \sqrt{(\hat x-x_{\mathrm{true}})^2+(\hat y-y_{\mathrm{true}})^2},\\
e_\theta &= \left|\operatorname{wrap}(\hat\theta-\theta_{\mathrm{true}})\right|.
\end{aligned}
```

The evaluator records localization errors, effective sample size, and measurement update time. Experiments compare Gaussian and empirical likelihood models, particle counts, and landmark availability.

## 6. Key Source Files

| File | Purpose |
| --- | --- |
| [`particle_filtering.py`](prob_rob_labs/src/particle_filtering/particle_filtering.py) | Particle filter implementation |
| [`measurement.py`](prob_rob_labs/src/particle_filtering/measurement.py) | Landmark measurements and residuals |
| [`likelihood.py`](prob_rob_labs/src/particle_filtering/likelihood.py) | Gaussian and empirical likelihoods |
| [`particle_filtering_launch.py`](prob_rob_labs/launch/particle_filtering_launch.py) | Simulation filter configuration |
| [`localization_evaluator.py`](prob_rob_labs/src/localization_evaluator/localization_evaluator.py) | Localization performance evaluation |
| [`data/calibration/`](data/calibration/) | Calibration measurements, analysis, and LUT diagnostics |

## 7. References

- Thrun, Burgard, and Fox. *Probabilistic Robotics*. MIT Press, 2005.
- EEME E6911 course materials.
- [ROS2 Documentation](https://docs.ros.org/)
- [TurtleBot3 Documentation](https://emanual.robotis.com/docs/en/platform/turtlebot3/overview/)
