# Global Robot Localization Using Particle Filtering and Visual Landmarks

**EEME E6911 – Probabilistic Robotics | Fall 2026**  
**Lab Group 4:** Ryan Chen, Jinglin Liao, Susan Zhang

## Overview

This project implements global robot localization using a custom Monte Carlo Localization (MCL) algorithm in ROS2 and Gazebo. A TurtleBot3 estimates its position and orientation without a known initial pose by combining wheel odometry with camera observations of five colored landmarks at known locations.

The project includes the complete localization pipeline: simulation, landmark perception, particle initialization, motion prediction, measurement updates, resampling, visualization, and performance evaluation.

## System Architecture

```mermaid
flowchart TD
    A[Gazebo / TurtleBot3] --> B[Wheel odometry]
    A --> C[Camera images]
    C --> D[Colored landmark detection]
    D --> E[Range and bearing estimation]
    F[Known landmark map] --> G[Particle filter]
    B --> G
    E --> G
    G --> H[Pose estimate and particle cloud]
    H --> I[RViz2 visualization]
    H --> J[Localization evaluator]
    A -->|Ground-truth pose| J
```

The landmark map provides global reference positions. Ground truth is used to evaluate localization accuracy, not to initialize or correct the particle filter.

## Running the Simulation

### 1. Build the workspace

Use the course-provided ROS2 environment with Gazebo, TurtleBot3, RViz2, and Python dependencies installed.

```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
git clone -b FinalProject https://github.com/20szha/EEMEE6911_ProbabilisticRoboticsLabs.git
cd ~/ros2_ws
colcon build --symlink-install
source install/setup.bash
```

If the repository is already cloned, switch to the `FinalProject` branch and rebuild instead. Source the workspace in each new terminal:

```bash
source ~/ros2_ws/install/setup.bash
```

### 2. Start Gazebo and landmark detection

Terminal 1:

```bash
ros2 launch prob_rob_labs turtlebot3_among_landmarks_launch.py
```

This launches the simulation environment and the landmark vision pipeline.

### 3. Start the particle filter

Terminal 2:

```bash
ros2 launch prob_rob_labs particle_filtering_launch.py
```

The launch file already contains the default configuration, including 5,000 particles, simulation time, and the Gaussian measurement model.

To use the empirical model instead, change only the likelihood model:

```bash
ros2 launch prob_rob_labs particle_filtering_launch.py likelihood_model:=empirical
```

Run only one particle filter instance at a time.

### 4. Visualize localization

Terminal 3:

```bash
rviz2 --ros-args -p use_sim_time:=true
```

Set the RViz2 fixed frame to `map` and add these displays:

| Display | Topic |
| --- | --- |
| PoseArray | `/particle_filter/particles` |
| MarkerArray | `/particle_filter/landmarks` |
| PoseWithCovariance | `/particle_filter/pose` |

### 5. Move the robot

Terminal 4:

```bash
ros2 run turtlebot3_teleop teleop_keyboard
```

Move and rotate the robot to observe landmarks and monitor the evolution of the particle cloud and estimated pose.

### 6. Evaluate localization (optional)

Terminal 5:

```bash
ros2 launch prob_rob_labs localization_evaluator_launch.py
```

The evaluator compares the estimated pose against simulation ground truth and saves results to `localization_error.csv` by default.

To plot localization errors in real time:

```bash
ros2 run rqt_plot rqt_plot /localization_error/position/data /localization_error/orientation/data
```

## Localization Algorithm

### 1. Landmark perception and map

The vision pipeline detects colored landmarks in camera images. Landmark identities associate observations with known positions in the map. The detected bounding boxes and camera intrinsics are used to estimate range and bearing, providing absolute positional information to complement relative wheel odometry.

### 2. Particle initialization

Each particle represents a possible robot pose `(x, y, theta)`. Particles are sampled uniformly across the configured map boundaries, excluding landmark collision regions. All particles start with equal weights.

```math
x_i\sim U(x_{\min},x_{\max}),\quad y_i\sim U(y_{\min},y_{\max}),\quad \theta_i\sim U(-\pi,\pi),\quad w_i=1/N
```

### 3. Motion prediction

The odometry-based motion model decomposes robot motion into an initial rotation, translation, and final rotation. Gaussian noise models motion uncertainty, and map constraints prevent invalid particle motion through landmarks.

```math
x_i^{\prime}=x_i+\hat{\delta}_{\mathrm{trans}}\cos(\theta_i+\hat{\delta}_{\mathrm{rot1}}),\quad

y_i^{\prime}=y_i+\hat{\delta}_{\mathrm{trans}}\sin(\theta_i+\hat{\delta}_{\mathrm{rot1}}),\quad

\theta_i^{\prime}=\mathrm{wrap}(\theta_i+\hat{\delta}_{\mathrm{rot1}}+\hat{\delta}_{\mathrm{rot2}})
```

### 4. Measurement update

For a known landmark at `(x_L, y_L)`, the expected range and bearing are calculated using each particle's predicted camera pose `(x_c, y_c, theta_c)`.

```math
\hat{r}_i=\sqrt{(x_L-x_{c,i})^2+(y_L-y_{c,i})^2},\quad

\hat{\phi}_i=\mathrm{wrap}(\mathrm{atan2}(y_L-y_{c,i},x_L-x_{c,i})-\theta_{c,i})
```

The observed measurements are compared with these predictions. Particles that better explain the observations receive higher likelihoods. Two measurement models are available:

- **Gaussian:** models range and bearing residuals using distance-dependent normal distributions.
- **Empirical:** evaluates residuals using probability density lookup tables generated from calibration data, with a Gaussian fallback outside the calibrated predicted-range interval.

```math
\begin{aligned}
L_{G,i} &= \frac{1}{2\pi\sigma_r\sigma_\phi}\exp\left[-\frac12\left(\frac{e_{r,i}^2}{\sigma_r^2}+\frac{e_{\phi,i}^2}{\sigma_\phi^2}\right)\right]\\
L_{E,i} &= p_r(e_{r,i}\mid\hat r_i)\,p_\phi(e_{\phi,i}\mid\hat r_i)
\end{aligned}
```

Both models include an outlier component. Particle weights are updated and normalized in log space for numerical stability.

```math
w_i'=\frac{w_i\,p(z_t\mid x_i)}{\sum_{j=1}^{N}w_j\,p(z_t\mid x_j)}
```

### 5. Resampling and pose estimation

Effective sample size (ESS) measures particle weight degeneracy.

```math
N_{eff}=\frac{1}{\sum_{i=1}^{N}w_i^2}
```

When ESS falls below half the particle count, systematic resampling is performed. Weights are reset uniformly, and small random perturbations maintain particle diversity.

The robot position is estimated using the weighted mean, while orientation is estimated using the weighted circular mean.

```math
\hat{x}=\sum_{i=1}^{N}w_i x_i,\quad

\hat{y}=\sum_{i=1}^{N}w_i y_i,\quad

\hat{\theta}=\mathrm{atan2}\left(\sum_{i=1}^{N}w_i\sin\theta_i,\sum_{i=1}^{N}w_i\cos\theta_i\right)
```

## Calibration and Performance Evaluation

Measurement calibration data characterize camera-based range and bearing errors at different distances. The empirical likelihood tables are built from these distributions.

| Range error distributions | Bearing error distributions |
| --- | --- |
| ![Range errors](data/calibration/results_all/range_error_histograms.png) | ![Bearing errors](data/calibration/results_all/bearing_error_histograms.png) |

| Empirical range likelihood | Empirical bearing likelihood |
| --- | --- |
| ![Range likelihood](data/calibration/empirical_lut_diagnostics/range_lut_heatmap.png) | ![Bearing likelihood](data/calibration/empirical_lut_diagnostics/bearing_lut_heatmap.png) |

Localization performance is evaluated against Gazebo ground truth using position and heading errors:

```math
e_{\mathrm{pos}}=\sqrt{(\hat{x}-x_{\mathrm{true}})^2+(\hat{y}-y_{\mathrm{true}})^2},\quad

e_\theta=\left|\mathrm{wrap}(\hat{\theta}-\theta_{\mathrm{true}})\right|
```

The evaluation framework supports comparisons of particle count, landmark availability, and measurement model, using localization accuracy, convergence behavior, ESS, and measurement update time. Configuration is provided in the launch files; no manual parameter changes are required for the default simulation.

## Key Files

| File or directory | Description |
| --- | --- |
| [`prob_rob_labs/launch/`](prob_rob_labs/launch/) | Simulation, vision, localization, and evaluation launch files |
| [`prob_rob_labs/config/`](prob_rob_labs/config/) | Landmark map and measurement model configuration |
| [`particle_filtering/`](prob_rob_labs/src/particle_filtering/) | Particle initialization, prediction, measurement update, resampling, and pose estimation |
| [`localization_evaluator/`](prob_rob_labs/src/localization_evaluator/) | Ground-truth comparison and performance logging |
| [`data/calibration/`](data/calibration/) | Measurement calibration data and diagnostic plots |

## References

- Thrun, Burgard, and Fox. *Probabilistic Robotics*. MIT Press, 2005.
- EEME E6911 Probabilistic Robotics course materials.
- [ROS2 Documentation](https://docs.ros.org/)
- [TurtleBot3 Documentation](https://emanual.robotis.com/docs/en/platform/turtlebot3/overview/)
