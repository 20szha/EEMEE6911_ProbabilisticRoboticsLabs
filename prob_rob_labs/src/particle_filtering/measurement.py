
import numpy as np

CAMERA_X = 0.073
CAMERA_Y = -0.011
CAMERA_YAW = 0.0

EDGE_MARGIN = 2

def wrap_angle(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


# Observed landmark measurement
def measure_landmark(msg, camera_info, landmark,
                     reject_edge=True):

    # Check whether measurement data is available
    if camera_info is None or msg is None or not msg.points:
        return None

    # Extract camera intrinsic parameters
    fx = camera_info.p[0]
    fy = camera_info.p[5]
    cx = camera_info.p[2]

    # Physical landmark height
    height = landmark['dimensions']['height']

    # Validate camera parameters
    if not np.all(np.isfinite([fx, fy, cx, height])):
        return None

    if fx <= 0 or fy <= 0 or height <= 0:
        return None

    # Convert detected corners into a NumPy array
    points = np.array(
        [(p.x, p.y) for p in msg.points],
        dtype=float
    )

    if not np.all(np.isfinite(points)):
        return None

    # Calculate landmark bounding box
    u_min, v_min = points.min(axis=0)
    u_max, v_max = points.max(axis=0)

    # Calculate landmark height in pixels
    pixel_height = v_max - v_min

    if pixel_height <= 0:
        return None

    # Reject landmarks close to horizontal image edges
    if reject_edge:

        width = camera_info.width

        if (width <= 0
                or u_min <= EDGE_MARGIN
                or u_max >= width - EDGE_MARGIN):
            return None

    # Calculate horizontal center
    u_center = (u_min + u_max) / 2.0

    # Calculate bearing relative to the camera
    # Positive bearing: landmark on the left
    # Negative bearing: landmark on the right
    bearing = np.arctan2(cx - u_center, fx)

    # Calculate horizontal distance to the landmark
    distance = (
        fy * height /
        (pixel_height * np.cos(bearing))
    )

    # Validate calculated distance
    if not np.isfinite(distance) or distance <= 0:
        return None

    return np.array(
        [distance, bearing],
        dtype=float
    )


# Predicted landmark measurement
def predict_measurement(
        poses,
        landmark,
        camera_x=CAMERA_X,
        camera_y=CAMERA_Y,
        camera_yaw=CAMERA_YAW):

    poses = np.asarray(poses, dtype=float)

    # Validate input shape
    if poses.ndim == 0 or poses.shape[-1] != 3:
        raise ValueError(
            'poses must have shape (..., 3)'
        )

    # Extract robot body poses
    x, y, yaw = np.moveaxis(poses, -1, 0)

    c = np.cos(yaw)
    s = np.sin(yaw)

    # Transform robot body pose into camera pose
    xc = x + camera_x * c - camera_y * s
    yc = y + camera_x * s + camera_y * c
    yawc = yaw + camera_yaw

    # Extract landmark position in the map frame
    landmark_x = landmark['position']['x']
    landmark_y = landmark['position']['y']

    # Relative landmark position
    dx = landmark_x - xc
    dy = landmark_y - yc

    # Predict distance
    distance = np.hypot(dx, dy)

    # Predict bearing relative to camera orientation
    bearing = wrap_angle(
        np.arctan2(dy, dx) - yawc
    )

    # Bearing is undefined if the camera and landmark
    # have the same horizontal position
    bearing = np.where(
        distance <= 1e-9,
        np.nan,
        bearing
    )

    # Combine range and bearing
    return np.stack(
        (distance, bearing),
        axis=-1
    )


# Measurement residual
def measurement_residual(observation, prediction):

    observation = np.asarray(observation, dtype=float)
    prediction = np.asarray(prediction, dtype=float)

    # Calculate residuals using NumPy broadcasting
    error = observation - prediction

    # Normalize angular residual
    error[..., 1] = wrap_angle(error[..., 1])

    return error