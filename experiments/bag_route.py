# Visualize the route of a bag and how many landmarks the robot sees

import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


LANDMARKS = {
    'red': (8.5, -5.0),
    'green': (8.5, 5.0),
    'yellow': (-11.5, 5.0),
    'magenta': (-11.5, -5.0),
    'cyan': (0.0, 0.0),
}

# color for 0, 1, 2, 3, 4, 5 landmarks in view
COUNT_COLORS = ['lightgrey', '#fec44f', '#fe9929', '#cc4c02', '#662506']

SEEN_TIME = 0.2   # a landmark counts for 0.2 s once detected
MIN_POINTS = 2    # a detection needs at least 2 corners
CIRCLE = 1.0      # radius of restriction


if len(sys.argv) < 2:
    print('Usage: python3 bag_route.py <bag_folder>')
    sys.exit(1)

bag_folder = sys.argv[1].rstrip('/')
bag_name = bag_folder.split('/')[-1]

reader = rosbag2_py.SequentialReader()
reader.open(rosbag2_py.StorageOptions(uri=bag_folder, storage_id='mcap'),
            rosbag2_py.ConverterOptions('cdr', 'cdr'))

topic_types = {}
for topic_info in reader.get_all_topics_and_types():
    topic_types[topic_info.name] = topic_info.type


# read bag
last_seen = {}   # last time this color landmark was detected
times = []
xs = []
ys = []
counts = []      # landmarks number in view

total_frames = {}   # number of corner messages of each color
seen_frames = {}    # number of those messages that were a detection
for color in LANDMARKS:
    total_frames[color] = 0
    seen_frames[color] = 0

while reader.has_next():
    topic, data, t_ns = reader.read_next()
    t = t_ns / 1e9

    if topic == '/tb3/ground_truth/pose':
        msg = deserialize_message(data, get_message(topic_types[topic]))
        # count landmarks that were detected in the last SEEN_TIME seconds
        count = 0
        for color in last_seen:
            if t - last_seen[color] <= SEEN_TIME:
                count = count + 1
        times.append(t)
        xs.append(msg.pose.position.x)
        ys.append(msg.pose.position.y)
        counts.append(count)

    elif topic.startswith('/vision_') and topic.endswith('/corners'):
        msg = deserialize_message(data, get_message(topic_types[topic]))
        color = topic.split('/')[1].replace('vision_', '')   # '/vision_red/corners' -> 'red'
        if color in total_frames:
            total_frames[color] = total_frames[color] + 1
        if len(msg.points) >= MIN_POINTS:
            last_seen[color] = t
            if color in seen_frames:
                seen_frames[color] = seen_frames[color] + 1

if len(times) < 2:
    print('No /tb3/ground_truth/pose messages in this bag')
    sys.exit(1)

times = np.array(times)
xs = np.array(xs)
ys = np.array(ys)
counts = np.array(counts)

#-------------------------------------
duration = times[-1] - times[0]
path_length = np.sum(np.sqrt(np.diff(xs) ** 2 + np.diff(ys) ** 2))
dt = np.diff(times, append=times[-1])

print(f'{bag_name}: {duration:.0f} s, path {path_length:.1f} m, start ({xs[0]:.2f}, {ys[0]:.2f})')
print('Share of time with N landmarks in view:')
for n in range(6):
    percent = 100 * np.sum(dt[counts == n]) / duration
    print(f'  {n} landmarks: {percent:5.1f} %')

# longest time with no landmark in view
longest = 0.0
current = 0.0
for i in range(len(counts)):
    if counts[i] == 0:
        current = current + dt[i]
    else:
        current = 0.0
    if current > longest:
        longest = current
print(f'Longest time with no landmark in view: {longest:.0f} s')

# for each landmark: how often it was detected, and closest distance
print('Landmark   detected (share of frames)   closest approach')
ranking = []
for color in LANDMARKS:
    lx, ly = LANDMARKS[color]
    closest = np.min(np.sqrt((xs - lx) ** 2 + (ys - ly) ** 2))
    if total_frames[color] > 0:
        share = 100 * seen_frames[color] / total_frames[color]
    else:
        share = 0.0
    print(f'  {color:8s} {share:6.1f} %                    {closest:.2f} m')
    ranking.append((share, color))

# landmarks seen most often
ranking.sort(reverse=True)
best = ranking[0][1]
second = ranking[1][1]
letter = bag_name[-1]   # 'bag_A' -> 'A'
print(f'For run_experiments.sh: TWO_{letter}={best},{second}  ONE_{letter}={best}')


fig, ax = plt.subplots(figsize=(9, 6))

for n in range(6):
    mask = counts == n
    if np.any(mask):
        ax.scatter(xs[mask], ys[mask], s=3, color=COUNT_COLORS[n], label=f'{n} in view')

for color in LANDMARKS:
    lx, ly = LANDMARKS[color]
    ax.plot(lx, ly, 'o', color=color, markersize=10, markeredgecolor='black')
    circle = plt.Circle((lx, ly), CIRCLE, fill=False, linestyle='--', color=color, linewidth=1)
    ax.add_patch(circle)

ax.plot(xs[0], ys[0], 'k^', markersize=10)
ax.text(xs[0], ys[0], '  start')
ax.plot(xs[-1], ys[-1], 'ks', markersize=8)
ax.text(xs[-1], ys[-1], '  end')

ax.set_aspect('equal')
ax.set_xlim(min(-14, xs.min() - 1), max(11, xs.max() + 1))
ax.set_ylim(min(-11, ys.min() - 1), max(11, ys.max() + 1))
ax.grid(alpha=0.3)
ax.set_xlabel('x (m)')
ax.set_ylabel('y (m)')
ax.set_title(f'{bag_name}: {duration:.0f} s, {path_length:.0f} m (dashed circles: {CIRCLE:.0f} m)')
ax.legend(loc='upper center', ncol=6, fontsize=8, markerscale=4)

out_file = bag_folder + '_route.png'
fig.savefig(out_file, dpi=130, bbox_inches='tight')
print(f'Saved {out_file}')
