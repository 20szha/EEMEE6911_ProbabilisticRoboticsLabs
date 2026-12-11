
import sys
import pandas as pd
import numpy as np

filename = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "cyan_01.csv"
)

TARGET = 500

df = pd.read_csv(filename)

# Keep valid calibration observations
df = df[
    (df["true_range"] >= 1.0)
    & (df["true_range"] <= 9.0)
    & (df["sync_dt"] <= 0.02)
].copy()

edges = np.arange(1.0, 10.0, 1.0)

counts, _ = np.histogram(
    df["true_range"],
    bins=edges
)

print("\nCALIBRATION PROGRESS")
print("=" * 55)

for i, count in enumerate(counts):

    progress = min(count / TARGET, 1.0)
    filled = int(progress * 20)

    bar = "#" * filled + "-" * (20 - filled)

    status = "OK" if count >= TARGET else "MORE"

    print(
        f"{edges[i]:.0f}-{edges[i+1]:.0f} m  "
        f"[{bar}] "
        f"{count:5d}/{TARGET}  {status}"
    )

print("=" * 55)
print(f"Total valid samples: {len(df)}")

if len(df) > 0:
    print(
        f"Maximum sync error: "
        f"{df['sync_dt'].max() * 1000:.2f} ms"
    )

    print("\nSamples by landmark:")
    print(df.groupby("color").size())

    print("\nSamples by bearing (degrees):")

    angles = np.degrees(df["true_bearing"])

    bearing_counts, bearing_edges = np.histogram(
        angles,
        bins=[-180, -20, -10, 0, 10, 20, 180]
    )

    for i, count in enumerate(bearing_counts):
        print(
            f"{bearing_edges[i]:4.0f} to "
            f"{bearing_edges[i+1]:4.0f}: {count}"
        )
