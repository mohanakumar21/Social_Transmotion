import os
import sys

import numpy as np
import zarr

np.set_printoptions(precision=4, suppress=True, linewidth=160)

root = sys.argv[1]
HORIZON_FRAMES = [11, 24, 37, 50, 63]  # 0.44, 0.96, 1.48, 2.00, 2.52 s at 25 fps
HORIZON_SECONDS = np.array(HORIZON_FRAMES) / 25.0


def arr(split, name):
    return zarr.open_array(os.path.join(root, split + ".zarr", name), mode="r")


def load(split):
    pre = np.asarray(arr(split, "pre_trajectories_and_poses")[:], dtype=np.float64)  # [n, 25, 39]
    pos = np.asarray(arr(split, "pos_trajectories")[:], dtype=np.float64)            # [n, 126]
    head = np.stack([pre[:, :, 0], pre[:, :, 13]], axis=2)   # joint 0 (head) x and y, [n, 25, 2]
    fut = np.stack([pos[:, :63], pos[:, 63:]], axis=2)       # future x and y, [n, 63, 2]
    return head, fut


def aswaee(pred, true):
    err = np.sqrt(((pred - true) ** 2).sum(axis=2))                      # [n, 63]
    per_horizon = np.array([err[:, k - 1].mean() for k in HORIZON_FRAMES])
    return float((per_horizon / HORIZON_SECONDS).mean()), per_horizon


tv = "training_validation"
aug = np.asarray(arr(tv, "augmentation")[:])
fold = np.asarray(arr(tv, "fold")[:])
print("training_validation: samples per fold, split by augmentation 0 / 1 / 2")
for f in np.unique(fold):
    print("  fold", int(f), [int(((fold == f) & (aug == a)).sum()) for a in (0, 1, 2)])
print("first 12 augmentation values:", aug[:12], "| first 12 fold values:", fold[:12])

head, fut = load("test")
print()
print("test samples:", len(head))
print("head at the last observed frame, mean abs (x, y):", np.abs(head[:, 24]).mean(axis=0))
junction = np.sqrt(((fut[:, 0] - head[:, 24]) ** 2).sum(axis=1)).mean()
obs_step = np.sqrt((np.diff(head, axis=1) ** 2).sum(axis=2)).mean()
fut_step = np.sqrt((np.diff(fut, axis=1) ** 2).sum(axis=2)).mean()
print(f"head step per frame: observed {obs_step:.4f} m | future {fut_step:.4f} m | "
      f"gap between last observed and first future point {junction:.4f} m")
print("mean distance from the origin after 2.52 s:", round(float(np.sqrt((fut[:, 62] ** 2).sum(axis=1)).mean()), 3), "m")

still = np.repeat(head[:, 24:25, :], 63, axis=1)
score, per_h = aswaee(still, fut)
print()
print(f"stand still:     ASWAEE {score:.4f} m/s | error at the 5 horizons (m): {per_h}")

vel = (head[:, 24] - head[:, 19]) / 5.0
steps = np.arange(1, 64).reshape(1, 63, 1)
walk = head[:, 24:25, :] + vel[:, None, :] * steps
score, per_h = aswaee(walk, fut)
print(f"constant speed:  ASWAEE {score:.4f} m/s | error at the 5 horizons (m): {per_h}")