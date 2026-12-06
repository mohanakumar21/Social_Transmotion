import os
import sys

import numpy as np
import zarr

np.set_printoptions(precision=3, suppress=True, linewidth=160)

root = sys.argv[1]
split = sys.argv[2] if len(sys.argv) > 2 else "training_validation"
base = os.path.join(root, split + ".zarr")


def arr(name):
    return zarr.open_array(os.path.join(base, name), mode="r")


pre = arr("pre_trajectories_and_poses")
pos = arr("pos_trajectories")
n_total = pre.shape[0]
print("split:", split, "| samples:", n_total)

for name in ["augmentation", "fold", "move", "wait", "start", "stop"]:
    vals, counts = np.unique(np.asarray(arr(name)[:]), return_counts=True)
    if len(vals) <= 20:
        print(f"{name}: {dict(zip(vals.tolist(), counts.tolist()))}")
    else:
        print(f"{name}: {len(vals)} distinct values, min {vals.min()}, max {vals.max()}")

for start in [0, n_total // 2]:
    sl = slice(start, start + 3000)
    p = np.asarray(pre[sl], dtype=np.float64)  # [n, 25, 39]
    f = np.asarray(pos[sl], dtype=np.float64)  # [n, 126]
    x, y, z = p[:, :, 0:13], p[:, :, 13:26], p[:, :, 26:39]

    print()
    print(f"--- samples {sl.start}..{sl.stop - 1} ---")
    print("NaN in observed:", int(np.isnan(p).sum()), "| NaN in future:", int(np.isnan(f).sum()))
    for nm, a in [("x", x), ("y", y), ("z", z)]:
        print(f"{nm}: min {np.nanmin(a):.2f}  max {np.nanmax(a):.2f}  mean {np.nanmean(a):.2f}")
    print("spread of the 13 joints at t=0 (std): x", round(float(np.nanmean(np.nanstd(x[:, 0, :], axis=1))), 3),
          "| z", round(float(np.nanmean(np.nanstd(z[:, 0, :], axis=1))), 3))
    print("sample 0, t=0, rows = x, y, z of the 13 joints:")
    print(p[0, 0, :].reshape(3, 13))

    layouts = {"A: 63 x values then 63 y values": (f[:, :63], f[:, 63:]),
               "B: x and y interleaved": (f[:, 0::2], f[:, 1::2])}
    best, best_s = None, None
    for lname, (fx, fy) in layouts.items():
        s = float(np.nanmean(np.abs(np.diff(fx, axis=1))) + np.nanmean(np.abs(np.diff(fy, axis=1))))
        print(f"layout {lname}: mean jump between consecutive future values = {s:.4f}")
        if best_s is None or s < best_s:
            best, best_s = lname, s
    print("smoother layout (probably the right one):", best)
    fx, fy = layouts[best]

    d_joint = np.sqrt((x[:, 24, :] - fx[:, 0:1]) ** 2 + (y[:, 24, :] - fy[:, 0:1]) ** 2)
    print("distance from each joint (last observed frame) to the first future point:")
    print(np.nanmean(d_joint, axis=0))
    mx, my = np.nanmean(x, axis=2), np.nanmean(y, axis=2)  # mean of all joints, [n, 25]
    d_mean = np.sqrt((mx[:, 24] - fx[:, 0]) ** 2 + (my[:, 24] - fy[:, 0]) ** 2)
    print("distance from the mean of all joints:", round(float(np.nanmean(d_mean)), 4))
    step_fut = np.sqrt(np.diff(fx, axis=1) ** 2 + np.diff(fy, axis=1) ** 2)
    step_obs = np.sqrt(np.diff(mx, axis=1) ** 2 + np.diff(my, axis=1) ** 2)
    print("typical step between consecutive frames: future", round(float(np.nanmean(step_fut)), 4),
          "| observed (mean of joints)", round(float(np.nanmean(step_obs)), 4))