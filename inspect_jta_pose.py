import pickle

import numpy as np

with open("data/jta_all_visual_cues/cache_compact/jta_val_compact.pkl", "rb") as f:
    scenes = pickle.load(f)  # list of [N, 21, 23, 3] arrays: slot 0 = trajectory, slots 1-22 = 3D pose joints

people = np.concatenate(scenes[:1500], axis=0)             # [M, 21, 23, 3]
pose = people[:, :, 1:, :].astype(np.float64)              # [M, 21, 22, 3]
pose = pose[~np.isnan(pose).any(axis=(1, 2, 3))]           # drop people with missing values
print("people used:", len(pose))

for a, name in enumerate("xyz"):
    v = pose[..., a]
    print(f"axis {name}: min {v.min():.2f}  max {v.max():.2f}  std {v.std():.3f}")

centered = pose - pose.mean(axis=2, keepdims=True)          # position relative to the body centre, per frame
spread = centered.std(axis=(0, 1, 2))
print("spread of the body around its centre (x, y, z):", np.round(spread, 3))
up = int(spread.argmax())
print("vertical axis (largest spread):", "xyz"[up])

height = centered[..., up].mean(axis=(0, 1))
order = np.argsort(-height)
print("joints from top to bottom (index:mean height):")
print("  ".join(f"{j}:{height[j]:.2f}" for j in order))

side = [a for a in range(3) if a != up]
reach = np.sqrt((centered[..., side] ** 2).sum(-1)).mean(axis=(0, 1))
print("sideways reach of each joint from the body axis:")
print(np.round(reach, 2))