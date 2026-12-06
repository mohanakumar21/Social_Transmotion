import pickle
import numpy as np

with open("data/jta_all_visual_cues/cache/jta_val.pkl", "rb") as f:
    data = pickle.load(f)

agents = np.array([j.shape[0] for j, m in data])
joints_bytes = sum(j.nbytes for j, m in data)
mask_bytes = sum(m.nbytes for j, m in data)
j0, m0 = data[0]
print("scenes:", len(data), "| agents per scene: mean", round(float(agents.mean()), 1), "median", int(np.median(agents)))
print("joints array:", j0.shape, j0.dtype, "| mask array:", m0.shape, m0.dtype)
print(f"total joints {joints_bytes/1e9:.2f} GB + masks {mask_bytes/1e9:.2f} GB")

allj = np.concatenate([j for j, m in data[:200]], axis=0)
print("fraction of exactly-zero values per slot (0=traj, 1=3dbox, 2=2dbox, 3-24=3dpose, 25-46=2dpose):")
print(np.round((allj == 0).mean(axis=(0, 1, 3)), 2))
print("any NaN:", bool(np.isnan(allj).any()))
print("masks all ones:", all(bool((m == 1).all()) for j, m in data[:200]))
print("value range:", float(np.nanmin(allj)), float(np.nanmax(allj)))