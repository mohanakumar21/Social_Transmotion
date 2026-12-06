
import pickle

import numpy as np

from dataset_jta_compact import KEEP_SLOTS, JtaCompactDataset, compact_path

with open("data/jta_all_visual_cues/cache/jta_val.pkl", "rb") as f:
    full = pickle.load(f)
with open(compact_path("val"), "rb") as f:
    comp = pickle.load(f)

assert len(full) == len(comp)
max_diff, nan_ok = 0.0, True
for (joints, mask), small in zip(full, comp):
    ref = joints[:, :, KEEP_SLOTS, :3]
    nan_ok &= bool((np.isnan(ref) == np.isnan(small)).all())
    d = np.abs(np.nan_to_num(ref) - np.nan_to_num(small.astype(np.float64)))
    max_diff = max(max_diff, float(d.max()))
print("scenes:", len(full), "| NaN positions identical:", nan_ok, "| max abs difference:", max_diff)

ds = JtaCompactDataset(split="val")
j, m = ds[0]
print("sample:", tuple(j.shape), j.dtype, tuple(m.shape), m.dtype)