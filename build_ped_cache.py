import os
import sys
import time

import numpy as np
import zarr

root = sys.argv[1]  # F:\IDP_da\pedestrians (1)
out_dir = os.path.join("data", "pedestrians_cache")
os.makedirs(out_dir, exist_ok=True)
BLOCK = 20000


def copy_array(split, name, out_name, dtype):
    src = zarr.open_array(os.path.join(root, split + ".zarr", name), mode="r")
    dst = np.lib.format.open_memmap(os.path.join(out_dir, out_name), mode="w+", dtype=dtype, shape=src.shape)
    for i in range(0, src.shape[0], BLOCK):
        dst[i:i + BLOCK] = src[i:i + BLOCK]
    dst.flush()
    del dst
    print(f"  {out_name}: shape {src.shape}", flush=True)


t0 = time.time()
for split, prefix in [("test", "test"), ("training_validation", "train")]:
    print(split, flush=True)
    copy_array(split, "pre_trajectories_and_poses", f"{prefix}_pre.npy", np.float32)
    copy_array(split, "pos_trajectories", f"{prefix}_fut.npy", np.float32)
    copy_array(split, "fold", f"{prefix}_fold.npy", np.int8)
    copy_array(split, "augmentation", f"{prefix}_aug.npy", np.int8)
print(f"done in {time.time() - t0:.0f}s")