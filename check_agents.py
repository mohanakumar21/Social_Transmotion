import logging
import numpy as np
from dataset_jta import create_dataset

logger = logging.getLogger("check")
ds = create_dataset("jta_all_visual_cues", logger, split="train", track_size=21, track_cutoff=9)

n = np.array([len(people) for people in ds.datalist])
print("samples:", len(n))
print("agents per sample: min", n.min(), "| median", int(np.median(n)), "| p99", int(np.percentile(n, 99)), "| max", n.max())

F = 21
for name, q in [("median", 50), ("p90", 90), ("p99", 99), ("max", 100)]:
    N = int(np.percentile(n, q))
    gb = 4 * 4 * (N * F) ** 2 * 4 / 1e9  # batch 4, 4 heads, fp32 attention scores, one layer
    print(f"{name:>6}: N={N:4d} agents -> attention scores about {gb:.2f} GB per layer")