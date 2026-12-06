import logging
import time

import dataset_jta_cached  # noqa: F401  (installs the cached loader)
from dataset_jta import create_dataset

logger = logging.getLogger("cache")
for split in ["val", "test", "train"]:
    t = time.time()
    create_dataset("jta_all_visual_cues", logger, split=split, track_size=21, track_cutoff=9)
    print(split, "ready in", round(time.time() - t), "s")