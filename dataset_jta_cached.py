import os
import pickle
import time

import dataset_jta
from dataset_jta import (batch_process_coords, collate_batch,  # re-exported for train/evaluate
                         create_dataset, get_datasets)
from utils.data import load_data_jta_all_visual_cues as _original_loader

CACHE_DIR = os.path.join("data", "jta_all_visual_cues", "cache")


def _cached_loader(split):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"jta_{split}.pkl")

    if os.path.exists(path):
        t = time.time()
        with open(path, "rb") as f:
            data = pickle.load(f)
        print(f"[cache] loaded '{split}' from {path} in {time.time() - t:.1f}s")
        return data

    t = time.time()
    data = list(_original_loader(split=split))
    print(f"[cache] parsed '{split}' in {time.time() - t:.1f}s, saving to {path}")
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return data


# dataset_jta looks this name up at call time, so replacing it here is enough
dataset_jta.load_data_jta_all_visual_cues = _cached_loader