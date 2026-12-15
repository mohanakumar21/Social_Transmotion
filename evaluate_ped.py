import argparse
import logging

import numpy as np
import torch

from dataset_ped import HORIZON_SECONDS, OBS, AswaeeMeter, PedLoader
from model_pooled import create_model

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--modality", choices=["traj+3dpose", "traj"], default="traj+3dpose")
p.add_argument("--split", choices=["test", "val"], default="test",
               help="val = the held-out validation fold (fold 1, augmentation 0). Use test only for the final model.")
args = p.parse_args()

ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
cfg = ckpt["config"]
cfg["DEVICE"] = "cuda:0" if torch.cuda.is_available() else "cpu"
logger = logging.getLogger("eval")

model = create_model(cfg, logger)
model.load_state_dict(ckpt["model"])
model.eval()

if args.split == "val":
    loader = PedLoader(cfg, "train", folds=[cfg["DATA"]["val_fold"]], augs=[0], batch_size=256)
else:
    loader = PedLoader(cfg, "test", batch_size=256)  # all 52,824 test samples

meter = AswaeeMeter()
with torch.no_grad():
    for in_j, in_m, out_j, out_m, pm in loader:
        if args.modality == "traj":
            in_j = in_j.clone()
            in_j[:, :, 1:, :] = 0  # remove the pose, keep only the head trajectory
        out = model(in_j, pm)
        meter.update(out[:, OBS:, 0, :], out_j[:, :, 0, :2])

score, per_h = meter.result()
print(f"split: {args.split} | samples: {loader.n} | input: {args.modality} | epoch trained: {ckpt.get('epoch')}")
print(f"ASWAEE: {score:.4f} m/s")
print("mean error (m) at " + ", ".join(f"{s:.2f} s" for s in HORIZON_SECONDS) + ":", np.round(per_h, 4))