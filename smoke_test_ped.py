import logging
import sys
import time

import torch
import yaml

from dataset_ped import FUT, OBS, AswaeeMeter, PedLoader
from model_pooled import create_model
from utils.metrics import MSE_LOSS

cfg_path = sys.argv[1] if len(sys.argv) > 1 else "configs/ped_pooled.yaml"
with open(cfg_path) as f:
    config = yaml.safe_load(f)
config["DEVICE"] = "cuda:0"
logger = logging.getLogger("ped_smoke")
folds = config["DATA"].get("train_folds", [2])
val_fold = config["DATA"].get("val_fold", 1)

# 1. one batch: shapes
val_loader = PedLoader(config, "train", folds=[val_fold], augs=[0], batch_size=256, max_samples=5000)
print(f"validation subset: {val_loader.n} of {val_loader.n_total_selected} samples (fold {val_fold}, augmentation 0)")
in_joints, in_masks, out_joints, out_masks, padding_mask = next(iter(val_loader))
print("in_joints", tuple(in_joints.shape), "| out_joints", tuple(out_joints.shape), "| padding_mask", tuple(padding_mask.shape))

# 2. forward, loss, backward on real data
model = create_model(config, logger)
print("parameters:", sum(p.numel() for p in model.parameters()))
model.train()
pred = model(in_joints, padding_mask)
loss = MSE_LOSS(pred[:, OBS:], out_joints, out_masks)
loss.backward()
print("output", tuple(pred.shape), "| training-mode loss", round(float(loss), 3), "(finite:", bool(torch.isfinite(loss)), ")")

# 3. ASWAEE of the untrained model on the validation subset
model.eval()
meter = AswaeeMeter()
with torch.no_grad():
    for batch in val_loader:
        i_j, i_m, o_j, o_m, pm = batch
        out = model(i_j, pm)
        meter.update(out[:, OBS:, 0, :], o_j[:, :, 0, :2])
score, per_h = meter.result()
print(f"untrained model: ASWAEE {score:.3f} m/s (the 'stand still' predictor scored 0.93 on the test set)")

# 4. speed and memory
print()
print(f"{'batch':>6} {'ms/step':>8} {'loader ms':>10} {'epoch min':>10} {'peak MB':>8}")
for bs in [64, 128, 256]:
    loader = PedLoader(config, "train", folds=folds, batch_size=bs, shuffle=True, max_samples=bs * 70)
    t = time.time()
    for _ in loader:
        pass
    torch.cuda.synchronize()
    load_ms = (time.time() - t) / len(loader) * 1000

    model = create_model(config, logger)
    opt = torch.optim.Adam(model.parameters(), lr=config["TRAIN"]["lr"])
    model.train()
    torch.cuda.reset_peak_memory_stats()
    n = 0
    for i, (i_j, i_m, o_j, o_m, pm) in enumerate(loader):
        if i == 10:
            torch.cuda.synchronize()
            t = time.time()
        opt.zero_grad()
        out = model(i_j, pm)
        loss = MSE_LOSS(out[:, OBS:], o_j, o_m)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["TRAIN"]["max_grad_norm"])
        opt.step()
        if i >= 10:
            n += 1
    torch.cuda.synchronize()
    step_ms = (time.time() - t) / n * 1000
    steps_per_epoch = -(-loader.n_total_selected // bs)
    print(f"{bs:6d} {step_ms:8.1f} {load_ms:10.1f} {steps_per_epoch * step_ms / 60000:10.1f} "
          f"{torch.cuda.max_memory_allocated() / 1e6:8.0f}")
    del model, opt
    torch.cuda.empty_cache()