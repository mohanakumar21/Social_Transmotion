import math
import os

import numpy as np
import torch

HORIZON_FRAMES = [11, 24, 37, 50, 63]  # 0.44, 0.96, 1.48, 2.00, 2.52 s at 25 fps
HORIZON_SECONDS = [k / 25.0 for k in HORIZON_FRAMES]
OBS = 25                  # observed frames (1 s)
FUT = 63                  # predicted frames (2.52 s)
NUM_JOINTS = 13
NUM_SLOTS = 1 + NUM_JOINTS  # slot 0 = head trajectory, slots 1..13 = 3D pose joints


class PedLoader:
    """Yields (in_joints, in_masks, out_joints, out_masks, padding_mask) batches, the same tuple the
    JTA training code uses. split is 'train' (the training_validation arrays) or 'test'.

    train_aug=True switches on the training-only augmentations from the config (both off by default):
      DATA.rot_aug        a new random rotation about the vertical axis for every sample in every batch
      DATA.pose_noise_std Gaussian jitter in meters on the pose joints (not on the head trajectory)
    """

    def __init__(self, config, split, folds=None, augs=None, batch_size=128, shuffle=False,
                 max_samples=None, seed=0, train_aug=False):
        data_dir = config["DATA"].get("data_dir", os.path.join("data", "pedestrians_cache"))
        self.device = config["DEVICE"]
        self.pose_mode = config["DATA"].get("pose_mode", "absolute")
        assert self.pose_mode in ("absolute", "relative_to_last"), self.pose_mode
        self.rot_aug = bool(train_aug and config["DATA"].get("rot_aug", False))
        self.pose_noise = float(config["DATA"].get("pose_noise_std", 0.0)) if train_aug else 0.0
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        prefix = "train" if split == "train" else "test"

        fold = np.load(os.path.join(data_dir, f"{prefix}_fold.npy"))
        aug = np.load(os.path.join(data_dir, f"{prefix}_aug.npy"))
        keep = np.ones(len(fold), dtype=bool)
        if folds is not None:
            keep &= np.isin(fold, folds)
        if augs is not None:
            keep &= np.isin(aug, augs)
        idx = np.flatnonzero(keep)
        self.n_total_selected = len(idx)
        if max_samples is not None and len(idx) > max_samples:
            idx = idx[:max_samples]

        pre = np.load(os.path.join(data_dir, f"{prefix}_pre.npy"), mmap_mode="r")
        fut = np.load(os.path.join(data_dir, f"{prefix}_fut.npy"), mmap_mode="r")
        self.pre = np.ascontiguousarray(pre[idx])  # [n, 25, 39]
        self.fut = np.ascontiguousarray(fut[idx])  # [n, 126]
        self.n = len(idx)

    def __len__(self):
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = self.rng.permutation(self.n) if self.shuffle else np.arange(self.n)
        for i in range(0, self.n, self.batch_size):
            yield self._make_batch(np.sort(order[i:i + self.batch_size]))

    def _make_batch(self, b):
        dev = self.device
        pre = torch.from_numpy(self.pre[b]).to(dev)   # [B, 25, 39]
        fut = torch.from_numpy(self.fut[b]).to(dev)   # [B, 126]
        B = pre.shape[0]

        # the 39 values are 13 x, then 13 y, then 13 z
        pose = torch.stack([pre[:, :, 0:13], pre[:, :, 13:26], pre[:, :, 26:39]], dim=-1)  # [B, 25, 13, 3]
        fut_xy = torch.stack([fut[:, :FUT], fut[:, FUT:]], dim=-1)                          # [B, 63, 2]

        if self.rot_aug:
            # one random rotation about the vertical (z) axis per sample, applied to the pose and the future path
            ang = torch.rand(B, device=dev) * (2.0 * math.pi)
            c, s = torch.cos(ang), torch.sin(ang)
            px, py = pose[..., 0], pose[..., 1]
            pose = torch.stack([c.view(B, 1, 1) * px - s.view(B, 1, 1) * py,
                                s.view(B, 1, 1) * px + c.view(B, 1, 1) * py,
                                pose[..., 2]], dim=-1)
            fx, fy = fut_xy[..., 0], fut_xy[..., 1]
            fut_xy = torch.stack([c.view(B, 1) * fx - s.view(B, 1) * fy,
                                  s.view(B, 1) * fx + c.view(B, 1) * fy], dim=-1)

        head = pose[:, :, 0, :2]                       # joint 0 is the head: the trajectory point (kept clean)
        pose_in = pose
        if self.pose_noise > 0:
            pose_in = pose_in + self.pose_noise * torch.randn_like(pose_in)
        if self.pose_mode == "relative_to_last":
            pose_in = pose_in - pose_in[:, OBS - 1:OBS]  # JTA-style: each joint relative to its last observed position

        slot0 = torch.nn.functional.pad(head, (0, 1)).unsqueeze(2)    # [B, 25, 1, 3]
        in_joints = torch.cat([slot0, pose_in], dim=2)                # [B, 25, 14, 3]

        out_joints = torch.zeros(B, FUT, NUM_SLOTS, 3, device=dev)
        out_joints[:, :, 0, :2] = fut_xy

        in_masks = torch.ones(B, OBS, NUM_SLOTS, device=dev)
        out_masks = torch.ones(B, FUT, NUM_SLOTS, device=dev)
        padding_mask = torch.zeros(B, 1, device=dev)                  # one person per sample
        return in_joints, in_masks, out_joints, out_masks, padding_mask


class AswaeeMeter:
    """ASWAEE for point forecasts: mean Euclidean error at the five horizons, each divided by its time in
    seconds, averaged over the five horizons (unit: m/s)."""

    def __init__(self):
        self.sums = torch.zeros(len(HORIZON_FRAMES), dtype=torch.float64)
        self.count = 0

    def update(self, pred_xy, true_xy):
        err = torch.sqrt(((pred_xy - true_xy) ** 2).sum(dim=-1)).double()  # [B, 63]
        for j, k in enumerate(HORIZON_FRAMES):
            self.sums[j] += err[:, k - 1].sum().cpu()
        self.count += err.shape[0]

    def result(self):
        per_horizon = (self.sums / self.count).numpy()
        return float((per_horizon / np.array(HORIZON_SECONDS)).mean()), per_horizon