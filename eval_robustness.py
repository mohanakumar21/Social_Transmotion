import argparse
import logging

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset_jta_compact import batch_process_coords, collate_batch, create_dataset
from model_pooled import create_model

J = 47            # slots per person in the JTA layout
P0, P1 = 3, 25    # slots 3..24 hold the 22 3D pose joints
NAMES = ["head_top", "head_center", "neck", "clavicle_A", "shoulder_A", "elbow_A", "wrist_A",
         "clavicle_B", "shoulder_B", "elbow_B", "wrist_B", "spine_1", "spine_2", "spine_3", "spine_4",
         "spine_5", "hip_A", "knee_A", "ankle_A", "hip_B", "knee_B", "ankle_B"]
ARMS = [4, 5, 6, 8, 9, 10]
LEGS = [16, 17, 18, 19, 20, 21]
GROUPS = {"head (0,1)": [0, 1], "neck+clavicles (2,3,7)": [2, 3, 7], "shoulders (4,8)": [4, 8],
          "elbows (5,9)": [5, 9], "wrists (6,10)": [6, 10], "spine (11-15)": [11, 12, 13, 14, 15],
          "hips (16,19)": [16, 19], "knees (17,20)": [17, 20], "ankles (18,21)": [18, 21]}

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--tables", default="3,4,9,joints", help="comma list from: 3, 4, 9, joints")
p.add_argument("--repeats", type=int, default=3, help="repeats for the random perturbations")
args = p.parse_args()

ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
config = ckpt["config"]
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
config["DEVICE"] = DEVICE
logger = logging.getLogger("robust")
model = create_model(config, logger)
model.load_state_dict(ckpt["model"])
model.eval()

in_F, out_F = config["TRAIN"]["input_track_size"], config["TRAIN"]["output_track_size"]
dataset = create_dataset("jta_all_visual_cues", logger, split="test", track_size=in_F + out_F, track_cutoff=in_F)
loader = DataLoader(dataset, batch_size=config["TRAIN"]["batch_size"], shuffle=False,
                    collate_fn=collate_batch, num_workers=0)


# ---------- perturbations (applied to the model input, after the repo's normal preprocessing) ----------
def make(edit):
    def perturb(x, valid, gen):
        y = x.clone().contiguous()
        B, F, NJ, K = y.shape
        v = y.view(B, F, NJ // J, J, K)
        edit(v, valid, gen)
        return y
    return perturb


def keep_trajectory_and_pose(p_traj, p_pose):
    def edit(v, valid, gen):
        B, F, N = v.shape[:3]
        if p_traj < 1.0:
            keep = (torch.rand((B, F, N, 1), generator=gen, device=v.device) < p_traj).float()
            v[:, :, :, 0, :2] *= keep
        if p_pose < 1.0:
            keep = (torch.rand((B, F, N, 22, 1), generator=gen, device=v.device) < p_pose).float()
            v[:, :, :, P0:P1, :3] *= keep
    return make(edit)


def gaussian_noise(sigma):
    def edit(v, valid, gen):
        B, F, N = v.shape[:3]
        noise = sigma * torch.randn((B, F, N, 22, 3), generator=gen, device=v.device)
        v[:, :, :, P0:P1, :3] += noise * valid.view(B, 1, N, 1, 1)
    return make(edit)


def zero_joints(ids):
    def edit(v, valid, gen):
        v[:, :, :, [P0 + i for i in ids], :3] = 0
    return make(edit)


def keep_only_joints(ids):
    def edit(v, valid, gen):
        m = torch.zeros(22, device=v.device)
        m[list(ids)] = 1.0
        v[:, :, :, P0:P1, :3] *= m.view(1, 1, 1, 22, 1)
    return make(edit)


def primary_pose_only():
    def edit(v, valid, gen):
        v[:, :, 1:, P0:P1, :3] = 0
    return make(edit)


def last_frames_only(n):
    def edit(v, valid, gen):
        v[:, :-n, :, P0:P1, :3] = 0
    return make(edit)


def random_limb_occlusion(p_drop):
    limb = torch.zeros(22)
    limb[ARMS + LEGS] = 1.0

    def edit(v, valid, gen):
        B, F, N = v.shape[:3]
        drop = (torch.rand((B, F, N, 22, 1), generator=gen, device=v.device) < p_drop).float()
        drop = drop * limb.to(v.device).view(1, 1, 1, 22, 1)
        v[:, :, :, P0:P1, :3] *= (1.0 - drop)
    return make(edit)


def frames_missing(p_missing):
    def edit(v, valid, gen):
        B, F, N = v.shape[:3]
        keep = (torch.rand((B, F, N, 1, 1), generator=gen, device=v.device) >= p_missing).float()
        v[:, :, :, P0:P1, :3] *= keep
    return make(edit)


# ---------- evaluation ----------
def evaluate(perturb, gen):
    ade_sum = fde_sum = 0.0
    n = 0
    with torch.no_grad():
        for joints, masks, padding_mask in loader:
            padding_mask = padding_mask.to(DEVICE)
            in_j, in_m, out_j, out_m, pm = batch_process_coords(joints, masks, padding_mask, config, "traj+3dpose")
            if perturb is not None:
                in_j = perturb(in_j, (pm < 0.5).float(), gen)
            pred = model(in_j, pm)[:, -out_F:, 0, :]          # [B, 12, 2]
            gt = out_j[:, :, 0, :2]                           # [B, 12, 2]
            err = torch.sqrt(((pred - gt) ** 2).sum(-1))      # [B, 12]
            ade_sum += err.mean(1).sum().item()
            fde_sum += err[:, -1].sum().item()
            n += err.shape[0]
    return ade_sum / n, fde_sum / n


def measure(perturb, random_op=True):
    reps = args.repeats if (perturb is not None and random_op) else 1
    ades, fdes = [], []
    for r in range(reps):
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(1000 + r)
        a, f = evaluate(perturb, gen)
        ades.append(a)
        fdes.append(f)
    return float(np.mean(ades)), float(np.mean(fdes)), float(np.std(ades))


def report(label, res, base):
    ade, fde, sd = res
    print(f"{label:<44s} {ade:.4f} / {fde:.4f}   ({100 * (ade / base[0] - 1):+5.1f}% / "
          f"{100 * (fde / base[1] - 1):+5.1f}%)   ade sd over repeats {sd:.4f}", flush=True)


tables = [t.strip() for t in args.tables.split(",")]
base = measure(None)
print()
print(f"UNPERTURBED trajectory + 3D pose: ADE {base[0]:.4f} / FDE {base[1]:.4f}  "
      f"(your earlier evaluation gave 0.8723 / 1.7927; they must match)", flush=True)

if "3" in tables:
    print("\n== Table 3 style: imperfect input (percent = chance that a trajectory frame / a pose joint is kept)")
    report("100% T + 100% pose", base, base)
    report("90% T + 90% pose", measure(keep_trajectory_and_pose(0.9, 0.9)), base)
    report("50% T + 50% pose", measure(keep_trajectory_and_pose(0.5, 0.5)), base)
    report("50% T + 10% pose", measure(keep_trajectory_and_pose(0.5, 0.1)), base)
    for s in (0.025, 0.05, 0.10, 0.25):
        report(f"pose noise std {s} m", measure(gaussian_noise(s)), base)

if "4" in tables:
    print("\n== Table 4 style: pose variations")
    report("full pose, all agents", base, base)
    report("only the primary agent's pose", measure(primary_pose_only(), False), base)
    report("only the last 3 pose frames", measure(last_frames_only(3), False), base)
    report("only head pose (joints 0, 1)", measure(keep_only_joints([0, 1]), False), base)
    report("no pose (trajectory only)", measure(zero_joints(list(range(22))), False), base)

if "9" in tables:
    print("\n== Table 9 style: occlusion")
    report("clean pose", base, base)
    report("random arm + leg occlusion (50%)", measure(random_limb_occlusion(0.5)), base)
    report("one leg occluded (joints 16-18)", measure(zero_joints([16, 17, 18]), False), base)
    report("complete frames missing 50%", measure(frames_missing(0.5)), base)
    report("complete frames missing 90%", measure(frames_missing(0.9)), base)
    report("complete frames missing 100%", measure(frames_missing(1.0), False), base)

if "joints" in tables:
    print("\n== Joint importance: error increase when ONE joint is removed from every person and frame")
    rows = []
    for j in range(22):
        res = measure(zero_joints([j]), False)
        rows.append((res[0] - base[0], j, res))
    for delta, j, res in sorted(rows, reverse=True):
        print(f"joint {j:2d} {NAMES[j]:<12s} ADE {res[0]:.4f} (+{delta:.4f})", flush=True)
    print("\n== Joint groups removed together")
    for name, ids in GROUPS.items():
        res = measure(zero_joints(ids), False)
        print(f"{name:<26s} ADE {res[0]:.4f} (+{res[0] - base[0]:.4f})", flush=True)

print("\nDefinitions used (our interpretation, the paper does not specify them exactly):")
print("- percentages: each trajectory frame / each pose joint is kept with that probability, otherwise set to zero")
print("- noise: Gaussian noise in meters on all observed pose coordinates")
print("- one leg = joints 16-18, arms = joints 4-10 without clavicles, legs = joints 16-21; sides A/B unverified")