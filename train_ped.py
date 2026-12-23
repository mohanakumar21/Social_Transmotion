import argparse
import csv
import logging
import os
import random
import time

import numpy as np
import torch
import yaml

from dataset_ped import OBS, AswaeeMeter, PedLoader
from model_pooled import create_model
from utils.metrics import MSE_LOSS


def make_logger(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("ped")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s")
    for h in (logging.StreamHandler(), logging.FileHandler(os.path.join(log_dir, "log.txt"))):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def set_lr(optimizer, epoch, cfg):
    t = cfg["TRAIN"]
    lr = t["lr"] * (t["lr_decay"] ** epoch)
    if t.get("lr_drop"):
        lr = lr * (0.1 ** (epoch // (t["epochs"] * 4.0 / 5.0)))  # x0.1 after 80% of the epochs
    for g in optimizer.param_groups:
        g["lr"] = lr
    return lr


def evaluate(model, loader):
    model.eval()
    meter = AswaeeMeter()
    with torch.no_grad():
        for in_j, in_m, out_j, out_m, pm in loader:
            out = model(in_j, pm)
            meter.update(out[:, OBS:, 0, :], out_j[:, :, 0, :2])
    return meter.result()


def save_checkpoint(path, model, optimizer, epoch, cfg, best_val):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                "config": cfg, "best_val": float(best_val)}, tmp)
    os.replace(tmp, path)  # a power cut mid-save cannot corrupt the previous checkpoint


def apply_overrides(cfg, items):
    """--set SECTION.key=value ..., for example --set TRAIN.weight_decay=0.1 DATA.rot_aug=true"""
    for item in items or []:
        key, _, value = item.partition("=")
        section, _, name = key.partition(".")
        if not name or not value or section not in cfg:
            raise SystemExit(f"Bad override '{item}'. Use SECTION.key=value, e.g. TRAIN.weight_decay=0.1")
        cfg[section][name] = yaml.safe_load(value)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", required=True)
    p.add_argument("--exp_name", required=True)
    p.add_argument("--epochs", type=int, help="override TRAIN.epochs (this also moves the learning-rate drop)")
    p.add_argument("--batch_size", type=int, help="override TRAIN.batch_size")
    p.add_argument("--pose_mode", choices=["absolute", "relative_to_last"], help="override DATA.pose_mode")
    p.add_argument("--train_folds", type=str, help="override DATA.train_folds, e.g. 1,2")
    p.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. --set TRAIN.weight_decay=0.1 DATA.rot_aug=true")
    p.add_argument("--stop_after", type=int, default=0,
                   help="stop after this many epochs; the schedule stays that of TRAIN.epochs")
    p.add_argument("--resume", type=str, default="", help="path to a last_checkpoint.pth.tar (its saved config is used, --set is ignored)")
    p.add_argument("--dry_run", action="store_true", help="20 training steps and a small validation, then stop")
    args = p.parse_args()

    resume = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if resume:
        cfg = resume["config"]
    else:
        with open(args.cfg) as f:
            cfg = yaml.safe_load(f)
        apply_overrides(cfg, args.set)
        if args.epochs:
            cfg["TRAIN"]["epochs"] = args.epochs
        if args.batch_size:
            cfg["TRAIN"]["batch_size"] = args.batch_size
        if args.pose_mode:
            cfg["DATA"]["pose_mode"] = args.pose_mode
        if args.train_folds:
            cfg["DATA"]["train_folds"] = [int(x) for x in args.train_folds.split(",")]
    if args.dry_run:
        cfg["TRAIN"]["epochs"] = 1

    cfg["DEVICE"] = "cuda:0" if torch.cuda.is_available() else "cpu"
    exp_dir = os.path.join("experiments", args.exp_name)
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    cfg["OUTPUT"] = {"log_dir": exp_dir, "ckpt_dir": ckpt_dir}
    if not resume and os.path.exists(os.path.join(ckpt_dir, "last_checkpoint.pth.tar")):
        raise SystemExit(f"{exp_dir} already has checkpoints. Use a new --exp_name, or --resume to continue it.")
    os.makedirs(ckpt_dir, exist_ok=True)
    logger = make_logger(exp_dir)
    logger.info(cfg)

    seed = cfg["SEED"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    d = cfg["DATA"]
    bs = cfg["TRAIN"]["batch_size"]
    epochs = cfg["TRAIN"]["epochs"]
    train_loader = PedLoader(cfg, "train", folds=d["train_folds"], batch_size=bs, shuffle=True, seed=seed,
                             max_samples=bs * 20 if args.dry_run else None, train_aug=True)
    val_loader = PedLoader(cfg, "train", folds=[d["val_fold"]], augs=[0], batch_size=256,
                           max_samples=2000 if args.dry_run else None)
    held_out = d["val_fold"] not in d["train_folds"]
    wd = float(cfg["TRAIN"].get("weight_decay", 0.0))
    logger.info(f"training samples {train_loader.n} | validation samples {val_loader.n} | "
                f"validation fold held out: {held_out} | pose_mode: {d.get('pose_mode', 'absolute')}")
    logger.info(f"regularization: rot_aug={train_loader.rot_aug} pose_noise_std={train_loader.pose_noise} "
                f"weight_decay={wd} dropout={cfg['MODEL'].get('dropout', 0.1)} "
                f"mask_ratio_traj/joint/modality={cfg['MODEL'].get('mask_ratio_traj', 0.1)}/"
                f"{cfg['MODEL'].get('mask_ratio', 0.1)}/{cfg['MODEL'].get('mask_ratio_modality', 0.3)}")
    if not held_out:
        logger.info("NOTE: the validation fold is part of the training data, so validation numbers are not held out.")

    model = create_model(cfg, logger)
    if wd > 0:
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["TRAIN"]["lr"], weight_decay=wd)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["TRAIN"]["lr"])
    logger.info(f"Model has {sum(p.numel() for p in model.parameters())} parameters.")

    start_epoch, best_val = 0, 1e9
    if resume:
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        start_epoch = resume["epoch"] + 1
        best_val = resume.get("best_val", 1e9)
        train_loader.rng = np.random.default_rng(seed + start_epoch)
        torch.manual_seed(seed + start_epoch)
        logger.info(f"Resuming from epoch {start_epoch}")
        if start_epoch >= epochs:
            raise SystemExit("Nothing left to train: the checkpoint already reached the configured number of epochs.")

    csv_path = os.path.join(exp_dir, "metrics.csv")
    new_csv = not os.path.exists(csv_path)
    csv_file = open(csv_path, "a", newline="")
    writer = csv.writer(csv_file)
    if new_csv:
        writer.writerow(["epoch", "lr", "train_loss", "val_aswaee", "minutes"])

    log_every = 500
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        lr = set_lr(optimizer, epoch, cfg)
        model.train()
        running = torch.zeros((), device=cfg["DEVICE"])
        seen = 0
        steps = len(train_loader)
        for i, (in_j, in_m, out_j, out_m, pm) in enumerate(train_loader):
            optimizer.zero_grad()
            out = model(in_j, pm)
            loss = MSE_LOSS(out[:, OBS:], out_j, out_m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["TRAIN"]["max_grad_norm"])
            optimizer.step()
            running += loss.detach() * in_j.shape[0]
            seen += in_j.shape[0]
            if (i + 1) % log_every == 0 or i + 1 == steps:
                avg = running.item() / seen
                if not np.isfinite(avg):
                    raise RuntimeError("The training loss is not finite. Stopping.")
                elapsed = time.time() - t0
                eta = elapsed / (i + 1) * (steps - i - 1)
                print(f"epoch {epoch} ({i + 1}/{steps}) | loss {avg:.4f} | elapsed {elapsed / 60:.1f} min | "
                      f"eta {eta / 60:.1f} min", flush=True)
        train_loss = running.item() / seen

        val_aswaee, per_h = evaluate(model, val_loader)
        minutes = (time.time() - t0) / 60
        logger.info(f"epoch {epoch}: lr {lr:.2e} | train loss {train_loss:.4f} | val ASWAEE {val_aswaee:.4f} m/s | "
                    f"{minutes:.1f} min")
        writer.writerow([epoch, f"{lr:.3e}", f"{train_loss:.4f}", f"{val_aswaee:.4f}", f"{minutes:.1f}"])
        csv_file.flush()

        if held_out and val_aswaee < best_val:
            best_val = val_aswaee
            save_checkpoint(os.path.join(ckpt_dir, "best_val_checkpoint.pth.tar"), model, optimizer, epoch, cfg, best_val)
            logger.info(f"best validation so far: {best_val:.4f}")
        if args.dry_run:
            break
        save_checkpoint(os.path.join(ckpt_dir, "last_checkpoint.pth.tar"), model, optimizer, epoch, cfg, best_val)
        if args.stop_after and epoch + 1 >= args.stop_after:
            logger.info(f"Stopping after {epoch + 1} epochs as requested (--stop_after).")
            break

    if not args.dry_run:
        save_checkpoint(os.path.join(ckpt_dir, "checkpoint.pth.tar"), model, optimizer, epoch, cfg, best_val)
    csv_file.close()
    logger.info("All done.")


if __name__ == "__main__":
    main()