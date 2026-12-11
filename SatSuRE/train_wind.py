import os
import csv
import argparse
import numpy as np
import xarray as xr
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

# Import from models_wind/
from models_wind.realesrgan import Generator as RealESRGANGenerator, Discriminator as RealESRGANDiscriminator
from models_wind.sinsr import SinSR_Model
from models_wind.srcnn import SRCNN
from models_wind.srgan import Generator as SRGANGenerator, Discriminator as SRGANDiscriminator
from models_wind.satsure import SatSuRE
from models_wind.mdsr import MDSR

############################################
# PATHS & MODEL CONFIGS
############################################

BASE = "data_wind"
TRAIN_U_LR = f"{BASE}/wind_u/train/LR/2015.nc"
TRAIN_V_LR = f"{BASE}/wind_v/train/LR/2015.nc"
TRAIN_U_HR = f"{BASE}/wind_u/train/HR/2015.nc"
TRAIN_V_HR = f"{BASE}/wind_v/train/HR/2015.nc"

VAL_U_LR = f"{BASE}/wind_u/val/LR/2020.nc"
VAL_V_LR = f"{BASE}/wind_v/val/LR/2020.nc"
VAL_U_HR = f"{BASE}/wind_u/val/HR/2020.nc"
VAL_V_HR = f"{BASE}/wind_v/val/HR/2020.nc"

WIND_CONFIGS = {
    "mdsr":       {"epochs": 10000, "batch_size": 16, "norm": "none",   "loss": "l1_ssim", "pre_up": False, "is_gan": False},
    "satsure":    {"epochs": 10000, "batch_size": 16, "norm": "none",   "loss": "l1_ssim", "pre_up": False, "is_gan": False},
    "srgan":      {"epochs": 6000,  "batch_size": 16, "norm": "minmax", "loss": "gan",     "pre_up": False, "is_gan": True},
    "realesrgan": {"epochs": 6000,  "batch_size": 8,  "norm": "zscore", "loss": "gan",     "pre_up": False, "is_gan": True},
    "srcnn":      {"epochs": 6000,  "batch_size": 16, "norm": "zscore", "loss": "mse",     "pre_up": True,  "is_gan": False},
    "sinsr":      {"epochs": 6000,  "batch_size": 16, "norm": "zscore", "loss": "mse",     "pre_up": True,  "is_gan": False},
}

############################################
# SSIM METRIC (2-CHANNEL SUPPORT)
############################################

def gaussian_ssim(img1, img2, window_size=11):
    channel = img1.size(1)
    gauss = torch.tensor(
        [np.exp(-(x - window_size // 2) ** 2 / (2 * 1.5**2)) for x in range(window_size)],
        dtype=torch.float32,
        device=img1.device,
    )
    gauss = gauss / gauss.sum()
    window = (gauss.unsqueeze(1) @ gauss.unsqueeze(0)).expand(channel, 1, window_size, window_size).contiguous()

    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)
    sigma1 = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1**2
    sigma2 = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2**2
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1 * mu2

    C1, C2 = 0.01**2, 0.03**2
    return (((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / ((mu1**2 + mu2**2 + C1) * (sigma1 + sigma2 + C2))).mean()

############################################
# UNIFIED WIND DATASET (NetCDF u10 + v10)
############################################

class WindDataset(Dataset):
    def __init__(self, lr_u_nc, lr_v_nc, hr_u_nc, hr_v_nc, norm_mode="none", mean=None, std=None):
        self.lr_u = xr.open_dataset(lr_u_nc)["u10"].values
        self.lr_v = xr.open_dataset(lr_v_nc)["v10"].values
        self.hr_u = xr.open_dataset(hr_u_nc)["u10"].values
        self.hr_v = xr.open_dataset(hr_v_nc)["v10"].values
        self.norm_mode = norm_mode

        if norm_mode == "zscore":
            if mean is None or std is None:
                all_data = np.concatenate([
                    self.lr_u.flatten(), self.lr_v.flatten(),
                    self.hr_u.flatten(), self.hr_v.flatten()
                ])
                self.mean = float(all_data.mean())
                self.std = float(all_data.std())
            else:
                self.mean = float(mean)
                self.std = float(std)
        else:
            self.mean = 0.0
            self.std = 1.0

    def normalize(self, x):
        if self.norm_mode == "zscore":
            return (x - self.mean) / (self.std + 1e-8)
        elif self.norm_mode == "minmax":
            return (x - x.min()) / (x.max() - x.min() + 1e-8)
        return x

    def __len__(self):
        return self.lr_u.shape[0]

    def __getitem__(self, idx):
        lr = np.stack([self.lr_u[idx], self.lr_v[idx]]).astype(np.float32)
        hr = np.stack([self.hr_u[idx], self.hr_v[idx]]).astype(np.float32)

        lr = self.normalize(lr)
        hr = self.normalize(hr)

        return torch.from_numpy(lr), torch.from_numpy(hr)

############################################
# MODEL BUILDER
############################################

def build_wind_models(model_name, device, rank):
    if model_name == "realesrgan":
        G = DDP(RealESRGANGenerator().to(device), device_ids=[rank])
        D = DDP(RealESRGANDiscriminator().to(device), device_ids=[rank])
        return G, D
    elif model_name == "srgan":
        G = DDP(SRGANGenerator().to(device), device_ids=[rank])
        D = DDP(SRGANDiscriminator().to(device), device_ids=[rank])
        return G, D
    elif model_name == "sinsr":
        return DDP(SinSR_Model().to(device), device_ids=[rank]), None
    elif model_name == "srcnn":
        return DDP(SRCNN().to(device), device_ids=[rank]), None
    elif model_name == "satsure":
        return DDP(SatSuRE().to(device), device_ids=[rank]), None
    elif model_name == "mdsr":
        return DDP(MDSR().to(device), device_ids=[rank]), None
    else:
        raise ValueError(f"Unknown model: {model_name}")

############################################
# TRAINING LOOP
############################################

def main():
    parser = argparse.ArgumentParser(description="Unified Wind (u10, v10) Super-Resolution DDP Trainer")
    parser.add_argument("--model", type=str, required=True, choices=list(WIND_CONFIGS.keys()))
    parser.add_argument("--epochs", type=int, default=None, help="Override default epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override default batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--save_every", type=int, default=500, help="Checkpoint interval")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    parser.add_argument("--force_start_epoch", type=int, default=1, help="Fallback epoch if checkpoint is state_dict only")
    args = parser.parse_args()

    cfg = WIND_CONFIGS[args.model]
    total_epochs = args.epochs or cfg["epochs"]
    batch_size = args.batch_size or cfg["batch_size"]
    is_gan = cfg["is_gan"]

    ckpt_dir = f"wind_uv_ckpt_{args.model}"
    csv_log = f"wind_uv_{args.model}_loss.csv"

    # DDP Init
    dist.init_process_group("nccl", init_method="env://")
    local_rank = int(os.environ.get("LOCAL_RANK", dist.get_rank()))
    rank = dist.get_rank()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    # Datasets
    train_dataset = WindDataset(TRAIN_U_LR, TRAIN_V_LR, TRAIN_U_HR, TRAIN_V_HR, norm_mode=cfg["norm"])
    mean, std = train_dataset.mean, train_dataset.std

    val_dataset = WindDataset(VAL_U_LR, VAL_V_LR, VAL_U_HR, VAL_V_HR, norm_mode=cfg["norm"], mean=mean, std=std)

    train_sampler = DistributedSampler(train_dataset)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2) if rank == 0 else None

    # Models & Optimizers
    G, D = build_wind_models(args.model, device, local_rank)
    g_opt = optim.Adam(G.parameters(), lr=args.lr)
    d_opt = optim.Adam(D.parameters(), lr=args.lr) if is_gan else None

    l1_loss = nn.L1Loss()
    mse_loss = nn.MSELoss()
    bce_logits = nn.BCEWithLogitsLoss()

    # Resume Logic (supports both old and new checkpoint keys)
    start_epoch = 1
    best_rmse = float("inf")

    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        if isinstance(ckpt, dict) and any(k in ckpt for k in ("model", "G", "generator")):
            if is_gan:
                g_key = "generator" if "generator" in ckpt else "G"
                d_key = "discriminator" if "discriminator" in ckpt else "D"
                g_opt_key = "optimizer_G" if "optimizer_G" in ckpt else "g_opt"
                d_opt_key = "optimizer_D" if "optimizer_D" in ckpt else "d_opt"

                G.module.load_state_dict(ckpt[g_key])
                D.module.load_state_dict(ckpt[d_key])
                if g_opt_key in ckpt: g_opt.load_state_dict(ckpt[g_opt_key])
                if d_opt_key in ckpt: d_opt.load_state_dict(ckpt[d_opt_key])
            else:
                G.module.load_state_dict(ckpt["model"])
                if "optimizer" in ckpt: g_opt.load_state_dict(ckpt["optimizer"])

            start_epoch = ckpt.get("epoch", args.force_start_epoch - 1) + 1
            best_rmse = ckpt.get("best_rmse", float("inf"))
        else:
            G.module.load_state_dict(ckpt)
            start_epoch = args.force_start_epoch

        dist.barrier()
        if rank == 0:
            print(f"[{args.model.upper()}] Resumed from {args.resume} -> Epoch {start_epoch} to {total_epochs}")

    # CSV Init
    if rank == 0:
        os.makedirs(ckpt_dir, exist_ok=True)
        mode = "a" if (args.resume and os.path.exists(csv_log)) else "w"
        with open(csv_log, mode, newline="") as f:
            writer = csv.writer(f)
            if mode == "w":
                if is_gan:
                    writer.writerow(["epoch", "g_loss", "d_loss", "val_l1"])
                elif cfg["loss"] == "mse":
                    writer.writerow(["epoch", "train_mse", "val_mse", "val_rmse"])
                else:
                    writer.writerow(["epoch", "train_loss", "val_loss"])

    # Training Loop
    for epoch in range(start_epoch, total_epochs + 1):
        train_sampler.set_epoch(epoch)
        G.train()
        if is_gan:
            D.train()

        g_total, d_total = 0.0, 0.0

        for lr, hr in train_loader:
            lr, hr = lr.to(device, non_blocking=True), hr.to(device, non_blocking=True)

            if cfg["pre_up"]:
                lr = F.interpolate(lr, size=hr.shape[-2:], mode="bilinear", align_corners=False)

            if is_gan:
                # 1. Generator
                g_opt.zero_grad()
                sr = G(lr)
                pred_fake = D(sr)
                adv_w = 0.01 if args.model == "realesrgan" else 1e-3
                loss_G = l1_loss(sr, hr) + adv_w * bce_logits(pred_fake, torch.ones_like(pred_fake))
                loss_G.backward()
                g_opt.step()

                # 2. Discriminator
                d_opt.zero_grad()
                pred_real = D(hr)
                pred_fake = D(sr.detach())
                loss_D = 0.5 * (
                    bce_logits(pred_real, torch.ones_like(pred_real))
                    + bce_logits(pred_fake, torch.zeros_like(pred_fake))
                )
                loss_D.backward()
                d_opt.step()

                g_total += loss_G.item()
                d_total += loss_D.item()

            else:
                g_opt.zero_grad()
                sr = G(lr, torch.randn_like(lr) * 0.1) if args.model == "sinsr" else G(lr)

                if cfg["loss"] == "mse":
                    loss = mse_loss(sr, hr)
                else:
                    loss = l1_loss(sr, hr) + 0.1 * (1.0 - gaussian_ssim(sr, hr))

                loss.backward()
                g_opt.step()
                g_total += loss.item()

        g_total /= len(train_loader)
        if is_gan:
            d_total /= len(train_loader)

        # Validation & Saving (Rank 0)
        if rank == 0:
            G.eval()
            val_loss, val_rmse = 0.0, 0.0

            with torch.no_grad():
                for lr, hr in val_loader:
                    lr, hr = lr.to(device, non_blocking=True), hr.to(device, non_blocking=True)
                    if cfg["pre_up"]:
                        lr = F.interpolate(lr, size=hr.shape[-2:], mode="bilinear", align_corners=False)

                    sr = G(lr, torch.randn_like(lr) * 0.1) if args.model == "sinsr" else G(lr)

                    if is_gan:
                        val_loss += l1_loss(sr, hr).item()
                    elif cfg["loss"] == "mse":
                        val_loss += mse_loss(sr, hr).item()
                        sr_dn = sr * std + mean
                        hr_dn = hr * std + mean
                        val_rmse += torch.sqrt(torch.mean((sr_dn - hr_dn) ** 2)).item()
                    else:
                        val_loss += (l1_loss(sr, hr) + 0.1 * (1.0 - gaussian_ssim(sr, hr))).item()

            val_loss /= len(val_loader)
            val_rmse /= len(val_loader)

            # Log & Print
            if is_gan:
                print(f"[{args.model}] Epoch {epoch}/{total_epochs} | G: {g_total:.6f} | D: {d_total:.6f} | Val L1: {val_loss:.6f}")
                with open(csv_log, "a", newline="") as f:
                    csv.writer(f).writerow([epoch, g_total, d_total, val_loss])
            elif cfg["loss"] == "mse":
                print(f"[{args.model}] Epoch {epoch}/{total_epochs} | Train MSE: {g_total:.6f} | Val MSE: {val_loss:.6f} | RMSE: {val_rmse:.6f}")
                with open(csv_log, "a", newline="") as f:
                    csv.writer(f).writerow([epoch, g_total, val_loss, val_rmse])

                if val_rmse < best_rmse:
                    best_rmse = val_rmse
                    torch.save({
                        "epoch": epoch,
                        "model": G.module.state_dict(),
                        "optimizer": g_opt.state_dict(),
                        "mean": mean,
                        "std": std,
                        "best_rmse": best_rmse,
                    }, f"{ckpt_dir}/best_model.pth")
            else:
                print(f"[{args.model}] Epoch {epoch}/{total_epochs} | Train: {g_total:.6f} | Val: {val_loss:.6f}")
                with open(csv_log, "a", newline="") as f:
                    csv.writer(f).writerow([epoch, g_total, val_loss])

            # Periodic Checkpoint
            if epoch % args.save_every == 0:
                ckpt_file = f"{ckpt_dir}/{args.model}_epoch_{epoch}.pth"
                if is_gan:
                    torch.save({
                        "epoch": epoch,
                        "generator": G.module.state_dict(),
                        "discriminator": D.module.state_dict(),
                        "g_opt": g_opt.state_dict(),
                        "d_opt": d_opt.state_dict(),
                        "mean": mean,
                        "std": std,
                    }, ckpt_file)
                else:
                    torch.save({
                        "epoch": epoch,
                        "model": G.module.state_dict(),
                        "optimizer": g_opt.state_dict(),
                        "mean": mean,
                        "std": std,
                    }, ckpt_file)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()