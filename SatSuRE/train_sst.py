import os
import csv
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

# Import SST (1-channel) architectures
from models_sst.realesrgan import RRDBNet, Discriminator as RealESRGANDiscriminator
from models_sst.sinsr import SinSR_UNet
from models_sst.srcnn import SRCNN
from models_sst.srgan import Generator as SRGANGenerator, Discriminator as SRGANDiscriminator
from models_sst.satsure import SatSuRE
from models_sst.mdsr import MDSR

############################################
# CONFIG & DEFAULTS
############################################

BASE = "./data/OISST"
TRAIN_LR = f"{BASE}/train/LR"
TRAIN_HR = f"{BASE}/train/HR"
VAL_LR = f"{BASE}/val/LR"
VAL_HR = f"{BASE}/val/HR"

MODEL_DEFAULTS = {
    "realesrgan": {"epochs": 6000, "batch_size": 8,  "norm": "0_1",   "pre_upsample": False, "is_gan": True},
    "sinsr":      {"epochs": 6000, "batch_size": 16, "norm": "-1_1",  "pre_upsample": True,  "is_gan": False},
    "srcnn":      {"epochs": 2500, "batch_size": 16, "norm": "0_1",   "pre_upsample": True,  "is_gan": False},
    "srgan":      {"epochs": 2500, "batch_size": 16, "norm": "0_1",   "pre_upsample": False, "is_gan": True},
    "satsure":    {"epochs": 2500, "batch_size": 16, "norm": "0_1",   "pre_upsample": False, "is_gan": False},
    "mdsr":       {"epochs": 6000, "batch_size": 16, "norm": "0_1",   "pre_upsample": False, "is_gan": False},
}

############################################
# LOSSES & METRICS
############################################

def gradient_loss(pred, target):
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    return F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t)


def ssim_loss_fast(pred, target):
    """3x3 box-filter SSIM loss used in SinSR."""
    C1, C2 = 0.01**2, 0.03**2
    mu_x = F.avg_pool2d(pred, 3, 1, 1)
    mu_y = F.avg_pool2d(target, 3, 1, 1)
    sigma_x = F.avg_pool2d(pred * pred, 3, 1, 1) - mu_x**2
    sigma_y = F.avg_pool2d(target * target, 3, 1, 1) - mu_y**2
    sigma_xy = F.avg_pool2d(pred * target, 3, 1, 1) - mu_x * mu_y
    ssim = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / (
        (mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2)
    )
    return 1.0 - ssim.mean()


def gaussian_ssim(img1, img2, window_size=11):
    """11x11 Gaussian SSIM used in SRCNN, SatSuRE, and MDSR."""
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
    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1, C2 = 0.01**2, 0.03**2
    return (((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))).mean()


def compute_non_gan_loss(model_name, pred, hr):
    if model_name == "sinsr":
        return (
            0.6 * F.mse_loss(pred, hr)
            + 0.2 * F.l1_loss(pred, hr)
            + 0.1 * gradient_loss(pred, hr)
            + 0.1 * ssim_loss_fast(pred, hr)
        )
    # srcnn, satsure, mdsr
    return F.l1_loss(pred, hr) + 0.1 * (1.0 - gaussian_ssim(pred, hr))

############################################
# UNIFIED DATASET
############################################

class SSTDataset(Dataset):
    def __init__(self, lr_dir, hr_dir, norm_mode="0_1", pre_upsample=False, vmin=25.0, vmax=35.0):
        def get_date(fname):
            return fname.split("_")[-1].replace(".npy", "")

        lr_dict = {get_date(f): os.path.join(lr_dir, f) for f in os.listdir(lr_dir) if f.endswith(".npy")}
        hr_dict = {get_date(f): os.path.join(hr_dir, f) for f in os.listdir(hr_dir) if f.endswith(".npy")}

        dates = sorted(set(lr_dict) & set(hr_dict))
        assert len(dates) > 0, f"No matching .npy dates found between {lr_dir} and {hr_dir}"

        self.lr_files = [lr_dict[d] for d in dates]
        self.hr_files = [hr_dict[d] for d in dates]
        self.norm_mode = norm_mode
        self.pre_upsample = pre_upsample
        self.vmin = vmin
        self.vmax = vmax

    def extract(self, data):
        if isinstance(data, dict):
            for v in data.values():
                if isinstance(v, np.ndarray):
                    return v
        if isinstance(data, np.ndarray) and data.dtype == object:
            return self.extract(data.item())
        if isinstance(data, np.ndarray):
            return data
        raise ValueError("Unsupported .npy data format")

    def normalize(self, x):
        scaled = (x - self.vmin) / (self.vmax - self.vmin)
        return (2.0 * scaled - 1.0) if self.norm_mode == "-1_1" else scaled

    def __len__(self):
        return len(self.lr_files)

    def __getitem__(self, idx):
        lr = np.squeeze(np.array(self.extract(np.load(self.lr_files[idx], allow_pickle=True)), dtype=np.float32))
        hr = np.squeeze(np.array(self.extract(np.load(self.hr_files[idx], allow_pickle=True)), dtype=np.float32))

        lr = torch.from_numpy(self.normalize(lr)).unsqueeze(0)
        hr = torch.from_numpy(self.normalize(hr)).unsqueeze(0)

        if self.pre_upsample:
            lr = F.interpolate(lr.unsqueeze(0), size=hr.shape[-2:], mode="bicubic", align_corners=False).squeeze(0)

        return lr, hr

############################################
# MODEL BUILDER
############################################

def build_models(model_name, device, rank):
    if model_name == "realesrgan":
        G = DDP(RRDBNet().to(device), device_ids=[rank])
        D = DDP(RealESRGANDiscriminator().to(device), device_ids=[rank])
        return G, D
    elif model_name == "srgan":
        G = DDP(SRGANGenerator().to(device), device_ids=[rank])
        D = DDP(SRGANDiscriminator().to(device), device_ids=[rank])
        return G, D
    elif model_name == "sinsr":
        return DDP(SinSR_UNet().to(device), device_ids=[rank]), None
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
    parser = argparse.ArgumentParser(description="Unified OISST Super-Resolution DDP Trainer")
    parser.add_argument("--model", type=str, required=True, choices=list(MODEL_DEFAULTS.keys()))
    parser.add_argument("--data_dir", type=str, default=BASE, help="Root directory containing train/ and val/")
    parser.add_argument("--epochs", type=int, default=None, help="Override default total epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override default batch size per GPU")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--save_every", type=int, default=500, help="Checkpoint interval in epochs")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pth file to resume from")
    parser.add_argument("--force_start_epoch", type=int, default=2001, help="Fallback start epoch if checkpoint lacks epoch key")
    args = parser.parse_args()

    cfg = MODEL_DEFAULTS[args.model]
    total_epochs = args.epochs or cfg["epochs"]
    batch_size = args.batch_size or cfg["batch_size"]
    is_gan = cfg["is_gan"]

    ckpt_dir = f"sst_ckpt_{args.model}"
    csv_log = f"loss_log_{args.model}.csv"

    # DDP Init
    dist.init_process_group("nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", dist.get_rank()))
    rank = dist.get_rank()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    # Data
    train_dataset = SSTDataset(
        os.path.join(args.data_dir, "train", "LR"),
        os.path.join(args.data_dir, "train", "HR"),
        norm_mode=cfg["norm"],
        pre_upsample=cfg["pre_upsample"],
    )
    val_dataset = SSTDataset(
        os.path.join(args.data_dir, "val", "LR"),
        os.path.join(args.data_dir, "val", "HR"),
        norm_mode=cfg["norm"],
        pre_upsample=cfg["pre_upsample"],
    )

    sampler = DistributedSampler(train_dataset)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=2, pin_memory=True) if rank == 0 else None

    # Models & Optimizers
    G, D = build_models(args.model, device, local_rank)
    g_opt = optim.Adam(G.parameters(), lr=args.lr)
    d_opt = optim.Adam(D.parameters(), lr=args.lr) if is_gan else None

    l1_loss = nn.L1Loss()
    adv_loss_fn = nn.BCEWithLogitsLoss() if args.model == "realesrgan" else nn.BCELoss()

    # Resume Logic
    start_epoch = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        if isinstance(ckpt, dict) and ("generator" in ckpt or "G" in ckpt or "model" in ckpt):
            if is_gan:
                g_key = "generator" if "generator" in ckpt else "G"
                d_key = "discriminator" if "discriminator" in ckpt else "D"
                G.module.load_state_dict(ckpt[g_key])
                D.module.load_state_dict(ckpt[d_key])
                if "g_opt" in ckpt: g_opt.load_state_dict(ckpt["g_opt"])
                if "d_opt" in ckpt: d_opt.load_state_dict(ckpt["d_opt"])
            else:
                G.module.load_state_dict(ckpt["model"])
                if "optimizer" in ckpt: g_opt.load_state_dict(ckpt["optimizer"])
            start_epoch = ckpt.get("epoch", args.force_start_epoch - 1) + 1
        else:
            G.module.load_state_dict(ckpt)
            start_epoch = args.force_start_epoch

        if rank == 0:
            print(f"[{args.model.upper()}] Resumed from {args.resume} -> starting at epoch {start_epoch}")

    # Logging Init
    if rank == 0:
        os.makedirs(ckpt_dir, exist_ok=True)
        file_mode = "a" if (args.resume and os.path.exists(csv_log)) else "w"
        with open(csv_log, file_mode, newline="") as f:
            writer = csv.writer(f)
            if file_mode == "w":
                if is_gan:
                    writer.writerow(["epoch", "train_g_loss", "train_d_loss", "val_l1_loss"])
                else:
                    writer.writerow(["epoch", "train_loss", "val_loss"])

    # Epoch Loop
    for epoch in range(start_epoch, total_epochs + 1):
        sampler.set_epoch(epoch)
        G.train()
        if is_gan:
            D.train()

        g_loss_total = 0.0
        d_loss_total = 0.0

        for lr, hr in train_loader:
            lr, hr = lr.to(device, non_blocking=True), hr.to(device, non_blocking=True)

            if is_gan:
                # 1. Train Discriminator
                with torch.no_grad():
                    fake_hr = G(lr)

                d_opt.zero_grad()
                pred_real = D(hr)
                pred_fake = D(fake_hr.detach())

                if args.model == "realesrgan":
                    d_loss = 0.5 * (
                        adv_loss_fn(pred_real, torch.ones_like(pred_real))
                        + adv_loss_fn(pred_fake, torch.zeros_like(pred_fake))
                    )
                else:  # srgan
                    d_loss = adv_loss_fn(pred_real, torch.ones_like(pred_real)) + adv_loss_fn(
                        pred_fake, torch.zeros_like(pred_fake)
                    )
                d_loss.backward()
                d_opt.step()

                # 2. Train Generator
                g_opt.zero_grad()
                fake_hr = G(lr)
                pred_fake = D(fake_hr)
                adv_weight = 0.01 if args.model == "realesrgan" else 1e-3
                g_loss = l1_loss(fake_hr, hr) + adv_weight * adv_loss_fn(pred_fake, torch.ones_like(pred_fake))
                g_loss.backward()
                g_opt.step()

                g_loss_total += g_loss.item()
                d_loss_total += d_loss.item()

            else:
                g_opt.zero_grad()
                pred = G(lr)
                loss = compute_non_gan_loss(args.model, pred, hr)
                loss.backward()
                g_opt.step()
                g_loss_total += loss.item()

        g_loss_total /= len(train_loader)
        if is_gan:
            d_loss_total /= len(train_loader)

        # Validation & Checkpointing (Rank 0)
        if rank == 0:
            G.eval()
            val_loss = 0.0
            with torch.no_grad():
                for lr, hr in val_loader:
                    lr, hr = lr.to(device, non_blocking=True), hr.to(device, non_blocking=True)
                    sr = G(lr)
                    if is_gan:
                        val_loss += l1_loss(sr, hr).item()
                    else:
                        val_loss += compute_non_gan_loss(args.model, sr, hr).item()

            val_loss /= len(val_loader)

            if is_gan:
                print(f"[{args.model}] Epoch {epoch}/{total_epochs} | G: {g_loss_total:.6f} | D: {d_loss_total:.6f} | Val L1: {val_loss:.6f}")
                with open(csv_log, "a", newline="") as f:
                    csv.writer(f).writerow([epoch, g_loss_total, d_loss_total, val_loss])
            else:
                print(f"[{args.model}] Epoch {epoch}/{total_epochs} | Train: {g_loss_total:.6f} | Val: {val_loss:.6f}")
                with open(csv_log, "a", newline="") as f:
                    csv.writer(f).writerow([epoch, g_loss_total, val_loss])

            if epoch % args.save_every == 0:
                ckpt_path = f"{ckpt_dir}/{args.model}_epoch_{epoch}.pth"
                if is_gan:
                    torch.save({
                        "epoch": epoch,
                        "generator": G.module.state_dict(),
                        "discriminator": D.module.state_dict(),
                        "g_opt": g_opt.state_dict(),
                        "d_opt": d_opt.state_dict(),
                    }, ckpt_path)
                else:
                    torch.save({
                        "epoch": epoch,
                        "model": G.module.state_dict(),
                        "optimizer": g_opt.state_dict(),
                    }, ckpt_path)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()