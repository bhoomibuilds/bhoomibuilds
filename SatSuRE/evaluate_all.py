import argparse
import os
import csv
import numpy as np
import torch
import torch.nn.functional as F
import xarray as xr
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# 1. Import SST (1-channel) architectures
from models_sst.satsure import SatSuRE as SST_SatSuRE
from models_sst.srcnn import SRCNN as SST_SRCNN
from models_sst.mdsr import MDSR as SST_MDSR
from models_sst.srgan import Generator as SST_SRGAN
from models_sst.realesrgan import RRDBNet as SST_RealESRGAN
from models_sst.sinsr import SinSR_UNet as SST_SinSR

# 2. Import Wind (2-channel u10, v10) architectures
from models_wind.satsure import SatSuRE as Wind_SatSuRE
from models_wind.srcnn import SRCNN as Wind_SRCNN
from models_wind.mdsr import MDSR as Wind_MDSR
from models_wind.srgan import Generator as Wind_SRGAN
from models_wind.realesrgan import Generator as Wind_RealESRGAN
from models_wind.sinsr import SinSR_Model as Wind_SinSR

SST_REGISTRY = {
    "SatSuRE":     {"cls": SST_SatSuRE,     "ckpt": "sst_ckpt_satsure/satsure_epoch_2500.pth",       "norm": "0_1",  "pre_up": False},
    "SRCNN":       {"cls": SST_SRCNN,       "ckpt": "sst_ckpt_srcnn/srcnn_epoch_2500.pth",           "norm": "0_1",  "pre_up": True},
    "MDSR":        {"cls": SST_MDSR,        "ckpt": "sst_ckpt_mdsr/epoch_6000.pth",                  "norm": "0_1",  "pre_up": False},
    "SRGAN":       {"cls": SST_SRGAN,       "ckpt": "sst_ckpt_srgan_final/srgan_epoch_2500.pth",     "norm": "0_1",  "pre_up": False},
    "Real-ESRGAN": {"cls": SST_RealESRGAN,  "ckpt": "sst_ckpt_realesrgan/realesrgan_epoch_6000.pth", "norm": "0_1",  "pre_up": False},
    "SinSR":       {"cls": SST_SinSR,       "ckpt": "sst_ckpt_sinsr_improved/sinsr_epoch_6000.pth",  "norm": "-1_1", "pre_up": True},
}

WIND_REGISTRY = {
    "SatSuRE":     {"cls": Wind_SatSuRE,    "ckpt": "wind_uv_ckpt_satsure/satsure_epoch_6000.pth",       "norm": "none",   "pre_up": False},
    "SRCNN":       {"cls": Wind_SRCNN,      "ckpt": "wind_uv_ckpt_srcnn/srcnn_epoch_6000.pth",           "norm": "zscore", "pre_up": True},
    "MDSR":        {"cls": Wind_MDSR,       "ckpt": "wind_uv_ckpt_mdsr/mdsr_epoch_6000.pth",             "norm": "none",   "pre_up": False},
    "SRGAN":       {"cls": Wind_SRGAN,      "ckpt": "wind_uv_ckpt_srgan/srgan_epoch_6000.pth",           "norm": "minmax", "pre_up": False},
    "Real-ESRGAN": {"cls": Wind_RealESRGAN, "ckpt": "wind_uv_ckpt_realesrgan/realesrgan_epoch_6000.pth", "norm": "zscore", "pre_up": False},
    "SinSR":       {"cls": Wind_SinSR,      "ckpt": "wind_uv_ckpt_sinsr/sinsr_epoch_6000.pth",           "norm": "zscore", "pre_up": True},
}


# ============================================
# METRICS & HELPERS
# ============================================
def compute_metrics(pred, target, data_range=None):
    """Calculate PSNR, SSIM, RMSE, and Pearson correlation in physical units."""
    if data_range is None:
        data_range = float(target.max() - target.min())
        if data_range < 1e-8:
            data_range = 1.0

    psnr = peak_signal_noise_ratio(target, pred, data_range=data_range)
    ssim = structural_similarity(target, pred, data_range=data_range)
    rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
    corr = (
        float(np.corrcoef(pred.flatten(), target.flatten())[0, 1])
        if np.std(pred) > 1e-8 and np.std(target) > 1e-8
        else 0.0
    )
    return psnr, ssim, rmse, corr


def load_generator_weights(model, ckpt_path, device):
    """Load generator weights across raw state_dict, 'model', 'generator', or 'G' keys."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict):
        for key in ("generator", "G", "model"):
            if key in ckpt:
                model.load_state_dict(ckpt[key])
                return ckpt
    model.load_state_dict(ckpt)
    return ckpt if isinstance(ckpt, dict) else {}


def find_npy_by_date(folder, date_str):
    for f in os.listdir(folder):
        if date_str in f and f.endswith(".npy"):
            return os.path.join(folder, f)
    raise FileNotFoundError(f"No .npy file matching '{date_str}' in {folder}")


def extract_npy(data):
    if isinstance(data, dict):
        for v in data.values():
            if isinstance(v, np.ndarray):
                return v
    if isinstance(data, np.ndarray) and data.dtype == object:
        return extract_npy(data.item())
    return data


# ============================================
# OISST EVALUATION
# ============================================
def plot_sst_panel(lr, sr, hr, model_name, target_date, save_path):
    error = sr - hr
    vmin, vmax = 25.3, 28.15
    err_min, err_max = -0.5, 0.5
    extent = [60, 72, 5, 20]  # [lon_min, lon_max, lat_min, lat_max]

    plt.figure(figsize=(10, 8))

    plt.subplot(2, 2, 1)
    plt.title("LR-OISST (1°)")
    plt.imshow(lr, cmap="jet", vmin=vmin, vmax=vmax, extent=extent, origin="lower", interpolation="bilinear")
    plt.colorbar(label="°C")

    plt.subplot(2, 2, 2)
    plt.title(f"{model_name} ({target_date})")
    plt.imshow(sr, cmap="jet", vmin=vmin, vmax=vmax, extent=extent, origin="lower", interpolation="bilinear")
    plt.colorbar(label="°C")

    plt.subplot(2, 2, 3)
    plt.title("HR-OISST (0.25°)")
    plt.imshow(hr, cmap="jet", vmin=vmin, vmax=vmax, extent=extent, origin="lower", interpolation="bilinear")
    plt.colorbar(label="°C")

    plt.subplot(2, 2, 4)
    plt.title("Error (SR - HR)")
    plt.imshow(error, cmap="bwr", vmin=err_min, vmax=err_max, extent=extent, origin="lower")
    plt.colorbar(label="°C")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def evaluate_oisst(oisst_dir, target_date, output_dir, device, vmin=25.0, vmax=35.0):
    val_lr_dir = os.path.join(oisst_dir, "val", "LR")
    val_hr_dir = os.path.join(oisst_dir, "val", "HR")

    lr_raw = np.squeeze(extract_npy(np.load(find_npy_by_date(val_lr_dir, target_date), allow_pickle=True))).astype(np.float32)
    hr_raw = np.squeeze(extract_npy(np.load(find_npy_by_date(val_hr_dir, target_date), allow_pickle=True))).astype(np.float32)

    sst_out = os.path.join(output_dir, "oisst")
    os.makedirs(sst_out, exist_ok=True)
    summary_rows = []

    print(f"\n==================== OISST EVALUATION ({target_date}) ====================")
    for name, cfg in SST_REGISTRY.items():
        if not os.path.exists(cfg["ckpt"]):
            print(f"[OISST] {name:12s} | SKIPPED (missing {cfg['ckpt']})")
            continue

        model = cfg["cls"]().to(device)
        load_generator_weights(model, cfg["ckpt"], device)
        model.eval()

        # Normalize per model's training scheme
        scaled = (lr_raw - vmin) / (vmax - vmin)
        lr_norm = (2.0 * scaled - 1.0) if cfg["norm"] == "-1_1" else scaled
        lr_t = torch.from_numpy(lr_norm).unsqueeze(0).unsqueeze(0).to(device)

        if cfg["pre_up"]:
            lr_t = F.interpolate(lr_t, size=hr_raw.shape[-2:], mode="bicubic", align_corners=False)

        with torch.no_grad():
            sr_t = model(lr_t)

        sr_np = sr_t.squeeze().cpu().numpy()
        if cfg["norm"] == "-1_1":
            sr_np = (sr_np + 1.0) / 2.0
        pred = sr_np * (vmax - vmin) + vmin

        psnr, ssim, rmse, corr = compute_metrics(pred, hr_raw, data_range=(vmax - vmin))
        print(f"[OISST] {name:12s} | PSNR: {psnr:.2f} dB | SSIM: {ssim:.4f} | RMSE: {rmse:.4f} °C | Corr: {corr:.4f}")
        summary_rows.append(["OISST", name, f"{psnr:.4f}", f"{ssim:.4f}", f"{rmse:.4f}", f"{corr:.4f}"])

        plot_path = os.path.join(sst_out, f"oisst_{name.lower().replace('-', '_')}_{target_date}.png")
        plot_sst_panel(lr_raw, pred, hr_raw, name, target_date, plot_path)

    return summary_rows


# ============================================
# WIND (u10, v10) EVALUATION
# ============================================
def global_norm(arrays):
    mn = min(a.min() for a in arrays)
    mx = max(a.max() for a in arrays)
    return [(a - mn) / (mx - mn + 1e-8) for a in arrays]


def plot_wind_panel(lr_u, lr_v, sr_u, sr_v, hr_u, hr_v, model_name, target_time, save_path):
    err_u = np.abs(sr_u - hr_u)
    err_v = np.abs(sr_v - hr_v)

    lr_u_n, sr_u_n, hr_u_n = global_norm([lr_u, sr_u, hr_u])
    lr_v_n, sr_v_n, hr_v_n = global_norm([lr_v, sr_v, hr_v])
    err_u_n = (err_u - err_u.min()) / (err_u.max() - err_u.min() + 1e-8)
    err_v_n = (err_v - err_v.min()) / (err_v.max() - err_v.min() + 1e-8)

    plt.figure(figsize=(20, 10))
    ticks = np.arange(0.0, 1.01, 0.2)
    extent = [80, 90, 5, 15]

    def draw(data, title, cmap="jet"):
        im = plt.imshow(data, cmap=cmap, vmin=0.0, vmax=1.0, extent=extent, interpolation="bilinear")
        cbar = plt.colorbar(im)
        cbar.set_ticks(ticks)
        plt.title(title)
        plt.xlabel("Longitude")
        plt.ylabel("Latitude")

    plt.subplot(2, 4, 1); draw(lr_u_n, "U - LR")
    plt.subplot(2, 4, 2); draw(sr_u_n, f"U - {model_name}")
    plt.subplot(2, 4, 3); draw(hr_u_n, "U - HR")
    plt.subplot(2, 4, 4); draw(err_u_n, "U Error", cmap="gray_r")

    plt.subplot(2, 4, 5); draw(lr_v_n, "V - LR")
    plt.subplot(2, 4, 6); draw(sr_v_n, f"V - {model_name}")
    plt.subplot(2, 4, 7); draw(hr_v_n, "V - HR")
    plt.subplot(2, 4, 8); draw(err_v_n, "V Error", cmap="gray_r")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def evaluate_wind(wind_dir, target_time, output_dir, device):
    lr_u_raw = xr.open_dataset(os.path.join(wind_dir, "wind_u/val/LR/2020.nc"))["u10"].sel(time=target_time).values.astype(np.float32)
    lr_v_raw = xr.open_dataset(os.path.join(wind_dir, "wind_v/val/LR/2020.nc"))["v10"].sel(time=target_time).values.astype(np.float32)
    hr_u_raw = xr.open_dataset(os.path.join(wind_dir, "wind_u/val/HR/2020.nc"))["u10"].sel(time=target_time).values.astype(np.float32)
    hr_v_raw = xr.open_dataset(os.path.join(wind_dir, "wind_v/val/HR/2020.nc"))["v10"].sel(time=target_time).values.astype(np.float32)

    lr_stack = np.stack([lr_u_raw, lr_v_raw])
    hr_stack = np.stack([hr_u_raw, hr_v_raw])

    wind_out = os.path.join(output_dir, "wind")
    os.makedirs(wind_out, exist_ok=True)
    safe_time = target_time.replace(":", "-")
    summary_rows = []

    print(f"\n==================== WIND EVALUATION ({target_time}) ====================")
    for name, cfg in WIND_REGISTRY.items():
        if not os.path.exists(cfg["ckpt"]):
            print(f"[WIND]  {name:12s} | SKIPPED (missing {cfg['ckpt']})")
            continue

        model = cfg["cls"]().to(device)
        ckpt = load_generator_weights(model, cfg["ckpt"], device)
        model.eval()

        # Normalize per model's training scheme
        if cfg["norm"] == "zscore":
            mean, std = float(ckpt["mean"]), float(ckpt["std"])
            lr_norm = (lr_stack - mean) / (std + 1e-8)
        elif cfg["norm"] == "minmax":
            mn, mx = float(lr_stack.min()), float(lr_stack.max())
            lr_norm = (lr_stack - mn) / (mx - mn + 1e-8)
        else:
            lr_norm = lr_stack

        lr_t = torch.from_numpy(lr_norm).unsqueeze(0).to(device)
        if cfg["pre_up"]:
            lr_t = F.interpolate(lr_t, size=hr_stack.shape[-2:], mode="bilinear", align_corners=False)

        with torch.no_grad():
            if name == "SinSR":
                sr_t = model(lr_t, torch.zeros_like(lr_t))
            else:
                sr_t = model(lr_t)

        sr_np = sr_t.squeeze(0).cpu().numpy()

        # Denormalize back to physical m/s
        if cfg["norm"] == "zscore":
            pred = sr_np * std + mean
        elif cfg["norm"] == "minmax":
            hr_mn, hr_mx = float(hr_stack.min()), float(hr_stack.max())
            pred = sr_np * (hr_mx - hr_mn + 1e-8) + hr_mn
        else:
            pred = sr_np

        pred_u, pred_v = pred[0], pred[1]
        psnr_u, ssim_u, rmse_u, corr_u = compute_metrics(pred_u, hr_u_raw)
        psnr_v, ssim_v, rmse_v, corr_v = compute_metrics(pred_v, hr_v_raw)

        # Wind speed magnitude metrics
        pred_spd = np.sqrt(pred_u**2 + pred_v**2)
        hr_spd = np.sqrt(hr_u_raw**2 + hr_v_raw**2)
        psnr_s, ssim_s, rmse_s, corr_s = compute_metrics(pred_spd, hr_spd)

        print(
            f"[WIND]  {name:12s} | U-RMSE: {rmse_u:.4f} | V-RMSE: {rmse_v:.4f} | "
            f"Speed PSNR: {psnr_s:.2f} dB | SSIM: {ssim_s:.4f} | RMSE: {rmse_s:.4f} m/s | Corr: {corr_s:.4f}"
        )
        summary_rows.append([
            "WIND", name, f"{psnr_s:.4f}", f"{ssim_s:.4f}", f"{rmse_s:.4f}", f"{corr_s:.4f}",
            f"{rmse_u:.4f}", f"{rmse_v:.4f}"
        ])

        plot_path = os.path.join(wind_out, f"wind_{name.lower().replace('-', '_')}_{safe_time}.png")
        plot_wind_panel(lr_u_raw, lr_v_raw, pred_u, pred_v, hr_u_raw, hr_v_raw, name, target_time, plot_path)

    return summary_rows


# ============================================
# MAIN
# ============================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate 6 SR models on OISST and Wind datasets")
    parser.add_argument("--oisst_dir", type=str, default="./data/OISST")
    parser.add_argument("--wind_dir", type=str, default="./data/wind")
    parser.add_argument("--oisst_date", type=str, default="2017-01-01")
    parser.add_argument("--wind_time", type=str, default="2020-06-06T16:00:00")
    parser.add_argument("--output_dir", type=str, default="./eval_results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    sst_rows = evaluate_oisst(args.oisst_dir, args.oisst_date, args.output_dir, device)
    wind_rows = evaluate_wind(args.wind_dir, args.wind_time, args.output_dir, device)

    # Save combined benchmark metrics CSV
    csv_path = os.path.join(args.output_dir, "all_models_metrics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Dataset", "Model", "PSNR_dB", "SSIM", "RMSE", "Pearson_Corr", "U_RMSE", "V_RMSE"])
        for r in sst_rows:
            writer.writerow(r + ["-", "-"])
        for r in wind_rows:
            writer.writerow(r)

    print(f"\nSaved combined metrics table -> {csv_path}")