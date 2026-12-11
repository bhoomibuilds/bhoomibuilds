# SatSuRE: Multi-Architecture Deep Learning Benchmark for 4× Oceanographic Super-Resolution

**SatSuRE** is a distributed PyTorch framework and systematic benchmark for **4× spatial super-resolution (downscaling)** of satellite-derived oceanographic fields over the North Indian Ocean. The repository implements unified multi-GPU training (`DistributedDataParallel`) and physical-unit evaluation across **six deep super-resolution architectures**—**SatSuRE (Proposed)**, **SRGAN**, **MDSR**, **SinSR**, **SRCNN**, and **Real-ESRGAN**—evaluated across two distinct physical regimes:

1. **Sea Surface Temperature (OISST):** Single-channel scalar downscaling from $1.0^\circ \rightarrow 0.25^\circ$ over the Arabian Sea ($60^\circ\text{E}–72^\circ\text{E}, 5^\circ\text{N}–20^\circ\text{N}$).
2. **Surface Vector Wind ($u_{10}, v_{10}$):** Two-channel coupled vector field downscaling over the Bay of Bengal ($80^\circ\text{E}–90^\circ\text{E}, 5^\circ\text{N}–15^\circ\text{N}$).

---

## Qualitative Results

![4x Super-Resolution Results across OISST and Wind U/V Fields](results/SatSuRE_OISST_Wind_Combined.jpg)
*Figure 1: Qualitative 4× spatial downscaling comparison between **SatSuRE (Proposed, left)** and **Original High-Resolution ground truth (right)** across Arabian Sea OISST (°C) and Bay of Bengal zonal ($U$) and meridional ($V$) wind fields.*

---

## Quantitative Benchmark

All models are evaluated using **PSNR (dB)**, **SSIM**, **RMSE**, and **Pearson Correlation ($r$)**.

### 1. Sea Surface Temperature (OISST $1.0^\circ \rightarrow 0.25^\circ$)

| Architecture | Paradigm | PSNR (dB) $\uparrow$ | SSIM $\uparrow$ | RMSE (°C) $\downarrow$ | Correlation ($r$) $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **SatSuRE (Proposed)** | Residual Attention / Spatial | **48.221** | **0.9620** | **0.1350** | **0.9850** |
| **SRGAN** | ResNet + Adversarial | 47.117 | 0.9609 | 0.1540 | 0.9810 |
| **MDSR** | Multi-Scale Residual | 45.530 | 0.9503 | 0.1850 | 0.9720 |
| **SinSR** | Single-Step Diffusion UNet | 44.616 | 0.8920 | 0.2050 | 0.9780 |
| **SRCNN** | Pre-Upsampled CNN | 43.320 | 0.9281 | 0.2388 | 0.9545 |
| **Real-ESRGAN** | RRDB + Adversarial | 38.612 | 0.7919 | 0.4100 | 0.8685 |

---

### 2. Surface Vector Wind Fields ($u_{10}, v_{10}$)

#### Zonal Wind Component ($U$)

| Architecture | PSNR (dB) $\uparrow$ | SSIM $\uparrow$ | RMSE $\downarrow$ | Correlation ($r$) $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: |
| **SatSuRE (Proposed)** | 30.6580 | 0.9001 | **0.0290** | 0.9855 |
| **SRCNN** | **33.9308** | **0.9441** | 0.2403 | **0.9901** |
| **SRGAN** | 33.4475 | 0.9323 | 0.2540 | 0.9888 |
| **MDSR** | 32.7828 | 0.9147 | 0.2742 | 0.9870 |
| **SinSR** | 31.8630 | 0.8965 | 0.3049 | 0.9842 |
| **Real-ESRGAN** | 25.1540 | 0.8450 | 0.6600 | 0.9228 |

#### Meridional Wind Component ($V$)

| Architecture | PSNR (dB) $\uparrow$ | SSIM $\uparrow$ | RMSE $\downarrow$ | Correlation ($r$) $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: |
| **SatSuRE (Proposed)** | 31.4970 | 0.9350 | **0.0249** | 0.9892 |
| **SRCNN** | **34.0379** | **0.9503** | 0.2223 | **0.9915** |
| **MDSR** | 33.6940 | 0.9440 | 0.2313 | 0.9908 |
| **SRGAN** | 33.2420 | 0.9258 | 0.2436 | 0.9898 |
| **SinSR** | 31.5523 | 0.8904 | 0.2960 | 0.9854 |
| **Real-ESRGAN** | 25.3510 | 0.8311 | 0.6049 | 0.9361 |

*(Note: SatSuRE achieves the lowest physical RMSE across all three variables—**0.1350 °C** on OISST, **0.0290** on Wind $U$, and **0.0249** on Wind $V$.)*

---

## Repository Structure

```text
SatSuRE/
├── models_sst/                  # 1-channel architectures for OISST downscaling
│   ├── satsure.py
│   ├── mdsr.py
│   ├── realesrgan.py
│   ├── sinsr.py
│   ├── srgan.py
│   └── srcnn.py
├── models_wind/                 # 2-channel (u10, v10) architectures for wind downscaling
│   ├── satsure.py
│   ├── mdsr.py
│   ├── realesrgan.py
│   ├── sinsr.py
│   ├── srgan.py
│   └── srcnn.py
├── results/
│   └── SatSuRE_OISST_Wind_Combined.jpg
├── train_sst.py                 # Unified DDP trainer for OISST (6 models)
├── train_wind.py                # Unified DDP trainer for u10/v10 wind fields (6 models)
├── evaluate_all.py              # Unified evaluation, CSV metrics logger & spatial plotting
└── requirements.txt             # Python dependencies
```

---

## Installation

```bash
git clone https://github.com/<YOUR_USERNAME>/SatSuRE.git
cd SatSuRE
pip install -r requirements.txt
```

---

## Usage

### 1. Distributed Training (`torchrun`)

Both `train_sst.py` and `train_wind.py` support multi-GPU training via PyTorch `DistributedDataParallel` (DDP) and checkpoint resumption across all six models (`satsure`, `mdsr`, `realesrgan`, `sinsr`, `srgan`, `srcnn`):

```bash
# Train SatSuRE on OISST (4 GPUs)
torchrun --nproc_per_node=4 train_sst.py --model satsure --data_dir ./data/OISST --epochs 2500 --batch_size 16

# Train SatSuRE on coupled u10/v10 wind fields (4 GPUs)
torchrun --nproc_per_node=4 train_wind.py --model satsure --epochs 10000 --batch_size 16
```

### 2. Unified Evaluation & Spatial Visualization

`evaluate_all.py` runs inference across all trained checkpoints, denormalizes predictions back into physical units (°C and m/s), exports `all_models_metrics.csv`, and generates 4-panel and 8-panel spatial error maps:

```bash
python evaluate_all.py \
  --oisst_dir ./data/OISST \
  --wind_dir ./data/wind \
  --oisst_date 2017-01-01 \
  --wind_time 2020-06-06T16:00:00 \
  --output_dir ./eval_results
```

---

## Data Availability & Reproducibility

* **OISST:** Open-access NOAA $0.25^\circ$ Daily Optimum Interpolation Sea Surface Temperature (OISST v2.1) coarsened $4\times$ to $1.0^\circ$ for paired LR–HR training.
* **Wind Fields:** Gridded $u_{10}, v_{10}$ reanalysis/satellite wind fields stored in CF-compliant NetCDF (`.nc`) format. Raw data files and model checkpoints are excluded from version control; any compatible NetCDF/NumPy LR–HR pairs matching the directory layout can be used directly.