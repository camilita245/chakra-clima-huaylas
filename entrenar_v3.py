"""Código V3 enviado por Camila (score Kaggle 0.40451).
Copia literal, salvo MODELS_DIR / SUBMISSION_PATH para no pisar el modelo que usa la app."""
import os
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
DATA_DIR = "data"
MODELS_DIR = "models_v3"
SUBMISSION_PATH = "submission_v3.csv"

EPOCHS = 40
BATCH_SIZE = 32
LR = 1.2e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def make_windows(X, k=3):
    if X.ndim == 5:
        return X
    idx = np.arange(len(X))
    return np.stack([X[np.clip(idx - (k - 1 - j), 0, None)] for j in range(k)], axis=1)


def extract_time_features(times_arr):
    feats = []
    for t in times_arr:
        dt = datetime.strptime(str(t)[:10], "%Y%m%d%H")
        h_ang = 2.0 * np.pi * dt.hour / 24.0
        d_ang = 2.0 * np.pi * dt.timetuple().tm_yday / 365.25
        feats.append([np.sin(h_ang), np.cos(h_ang), np.sin(d_ang), np.cos(d_ang)])
    return np.asarray(feats, dtype=np.float32)


def _suavizar(a, k=9):
    p = k // 2
    ap = np.pad(a, p, mode="edge")
    out = np.zeros_like(a, dtype=np.float32)
    for di in range(k):
        for dj in range(k):
            out += ap[di:di + a.shape[0], dj:dj + a.shape[1]]
    return out / (k * k)


def build_grid(static):
    lat_g = static["gfs_lats"][::-1].astype(np.float32)
    lon_g = static["gfs_lons"].astype(np.float32)
    wrf_lats = static["wrf_lats"].astype(np.float32)
    wrf_lons = static["wrf_lons"].astype(np.float32)

    y_norm = 2.0 * (wrf_lats - lat_g[0]) / (lat_g[-1] - lat_g[0]) - 1.0
    x_norm = 2.0 * (wrf_lons - lon_g[0]) / (lon_g[-1] - lon_g[0]) - 1.0
    YY, XX = np.meshgrid(y_norm, x_norm, indexing="ij")
    grid = np.stack([XX, YY], axis=-1)[None, ...]
    return torch.from_numpy(grid).float()


def build_static_tensor(static):
    """8 canales estáticos: dem, anom9, anom21, grad_lat, grad_lon, slope, lat, lon."""
    dem = static["dem"].astype(np.float32)
    dem_anom9 = dem - _suavizar(dem, k=9)
    dem_anom21 = dem - _suavizar(dem, k=21)
    grad_lat, grad_lon = np.gradient(dem)
    slope = np.sqrt(grad_lat**2 + grad_lon**2)
    lats = static["wrf_lats"].astype(np.float32)
    lons = static["wrf_lons"].astype(np.float32)
    LA, LO = np.meshgrid(lats, lons, indexing="ij")

    feats = []
    for arr in [dem, dem_anom9, dem_anom21, grad_lat, grad_lon, slope, LA, LO]:
        feats.append((arr - arr.mean()) / (arr.std() + 1e-6))
    st = np.stack(feats, axis=0)[None, ...]
    return torch.from_numpy(st).float(), torch.from_numpy(dem_anom9).float()


def align_gfs_to_wrf(x_gfs, grid):
    x = torch.flip(x_gfs, dims=[2])
    B = x.shape[0]
    x_ch = x.permute(0, 1, 4, 2, 3).reshape(B, 12, 17, 13)
    g = grid.expand(B, -1, -1, -1)
    x_aligned = F.grid_sample(x_ch, g, mode="bilinear", align_corners=True)
    x_t = x_aligned[:, 8:12, :, :].permute(0, 2, 3, 1)
    return x_aligned, x_t


class SEBlock(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, max(ch // r, 8), 1),
            nn.GELU(),
            nn.Conv2d(max(ch // r, 8), ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class ResSEBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
        )
        self.se = SEBlock(out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.se(self.conv(x)) + self.skip(x))


class DownscalingUNetV3(nn.Module):
    def __init__(self, base=64):
        super().__init__()
        self.gfs_enc = nn.Sequential(
            nn.Conv2d(20, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.enc1 = ResSEBlock(56, base)
        self.enc2 = ResSEBlock(base, base * 2)
        self.enc3 = ResSEBlock(base * 2, base * 4)
        self.bottleneck = ResSEBlock(base * 4, base * 4)

        self.dec3 = ResSEBlock(base * 4 + base * 4, base * 2)
        self.dec2 = ResSEBlock(base * 2 + base * 2, base)
        self.dec1 = ResSEBlock(base + base, base)
        self.head = nn.Conv2d(base, 4, kernel_size=1)

    def forward(self, x_gfs_norm, x_base_t, t_feat, x_static, grid, res_mean, res_std):
        B = x_gfs_norm.shape[0]
        x_flip = torch.flip(x_gfs_norm, dims=[2])
        dx1 = (x_flip[:, 2] - x_flip[:, 1]).permute(0, 3, 1, 2)
        dx2 = (x_flip[:, 1] - x_flip[:, 0]).permute(0, 3, 1, 2)
        x_ch = x_flip.permute(0, 1, 4, 2, 3).reshape(B, 12, 17, 13)

        gfs_ctx = self.gfs_enc(torch.cat([x_ch, dx1, dx2], dim=1))
        g = grid.expand(B, -1, -1, -1)
        gfs_ctx_w = F.grid_sample(gfs_ctx, g, mode="bilinear", align_corners=True)
        gfs_loc_w = F.grid_sample(x_ch, g, mode="bilinear", align_corners=True)

        s = x_static.expand(B, -1, -1, -1)
        t_map = t_feat[:, :, None, None].expand(B, 4, 70, 35)

        x0 = torch.cat([gfs_ctx_w, gfs_loc_w, s, t_map], dim=1)
        e1 = self.enc1(x0)
        e2 = self.enc2(F.avg_pool2d(e1, 2, ceil_mode=True))
        e3 = self.enc3(F.avg_pool2d(e2, 2, ceil_mode=True))
        b = self.bottleneck(F.avg_pool2d(e3, 2, ceil_mode=True))

        u3 = F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))
        u2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        delta_norm = self.head(d1).permute(0, 2, 3, 1)
        return x_base_t + delta_norm * res_std + res_mean


def compute_r2(preds, trues):
    r2s = []
    for c in range(4):
        p = preds[..., c].ravel()
        y = trues[..., c].ravel()
        ss_res = np.sum((y - p) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2) + 1e-8
        r2s.append(1.0 - ss_res / ss_tot)
    return r2s, float(np.mean(r2s))
