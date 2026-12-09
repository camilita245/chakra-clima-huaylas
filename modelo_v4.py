"""V4: igual que V3 pero con ventana GFS t-2..t+2 (usa horas futuras del mismo pronóstico)."""
import os
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_windows(X, k=3, fut=0):
    """Frames t-(k-1)..t+fut (fut>0 usa horas futuras del mismo pronóstico GFS)."""
    if X.ndim == 5:
        return X
    idx = np.arange(len(X))
    offs = list(range(-(k - 1), fut + 1))
    return np.stack([X[np.clip(idx + o, 0, len(X) - 1)] for o in offs], axis=1)


def hour_features(times_arr):
    hours = np.array([int(str(t)[8:10]) for t in times_arr], dtype=np.float32)
    ang = 2.0 * np.pi * hours / 24.0
    return np.stack([np.sin(ang), np.cos(ang)], axis=-1).astype(np.float32)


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


def align_gfs_to_wrf(x_gfs, grid, t_idx=-1):
    x = torch.flip(x_gfs, dims=[2])
    B, nf = x.shape[0], x.shape[1]
    x_ch = x.permute(0, 1, 4, 2, 3).reshape(B, nf * 4, 17, 13)
    g = grid.expand(B, -1, -1, -1)
    x_aligned = F.grid_sample(x_ch, g, mode="bilinear", align_corners=True)
    ti = t_idx % nf
    x_t = x_aligned[:, ti * 4:(ti + 1) * 4, :, :].permute(0, 2, 3, 1)
    return x_aligned, x_t


class SEBlock(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, max(ch // r, 8), 1), nn.GELU(),
                                nn.Conv2d(max(ch // r, 8), ch, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)


class ResSEBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.GELU(),
                                  nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch))
        self.se = SEBlock(out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.se(self.conv(x)) + self.skip(x))


class DownscalingUNetV4(nn.Module):
    def __init__(self, base=64, n_t=2, nf=5):
        super().__init__()
        self.n_t = n_t
        self.nf = nf
        self.gfs_enc = nn.Sequential(nn.Conv2d(nf * 4 + (nf - 1) * 4, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
                                     nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU())
        self.enc1 = ResSEBlock(32 + nf * 4 + 8 + n_t, base)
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
        nf = self.nf
        dxs = [(x_flip[:, k + 1] - x_flip[:, k]).permute(0, 3, 1, 2) for k in range(nf - 1)]
        x_ch = x_flip.permute(0, 1, 4, 2, 3).reshape(B, nf * 4, 17, 13)
        gfs_ctx = self.gfs_enc(torch.cat([x_ch] + dxs, dim=1))
        g = grid.expand(B, -1, -1, -1)
        gfs_ctx_w = F.grid_sample(gfs_ctx, g, mode="bilinear", align_corners=True)
        gfs_loc_w = F.grid_sample(x_ch, g, mode="bilinear", align_corners=True)
        s = x_static.expand(B, -1, -1, -1)
        t_map = t_feat[:, :self.n_t, None, None].expand(B, self.n_t, 70, 35)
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
