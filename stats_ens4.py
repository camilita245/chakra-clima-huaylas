"""Regenera las estadísticas de normalización de la familia ens4 (models_v3/full_s1..s4) con la receta exacta
de exp_v3.py (--full 1 --f64 1): 100 % del train, cálculo en float64. Guarda models/norm_stats_ens4.npz."""
import os

import numpy as np
import torch

from entrenar_v3 import align_gfs_to_wrf, build_grid, build_static_tensor, make_windows

assert not os.path.exists("models/norm_stats_ens4.npz"), "ya existe"
static = dict(np.load("DATA/static.npz"))
train = np.load("DATA/train.npz")
X = make_windows(train["X"].astype(np.float32))
Y = train["Y"].astype(np.float32)
grid = build_grid(static)
_, dem_anom = build_static_tensor(static)
dem_anom = dem_anom.numpy()
out = []
with torch.no_grad():
    for i in range(0, len(X), 128):
        xt = align_gfs_to_wrf(torch.from_numpy(X[i:i + 128]), grid)[1].numpy()
        xt[..., 1] -= 0.0065 * dem_anom[None]
        out.append(xt)
Xb = np.concatenate(out)
dt = np.float64
f32 = lambda v: np.asarray(v, dtype=np.float32)
x_mean = f32(X.mean(axis=(0, 1, 2, 3), keepdims=True, dtype=dt))
x_std = f32(X.astype(dt).std(axis=(0, 1, 2, 3), keepdims=True) + 1e-6)
res = (Y - Xb).astype(dt)
res_mean = f32(res.mean(axis=(0, 1, 2), keepdims=True))
res_std = f32(res.std(axis=(0, 1, 2), keepdims=True) + 1e-6)
print("res_mean", res_mean.flatten().round(3), "res_std", res_std.flatten().round(3))
np.savez("models/norm_stats_ens4.npz", x_mean=x_mean, x_std=x_std, res_mean=res_mean, res_std=res_std)
print("Listo: models/norm_stats_ens4.npz")
