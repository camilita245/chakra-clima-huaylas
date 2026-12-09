"""Experimentos sobre el modelo V3 (entrenar_v3.py) con validación TEMPORAL.

El test de Kaggle es jul-ago y el train feb-jun, así que validar con los últimos días
de junio imita mejor el leaderboard que la validación intercalada.

Uso:
  python exp_v3.py --tag a --doy 1 --epochs 25              # valida con últimos 14 días
  python exp_v3.py --tag full_s1 --full 1 --seed 1          # entrena con 100% y guarda pred. de test
Guarda en models_v3/: <tag>.pt, pred_<tag>.npz (val y/o test)
"""
import argparse
import os
import time
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from entrenar_v3 import (DATA_DIR, make_windows, extract_time_features, build_grid,
                         build_static_tensor, align_gfs_to_wrf, DownscalingUNetV3, compute_r2)

p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--epochs", type=int, default=25)
p.add_argument("--base", type=int, default=64)
p.add_argument("--lr", type=float, default=1.2e-3)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--doy", type=int, default=1, help="1 = usar día del año (sin/cos); 0 = ponerlo a cero")
p.add_argument("--val_days", type=int, default=14)
p.add_argument("--full", type=int, default=0, help="1 = entrenar con todo el train")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--threads", type=int, default=8)
p.add_argument("--f64", type=int, default=1, help="1 = estadísticas de normalización en float64")
p.add_argument("--tau", type=float, default=0, help="peso por recencia (días); 0 = desactivado")
p.add_argument("--floor", type=float, default=0.3)
p.add_argument("--max_batches", type=int, default=0, help="solo para medir tiempos")
a = p.parse_args()

torch.set_num_threads(a.threads)
torch.manual_seed(a.seed); np.random.seed(a.seed)
OUT = "models_v3"
os.makedirs(OUT, exist_ok=True)

static = dict(np.load(os.path.join(DATA_DIR, "static.npz")))
train = np.load(os.path.join(DATA_DIR, "train.npz"))
test = np.load(os.path.join(DATA_DIR, "test.npz"))
X = make_windows(train["X"].astype(np.float32))
Y = train["Y"].astype(np.float32)
Xte = make_windows(test["X"].astype(np.float32))
T = extract_time_features(train["times"].astype(str))
Tte = extract_time_features(test["times"].astype(str))
if not a.doy:
    T[:, 2:] = 0.0
    Tte[:, 2:] = 0.0

grid = build_grid(static)
xs, dem_anom = build_static_tensor(static)
dem_anom = dem_anom.numpy()


def base_t(Xa):
    out = []
    with torch.no_grad():
        for i in range(0, len(Xa), 128):
            xt = align_gfs_to_wrf(torch.from_numpy(Xa[i:i + 128]), grid)[1].numpy()
            xt[..., 1] -= 0.0065 * dem_anom[None]
            out.append(xt)
    return np.concatenate(out)


Xb, Xte_b = base_t(X), base_t(Xte)

n = len(X)
if a.full:
    tr = np.arange(n); va = np.arange(n - a.val_days * 24, n)  # va solo informativo (está en train)
else:
    tr = np.arange(n - a.val_days * 24); va = np.arange(n - a.val_days * 24, n)

# OJO: en float32, numpy acumula mal sobre axis=(0,1,2) (y_std de T salía 16.7 en vez de 5.7).
# Con --f64 1 las estadísticas se calculan en float64 y luego se pasan a float32.
dt = np.float64 if a.f64 else np.float32
f32 = lambda v: np.asarray(v, dtype=np.float32)
x_mean = f32(X[tr].mean(axis=(0, 1, 2, 3), keepdims=True, dtype=dt))
x_std = f32(X[tr].astype(dt).std(axis=(0, 1, 2, 3), keepdims=True) + 1e-6)
res = (Y[tr] - Xb[tr]).astype(dt)
res_mean = f32(res.mean(axis=(0, 1, 2), keepdims=True))
res_std = f32(res.std(axis=(0, 1, 2), keepdims=True) + 1e-6)
del res
Xn, Xte_n = (X - x_mean) / x_std, (Xte - x_mean) / x_std
rm, rs = torch.from_numpy(res_mean), torch.from_numpy(res_std)
y_std = torch.from_numpy(f32(Y[tr].astype(dt).std(axis=(0, 1, 2), keepdims=True) + 1e-6))
print("y_std", y_std.flatten().numpy().round(3), "res_mean", res_mean.flatten().round(3),
      "res_std", res_std.flatten().round(3), flush=True)

# Peso por recencia: los datos más cercanos a julio pesan más (--tau en días; 0 = sin peso)
age_days = (n - 1 - np.arange(n)) / 24.0
W = np.ones(n, dtype=np.float32)
if a.tau > 0:
    W = (a.floor + (1 - a.floor) * np.exp(-age_days / a.tau)).astype(np.float32)
W = W / W[tr].mean()

r2b, mb = compute_r2(Xb[va], Y[va])
print(f"[base GFS+lapse] val_R2 {mb:.4f} ({' '.join(f'{v:.3f}' for v in r2b)})", flush=True)

ds = TensorDataset(*(torch.from_numpy(v[tr]) for v in (Xn, Xb, T, Y, W)))
loader = DataLoader(ds, batch_size=a.bs, shuffle=True, drop_last=True)
model = DownscalingUNetV3(base=a.base)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=3e-4)
steps = a.epochs * len(loader)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)


def predict(xn, xb, tf):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(xn), 64):
            out.append(model(torch.from_numpy(xn[i:i + 64]), torch.from_numpy(xb[i:i + 64]),
                             torch.from_numpy(tf[i:i + 64]), xs, grid, rm, rs).numpy())
    return np.concatenate(out)


best = -1e9
for ep in range(1, a.epochs + 1):
    model.train(); t0 = time.time(); tl = 0.0; nb = 0
    for xn, xb, tf, y, w in loader:
        opt.zero_grad()
        loss = (((model(xn, xb, tf, xs, grid, rm, rs) - y) / y_std).pow(2).mean(dim=(1, 2, 3)) * w).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()
        tl += loss.item(); nb += 1
        if a.max_batches and nb >= a.max_batches:
            print(f"{nb} batches en {time.time() - t0:.1f}s -> época completa ~{(time.time() - t0) / nb * len(loader) / 60:.1f} min")
            raise SystemExit
    Pv = predict(Xn[va], Xb[va], T[va])
    r2s, m = compute_r2(Pv, Y[va])
    print(f"[{time.strftime('%H:%M')}] {a.tag} ep {ep:02d}/{a.epochs} loss {tl / nb:.4f} "
          f"val_R2 {m:.4f} (RH {r2s[0]:.3f} T {r2s[1]:.3f} U {r2s[2]:.3f} V {r2s[3]:.3f}) {time.time() - t0:.0f}s", flush=True)
    if a.full or m > best:  # con --full se guarda la última época
        best = m
        torch.save(model.state_dict(), os.path.join(OUT, f"{a.tag}.pt"))
        best_val = Pv

model.load_state_dict(torch.load(os.path.join(OUT, f"{a.tag}.pt")))
np.savez(os.path.join(OUT, f"pred_{a.tag}.npz"), val=best_val, va_idx=va,
         te=predict(Xte_n, Xte_b, Tte))
print(f"FIN {a.tag}: val_R2 guardado {best:.4f}", flush=True)
