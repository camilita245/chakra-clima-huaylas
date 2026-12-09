"""Modelo FINAL de Kaggle = exactamente submission_camila17.csv (envío final; misma receta que camila14, 0.49912):
  base  = promedio en partes iguales de tres ensambles (V3 semillas s0-s3, V4 s0-s4, V5 s0-s4):
          V3 (modelo_v3.py + models/modelo_v3_s*.pt + norm_stats_v3.npz + sesgo_hora.npy)
          V4 (modelo_v4.py + models/modelo_v4_s*.pt + norm_stats_v4.npz + sesgo_hora_v4.npy, ventana GFS t-2..t+2)
          V5 (modelo_v4.py con nf=8 + models/modelo_v5_s*.pt + norm_stats_v5.npz + sesgo_hora_v5.npy, ventana t-2..t+5)
  mez   = 0.8 * base + 0.2 * MOS3   (regresión ridge lineal por píxel con 8 vecinos GFS: models/mos3_coef.npz)
  mez2  = 0.9 * mez  + 0.1 * ens4   (entrenar_v3.DownscalingUNetV3(base=32): models_v3/full_s1..s4.pt
                                     + models/norm_stats_ens4.npz, sin día del año, sin corrección por hora)
  final = mez2 con RH + 1.0 (corrección de sesgo estacional medida en Kaggle), RH recortado a [0, 100]."""
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, RAIZ)
import entrenar_v3 as e3  # noqa: E402
import modelo_v3 as m3  # noqa: E402
import modelo_v4 as m4  # noqa: E402

PESO_MOS3 = 0.2
PESO_ENS4 = 0.1
AJUSTE_RH = 1.0

DATA_DIR = os.path.join(RAIZ, "DATA")
MODELS_DIR = os.path.join(RAIZ, "models")


class _Familia:
    def __init__(self, mod, cls, patron, stats, sesgo, fut, static, models_dir):
        self.mod, self.fut = mod, fut
        st = dict(np.load(os.path.join(models_dir, stats)))
        self.x_mean, self.x_std = st["x_mean"].astype(np.float32), st["x_std"].astype(np.float32)
        self.res_mean = torch.from_numpy(st["res_mean"].astype(np.float32))
        self.res_std = torch.from_numpy(st["res_std"].astype(np.float32))
        self.sesgo = np.load(os.path.join(models_dir, sesgo))
        self.grid = mod.build_grid(static)
        self.x_static, da = mod.build_static_tensor(static)
        self.dem_anom = da.numpy()
        self.modelos = []
        archivos = [os.path.join(models_dir, p) for p in patron] if isinstance(patron, (list, tuple)) \
            else sorted(glob.glob(os.path.join(models_dir, patron)))
        for f in archivos:
            m = cls()
            m.load_state_dict(torch.load(f, map_location="cpu"))
            m.eval()
            self.modelos.append(m)
        if not self.modelos:
            raise FileNotFoundError(f"No hay pesos {patron}")

    def predecir(self, X_gfs, times, lote=32):
        if self.fut:
            Xw = self.mod.make_windows(X_gfs.astype(np.float32), 3, self.fut)
        else:
            Xw = self.mod.make_windows(X_gfs.astype(np.float32))
        Xn = (Xw - self.x_mean) / self.x_std
        H = self.mod.hour_features(times)
        salidas, base = [], []
        with torch.no_grad():
            for i in range(0, len(Xw), lote):
                xr = torch.from_numpy(Xw[i:i + lote])
                xt = self.mod.align_gfs_to_wrf(xr, self.grid, 2)[1] if self.fut else self.mod.align_gfs_to_wrf(xr, self.grid)[1]
                interp = xt.numpy()
                xb = interp.copy()
                xb[..., 1] -= 0.0065 * self.dem_anom[None]
                xn, xbt, h = torch.from_numpy(Xn[i:i + lote]), torch.from_numpy(xb), torch.from_numpy(H[i:i + lote])
                ys = [m(xn, xbt, h, self.x_static, self.grid, self.res_mean, self.res_std).numpy() for m in self.modelos]
                salidas.append(np.mean(ys, axis=0))
                base.append(interp)
        Y = np.concatenate(salidas) + self.sesgo[np.array([int(str(t)[8:10]) for t in times])]
        return Y, np.concatenate(base)


class _MOS3:
    """Regresión lineal por píxel (receta de entrenar_mos3.py): GFS alineado t-2..t+2 en el píxel, 8 vecinos en t,
    armónicos de la hora y medias de la grilla GFS. Coeficientes en models/mos3_coef.npz."""
    VECINOS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]

    def __init__(self, static, models_dir):
        c = np.load(os.path.join(models_dir, "mos3_coef.npz"))
        self.mu, self.sd, self.coef = c["mu"], c["sd"], c["coef"]  # (1,76,P), (1,76,P), (P,77,4)
        self.grid = m4.build_grid(static)

    def _alinear(self, X, dx, dy):
        x = torch.flip(torch.from_numpy(X), dims=[2])
        B, nf = x.shape[0], x.shape[1]
        xc = x.permute(0, 1, 4, 2, 3).reshape(B, nf * 4, 17, 13)
        gg = self.grid.clone()
        gg[..., 0] += dx * 2 / 12
        gg[..., 1] += dy * 2 / 16
        return F.grid_sample(xc, gg.expand(B, -1, -1, -1), mode="bilinear", align_corners=True,
                             padding_mode="border").numpy()

    def predecir(self, X_gfs, times):
        X = m4.make_windows(X_gfs.astype(np.float32), 3, 2)
        n, P = len(X), 70 * 35
        partes = []
        with torch.no_grad():
            for dx, dy in self.VECINOS:
                A = np.concatenate([self._alinear(X[i:i + 128], dx, dy) for i in range(0, n, 128)]).reshape(n, 20, P)
                partes.append(A if (dx, dy) == (0, 0) else A[:, 8:12])
        h = np.array([int(str(t)[8:10]) for t in times])
        ang = 2 * np.pi * h / 24
        partes.append(np.repeat(np.stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)], 1)[:, :, None], P, 2))
        partes.append(np.repeat(X.mean(axis=(2, 3)).reshape(n, -1)[:, :, None], P, 2))
        Fe = np.concatenate(partes, 1).astype(np.float32)
        Fn = np.concatenate([(Fe - self.mu) / self.sd, np.ones((n, 1, P), np.float32)], 1)
        Y = np.einsum("pnf,pfc->npc", Fn.transpose(2, 0, 1), self.coef).reshape(n, 70, 35, 4)
        Y[..., 0] = np.clip(Y[..., 0], 0, 100)
        return Y


class _Ens4:
    """Ensamble de 4 U-Net V3 (base=32) entrenados con exp_v3.py --full 1 --doy 0 --tau 30 (models_v3/full_s1..s4)."""

    def __init__(self, static, raiz, models_dir):
        st = dict(np.load(os.path.join(models_dir, "norm_stats_ens4.npz")))
        self.x_mean, self.x_std = st["x_mean"], st["x_std"]
        self.rm, self.rs = torch.from_numpy(st["res_mean"]), torch.from_numpy(st["res_std"])
        self.grid = e3.build_grid(static)
        self.xs, da = e3.build_static_tensor(static)
        self.dem_anom = da.numpy()
        self.modelos = []
        for f in [os.path.join(raiz, "models_v3", f"full_s{i}.pt") for i in range(1, 5)]:
            m = e3.DownscalingUNetV3(base=32)
            m.load_state_dict(torch.load(f, map_location="cpu"))
            m.eval()
            self.modelos.append(m)
        if not self.modelos:
            raise FileNotFoundError("No hay pesos models_v3/full_s*.pt")

    def predecir(self, X_gfs, times, lote=64):
        Xw = e3.make_windows(X_gfs.astype(np.float32))
        Xn = (Xw - self.x_mean) / self.x_std
        T = e3.extract_time_features(times)
        T[:, 2:] = 0.0  # sin día del año (--doy 0)
        salidas = []
        with torch.no_grad():
            for i in range(0, len(Xw), lote):
                xb = e3.align_gfs_to_wrf(torch.from_numpy(Xw[i:i + lote]), self.grid)[1].numpy()
                xb[..., 1] -= 0.0065 * self.dem_anom[None]
                xn, xbt, tf = torch.from_numpy(Xn[i:i + lote]), torch.from_numpy(xb), torch.from_numpy(T[i:i + lote])
                ys = [m(xn, xbt, tf, self.xs, self.grid, self.rm, self.rs).numpy() for m in self.modelos]
                salidas.append(np.mean(ys, axis=0))
        Y = np.concatenate(salidas)
        Y[..., 0] = np.clip(Y[..., 0], 0, 100)
        return Y


class Downscaler:
    def __init__(self, models_dir=MODELS_DIR, data_dir=DATA_DIR):
        self.static = dict(np.load(os.path.join(data_dir, "static.npz")))
        self.familias = [
            # Semillas fijas = exactamente las de submission_camila17.csv (V3 s0-s3, V4 s0-s4, V5 s0-s4)
            _Familia(m3, m3.DownscalingUNetV3, [f"modelo_v3_s{i}.pt" for i in range(4)], "norm_stats_v3.npz", "sesgo_hora.npy", 0, self.static, models_dir),
            _Familia(m4, m4.DownscalingUNetV4, [f"modelo_v4_s{i}.pt" for i in range(5)], "norm_stats_v4.npz", "sesgo_hora_v4.npy", 2, self.static, models_dir),
            _Familia(m4, lambda: m4.DownscalingUNetV4(nf=8), [f"modelo_v5_s{i}.pt" for i in range(5)], "norm_stats_v5.npz", "sesgo_hora_v5.npy", 5, self.static, models_dir),
        ]
        self.mos3 = _MOS3(self.static, models_dir)
        self.ens4 = _Ens4(self.static, RAIZ, models_dir)

    @property
    def lats(self):
        return self.static["wrf_lats"]

    @property
    def lons(self):
        return self.static["wrf_lons"]

    @property
    def dem(self):
        return self.static["dem"]

    def predecir(self, X_gfs, times):
        res = [f.predecir(X_gfs, times) for f in self.familias]
        fams = []
        for r in res:
            y = r[0].copy()
            y[..., 0] = np.clip(y[..., 0], 0, 100)
            fams.append(y)
        Y = np.mean(fams, axis=0)                                            # base V3+V4+V5
        Y = (1 - PESO_MOS3) * Y + PESO_MOS3 * self.mos3.predecir(X_gfs, times)
        Y[..., 0] = np.clip(Y[..., 0], 0, 100)
        Y = (1 - PESO_ENS4) * Y + PESO_ENS4 * self.ens4.predecir(X_gfs, times)
        Y[..., 0] = np.clip(Y[..., 0] + AJUSTE_RH, 0, 100)
        return Y, res[0][1]

    def indice_mas_cercano(self, lat, lon):
        return int(np.abs(self.lats - lat).argmin()), int(np.abs(self.lons - lon).argmin())
