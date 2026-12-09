"""V5 (ventana GFS t-2..t+5). Entrenamiento final (versión que mejora 0.40451 -> objetivo 0.45+).

Cambios respecto a la V3 original:
  1. Pérdida = la métrica de Kaggle: promedio de RMSE_var / RMSE_climatología (pesa T y V como el leaderboard).
  2. Sin "día del año" (el test es jul-ago, fuera del rango feb-jun del train): solo hora sin/cos.
  3. Más peso a los datos recientes (junio se parece más a julio-agosto).
  4. Ensamble de 2 semillas entrenadas con el 100 % de los datos.
  5. Corrección de sesgo por píxel y hora del día, medida fuera de muestra en la 2.a quincena de junio (factor 0.5).

Uso (desde la raíz del repo):
    python entrenar_final.py --etapa sesgo --semilla 0   # modelos hasta 14-jun, mide el sesgo en 15-30 jun
    python entrenar_final.py --etapa sesgo --semilla 1
    python entrenar_final.py --etapa final --semilla 0   # modelos con 100 % de datos
    python entrenar_final.py --etapa final --semilla 1
    python entrenar_final.py --etapa submission          # junta todo y escribe submission.csv
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from modelo_v4 import (DownscalingUNetV4, align_gfs_to_wrf, build_grid, build_static_tensor,
                       hour_features, make_windows)

DATA_DIR = "DATA"
MODELS_DIR = "models"
CLIM = np.array([25.360, 2.0652, 2.6776, 2.0876], dtype=np.float32)  # denominadores de la métrica
FECHA_CORTE = "2024061500"
ALPHA_SESGO = 0.5


def preparar():
    static = dict(np.load(os.path.join(DATA_DIR, "static.npz")))
    train = np.load(os.path.join(DATA_DIR, "train.npz"))
    X = make_windows(train["X"].astype(np.float32), 3, 5)
    Y = train["Y"].astype(np.float32)
    tt = train["times"].astype(str)
    grid = build_grid(static)
    x_static, dem_anom = build_static_tensor(static)
    return static, X, Y, tt, grid, x_static, dem_anom.numpy()


def base_t(X, grid, dem_anom):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            xt = align_gfs_to_wrf(torch.from_numpy(X[i:i + 256]), grid, 2)[1].numpy()
            xt[..., 1] -= 0.0065 * dem_anom[None]
            out.append(xt)
    return np.concatenate(out)


def stats(X, Y, XB, mask):
    x_mean = X[mask].mean(axis=(0, 1, 2, 3), keepdims=True)
    x_std = X[mask].std(axis=(0, 1, 2, 3), keepdims=True) + 1e-6
    res = Y[mask] - XB[mask]
    return dict(x_mean=x_mean, x_std=x_std, res_mean=res.mean(axis=(0, 1, 2), keepdims=True),
                res_std=res.std(axis=(0, 1, 2), keepdims=True) + 1e-6)


def predecir(model, XN, XB, T, ids, x_static, grid, st):
    rm, rs = torch.from_numpy(st["res_mean"]), torch.from_numpy(st["res_std"])
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ids), 64):
            b = ids[i:i + 64]
            out.append(model(torch.from_numpy(XN[b]), torch.from_numpy(XB[b]), torch.from_numpy(T[b]),
                             x_static, grid, rm, rs).numpy())
    return np.concatenate(out)


def entrenar(X, Y, XB, T, idx_tr, st, x_static, grid, epochs, seed, recent=1.5, lr=1.2e-3, bs=32):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    XN = (X - st["x_mean"]) / st["x_std"]
    rm, rs = torch.from_numpy(st["res_mean"]), torch.from_numpy(st["res_std"])
    ck = torch.from_numpy(CLIM)
    w = np.exp(recent * np.linspace(-1, 0, len(idx_tr)))
    w /= w.sum()
    model = DownscalingUNetV4(nf=8)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    steps = len(idx_tr) // bs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.15)
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        tot = 0.0
        for _ in range(steps):
            b = rng.choice(idx_tr, bs, p=w)
            p = model(torch.from_numpy(XN[b]), torch.from_numpy(XB[b]), torch.from_numpy(T[b]), x_static, grid, rm, rs)
            y = torch.from_numpy(Y[b])
            loss = (((p - y) ** 2).mean(dim=(0, 1, 2)).add(1e-6).sqrt() / ck).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            tot += loss.item()
        print(f"  semilla {seed} | época {ep + 1}/{epochs} | pérdida {tot / steps:.4f} | {time.time() - t0:.0f}s", flush=True)
    return model, XN


def score(P, Y):
    r = np.sqrt(((P - Y) ** 2).mean(axis=(0, 1, 2)))
    return 1 - (r / CLIM).mean(), r / CLIM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=["sesgo", "final", "submission"], required=True)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--epocas", type=int, default=None)
    ap.add_argument("--salida", default="submission.csv")
    a = ap.parse_args()
    os.makedirs(MODELS_DIR, exist_ok=True)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))

    static, X, Y, tt, grid, x_static, dem_anom = preparar()
    XB = base_t(X, grid, dem_anom)
    T = hour_features(tt)
    hours = np.array([int(t[-2:]) for t in tt])

    if a.etapa == "sesgo":
        tr = tt < FECHA_CORTE
        st = stats(X, Y, XB, tr)
        model, XN = entrenar(X, Y, XB, T, np.where(tr)[0], st, x_static, grid, a.epocas or 6, a.semilla)
        va = np.where(~tr)[0]
        P = predecir(model, XN, XB, T, va, x_static, grid, st)
        print("score validación 15-30 jun:", score(P, Y[va]))
        np.save(os.path.join(MODELS_DIR, f"v5_val_pred_{a.semilla}.npy"), P)

    elif a.etapa == "final":
        todo = np.ones(len(tt), bool)
        st = stats(X, Y, XB, todo)
        np.savez(os.path.join(MODELS_DIR, "norm_stats_v5.npz"), **st)
        model, _ = entrenar(X, Y, XB, T, np.arange(len(tt)), st, x_static, grid, a.epocas or 10, a.semilla)
        torch.save(model.state_dict(), os.path.join(MODELS_DIR, f"modelo_v5_s{a.semilla}.pt"))

    else:  # submission
        va = np.where(tt >= FECHA_CORTE)[0]
        vals = [np.load(os.path.join(MODELS_DIR, f)) for f in sorted(os.listdir(MODELS_DIR)) if f.startswith("v5_val_pred_")]
        if vals:
            Pv = np.mean(vals, axis=0)
            print("score validación ensamble:", score(Pv, Y[va]))
            R = Y[va] - Pv
            bias = np.stack([R[hours[va] == h].mean(0) for h in range(24)]) * ALPHA_SESGO  # (24, 70, 35, 4)
            np.save(os.path.join(MODELS_DIR, "sesgo_hora_v5.npy"), bias.astype(np.float32))
        elif os.path.exists(os.path.join(MODELS_DIR, "sesgo_hora_v5.npy")):  # calculado antes
            bias = np.load(os.path.join(MODELS_DIR, "sesgo_hora_v5.npy"))
        else:
            print("Aviso: sin corrección de sesgo (falta la etapa 'sesgo')")
            bias = np.zeros((24, 70, 35, 4), np.float32)

        test = np.load(os.path.join(DATA_DIR, "test.npz"))
        Xt = make_windows(test["X"].astype(np.float32), 3, 5)
        tts = test["times"].astype(str)
        st = dict(np.load(os.path.join(MODELS_DIR, "norm_stats_v5.npz")))
        XBt = base_t(Xt, grid, dem_anom)
        XNt = (Xt - st["x_mean"]) / st["x_std"]
        Tt = hour_features(tts)
        preds = []
        for f in sorted(os.listdir(MODELS_DIR)):
            if f.startswith("modelo_v5_s"):
                m = DownscalingUNetV4(nf=8)
                m.load_state_dict(torch.load(os.path.join(MODELS_DIR, f), map_location="cpu"))
                preds.append(predecir(m, XNt, XBt, Tt, np.arange(len(tts)), x_static, grid, st))
                print("modelo usado:", f)
        Yp = np.mean(preds, axis=0) + bias[np.array([int(t[-2:]) for t in tts])]

        sub = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"), usecols=["id"])
        sub_times = sub["id"].str.split("_").str[0].unique()
        t2i = {t: i for i, t in enumerate(tts)}
        Ys = Yp[[t2i[t] for t in sub_times]].reshape(-1, 4)
        assert len(Ys) == len(sub) and not np.isnan(Ys).any()
        sub["RH"] = np.clip(Ys[:, 0], 0, 100).round(2)
        sub["T"] = Ys[:, 1].round(2)
        sub["U"] = Ys[:, 2].round(2)
        sub["V"] = Ys[:, 3].round(2)
        sub.to_csv(a.salida, index=False)
        print(f"Listo: {a.salida} con {len(sub)} filas")


if __name__ == "__main__":
    main()
