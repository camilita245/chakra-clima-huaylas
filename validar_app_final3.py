"""Valida que APP_final3/modelo.py reproduzca submission_camila14.csv sobre test.npz (y cada componente)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "APP_final3"))
from modelo import Downscaler  # noqa: E402

te = np.load("DATA/test.npz")
X, tt = te["X"], te["times"].astype(str)
ds = Downscaler()
print("modelos por familia:", [len(f.modelos) for f in ds.familias], "ens4:", len(ds.ens4.modelos))

# componentes contra sus archivos de referencia
mos = ds.mos3.predecir(X, tt)
ref = np.load("models/mos3_test.npy")
print("MOS3 rms vs mos3_test.npy:", np.sqrt(((mos - ref) ** 2).mean(axis=(0, 1, 2))).round(4))
e4 = ds.ens4.predecir(X, tt)
ref4 = np.mean([np.load(f"models_v3/pred_full_s{i}.npz")["te"] for i in range(1, 5)], axis=0)
ref4[..., 0] = np.clip(ref4[..., 0], 0, 100)
print("ens4 rms vs pred_full_s1..4:", np.sqrt(((e4 - ref4) ** 2).mean(axis=(0, 1, 2))).round(4))

Y, _ = ds.predecir(X, tt)
sub = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "submission_camila17.csv")
sub_times = sub["id"].str.split("_").str[0].unique()
t2i = {t: i for i, t in enumerate(tt)}
Ys = Y[[t2i[t] for t in sub_times]].reshape(-1, 4)
for c, col in enumerate(["RH", "T", "U", "V"]):
    d = Ys[:, c] - sub[col].values
    print(f"{col}: rms dif app vs referencia {np.sqrt((d ** 2).mean()):.4f}  max {np.abs(d).max():.3f}")
print("primera fila app:", Ys[0].round(2), " csv:", sub.iloc[0, 1:].values)
