"""Mezcla un submission base con el modelo MOS3 por píxel (8 vecinos GFS) (regresión ridge lineal por celda, entrenada solo con train.npz).
Uso: python mezclar_mos.py BASE.csv SALIDA.csv [peso_mos=0.1]"""
import sys
import numpy as np
import pandas as pd

base, salida = sys.argv[1], sys.argv[2]
w = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
mos = np.load("models/mos3_test.npy").astype(np.float32)          # (792, 70, 35, 4) en el orden de test.npz
tts = np.load("DATA/test.npz")["times"].astype(str)
sub = pd.read_csv(base)
ids = pd.read_csv("DATA/sample_submission.csv", usecols=["id"])["id"]
assert (sub["id"].values == ids.values).all()
sub_times = ids.str.split("_").str[0].unique()
t2i = {t: i for i, t in enumerate(tts)}
M = mos[[t2i[t] for t in sub_times]].reshape(-1, 4)
for c, col in enumerate(["RH", "T", "U", "V"]):
    sub[col] = ((1 - w) * sub[col].values + w * M[:, c]).round(2)
sub["RH"] = sub["RH"].clip(0, 100)
assert len(sub) == 646800 and not sub.isna().any().any()
sub.to_csv(salida, index=False)
print("Listo:", salida, "peso MOS", w)
