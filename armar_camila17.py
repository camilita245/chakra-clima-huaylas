"""submission_camila17.csv = misma receta que camila14 con todas las semillas disponibles:
base_v3 = promedio por familia (V3 x4, V4 todas, V5 todas) -> 0.8*base_v3 + 0.2*MOS3 -> 0.9*. + 0.1*ens4 -> RH +1.0, clip.
Uso: python armar_camila17.py [salida.csv]   (requiere submission_v4_all.csv y submission_v5_all.csv generados antes)."""
import sys

import numpy as np
import pandas as pd

salida = sys.argv[1] if len(sys.argv) > 1 else "submission_camila17.csv"
ref = pd.read_csv("DATA/sample_submission.csv", usecols=["id"])
fam = [pd.read_csv(f) for f in ["submission_v3_4s.csv", "submission_v4_all.csv", "submission_v5_all.csv"]]
for d in fam:
    assert (d["id"] == ref["id"]).all()
cols = ["RH", "T", "U", "V"]
base = ref.copy()
for c in cols:
    base[c] = (sum(d[c] for d in fam) / 3).round(2)
base["RH"] = base["RH"].clip(0, 100)

tts = np.load("DATA/test.npz")["times"].astype(str)
t2i = {t: i for i, t in enumerate(tts)}
sel = [t2i[t] for t in ref["id"].str.split("_").str[0].unique()]
M3 = np.load("models/mos3_test.npy").astype(np.float32)[sel].reshape(-1, 4)
e4 = pd.read_csv("submission_ens4.csv")
assert (e4["id"] == ref["id"]).all()

out = ref.copy()
for k, c in enumerate(cols):
    m = (0.8 * base[c].values + 0.2 * M3[:, k]).round(2)
    if c == "RH":
        m = np.clip(m, 0, 100)
    v = (0.9 * m + 0.1 * e4[c].values).round(2)
    if c == "RH":
        v = np.clip(np.clip(v, 0, 100) + 1.0, 0, 100).round(2)
    out[c] = v
assert len(out) == 646800 and not out.isna().any().any()
out.to_csv(salida, index=False)
c14 = pd.read_csv("submission_camila14.csv")
print("rms vs camila14:", {c: round(float(np.sqrt(((out[c] - c14[c]) ** 2).mean())), 4) for c in cols})
print("Listo:", salida, out.shape)
