"""Promedia las predicciones de test de models_v3/pred_full_*.npz y escribe submission_v3_ens.csv."""
import glob
import os
import numpy as np
import pandas as pd

files = sorted(glob.glob(os.path.join("models_v3", "pred_full_*.npz")))
assert files, "No hay models_v3/pred_full_*.npz"
P = np.mean([np.load(f)["te"] for f in files], axis=0)
print("Modelos en el ensamble:", [os.path.basename(f) for f in files])

te_times = np.load(os.path.join("data", "test.npz"))["times"].astype(str)
sub = pd.read_csv(os.path.join("data", "sample_submission.csv"), usecols=["id"])
sub_times = sub["id"].str.split("_").str[0].unique()
idx = {t: i for i, t in enumerate(te_times)}
Ys = P[[idx[t] for t in sub_times]].reshape(-1, 4)
assert len(Ys) == len(sub) and not np.isnan(Ys).any()
sub["RH"] = np.clip(Ys[:, 0], 0, 100).round(2)
sub["T"] = Ys[:, 1].round(2)
sub["U"] = Ys[:, 2].round(2)
sub["V"] = Ys[:, 3].round(2)
sub.to_csv("submission_v3_ens.csv", index=False)
print("Listo: submission_v3_ens.csv con", len(sub), "filas")
