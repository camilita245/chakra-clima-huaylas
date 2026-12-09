# models — pesos del modelo final (submission_camila17.csv)
| Archivo | Qué es |
|---|---|
| `modelo_v3_s0..s3.pt` + `norm_stats_v3.npz` + `sesgo_hora.npy` | Familia V3 (ventana GFS t−2..t), 4 semillas |
| `modelo_v4_s0..s4.pt` + `norm_stats_v4.npz` + `sesgo_hora_v4.npy` | Familia V4 (ventana t−2..t+2), 5 semillas |
| `modelo_v5_s0..s4.pt` + `norm_stats_v5.npz` + `sesgo_hora_v5.npy` | Familia V5 (ventana t−2..t+5, 8 frames), 5 semillas |
| `mos3_coef.npz` | MOS3: regresión ridge por píxel (20 %) |
| `norm_stats_ens4.npz` | Normalización de ens4 (`models_v3/full_s*.pt`, 10 %) |
