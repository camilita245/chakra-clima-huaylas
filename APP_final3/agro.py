"""Reglas agronómicas simples para la sierra de Áncash, aplicadas a la salida del modelo."""
from datetime import timedelta

import numpy as np
import pandas as pd

LIMA = timedelta(hours=-5)

# Temperatura del aire (2 m) a la que empieza el daño por helada. Valores aproximados
# de literatura agronómica andina; a ras de suelo suele hacer 1-2 °C menos.
CULTIVOS = {
    "Papa": {"helada": -1.0, "rancha": True,
             "consejo": "Riega la tarde anterior (el suelo húmedo guarda calor), aporca y, si puedes, cubre con paja o manta."},
    "Maíz": {"helada": 0.0, "rancha": False,
             "consejo": "Riega la tarde anterior. Si está en almácigo o recién emergido, cubre las plantitas."},
    "Quinua": {"helada": -3.0, "rancha": False,
               "consejo": "Es tolerante, pero en floración se daña: riega la tarde anterior y vigila la madrugada."},
    "Cebada / trigo": {"helada": -3.0, "rancha": False,
                       "consejo": "Vigila sobre todo en espigado y floración; un riego ligero en la tarde ayuda."},
    "Haba / arveja": {"helada": -2.0, "rancha": False,
                      "consejo": "En floración es sensible: riega la tarde anterior."},
    "Hortalizas": {"helada": 0.5, "rancha": False,
                   "consejo": "Cubre con plástico, malla o paja antes del anochecer y destápalo al salir el sol."},
}

# Lugares del Callejón de Huaylas (coordenadas aproximadas)
LUGARES = {
    "Huaraz": (-9.527, -77.528),
    "Independencia (Huaraz)": (-9.510, -77.545),
    "Monterrey": (-9.475, -77.538),
    "Jangas": (-9.400, -77.577),
    "Tarica": (-9.390, -77.570),
    "Marcará": (-9.322, -77.603),
    "Carhuaz": (-9.282, -77.645),
    "Mancos": (-9.190, -77.712),
    "Yungay": (-9.139, -77.744),
    "Caraz": (-9.048, -77.810),
    "Olleros": (-9.666, -77.465),
    "Recuay": (-9.722, -77.456),
    "Cátac": (-9.800, -77.430),
    "Pira (Cordillera Negra)": (-9.583, -77.708),
    "Chiquián": (-10.152, -77.157),
}


def serie_punto(Y, times, i, j, gfs_interp=None):
    """DataFrame horario (hora Lima) para un píxel del modelo."""
    t_utc = pd.to_datetime(pd.Series(times), format="%Y%m%d%H")
    df = pd.DataFrame({
        "hora": t_utc + LIMA,
        "RH": Y[:, i, j, 0],
        "T": Y[:, i, j, 1] - 273.15,
        "U": Y[:, i, j, 2],
        "V": Y[:, i, j, 3],
    })
    df["viento"] = np.hypot(df["U"], df["V"])
    if gfs_interp is not None:
        df["T_gfs"] = gfs_interp[:, i, j, 1] - 273.15
        df["RH_gfs"] = gfs_interp[:, i, j, 0]
    # punto de rocío (Magnus)
    a, b = 17.62, 243.12
    g = np.log(np.clip(df["RH"], 1, 100) / 100) + a * df["T"] / (b + df["T"])
    df["rocio"] = b * g / (a - g)
    df["fumigar"] = (
        df["hora"].dt.hour.between(6, 17)
        & df["viento"].between(0.5, 3.5)
        & df["T"].between(5, 27)
        & (df["RH"] < 90)
    )
    df["rancha_h"] = (df["RH"] >= 90) & df["T"].between(7, 25)
    return df


def _ra_mm(lat_deg, dia_juliano):
    """Radiación extraterrestre (FAO-56) en mm/día equivalentes."""
    phi = np.deg2rad(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * dia_juliano / 365)
    dec = 0.409 * np.sin(2 * np.pi * dia_juliano / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    ra = 24 * 60 / np.pi * 0.082 * dr * (ws * np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.sin(ws))
    return 0.408 * ra


def resumen_diario(df, lat, cultivo):
    c = CULTIVOS[cultivo]
    df = df.copy()
    df["dia"] = df["hora"].dt.date
    filas = []
    for dia, g in df.groupby("dia"):
        if len(g) < 18:  # día incompleto
            continue
        tmin, tmax, tmed = g["T"].min(), g["T"].max(), g["T"].mean()
        h_rancha = int(g["rancha_h"].sum())
        et0 = 0.0023 * _ra_mm(lat, pd.Timestamp(dia).dayofyear) * (tmed + 17.8) * np.sqrt(max(tmax - tmin, 0))
        horas_fum = g.loc[g["fumigar"], "hora"].dt.hour.tolist()
        filas.append({
            "dia": pd.Timestamp(dia),
            "Tmin": tmin, "Tmax": tmax, "RH_media": g["RH"].mean(),
            "viento_max": g["viento"].max(),
            "horas_helada": int((g["T"] <= c["helada"]).sum()),
            "horas_bajo_0": int((g["T"] <= 0).sum()),
            "riesgo_helada": _nivel_helada(tmin, c["helada"]),
            "horas_rancha": h_rancha,
            "riesgo_rancha": ("Alto" if h_rancha >= 10 else "Medio" if h_rancha >= 6 else "Bajo") if c["rancha"] else "—",
            "et0_mm": et0,
            "fumigar": _rangos(horas_fum),
        })
    return pd.DataFrame(filas)


def _nivel_helada(tmin, umbral):
    if tmin <= umbral:
        return "Alto"
    if tmin <= umbral + 2:
        return "Medio"
    return "Bajo"


def _rangos(horas):
    if not horas:
        return "Sin buena hora"
    tramos, ini, prev = [], horas[0], horas[0]
    for h in horas[1:] + [None]:
        if h is not None and h == prev + 1:
            prev = h
            continue
        tramos.append(f"{ini}:00–{prev + 1}:00")
        if h is not None:
            ini = prev = h
    return ", ".join(tramos)


DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


def mensaje_whatsapp(lugar, altitud, cultivo, res):
    c = CULTIVOS[cultivo]
    lineas = [f"🌱 *Chakra Clima* – {lugar} ({altitud:,.0f} m) – {cultivo}".replace(",", " ")]
    for _, r in res.iterrows():
        dia = f"{DIAS[r['dia'].dayofweek].capitalize()} {r['dia'].day}"
        icono = {"Alto": "🔴", "Medio": "🟡", "Bajo": "🟢"}[r["riesgo_helada"]]
        txt = f"{icono} {dia}: mín {r['Tmin']:.0f}°C, máx {r['Tmax']:.0f}°C"
        if r["riesgo_helada"] != "Bajo":
            txt += f" – riesgo de helada {r['riesgo_helada'].lower()}"
        if r["riesgo_rancha"] in ("Alto", "Medio"):
            txt += f" – rancha {r['riesgo_rancha'].lower()}"
        lineas.append(txt)
    if (res["riesgo_helada"] != "Bajo").any():
        lineas.append(f"❄️ Consejo: {c['consejo']}")
    if c["rancha"] and (res["riesgo_rancha"] == "Alto").any():
        lineas.append("🍂 Rancha: revisa hojas y aplica fungicida preventivo en las horas buenas para fumigar.")
    buenos = res[res["fumigar"] != "Sin buena hora"]
    if len(buenos):
        r = buenos.iloc[0]
        lineas.append(f"💨 Mejor hora para fumigar ({DIAS[r['dia'].dayofweek]}): {r['fumigar']}")
    lineas.append("Pronóstico IA a 3 km (GFS + modelo PUCP).")
    return "\n".join(lineas)
