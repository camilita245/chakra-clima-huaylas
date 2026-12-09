"""Descarga del pronóstico GFS en vivo desde la API de Open-Meteo.

Devuelve un arreglo con la misma forma y orden que usa el modelo de Kaggle:
X: (N, 17, 13, 4) con canales [RH (%), T (K), U (m/s), V (m/s)],
filas = gfs_lats de static.npz (norte -> sur), columnas = gfs_lons (oeste -> este),
y times: 'YYYYMMDDHH' en UTC, una fila por hora consecutiva.
"""
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import requests

API_URL = "https://api.open-meteo.com/v1/gfs"
# Modelos a probar en orden: GFS 0.25° nativo (igual resolución que la data de entrenamiento)
MODELOS = ["gfs025", "gfs_global", None]
VARIABLES = "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m"
CACHE_TTL_S = 3600
LOTE = 60  # puntos por petición (la malla tiene 17 x 13 = 221)


def _pedir(lats, lons, model, past_days, forecast_days):
    params = {
        "latitude": ",".join(f"{v:.2f}" for v in lats),
        "longitude": ",".join(f"{v:.2f}" for v in lons),
        "hourly": VARIABLES,
        "wind_speed_unit": "ms",
        "timezone": "GMT",
        "past_days": past_days,
        "forecast_days": forecast_days,
        "cell_selection": "nearest",
    }
    if model:
        params["models"] = model
    r = requests.get(API_URL, params=params, timeout=60)
    r.raise_for_status()
    data = r.json()
    return data if isinstance(data, list) else [data]


def descargar_gfs(gfs_lats, gfs_lons, past_days=1, forecast_days=5, cache_dir="cache"):
    """Descarga la malla GFS completa. Usa caché de 1 hora y, si no hay internet,
    el último pronóstico guardado. Devuelve (X, times, info)."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_npz = os.path.join(cache_dir, "gfs_ultimo.npz")
    cache_meta = os.path.join(cache_dir, "gfs_ultimo.json")

    if os.path.exists(cache_npz) and os.path.exists(cache_meta):
        meta = json.load(open(cache_meta, encoding="utf-8"))
        if time.time() - meta["descargado_ts"] < CACHE_TTL_S and meta.get("forecast_days") == forecast_days:
            d = np.load(cache_npz)
            return d["X"], d["times"].astype(str), meta

    LA, LO = np.meshgrid(gfs_lats, gfs_lons, indexing="ij")
    flat_lat, flat_lon = LA.ravel(), LO.ravel()
    ultimo_error = None
    for model in MODELOS:
        try:
            respuestas = []
            for i in range(0, len(flat_lat), LOTE):
                respuestas += _pedir(flat_lat[i:i + LOTE], flat_lon[i:i + LOTE], model, past_days, forecast_days)
            X, times = _armar(respuestas, len(gfs_lats), len(gfs_lons))
            meta = {
                "fuente": "Open-Meteo GFS",
                "modelo": model or "por defecto",
                "descargado_ts": time.time(),
                "descargado": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                "forecast_days": forecast_days,
                "en_vivo": True,
            }
            np.savez_compressed(cache_npz, X=X, times=times)
            json.dump(meta, open(cache_meta, "w", encoding="utf-8"))
            return X, times, meta
        except Exception as e:  # probar el siguiente modelo
            ultimo_error = e

    if os.path.exists(cache_npz):
        d = np.load(cache_npz)
        meta = json.load(open(cache_meta, encoding="utf-8"))
        meta["en_vivo"] = False
        meta["error"] = str(ultimo_error)
        return d["X"], d["times"].astype(str), meta
    raise RuntimeError(f"No se pudo descargar el GFS de Open-Meteo: {ultimo_error}")


def _armar(respuestas, n_lat, n_lon):
    h0 = respuestas[0]["hourly"]
    times_iso = h0["time"]
    N = len(times_iso)
    X = np.full((N, n_lat * n_lon, 4), np.nan, dtype=np.float32)
    for p, resp in enumerate(respuestas):
        h = resp["hourly"]
        t = np.array(h["temperature_2m"], dtype=np.float32) + 273.15  # °C -> K (como la data)
        rh = np.array(h["relative_humidity_2m"], dtype=np.float32)
        ws = np.array(h["wind_speed_10m"], dtype=np.float32)
        wd = np.deg2rad(np.array(h["wind_direction_10m"], dtype=np.float32))
        u = -ws * np.sin(wd)  # convención meteorológica: dirección DE donde viene
        v = -ws * np.cos(wd)
        X[:, p, :] = np.stack([rh, t, u, v], axis=-1)
    X = X.reshape(N, n_lat, n_lon, 4)
    # quitar horas sin dato al final (pronóstico incompleto) y rellenar huecos sueltos
    validas = ~np.isnan(X).reshape(N, -1).any(axis=1)
    ultimo = np.where(validas)[0].max()
    X, times_iso = X[: ultimo + 1], times_iso[: ultimo + 1]
    for i in range(1, len(X)):
        m = np.isnan(X[i])
        X[i][m] = X[i - 1][m]
    times = np.array([s.replace("-", "").replace("T", "")[:10] for s in times_iso])
    return X, times
