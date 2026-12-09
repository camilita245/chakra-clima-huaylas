"""Chakra Clima Huaylas — pronóstico agroclimático a 3 km para agricultores del Callejón de Huaylas.

Ejecutar desde la raíz del repositorio:
    streamlit run APP/app.py
"""
import os
import urllib.parse

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import asistente
import plan
import portada

from agro import CULTIVOS, DIAS, LUGARES, mensaje_whatsapp, resumen_diario, serie_punto
from gfs_openmeteo import descargar_gfs
from modelo import Downscaler

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")

st.set_page_config(page_title="Chakra Clima Huaylas", page_icon="🌱", layout="wide")


@st.cache_resource(show_spinner="Cargando el modelo de IA…")
def cargar_modelo():
    return Downscaler()


@st.cache_data(ttl=3600, show_spinner="Descargando el pronóstico GFS de Open-Meteo y aplicando el modelo…")
def pronostico(dias):
    ds = cargar_modelo()
    s = ds.static
    X, times, meta = descargar_gfs(s["gfs_lats"], s["gfs_lons"], past_days=1, forecast_days=dias, cache_dir=CACHE_DIR)
    Y, base = ds.predecir(X, times)
    return Y, base, times, meta


ds = cargar_modelo()

# ---------------- Barra lateral ----------------
idioma = st.sidebar.radio("Idioma / Simi", ["Español", "Runa Simi (quechua)"], horizontal=True)
QU = idioma.startswith("Runa")


def T(es, qu):
    return qu if QU else es


if st.session_state.get("_idioma_prev") != idioma:
    st.session_state["asist_idioma"] = "Quechua (Runa Simi)" if QU else "Español"
    st.session_state["_idioma_prev"] = idioma
st.sidebar.title("🌱 Chakra Clima")
st.sidebar.caption(T("Pronóstico del tiempo para tu chacra, a 3 km, con inteligencia artificial.", "Chakraykipaq tiempo willakuy, 3 km, inteligencia artificialwan."))
if QU:
    st.sidebar.caption("Runa simi: versión preliminar, por validar con hablantes de Áncash.")
modo = st.sidebar.radio(T("¿Dónde está tu chacra?", "Maychawtaq chakrayki?"), ["Elegir pueblo", "Coordenadas"], horizontal=True,
                        format_func=lambda x: T(x, {"Elegir pueblo": "Llaqta akllay", "Coordenadas": "Coordenadas"}[x]))
if modo == "Elegir pueblo":
    lugar = st.sidebar.selectbox(T("Pueblo o distrito", "Llaqta"), list(LUGARES), index=0)
    lat, lon = LUGARES[lugar]
else:
    lat = st.sidebar.number_input("Latitud", -10.26, -8.41, -9.53, 0.01, format="%.3f")
    lon = st.sidebar.number_input("Longitud", -78.03, -77.11, -77.53, 0.01, format="%.3f")
    lugar = f"({lat:.3f}, {lon:.3f})"
cultivo = st.sidebar.selectbox(T("Cultivo", "Murukuna"), list(CULTIVOS))
dias = st.sidebar.slider(T("Días de pronóstico", "Ayka punchaw"), 3, 7, 5)
if st.sidebar.button(T("🔄 Actualizar pronóstico", "🔄 Musuqyachiy")):
    pronostico.clear()

try:
    Y, base, times, meta = pronostico(dias)
except Exception as e:  # sin internet y sin caché
    st.error(f"No se pudo obtener el pronóstico: {e}")
    st.stop()

i, j = ds.indice_mas_cercano(lat, lon)
altitud = float(ds.dem[i, j])
df = serie_punto(Y, times, i, j, base)
ahora = pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(hours=5)
df_fut = df[df["hora"] >= ahora.floor("h")].reset_index(drop=True)
res = resumen_diario(df_fut, lat, cultivo)

estado = "en vivo" if meta.get("en_vivo") else "⚠️ sin conexión, último pronóstico guardado"
st.sidebar.caption(f"Fuente: {meta['fuente']} ({meta['modelo']}), {meta['descargado']} · {estado}")

# ---------------- Encabezado ----------------
st.title(T(f"Tu chacra en {lugar}", f"{lugar} llaqtachaw chakrayki"))
st.caption(f"Celda de 3 km a **{altitud:,.0f} m** de altitud · cultivo: **{cultivo}** · horas en hora de Perú".replace(",", " "))

if len(res) == 0:
    st.warning("Todavía no hay días completos de pronóstico. Prueba actualizar en unos minutos.")
    st.stop()

prox = res.iloc[0]
manana = res.iloc[1] if len(res) > 1 else prox
peor = res.loc[res["Tmin"].idxmin()]
portada.render(res, cultivo, CULTIVOS, idioma)

c1, c2, c3, c4 = st.columns(4)
c1.metric(T("Mínima más baja", "Aswan chiri"), f"{peor['Tmin']:.1f} °C", f"{DIAS[peor['dia'].dayofweek]} {peor['dia'].day}", delta_color="off")
c2.metric(T("Días con riesgo de helada", "Qasa punchawkuna"), f"{int((res['riesgo_helada'] != 'Bajo').sum())} de {len(res)}")
if CULTIVOS[cultivo]["rancha"]:
    n_alto, n_medio = int((res['riesgo_rancha'] == 'Alto').sum()), int((res['riesgo_rancha'] == 'Medio').sum())
    c3.metric(T("Días con riesgo de rancha", "Rancha qeshya punchawkuna"), f"{n_alto + n_medio} de {len(res)}", f"{n_alto} alto · {n_medio} medio", delta_color="off")
else:
    c3.metric("Agua que pierde el cultivo (ET₀)", f"{res['et0_mm'].mean():.1f} mm/día")
tramos = manana["fumigar"].split(", ")
c4.metric(T("Fumigar mañana", "Paqarin fumigay"), tramos[0], ("también " + ", ".join(tramos[1:])) if len(tramos) > 1 else None, delta_color="off")

# Alertas principales
alto = res[res["riesgo_helada"] == "Alto"]
if len(alto):
    dias_txt = ", ".join(f"{DIAS[d.dayofweek]} {d.day}" for d in alto["dia"])
    st.error(T(f"❄️ **Riesgo alto de helada para {cultivo.lower()}**: {dias_txt}. {CULTIVOS[cultivo]['consejo']}",
               f"❄️ **Qasa chayamunqam!** {dias_txt}. ({CULTIVOS[cultivo]['consejo']})"))
elif (res["riesgo_helada"] == "Medio").any():
    st.warning(f"🌡️ Madrugadas frías cerca del límite para {cultivo.lower()}. {CULTIVOS[cultivo]['consejo']}")
else:
    st.success(T("✅ Sin riesgo de helada en los próximos días.", "✅ Manam qasa kanqachu."))
if CULTIVOS[cultivo]["rancha"] and (res["riesgo_rancha"] == "Alto").any():
    st.warning("🍂 **Condiciones favorables para la rancha** (muchas horas con humedad sobre 90 %). Revisa las hojas y aplica fungicida preventivo en las horas buenas para fumigar.")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([T("📅 Próximos días", "📅 Kay semana punchawkuna"), T("📋 Plan de la semana", "📋 Semanapaq ruranakuna"),
                                              T("🤖 Asistente", "🤖 Yanapaq"), T("🗺️ Mapa del callejón", "🗺️ Mapa"),
                                              T("📲 Mensaje WhatsApp", "📲 WhatsApp"), T("🧠 Cómo funciona", "🧠 Imanaw llamkan")])

# ---------------- Próximos días ----------------
with tab1:
    cols = st.columns(len(res))
    for col, (_, r) in zip(cols, res.iterrows()):
        icono = {"Alto": "🔴", "Medio": "🟡", "Bajo": "🟢"}[r["riesgo_helada"]]
        col.markdown(
            f"**{DIAS[r['dia'].dayofweek].capitalize()} {r['dia'].day}**  \n"
            f"{icono} {T('mín', 'chiri')} **{r['Tmin']:.0f}°** / {T('máx', 'rupay')} {r['Tmax']:.0f}°  \n"
            f"💧 humedad {r['RH_media']:.0f} %  \n"
            f"💨 {T('viento máx', 'wayra')} {r['viento_max']*3.6:.0f} km/h  \n"
            f"🚿 ET₀ {r['et0_mm']:.1f} mm  \n"
            + (f"🍂 rancha: {r['riesgo_rancha']}  \n" if CULTIVOS[cultivo]["rancha"] else "")
            + f"🧴 fumigar: {r['fumigar']}"
        )

    fig = go.Figure()
    umbral = CULTIVOS[cultivo]["helada"]
    fig.add_hrect(y0=-15, y1=umbral, fillcolor="#7aa7e0", opacity=0.18, line_width=0,
                  annotation_text=f"daño por helada en {cultivo.lower()} (≤ {umbral:g} °C)", annotation_position="bottom left")
    fig.add_trace(go.Scatter(x=df_fut["hora"], y=df_fut["T"], name="Temperatura IA 3 km (°C)", line=dict(color="#d9534f", width=3)))
    fig.add_trace(go.Scatter(x=df_fut["hora"], y=df_fut["T_gfs"], name="GFS sin IA (°C)", line=dict(color="#999", dash="dot")))
    fig.add_trace(go.Scatter(x=df_fut["hora"], y=df_fut["RH"], name="Humedad (%)", yaxis="y2", line=dict(color="#2b7bba", width=1.5)))
    fum = df_fut[df_fut["fumigar"]]
    fig.add_trace(go.Scatter(x=fum["hora"], y=[df_fut["T"].max() + 2] * len(fum), mode="markers", name="Buena hora para fumigar",
                             marker=dict(symbol="square", color="#5cb85c", size=7)))
    ymin = min(df_fut["T"].min(), umbral) - 2
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12),
                      yaxis=dict(title="°C", range=[ymin, df_fut["T"].max() + 4]),
                      yaxis2=dict(title="%", overlaying="y", side="right", range=[0, 105], showgrid=False),
                      hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

# ---------------- Mapa ----------------
with tab2:
    plan.render(res, cultivo, lugar, CULTIVOS)

with tab3:
    asistente.render(res, cultivo, lugar, CULTIVOS)

with tab4:
    st.markdown("Temperatura **mínima** de la próxima madrugada en cada celda de 3 km. Los valles bajos y las punas se enfrían distinto: el modelo lo aprende del relieve.")
    noche = (df["hora"] >= ahora.floor("h")) & (df["hora"] <= ahora.floor("h") + pd.Timedelta(hours=24))
    idx = np.where(noche.values)[0]
    var = st.radio("Mostrar", ["Temperatura mínima (°C)", "Humedad máxima (%)", "Altitud (m)"], horizontal=True)
    if var.startswith("Temp"):
        Z, esc = Y[idx, :, :, 1].min(axis=0) - 273.15, "RdBu_r"
    elif var.startswith("Hum"):
        Z, esc = Y[idx, :, :, 0].max(axis=0), "Blues"
    else:
        Z, esc = ds.dem, "Earth"
    mp = go.Figure(go.Heatmap(z=Z, x=ds.lons, y=ds.lats, colorscale=esc, colorbar=dict(title=var.split(" (")[1][:-1]),
                              zsmooth="best", hovertemplate="lat %{y:.2f}, lon %{x:.2f}<br>%{z:.1f}<extra></extra>"))
    mp.add_trace(go.Contour(z=ds.dem, x=ds.lons, y=ds.lats, contours=dict(coloring="none", start=1000, end=6000, size=500),
                            line=dict(color="rgba(0,0,0,0.35)", width=0.7), showscale=False, hoverinfo="skip"))
    nombres = list(LUGARES)
    mp.add_trace(go.Scatter(x=[LUGARES[n][1] for n in nombres], y=[LUGARES[n][0] for n in nombres], mode="markers+text",
                            text=nombres, textposition="middle right", textfont=dict(size=10),
                            marker=dict(color="black", size=5), name="Pueblos", hoverinfo="text"))
    mp.add_trace(go.Scatter(x=[lon], y=[lat], mode="markers", marker=dict(symbol="star", size=16, color="gold", line=dict(color="black", width=1)),
                            name="Tu chacra"))
    mp.update_layout(height=750, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
                     yaxis=dict(scaleanchor="x", title="Latitud"), xaxis=dict(title="Longitud"))
    st.plotly_chart(mp, use_container_width=True)
    st.caption("Malla del modelo: 3 km (70 × 35 celdas). El suavizado es solo visual; las líneas grises son curvas de nivel cada 500 m.")

# ---------------- WhatsApp ----------------
with tab5:
    st.markdown("Comparte el pronóstico con tu familia, tu comunidad o tu junta de usuarios de riego.")
    msg = mensaje_whatsapp(lugar, altitud, cultivo, res)
    st.code(msg, language=None)
    st.link_button("Enviar por WhatsApp", "https://wa.me/?text=" + urllib.parse.quote(msg))

# ---------------- Cómo funciona ----------------
with tab6:
    st.markdown(f"""
1. **Pronóstico global en vivo.** Cada hora la app descarga de la API de **Open-Meteo** el pronóstico **GFS** (NOAA) en la malla de 0.25° (≈25 km)
   que rodea Áncash: 17 × 13 puntos, con humedad, temperatura y viento.
2. **Nuestro modelo de IA (el mismo de Kaggle).** Una U-Net residual entrenada con simulaciones WRF de alta resolución de un proyecto de
   investigación de la PUCP. Usa el relieve (altitud, pendientes), la hora del día y las 3 últimas horas del GFS para corregirlo y
   bajarlo a una malla de **70 × 35 celdas de ≈3 km**, donde sí se distinguen el valle del Santa, la Cordillera Negra y la Blanca.
3. **Reglas agronómicas.** Umbrales de helada por cultivo, horas de humedad alta para la rancha, horas sin viento para fumigar
   y evapotranspiración (Hargreaves) para el riego.

En tu celda, la IA corrige al GFS en promedio **{(df_fut['T'] - df_fut['T_gfs']).mean():+.1f} °C** de temperatura en los próximos días:
esa diferencia es la que decide si una helada llega o no a tu chacra.
""")
    st.caption("Los umbrales agronómicos son orientativos. Consulta también a SENAMHI y a tu agencia agraria.")
