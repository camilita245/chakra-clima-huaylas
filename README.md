# Chakra Clima Huaylas 🌱 — Downscaling del clima para agricultores de Huaraz

**Hackathon IA PUCP 2026** · Autora: Camila Conopuma

Este proyecto convierte el pronóstico global **GFS (~27 km)** en un pronóstico local de **3 km** para el
Callejón de Huaylas (Áncash). Predice humedad relativa, temperatura y viento a 2–10 m del suelo, imitando
al modelo físico regional **WRF**, pero en segundos y sin supercomputadora. Con eso, la app **Chakra Clima**
avisa a los agricultores de Huaraz sobre heladas, calor, sequedad y viento en su chacra.

## 1. Resultado en Kaggle
| Versión | Score público |
|---|---|
| Línea base (U-Net V3 inicial) | 0.40451 |
| V3 final (pérdida = métrica, sesgo por hora) | 0.47791 |
| Ensamble V3 + V4 | 0.49026 |
| + familia V5 + MOS3 20 % | 0.49853 |
| + ajuste de humedad (+1.0) + 10 % ens4 | 0.49912 |
| **Final: misma receta con 5 semillas V4/V5 (`submission_camila17.csv`)** | **≈ 0.499** |

Métrica: `score = 1 − mean(RMSE_v / C_v)` con C = [RH 25.36, T 2.0652, U 2.6776, V 2.0876].

## 2. Modelo
- **Entrada:** GFS 17×13×4 (RH, T, U, V) en una ventana de horas (t−2 … t+5 según la familia) + relieve (DEM, anomalías,
  pendiente) + hora del día (sin/cos). No se usa el día del año porque el test (jul–ago) está fuera del rango de entrenamiento.
- **Arquitectura:** U-Net residual con bloques Squeeze-and-Excitation que predice la **corrección** sobre el GFS
  interpolado y ajustado por altura (−6.5 °C/km).
- **Familias del ensamble:**
  - V3: ventana t−2..t, 4 semillas.
  - V4: ventana t−2..t+2, 5 semillas.
  - V5: ventana t−2..t+5 (8 frames), 5 semillas.
  - ens4: U-Net V3 base32, 4 semillas (10 %).
- **Entrenamiento:** la pérdida es la métrica de Kaggle (RMSE/C promediado por variable). Se da más peso a los datos
  recientes (junio se parece más a julio), con OneCycleLR por 10 épocas en CPU.
- **Post-proceso:**
  - Corrección de sesgo por píxel y hora del día ×0.5, medida en la validación del 15 al 30 de junio.
  - MOS3: regresión ridge por píxel con 9 vecinos espaciales, mezclada al 20 %.
  - Ajuste de humedad de +1.0 por el cambio de estación.
- **Validación:** corte temporal (entrenamiento hasta el 14 de junio, validación del 15 al 30 de junio), nunca aleatorio.

Fórmula final: `0.9·(0.8·mean(V3,V4,V5) + 0.2·MOS3) + 0.1·ens4`, más 1.0 en la humedad (RH) y recorte a 0–100.

## 3. Reproducir el entrenamiento
```bash
pip install -r requirements.txt          # numpy, pandas, torch, streamlit, plotly, requests
# datos de la competencia en DATA/ (train.npz, test.npz, static.npz, sample_submission.csv)
jupyter notebook entrenamiento.ipynb     # notebook reproducible (V3); entrenamiento_v4.ipynb para V4/V5
# o con los scripts:
python entrenar_final.py --etapa sesgo --semilla 0 ; python entrenar_final.py --etapa final --semilla 0   # V3 (s0..s3)
python entrenar_final_v4.py ... ; python entrenar_final_v5.py ...                                          # V4 / V5 (s0..s4)
python entrenar_v3.py ...                # ens4 (U-Net V3 base 32 -> models_v3/full_s1..s4.pt)
python entrenar_mos3.py                  # MOS3 -> models/mos3_coef.npz
python armar_camila17.py                 # mezcla final -> submission_camila17.csv
```
Los pesos entrenados están en `models/` y `models_v3/` (ver los README de cada carpeta).

## 4. Producto: app Chakra Clima (regla 7d)
La app usa **el mismo modelo del envío final**, alimentado con el GFS en vivo de la API de **Open-Meteo**
(`/v1/gfs`, celda más cercana, UTC, viento en m/s → U = −v·sin(dir), V = −v·cos(dir)).
```bash
git clone https://github.com/camilita245/chakra-clima-huaylas
cd chakra-clima-huaylas
pip install -r requirements.txt
streamlit run APP_final3/app.py   # abre http://localhost:8501
```
Necesita internet (Open-Meteo) y `DATA/static.npz` (incluido). Detalle del producto en [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md).
La app muestra el mapa de 3 km, el pronóstico por chacra y alertas para el agricultor:
- Helada (T < 0 °C)
- Estrés por calor
- Aire seco (riesgo de riego)
- Viento fuerte para fumigar

> Nota: si el navegador ofrece traducir la página, elige "No traducir", porque la traducción automática rompe la interfaz.

## 5. Datos y licencia
Datos de la competencia (AIRE-ANDINO PUCP, CC BY-NC-SA 4.0): solo se incluye `DATA/static.npz` (relieve y coordenadas), necesario para la app; el resto se descarga de Kaggle. Cita:
Carhuancho et al. (2025), *Artificial Intelligence in Geosciences* 6, 100143.

## 6. Estructura del repositorio
```
APP_final3/           app Streamlit (app.py, modelo.py, gfs_openmeteo.py, agro.py, plan.py, asistente.py, portada.py)
modelo_v3.py, modelo_v4.py         arquitectura + preprocesamiento (compartidos por entrenamiento y app)
entrenar_final*.py, entrenar_v3.py, entrenar_mos3.py, armar_camila17.py   entrenamiento y mezcla final
entrenamiento.ipynb, entrenamiento_v4.ipynb                               notebooks reproducibles
models/, models_v3/   pesos del modelo final
DATA/static.npz       relieve y coordenadas (el resto de la data va aquí, desde Kaggle)
REPORTE_PRODUCTO.md   reporte del producto
docs/guion_video.md   guion del video pitch
```
