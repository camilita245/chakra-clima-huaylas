# 🌱 Chakra Clima Huaylas

**Pronóstico agroclimático a 3 km para agricultores del Callejón de Huaylas (Huaraz, Áncash).**

Las heladas y la rancha (tizón tardío) hacen perder cosechas enteras de papa, maíz y quinua en la sierra de Áncash.
Los pronósticos globales (GFS, ≈25 km) no ven la diferencia entre el fondo del valle del Santa y una chacra a 3 800 m.
Chakra Clima baja ese pronóstico a **celdas de ≈3 km** con nuestro modelo de IA y lo traduce en decisiones concretas:

- ❄️ **Alerta de helada** por cultivo (papa, maíz, quinua, cebada/trigo, haba, hortalizas), con consejo práctico.
- 🍂 **Riesgo de rancha** en papa (horas con humedad ≥ 90 % y temperatura de 7 a 25 °C).
- 🧴 **Mejores horas para fumigar** (viento suave, sin rocío, de día).
- 🚿 **Evapotranspiración (ET₀)** diaria para planificar el riego.
- 🗺️ **Mapa del callejón** con la mínima de la próxima madrugada en cada celda.
- 📲 **Mensaje listo para WhatsApp** para compartir con la familia o la comunidad.
- 📋 **Plan de la semana** (`plan.py`): tareas concretas por día (regar antes de la helada, cuándo fumigar, proteger del viento/calor, días para secar cosecha), con casillas y texto para copiar.
- 🤖 **Asistente** (`asistente.py`): responde preguntas en **español o quechua** (preliminar) con el mismo pronóstico de 3 km y **lee la respuesta en voz alta** (voz del navegador); funciona sin API externas.

## Cómo funciona

```
Open-Meteo API (GFS 0.25°, 17×13 puntos, cada hora)
        │  RH, T, viento → U/V   (gfs_openmeteo.py)
        ▼
Modelo final = submission_camila17.csv (envío final de Kaggle): 0.9·(0.8·promedio V3[s0-s3]/V4[s0-s4]/V5[s0-s4] + 0.2·MOS3) + 0.1·ens4, RH +1.0 = MISMO modelo de Kaggle   (modelo_v3.py + modelo_v4.py + models/modelo_v3_s*.pt + models/modelo_v4_s*.pt + models/modelo_v5_s*.pt + models/mos3_coef.npz + models_v3/full_s*.pt + models/norm_stats_ens4.npz)
        │  RH, T, U, V en malla WRF 70×35 (≈3 km), hora a hora
        ▼
Reglas agronómicas (agro.py)  →  Interfaz Streamlit (app.py)
```

- `APP_final3/modelo.py` **importa la arquitectura y el preprocesamiento de `modelo_v3.py` y `modelo_v4.py`**, los mismos archivos que usan `entrenar_final.py` y `entrenar_final_v4.py`
  para entrenar y generar la submission de Kaggle, y carga los mismos pesos, estadísticas y corrección de sesgo por hora.
- `APP_final3/gfs_openmeteo.py` descarga la malla GFS (mismas latitudes/longitudes de `static.npz`) desde `https://api.open-meteo.com/v1/gfs`,
  convierte °C→K y velocidad/dirección del viento→componentes U/V, en hora UTC como la data de entrenamiento.
  Guarda una caché de 1 hora y, si no hay internet, usa el último pronóstico descargado (lo indica en pantalla).

## Instalación y ejecución (local, ≈3 pasos)

Requisitos: Python 3.10+ e internet (para Open-Meteo).

```bash
# 1. Instalar dependencias (desde la raíz del repositorio)
pip install -r APP_final3/requirements.txt

# 2. Abrir la app
streamlit run APP_final3/app.py
```

Se abre en `http://localhost:8501`. (Si el navegador ofrece traducir la página, no lo aceptes: rompe la interfaz de Streamlit.) Elige tu pueblo (o escribe coordenadas), tu cultivo y los días de pronóstico.

Estructura esperada del repositorio:

```
modelo_v4.py             # arquitectura + preprocesamiento (compartido por entrenamiento y app)
entrenar_final_v4.py        # entrenamiento + submission de Kaggle
DATA/static.npz          # relieve y coordenadas (necesario para la app)
models/modelo_v4_s0.pt, modelo_v4_s1.pt   # pesos del ensamble
models/norm_stats_v4.npz, sesgo_hora_v4.npy  # normalización y corrección de sesgo
APP_final3/app.py, modelo.py, gfs_openmeteo.py, agro.py, plan.py, asistente.py, requirements.txt
```

## Limitaciones

- Los umbrales agronómicos son orientativos (literatura andina); se recomienda validarlos con la agencia agraria local y SENAMHI.
- El modelo predice el aire a 2 m: a ras de suelo, en noches despejadas, puede hacer 1–2 °C menos.
- Las coordenadas de los pueblos son aproximadas; para una chacra exacta usa la opción "Coordenadas".
