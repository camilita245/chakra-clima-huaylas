# Guion del video (máx. 5 min) — Chakra Clima Huaylas

**0:00–0:40 · El problema.** Muestra una foto o el mapa del Callejón de Huaylas y di:
"En Huaraz, una helada puede matar en una noche la papa o el maíz de una familia. Los pronósticos
gratuitos como el GFS miden cada 27 km, y en la sierra, a 27 km tienes un valle y un nevado. El modelo
WRF da 3 km, pero necesita horas de supercomputadora."

**0:40–1:40 · La solución con IA.** Muestra un diagrama de GFS borroso → U-Net → mapa de 3 km y di:
"Entrenamos una red U-Net que aprende a pasar del GFS al WRF usando el relieve: altura, pendiente y valles.
Predice la corrección sobre el GFS y lo hace en segundos."
Menciona las claves:
- La pérdida es igual a la métrica.
- La validación es temporal.
- El ensamble tiene 3 familias con ventanas de tiempo distintas.
- Hay corrección de sesgo por hora y una regresión MOS.

**1:40–2:20 · Resultados.** Muestra la tabla del README y di:
"Pasamos de 0.405 a 0.499 en Kaggle, casi +25 %. El mapa refleja el relieve: frío en los nevados y calor en el valle."

**2:20–4:20 · Demo de la app (graba la pantalla de localhost:8501).**
1. Elige una chacra o un distrito, por ejemplo Huaraz o Carhuaz.
2. Muestra el pronóstico de 3 km de hoy y mañana, con el mapa de temperatura.
3. Muestra las alertas: "Riesgo de helada a las 5 am → cubre tus cultivos o riega la tarde anterior".
4. Explica que usa el GFS en vivo de Open-Meteo y el mismo modelo de Kaggle (regla 7d).

**4:20–5:00 · Impacto y cierre.**
"Un agricultor con un celular puede saber si esa noche hiela en su chacra, no a 27 km. El siguiente paso es
llevarlo a WhatsApp o SMS en quechua y validarlo con estaciones del SENAMHI. Chakra Clima: IA para
proteger la chacra."

Consejos:
- Graba con OBS o con la grabadora de Windows (Win+Alt+R).
- Habla en voz alta y pausada.
- Sube el video a YouTube como "No listado" y pega el enlace en el formulario.
