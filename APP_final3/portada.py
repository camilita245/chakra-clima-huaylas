"""Portada sencilla: un semáforo grande con UNA frase para mañana, y botón para escucharla."""
import html

import streamlit as st
import streamlit.components.v1 as components

DIAS_ES = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


def frase(res, cultivo, cultivos):
    r = res.iloc[1] if len(res) > 1 else res.iloc[0]
    dia = f"{DIAS_ES[r['dia'].dayofweek]} {r['dia'].day}"
    if r["riesgo_helada"] == "Alto":
        return "#d9534f", "❄️", f"¡Cuidado! Mañana {dia} puede helar (mínima {r['Tmin']:.0f} °C). Riega esta tarde y cubre tu {cultivo.lower()}."
    if r["riesgo_helada"] == "Medio":
        return "#f0ad4e", "🌡️", f"Mañana {dia} la madrugada será fría (mínima {r['Tmin']:.0f} °C). Está cerca del límite: vigila tu {cultivo.lower()}."
    if cultivos[cultivo]["rancha"] and r["riesgo_rancha"] == "Alto":
        return "#f0ad4e", "🍂", f"Mañana {dia} habrá mucha humedad: riesgo de rancha. Fumiga en: {r['fumigar']}."
    return "#5cb85c", "✅", f"Mañana {dia} es un buen día: mínima {r['Tmin']:.0f} °C, máxima {r['Tmax']:.0f} °C. Puedes fumigar en: {r['fumigar']}."


def render(res, cultivo, cultivos, idioma="Español"):
    color, icono, texto = frase(res, cultivo, cultivos)
    if idioma.startswith("Runa"):
        texto = "Paqarin: " + texto
    t = html.escape(texto).replace("'", "\\'")
    components.html(f"""
<div style="background:{color};color:white;border-radius:14px;padding:16px 20px;font-family:sans-serif;display:flex;align-items:center;gap:16px">
  <div style="font-size:48px">{icono}</div>
  <div style="font-size:clamp(15px,2.2vw,22px);font-weight:600;flex:1;line-height:1.25">{html.escape(texto)}</div>
  <button id="bp" style="font-size:18px;border:none;border-radius:10px;padding:10px 14px;cursor:pointer">🔊 Escuchar</button>
</div>
<script>
document.getElementById('bp').onclick = () => {{
  const u = new SpeechSynthesisUtterance('{t}'); u.lang = 'es-PE'; u.rate = 0.95;
  speechSynthesis.cancel(); speechSynthesis.speak(u);
}};
</script>""", height=150)
