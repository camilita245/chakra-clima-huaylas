"""Asistente Chakra Clima: responde preguntas sobre el pronóstico de la chacra (español / quechua).

Funciona sin internet ni API externas: entiende la pregunta por palabras clave y responde con los
números del MISMO pronóstico de 3 km que muestra la app (modelo de Kaggle). Incluye lectura en voz alta
(voz del navegador). El quechua es una versión preliminar (quechua ancashino básico) para validar con hablantes.
"""
import html
import unicodedata

import streamlit as st
import streamlit.components.v1 as components

DIAS_ES = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]

INTENCIONES = {
    "helada": ["helada", "hela", "qasa", "chiri", "frio", "congel", "minima", "madrugada"],
    "fumigar": ["fumig", "aplicar", "rociar", "fungicida", "insecticida"],
    "viento": ["viento", "wayra", "ventarron"],
    "riego": ["rieg", "regar", "agua", "yaku", "seco", "sequia", "evapo", "et0"],
    "lluvia": ["lluv", "tamya", "humedad", "nublado"],
    "rancha": ["rancha", "hongo", "tizon", "enfermedad", "plaga"],
    "calor": ["calor", "rupay", "maxima", "sol", "caliente"],
    "hoy": ["hoy", "manana", "kanan", "paqarin", "semana", "pronostico", "tiempo", "clima"],
    "saludo": ["hola", "buenas", "allillanchu", "napaykuy", "rimaykull", "ayuda", "que puedes"],
}


def _norm(t):
    t = unicodedata.normalize("NFD", t.lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def _intencion(pregunta):
    p = _norm(pregunta)
    for k, palabras in INTENCIONES.items():
        if any(w in p for w in palabras):
            return k
    return "hoy"


def _dia(r):
    return f"{DIAS_ES[r['dia'].dayofweek]} {r['dia'].day}"


def responder(pregunta, res, cultivo, lugar, cultivos, idioma="Español"):
    """Devuelve (texto_es, texto_qu) para la pregunta, usando el resumen diario `res` de la app."""
    k = _intencion(pregunta)
    r0 = res.iloc[0]
    r1 = res.iloc[1] if len(res) > 1 else r0
    umbral = cultivos[cultivo]["helada"]
    consejo = cultivos[cultivo]["consejo"]
    if k == "saludo":
        es = (f"¡Hola! Soy el asistente de Chakra Clima para tu chacra en {lugar}. Pregúntame por heladas, "
              "lluvia o humedad, viento, cuándo fumigar, riego o el calor de los próximos días.")
        qu = (f"Allillanchu! Chakra Clima kaa, {lugar} chakraykipaq. Tapukamay: qasa (helada), tamya (lluvia), "
              "wayra (viento), yaku (riego), rupay (calor).")
    elif k == "helada":
        riesgo = res[res["riesgo_helada"] != "Bajo"]
        peor = res.loc[res["Tmin"].idxmin()]
        if len(riesgo):
            dias = ", ".join(_dia(r) for _, r in riesgo.iterrows())
            es = (f"Hay riesgo de helada para {cultivo.lower()} el {dias}. La mínima más baja será "
                  f"{peor['Tmin']:.0f} °C el {_dia(peor)} en la madrugada (tu cultivo se daña desde {umbral:g} °C). {consejo}")
            qu = (f"Qasa chayamunqam: {dias}. Aswan chiri: {peor['Tmin']:.0f} °C, {_dia(peor)} tutapa. "
                  f"Chakraykita amachay! ({consejo})")
        else:
            es = (f"No se espera helada en los próximos {len(res)} días. La mínima más baja será {peor['Tmin']:.0f} °C "
                  f"el {_dia(peor)}, por encima del límite de daño de {cultivo.lower()} ({umbral:g} °C).")
            qu = f"Manam qasa kanqachu. Aswan chiri: {peor['Tmin']:.0f} °C, {_dia(peor)}. Allillanmi."
    elif k in ("fumigar", "viento"):
        vmax = r1["viento_max"] * 3.6
        es = (f"Mañana ({_dia(r1)}) las mejores horas para fumigar son: {r1['fumigar']}. El viento máximo será "
              f"de {vmax:.0f} km/h; evita fumigar con viento fuerte o justo antes de lluvia.")
        qu = (f"Paqarin ({_dia(r1)}) fumiganaykipaq allin horakuna: {r1['fumigar']}. Wayra: {vmax:.0f} km/h. "
              "Sinchi wayrachaw ama fumigaychu.")
    elif k == "riego":
        et = res["et0_mm"].mean()
        es = (f"Tu cultivo perderá en promedio {et:.1f} mm de agua por día (ET₀). Riega temprano en la mañana o al "
              f"atardecer. La humedad media de mañana será {r1['RH_media']:.0f} %.")
        qu = (f"Chakraykiqa {et:.1f} mm yakutam hukllay punchawchaw ushan. Tutamanta o chisinlla yakuchay. "
              f"Paqarin humedad: {r1['RH_media']:.0f} %.")
    elif k in ("lluvia", "rancha"):
        hum = r1["RH_media"]
        extra = ""
        if cultivos[cultivo]["rancha"]:
            extra = f" Riesgo de rancha mañana: {r1['riesgo_rancha'].lower()}."
        es = (f"La humedad media de mañana ({_dia(r1)}) será {hum:.0f} %. Con humedad sobre 90 % por muchas horas "
              f"aumenta el riesgo de enfermedades como la rancha.{extra} (El modelo predice humedad, no lluvia exacta.)")
        qu = f"Paqarin humedad: {hum:.0f} %. Achka humedad kaptinqa, rancha qeshyam yurinman.{extra}"
    elif k == "calor":
        tmax = res["Tmax"].max()
        es = (f"La máxima más alta será {tmax:.0f} °C. Hoy ({_dia(r0)}) la máxima es {r0['Tmax']:.0f} °C y la mínima "
              f"{r0['Tmin']:.0f} °C. Con sol fuerte, riega temprano y protégete del sol.")
        qu = f"Aswan rupay: {tmax:.0f} °C. Kanan ({_dia(r0)}): {r0['Tmax']:.0f} °C rupay, {r0['Tmin']:.0f} °C chiri."
    else:
        es = (f"Hoy ({_dia(r0)}): mínima {r0['Tmin']:.0f} °C, máxima {r0['Tmax']:.0f} °C, humedad {r0['RH_media']:.0f} %. "
              f"Mañana ({_dia(r1)}): mínima {r1['Tmin']:.0f} °C, máxima {r1['Tmax']:.0f} °C, riesgo de helada "
              f"{r1['riesgo_helada'].lower()}.")
        qu = (f"Kanan ({_dia(r0)}): chiri {r0['Tmin']:.0f} °C, rupay {r0['Tmax']:.0f} °C. "
              f"Paqarin ({_dia(r1)}): chiri {r1['Tmin']:.0f} °C, rupay {r1['Tmax']:.0f} °C.")
    return es, qu


def _boton_voz(texto, clave):
    """Botón que lee el texto en voz alta con la voz del navegador (español de Perú)."""
    t = html.escape(texto).replace("\n", " ").replace("'", "\\'")
    components.html(f"""
<button id="b{clave}" style="border:1px solid #ccc;border-radius:8px;padding:4px 10px;background:#fff;cursor:pointer">🔊 Escuchar</button>
<script>
document.getElementById('b{clave}').onclick = () => {{
  const u = new SpeechSynthesisUtterance('{t}'); u.lang = 'es-PE'; u.rate = 0.95;
  speechSynthesis.cancel(); speechSynthesis.speak(u);
}};
</script>""", height=42)


def render(res, cultivo, lugar, cultivos):
    st.markdown("Pregúntale al asistente sobre el tiempo en tu chacra. Responde con el **mismo pronóstico de IA a 3 km** "
                "de esta página, en **español o quechua**, y puede **leerte la respuesta en voz alta**.")
    idioma = st.radio("Idioma / Simi", ["Español", "Quechua (Runa Simi)", "Ambos"], horizontal=True, key="asist_idioma")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    rapidas = ["¿Va a helar?", "¿Cuándo fumigo?", "¿Cuánto debo regar?", "¿Habrá mucha humedad?", "¿Cómo estará mañana?"]
    cols = st.columns(len(rapidas))
    pregunta = None
    for c, q in zip(cols, rapidas):
        if c.button(q, use_container_width=True):
            pregunta = q
    escrita = st.chat_input("Escribe tu pregunta… (ej.: ¿va a helar el jueves? / ¿qasa kanqachu?)")
    pregunta = escrita or pregunta
    if pregunta:
        es, qu = responder(pregunta, res, cultivo, lugar, cultivos)
        st.session_state.chat.append((pregunta, es, qu))
    for n, (q, es, qu) in enumerate(reversed(st.session_state.chat[-6:])):
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant", avatar="🌱"):
            if idioma in ("Español", "Ambos"):
                st.write(es)
            if idioma in ("Quechua (Runa Simi)", "Ambos"):
                st.write(("🗣️ " if idioma == "Ambos" else "") + qu)
            _boton_voz(qu if idioma.startswith("Quechua") else es, f"{len(st.session_state.chat)}_{n}")
    st.caption("El quechua es una versión preliminar (quechua ancashino básico) y está pendiente de validar con hablantes de la zona. "
               "Próximos pasos: preguntar por voz, más variantes de quechua y lenguas amazónicas como el asháninka para otras regiones, y envío por WhatsApp o SMS.")
