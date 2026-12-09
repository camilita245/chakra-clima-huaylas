"""Plan de la semana: convierte el pronóstico de IA a 3 km en tareas concretas para la chacra."""
import streamlit as st

DIAS_ES = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


def _d(r):
    return f"{DIAS_ES[r['dia'].dayofweek].capitalize()} {r['dia'].day}"


def tareas(res, cultivo, cultivos):
    """Lista de (día, [tareas]) a partir del resumen diario de la app."""
    c = cultivos[cultivo]
    plan = []
    for k in range(len(res)):
        r = res.iloc[k]
        t = []
        sig = res.iloc[k + 1] if k + 1 < len(res) else None
        # Prepararse HOY para la helada de la madrugada siguiente
        if sig is not None and sig["riesgo_helada"] != "Bajo":
            nivel = "ALTO" if sig["riesgo_helada"] == "Alto" else "medio"
            t.append(f"🚿 **Riega por la tarde (16:00–18:00)**: mañana de madrugada hay riesgo {nivel} de helada "
                     f"(mín. {sig['Tmin']:.0f} °C). El suelo húmedo guarda calor.")
            t.append(f"🛡️ **Antes de las 18:00**: {c['consejo']}")
        if r["riesgo_helada"] != "Bajo":
            h = int(r.get("horas_helada", 0))
            t.append(f"❄️ **Madrugada fría** (mín. {r['Tmin']:.0f} °C" + (f", ~{h} h bajo {c['helada']:g} °C" if h else "") +
                     "). Revisa el cultivo al salir el sol y no lo riegues con el sol fuerte encima de las hojas heladas.")
        if c["rancha"] and r["riesgo_rancha"] in ("Alto", "Medio"):
            t.append(f"🍂 **Rancha ({r['riesgo_rancha'].lower()})**: revisa el envés de las hojas y aplica fungicida preventivo en "
                     (f"las horas buenas ({r['fumigar']})." if r['fumigar'] != "Sin buena hora" else "cuanto baje el viento (hoy no hay buena hora)."))
        elif r["fumigar"] != "Sin buena hora":
            t.append(f"🧴 Si necesitas fumigar o abonar foliar, hazlo en: **{r['fumigar']}** (poco viento).")
        else:
            t.append("🚫 **No fumigues hoy**: mucho viento o humedad; el producto se pierde.")
        if r["et0_mm"] >= 4:
            t.append(f"💧 Día de mucha evaporación ({r['et0_mm']:.1f} mm): riega temprano o al atardecer, nunca al mediodía.")
        if r["viento_max"] * 3.6 >= 30:
            t.append(f"💨 Viento fuerte ({r['viento_max']*3.6:.0f} km/h): asegura plásticos, tutores y techos de almacén.")
        if r["Tmax"] >= 24:
            t.append(f"☀️ Calor ({r['Tmax']:.0f} °C): protege almácigos y animales del sol del mediodía.")
        if r["riesgo_helada"] == "Bajo" and r["RH_media"] < 65 and (sig is None or sig["riesgo_helada"] == "Bajo"):
            t.append("🌾 Buen día para **secar y guardar cosecha**, deshierbar o aporcar.")
        plan.append((r, t))
    return plan


def texto_plan(plan, lugar, cultivo):
    lineas = [f"🌱 Plan de la semana – {cultivo} en {lugar} (Chakra Clima, IA 3 km)"]
    for r, t in plan:
        lineas.append(f"\n{_d(r)}:")
        lineas += ["• " + x.replace("**", "") for x in t]
    return "\n".join(lineas)


def render(res, cultivo, lugar, cultivos):
    st.markdown(f"Qué hacer **cada día** en tu chacra de **{cultivo.lower()}**, según el pronóstico de IA a 3 km. "
                "Marca las tareas cuando las cumplas.")
    plan = tareas(res, cultivo, cultivos)
    n_hel = sum(1 for r, _ in plan if r["riesgo_helada"] != "Bajo")
    c1, c2 = st.columns(2)
    c1.metric("Noches para proteger del frío", f"{n_hel} de {len(plan)}")
    c2.metric("Tareas en la semana", sum(len(t) for _, t in plan))
    for k, (r, t) in enumerate(plan):
        icono = {"Alto": "🔴", "Medio": "🟡", "Bajo": "🟢"}[r["riesgo_helada"]]
        with st.expander(f"{icono} {_d(r)} · mín {r['Tmin']:.0f}° / máx {r['Tmax']:.0f}°", expanded=(k < 2)):
            for n, x in enumerate(t):
                st.checkbox(x, key=f"plan_{r['dia'].date()}_{n}")
    with st.expander("📲 Copiar el plan para WhatsApp o para imprimir"):
        st.code(texto_plan(plan, lugar, cultivo), language=None)
    st.caption("Recomendaciones orientativas basadas en umbrales agronómicos; consulta también a SENAMHI y a tu agencia agraria.")
