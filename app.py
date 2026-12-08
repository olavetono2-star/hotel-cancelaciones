import io

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from logica import (BANDAS, COLORES, CORTES, MESES, accion_principal, predecir, preparar_reservas,
                    recomendar)

st.set_page_config(page_title="Riesgo de cancelación de reservas", page_icon="🏨", layout="wide")

REPO = "https://github.com/olavetono2-star/hotel-cancelaciones"

ETIQUETAS = {
    "meal": {"BB": "Desayuno (BB)", "HB": "Media pensión (HB)", "FB": "Pensión completa (FB)",
             "SC": "Sin comidas (SC)"},
    "market_segment": {"Online TA": "Agencia en línea", "Offline TA/TO": "Agencia tradicional / operador",
                       "Direct": "Directo con el hotel", "Groups": "Grupos", "Corporate": "Corporativo",
                       "Complementary": "Cortesía", "Aviation": "Aerolínea"},
    "deposit_type": {"No Deposit": "Sin depósito", "Non Refund": "No reembolsable",
                     "Refundable": "Reembolsable"},
    "customer_type": {"Transient": "Individual (Transient)", "Transient-Party": "Individual ligado a otra reserva",
                      "Contract": "Con contrato", "Group": "Grupo"},
}


@st.cache_resource
def cargar():
    modelo = joblib.load("modelo_cancelaciones.joblib")
    config = joblib.load("configuracion.joblib")
    recursos = joblib.load("recursos_app.joblib")
    return modelo, config, recursos


modelo, config, recursos = cargar()
evidencia = recursos["evidencia"]
fila_modelo = config["tabla_test"].set_index("Modelo").loc[config["modelo"]]


def etiqueta(columna, valor):
    if columna == "arrival_date_month":
        return MESES.get(valor, valor)
    if columna == "agent":
        return valor if valor in ("Sin agencia", "Otra agencia") else f"Agencia {valor}"
    return ETIQUETAS.get(columna, {}).get(valor, valor)


def pct(x):
    return f"{x * 100:.1f}".replace(".", ",") + " %"


def euros(x):
    return f"{x:,.0f} €".replace(",", ".")


def a_excel(tabla):
    salida = io.BytesIO()
    with pd.ExcelWriter(salida, engine="openpyxl") as escritor:
        tabla.to_excel(escritor, index=False, sheet_name="Predicciones")
    return salida.getvalue()


def resultados_con_acciones(preparadas):
    salida = predecir(modelo, preparadas, config)
    salida["accion_principal"] = ""
    salida["todas_las_acciones"] = ""
    for i, fila in salida[salida["valida"]].iterrows():
        acciones = recomendar(fila, evidencia)
        salida.at[i, "accion_principal"] = acciones[0][0]
        salida.at[i, "todas_las_acciones"] = " | ".join(a for a, _ in acciones)
    return salida


# ---------------------------------------------------------------------------
st.markdown(
    "<div style='background:linear-gradient(120deg,#12355b,#1f6f8b);padding:22px 28px;border-radius:14px;color:white'>"
    "<div style='font-size:2rem;font-weight:700'>🏨 Riesgo de cancelación de reservas</div>"
    "<div style='font-size:1.02rem;opacity:0.92;margin-top:6px'>Estima, al confirmar una reserva, la probabilidad de que "
    "se cancele antes de la llegada y sugiere qué hacer con ella. Funciona con una reserva o con un archivo de muchas.</div>"
    "</div>", unsafe_allow_html=True)
st.write("")

with st.sidebar:
    st.header("Modelo en uso")
    st.markdown(f"**{config['modelo']}**")
    c1, c2 = st.columns(2)
    c1.metric("F1 en prueba", f"{fila_modelo['F1']:.3f}".replace(".", ","))
    c2.metric("AUC-ROC", f"{fila_modelo['AUC-ROC']:.3f}".replace(".", ","))
    c1.metric("Detecta", pct(fila_modelo["Sensibilidad (recall)"]), help="Sensibilidad: de las reservas que se "
              "cancelaron en la prueba, cuántas marcó el modelo.")
    c2.metric("Acierta", pct(fila_modelo["Precisión"]), help="Precisión: de las reservas que el modelo marcó como "
              "cancelación, cuántas se cancelaron de verdad.")
    st.divider()
    st.subheader("Bandas de riesgo")
    limites = [0] + CORTES + [1]
    for b, lo, hi in zip(BANDAS, limites[:-1], limites[1:]):
        st.markdown(f"<span style='color:{COLORES[b]};font-weight:700'>■ {b}</span> "
                    f"{lo:.0%} a {hi:.0%} · se canceló el {pct(evidencia['bandas'][b])} en la prueba",
                    unsafe_allow_html=True)
    st.divider()
    st.caption(f"Datos: Hotel Booking Demand (Kaggle), dos hoteles de Portugal, 2015 a 2017. "
               f"[Código y notebooks]({REPO})")

tab1, tab2, tab3, tab4 = st.tabs(["🔎 Una reserva", "📂 Varias reservas (archivo)", "📊 Desempeño de los modelos",
                                  "📘 Cómo funciona"])

# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Datos de la reserva")
    cats = config["categorias"]
    with st.form("form_reserva"):
        a, b, c = st.columns(3)
        with a:
            st.markdown("**Estadía**")
            meses = list(MESES)
            mes = st.selectbox("Mes de llegada", meses, index=meses.index("August"), format_func=MESES.get)
            lead_time = st.number_input("Anticipación (días entre la reserva y la llegada)", 0, 730, 60)
            fin_semana = st.number_input("Noches de fin de semana", 0, 16, 1)
            entre_semana = st.number_input("Noches entre semana", 0, 30, 2)
            habitacion = st.selectbox("Tipo de habitación reservada", cats["reserved_room_type"],
                                      index=cats["reserved_room_type"].index("A"))
            adr = st.number_input("Tarifa promedio por noche (€)", 0.0, 1000.0, 110.0, step=5.0)
        with b:
            st.markdown("**Huéspedes**")
            adultos = st.number_input("Adultos", 1, 4, 2)
            ninos = st.number_input("Niños", 0, 3, 0)
            comidas = st.selectbox("Plan de comidas", cats["meal"], index=cats["meal"].index("BB"),
                                   format_func=lambda v: etiqueta("meal", v))
            solicitudes = st.number_input("Solicitudes especiales (cama, piso, celebración...)", 0, 5, 0)
            repite = st.checkbox("Ya se ha hospedado antes en el hotel")
            canc_previas = st.number_input("Reservas que canceló antes", 0, 20, 0)
            no_canc_previas = st.number_input("Reservas anteriores que sí llegaron", 0, 100, 0)
        with c:
            st.markdown("**Canal y condiciones**")
            segmento = st.selectbox("Segmento de mercado", cats["market_segment"],
                                    index=cats["market_segment"].index("Online TA"),
                                    format_func=lambda v: etiqueta("market_segment", v))
            agencia = st.selectbox("Agencia", cats["agent"],
                                   index=cats["agent"].index("9") if "9" in cats["agent"] else 0,
                                   format_func=lambda v: etiqueta("agent", v),
                                   help="Las 10 agencias con más reservas. Cualquier otra va como «Otra agencia».")
            deposito = st.selectbox("Tipo de depósito", cats["deposit_type"],
                                    index=cats["deposit_type"].index("No Deposit"),
                                    format_func=lambda v: etiqueta("deposit_type", v))
            cliente = st.selectbox("Tipo de cliente", cats["customer_type"],
                                   index=cats["customer_type"].index("Transient"),
                                   format_func=lambda v: etiqueta("customer_type", v))
        enviado = st.form_submit_button("Calcular riesgo", type="primary", width="stretch")

    reserva = pd.DataFrame([{
        "lead_time": lead_time, "stays_in_weekend_nights": fin_semana, "stays_in_week_nights": entre_semana,
        "adults": adultos, "children": ninos, "is_repeated_guest": int(repite),
        "previous_cancellations": canc_previas, "previous_bookings_not_canceled": no_canc_previas,
        "adr": adr, "total_of_special_requests": solicitudes, "arrival_date_month": mes, "meal": comidas,
        "market_segment": segmento, "reserved_room_type": habitacion, "deposit_type": deposito,
        "agent": agencia, "customer_type": cliente}])

    if enviado:
        st.session_state["reserva_actual"] = reserva
    if "reserva_actual" not in st.session_state:
        st.info("Completa los datos y pulsa **Calcular riesgo**.")
    else:
        preparada = preparar_reservas(st.session_state["reserva_actual"], config)
        fila = predecir(modelo, preparada, config).iloc[0]
        if not fila["valida"]:
            st.error(f"Esta reserva no se puede evaluar: {fila['motivo']}. Son las mismas reglas de calidad "
                     "con las que se limpió el entrenamiento.")
        else:
            p = fila["probabilidad"]
            color = COLORES[fila["banda"]]
            st.divider()
            g, r = st.columns([1, 1.6])
            with g:
                medidor = go.Figure(go.Indicator(
                    mode="gauge+number", value=p * 100, number={"suffix": " %", "valueformat": ".1f"},
                    title={"text": "Probabilidad de cancelar"},
                    gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                           "steps": [{"range": [lo * 100, hi * 100], "color": COLORES[bn] + "33"}
                                     for bn, lo, hi in zip(BANDAS, [0] + CORTES, CORTES + [1])],
                           "threshold": {"line": {"color": "black", "width": 3}, "value": 50}}))
                medidor.update_layout(height=270, margin=dict(t=60, b=10, l=30, r=30), separators=",.")
                st.plotly_chart(medidor, width="stretch")
                st.markdown(f"<div style='text-align:center;font-size:1.3rem'>Riesgo "
                            f"<b style='color:{color}'>{fila['banda']}</b> · el modelo predice que "
                            f"<b>{'se cancela' if p >= 0.5 else 'llega'}</b></div>", unsafe_allow_html=True)
                m1, m2 = st.columns(2)
                m1.metric("Valor de la reserva", euros(fila["ingreso_reserva"]))
                m2.metric("Ingreso en riesgo", euros(fila["ingreso_en_riesgo"]),
                          help="Probabilidad de cancelar × tarifa × noches.")
            with r:
                st.markdown("#### Qué hacer con esta reserva")
                for i, (accion, porque) in enumerate(recomendar(fila, evidencia), start=1):
                    st.markdown(f"**{i}. {accion}**")
                    st.caption(porque)

            # Palancas: cómo cambiaría la probabilidad si cambia algo que el hotel puede promover
            pruebas = []
            base = st.session_state["reserva_actual"].iloc[0].to_dict()
            if base["total_of_special_requests"] < 5:
                pruebas.append(("El huésped registra una solicitud especial más",
                                {**base, "total_of_special_requests": base["total_of_special_requests"] + 1}))
            if base["market_segment"] == "Online TA":
                pruebas.append(("La reserva se gestiona directo con el hotel, sin agencia",
                                {**base, "market_segment": "Direct", "agent": "Sin agencia"}))
            if pruebas:
                tabla = pd.DataFrame([d for _, d in pruebas])
                nuevas = predecir(modelo, preparar_reservas(tabla, config), config)["probabilidad"].values
                st.markdown("#### ¿Qué pasaría si...?")
                st.dataframe(pd.DataFrame({
                    "Cambio": [t for t, _ in pruebas],
                    "Probabilidad actual": [pct(p)] * len(pruebas),
                    "Probabilidad con el cambio": [pct(x) for x in nuevas],
                    "Diferencia (puntos)": [f"{(x - p) * 100:+.1f}".replace(".", ",") for x in nuevas],
                }), hide_index=True, width="stretch")
                st.caption("El modelo mide asociaciones del histórico, no causas. Sirve para priorizar el contacto "
                           "y elegir el argumento, no para prometer un efecto exacto.")

# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Evaluar muchas reservas con un archivo")
    st.markdown("1. Descarga la plantilla y llénala con las reservas, una por fila (o usa las de ejemplo).\n"
                "2. Súbela en CSV o Excel. La aplicación revisa cada reserva con las reglas de calidad, calcula la "
                "probabilidad y sugiere una acción.\n"
                "3. Descarga el resultado, ordenado de mayor a menor ingreso en riesgo.")
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Plantilla vacía (CSV)", recursos["plantilla"].to_csv(index=False).encode("utf-8"),
                       "plantilla_reservas.csv", "text/csv", width="stretch")
    d2.download_button("⬇️ 40 reservas de ejemplo (CSV)", recursos["ejemplo"].to_csv(index=False).encode("utf-8"),
                       "reservas_nuevas.csv", "text/csv", width="stretch")

    archivo = st.file_uploader("Archivo de reservas", type=["csv", "xlsx"])
    usar_ejemplo = st.toggle("Usar las 40 reservas de ejemplo", value=archivo is None)

    datos = None
    if archivo is not None:
        try:
            datos = pd.read_excel(archivo) if archivo.name.endswith(".xlsx") else pd.read_csv(archivo, sep=None,
                                                                                              engine="python")
        except Exception as error:
            st.error(f"No se pudo leer el archivo: {error}")
    elif usar_ejemplo:
        datos = recursos["ejemplo"]

    if datos is not None:
        try:
            preparadas = preparar_reservas(datos, config)
        except ValueError as error:
            st.error(str(error))
            st.stop()
        res = resultados_con_acciones(preparadas)
        if "id_reserva" not in res.columns:
            res.insert(0, "id_reserva", [f"R{i + 1:04d}" for i in range(len(res))])
        validas = res[res["valida"]]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Reservas en el archivo", len(res))
        k2.metric("Se pudieron evaluar", len(validas))
        k3.metric("Marcadas como cancelación", int((validas["prediccion"] == "Cancela").sum()))
        k4.metric("Cancelaciones esperadas", f"{validas['probabilidad'].sum():.1f}".replace(".", ","),
                  help="Suma de las probabilidades: cuántas cancelaciones se esperan en total.")
        k5.metric("Ingreso en riesgo", euros(validas["ingreso_en_riesgo"].sum()))

        g1, g2 = st.columns(2)
        conteo = validas["banda"].value_counts().reindex(BANDAS, fill_value=0).reset_index()
        conteo.columns = ["Banda", "Reservas"]
        fig = px.bar(conteo, x="Banda", y="Reservas", color="Banda", color_discrete_map=COLORES, text="Reservas",
                     title="Reservas por banda de riesgo")
        fig.update_layout(showlegend=False, height=340)
        g1.plotly_chart(fig, width="stretch")
        top = validas.nlargest(10, "ingreso_en_riesgo")
        fig2 = px.bar(top.sort_values("ingreso_en_riesgo"), x="ingreso_en_riesgo", y="id_reserva", color="banda",
                      color_discrete_map=COLORES, orientation="h", title="10 reservas con más ingreso en riesgo",
                      category_orders={"banda": BANDAS},
                      labels={"ingreso_en_riesgo": "Ingreso en riesgo (€)", "id_reserva": "", "banda": "Banda"})
        fig2.update_layout(height=340, yaxis={"categoryorder": "total ascending"})
        g2.plotly_chart(fig2, width="stretch")

        filtro = st.multiselect("Mostrar bandas", BANDAS, default=BANDAS)
        vista = validas[validas["banda"].isin(filtro)].sort_values("ingreso_en_riesgo", ascending=False)
        st.dataframe(
            vista[["id_reserva", "arrival_date_month", "lead_time", "market_segment", "deposit_type", "adr",
                   "probabilidad", "banda", "prediccion", "ingreso_en_riesgo", "accion_principal"]],
            hide_index=True, width="stretch",
            column_config={
                "id_reserva": "Reserva", "arrival_date_month": "Mes", "lead_time": "Anticipación (días)",
                "market_segment": "Segmento", "deposit_type": "Depósito", "adr": st.column_config.NumberColumn(
                    "Tarifa (€/noche)", format="%.0f"),
                "probabilidad": st.column_config.ProgressColumn("Probabilidad de cancelar", format="%.2f",
                                                                min_value=0, max_value=1),
                "banda": "Banda", "prediccion": "Predicción",
                "ingreso_en_riesgo": st.column_config.NumberColumn("Ingreso en riesgo (€)", format="%.0f"),
                "accion_principal": "Acción sugerida"})

        malas = res[~res["valida"]]
        if len(malas):
            with st.expander(f"⚠️ {len(malas)} reservas no se evaluaron por errores en los datos"):
                st.dataframe(malas[["id_reserva", "adults", "stays_in_weekend_nights", "stays_in_week_nights", "adr",
                                    "market_segment", "motivo"]], hide_index=True, width="stretch")
        avisos = res[res["aviso"] != ""]
        if len(avisos):
            with st.expander(f"ℹ️ {len(avisos)} reservas con categorías nuevas (se evaluaron igual)"):
                st.dataframe(avisos[["id_reserva", "aviso"]], hide_index=True, width="stretch")

        exportar = res.sort_values("ingreso_en_riesgo", ascending=False, na_position="last")
        columnas = [c for c in datos.columns if c in exportar.columns] + [
            "valida", "motivo", "probabilidad", "banda", "prediccion", "ingreso_reserva", "ingreso_en_riesgo",
            "accion_principal", "todas_las_acciones"]
        columnas = list(dict.fromkeys(["id_reserva"] + columnas))
        e1, e2 = st.columns(2)
        e1.download_button("⬇️ Descargar resultados (CSV)", exportar[columnas].to_csv(index=False).encode("utf-8"),
                           "predicciones_reservas.csv", "text/csv", width="stretch", type="primary")
        e2.download_button("⬇️ Descargar resultados (Excel)", a_excel(exportar[columnas]), "predicciones_reservas.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           width="stretch")

# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Los ocho modelos que se compararon")
    cv = config["tabla_cv"][["Modelo", "F1 entrenamiento", "F1 validación", "Diferencia", "Diagnóstico"]]
    tabla = cv.merge(config["tabla_test"], on="Modelo").sort_values("F1 validación", ascending=False)
    tabla.insert(0, "", np.where(tabla["Modelo"] == config["modelo"], "⭐", ""))
    st.dataframe(tabla.rename(columns={"F1": "F1 prueba"}), hide_index=True, width="stretch")
    st.caption(f"Validación cruzada de 5 pliegues sobre el 70 % de los datos; prueba con el 30 % restante, usado una "
               f"sola vez. ANOVA sobre el F1 de los pliegues: F = {config['anova']['F']:.1f}, "
               f"p = {config['anova']['p']:.1e}. ⭐ = modelo en uso, elegido con la prueba de Tukey entre los que no "
               f"sobreajustan.")

    m1, m2 = st.columns(2)
    with m1:
        st.markdown(f"**Matriz de confusión del modelo en uso (prueba, {recursos['n_prueba']:,} reservas)**"
                    .replace(",", "."))
        cm = recursos["matriz_confusion"]
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                        x=["Predice: llega", "Predice: cancela"], y=["Real: llegó", "Real: canceló"])
        fig.update_layout(coloraxis_showscale=False, height=330, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
    with m2:
        st.markdown("**Qué significa cada banda (prueba)**")
        bandas = pd.DataFrame({
            "Banda": BANDAS,
            "Probabilidad": [f"{lo:.0%} a {hi:.0%}" for lo, hi in zip([0] + CORTES, CORTES + [1])],
            "% de las reservas": [pct(evidencia["bandas_tamano"][b]) for b in BANDAS],
            "Se cancelaron de verdad": [pct(evidencia["bandas"][b]) for b in BANDAS]})
        st.dataframe(bandas, hide_index=True, width="stretch")
        st.caption("Por eso la probabilidad del modelo se lee como un puntaje de riesgo: el modelo se entrenó con "
                   "clases balanceadas y sus probabilidades salen más altas que la tasa real.")

    imp = config["importancia"].head(12).sort_values()
    fig = px.bar(imp, orientation="h", labels={"value": "Caída del F1 al desordenar la variable", "index": ""},
                 title="Variables que más usa el modelo (importancia por permutación, entrenamiento)")
    fig.update_layout(showlegend=False, height=420)
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Cómo funciona")
    st.markdown(
        "- **Cuándo se usa:** al confirmar la reserva. Por eso el modelo no usa nada que se sepa después: el estado "
        "de la reserva, la habitación asignada, los cambios hechos, el parqueadero ni el país (que se corrige al "
        "llegar). Usarlos sería **fuga de datos**: el modelo saldría perfecto en las pruebas y fallaría en la vida real.\n"
        "- **Qué hace con cada reserva:** aplica las mismas reglas de calidad del entrenamiento (adultos de 1 a 4, "
        "entre 1 y 30 noches, tarifa de 0 a 1.000 €...), agrupa las agencias poco frecuentes en «Otra agencia», "
        "imputa los niños faltantes con la mediana del entrenamiento, estandariza las numéricas, codifica las "
        "categóricas y calcula la probabilidad. Todos esos pasos van guardados dentro del modelo.\n"
        "- **Cómo se eligió el modelo:** se compararon 5 modelos clásicos y 3 ensambles con validación cruzada, se "
        "descartaron los que sobreajustaban y se eligió el mejor con ANOVA y Tukey.\n"
        "- **Límites:** los datos son de dos hoteles de Portugal entre 2015 y 2017. Para usarlo en otro hotel hay que "
        "reentrenarlo con su propio histórico. Las recomendaciones se basan en asociaciones del histórico, no en "
        "experimentos.")
    st.markdown("**Columnas del archivo de reservas**")
    st.dataframe(recursos["diccionario"], hide_index=True, width="stretch")
