"""Preparación de reservas nuevas, bandas de riesgo y recomendaciones.

Este archivo lo usan la aplicación de Streamlit y el notebook de despliegue (parte 5),
para que las dos preparen y expliquen las reservas exactamente igual.
"""
import numpy as np
import pandas as pd

# Columnas que existen en el sistema de reservas pero que el modelo no usa.
# Las de fuga de datos ni siquiera existen al confirmar la reserva; si llegan en un archivo, se ignoran.
COLUMNAS_FUGA = ["reservation_status", "reservation_status_date", "assigned_room_type", "booking_changes",
                 "required_car_parking_spaces", "country", "arrival_date_year", "is_canceled"]

MESES = {"January": "Enero", "February": "Febrero", "March": "Marzo", "April": "Abril", "May": "Mayo",
         "June": "Junio", "July": "Julio", "August": "Agosto", "September": "Septiembre",
         "October": "Octubre", "November": "Noviembre", "December": "Diciembre"}

# Bandas de riesgo según la probabilidad de cancelar que da el modelo
CORTES = [0.30, 0.50, 0.75]
BANDAS = ["Bajo", "Medio", "Alto", "Muy alto"]
COLORES = {"Bajo": "#2e8b57", "Medio": "#d4a017", "Alto": "#e06c00", "Muy alto": "#c0392b"}

# Nombres legibles para el formulario y los resultados. En el dataset original los tipos de habitación
# y las agencias vienen anonimizados (letras y números): los nombres de habitación se asignaron según la
# tarifa mediana y la ocupación de cada código en el histórico, y los de agencia son ficticios.
NOMBRES_HABITACION = {
    "A": "Estándar doble", "B": "Económica con cama auxiliar", "C": "Familiar", "D": "Superior con dos camas",
    "E": "Deluxe doble", "F": "Junior suite familiar", "G": "Suite familiar", "H": "Suite grande",
    "L": "Especial",
}
DETALLE_HABITACION = {
    "A": "La más común. Mediana de 89 €/noche, casi siempre 2 personas",
    "B": "Mediana de 89 €/noche; el 30 % lleva niños",
    "C": "Mediana de 164 €/noche, 3 a 4 personas; el 73 % lleva niños",
    "D": "Mediana de 122 €/noche; la que más reservas de 3 adultos tiene",
    "E": "Mediana de 115 €/noche, 2 personas",
    "F": "Mediana de 177 €/noche, 3 personas; la mitad lleva niños",
    "G": "Mediana de 180 €/noche, 3 a 4 personas; el 71 % lleva niños",
    "H": "Mediana de 185 €/noche, hasta 4 adultos",
    "L": "Casi sin reservas en el histórico",
}
NOMBRES_AGENCIA = {
    "9": "Clicviaje · agencia en línea",
    "240": "Costa Online · agencia en línea",
    "241": "Playa Fácil · agencia en línea",
    "7": "ReservaYa · agencia en línea",
    "8": "Viajes Mirador · agencia en línea",
    "6": "Atlántico Tours · operador turístico",
    "28": "Lusitania Viajes · operador turístico",
    "1": "Grupos Ibéricos · agencia de grupos",
    "14": "Central de Reservas Lisboa · reserva directa",
    "250": "Central de Reservas Algarve · reserva directa",
    "Otra agencia": "Otra agencia (cualquier otra)",
    "Sin agencia": "Sin agencia (reservó el huésped)",
}
NOMBRES_CLIENTE = {
    "Transient": "Individual: reserva suelta, sin grupo ni contrato",
    "Transient-Party": "Individual ligada a otra reserva (familia o amigos en varias habitaciones)",
    "Contract": "Con contrato: cupo o tarifa pactada con una empresa u operador",
    "Group": "Grupo: parte de un bloque de habitaciones (evento, excursión, congreso)",
}
SOLICITUDES = [
    "Tipo de cama (doble o dos camas)",
    "Piso alto o bajo",
    "Habitación tranquila o lejos del ascensor",
    "Cuna para bebé",
    "Celebración (cumpleaños, aniversario, luna de miel)",
    "Llegada temprana (early check-in)",
    "Salida tarde (late check-out)",
    "Habitaciones contiguas",
    "Traslado desde el aeropuerto",
    "Dieta especial o alergias",
]


def nombre_agencia(codigo):
    codigo = str(codigo)
    return NOMBRES_AGENCIA.get(codigo, f"Agencia {codigo}")


def nombre_agencia_corto(codigo):
    """Nombre sin el tipo de agencia, para usar dentro de una frase."""
    return nombre_agencia(codigo).split(" · ")[0].split(" (")[0]


def reserva_aleatoria(rng=None):
    """Una reserva inventada pero realista, tomada de uno de ocho perfiles de cliente.

    Devuelve el nombre del perfil, las 17 variables del modelo y la lista de solicitudes especiales
    (el modelo solo usa cuántas son). Sirve para probar el formulario de la aplicación.
    """
    rng = rng or np.random.default_rng()
    meses = list(MESES)

    def entre(a, b):
        return int(rng.integers(a, b + 1))

    def elegir(opciones):
        return opciones[int(rng.integers(len(opciones)))]

    base = {"lead_time": 30, "stays_in_weekend_nights": 1, "stays_in_week_nights": 2, "adults": 2, "children": 0,
            "is_repeated_guest": 0, "previous_cancellations": 0, "previous_bookings_not_canceled": 0, "adr": 100.0,
            "arrival_date_month": elegir(meses), "meal": "BB", "market_segment": "Online TA",
            "reserved_room_type": "A", "deposit_type": "No Deposit", "agent": "9", "customer_type": "Transient"}
    perfiles = {
        "Pareja por agencia en línea": lambda: dict(
            lead_time=entre(10, 240), stays_in_weekend_nights=entre(0, 2), stays_in_week_nights=entre(1, 4),
            agent=elegir(["9", "240", "241", "7", "8"]), reserved_room_type=elegir(["A", "A", "D", "E"]),
            adr=float(entre(75, 170)), n_solicitudes=entre(0, 2)),
        "Familia que reserva directo": lambda: dict(
            lead_time=entre(20, 160), arrival_date_month=elegir(["June", "July", "August"]),
            stays_in_weekend_nights=2, stays_in_week_nights=entre(3, 5), children=entre(1, 2),
            meal=elegir(["HB", "BB"]), market_segment="Direct", agent=elegir(["Sin agencia", "250"]),
            reserved_room_type=elegir(["C", "F", "G"]), adr=float(entre(140, 260)), n_solicitudes=entre(1, 3)),
        "Grupo de excursión": lambda: dict(
            lead_time=entre(60, 300), stays_in_weekend_nights=1, stays_in_week_nights=entre(1, 3),
            market_segment="Groups", agent=elegir(["1", "Sin agencia"]), customer_type=elegir(["Transient-Party", "Group"]),
            adr=float(entre(55, 95)), n_solicitudes=0),
        "Viajero de negocios": lambda: dict(
            lead_time=entre(0, 14), arrival_date_month=elegir(["February", "March", "October", "November"]),
            stays_in_weekend_nights=0, stays_in_week_nights=entre(1, 3), adults=1, market_segment="Corporate",
            agent="Sin agencia", is_repeated_guest=entre(0, 1), previous_bookings_not_canceled=entre(0, 4),
            adr=float(entre(70, 115)), n_solicitudes=entre(0, 1)),
        "Paquete de operador con contrato": lambda: dict(
            lead_time=entre(90, 260), stays_in_weekend_nights=2, stays_in_week_nights=entre(4, 6), meal="HB",
            market_segment="Offline TA/TO", agent=elegir(["6", "28"]), customer_type="Contract",
            reserved_room_type=elegir(["A", "D"]), adr=float(entre(50, 90)), n_solicitudes=entre(0, 1)),
        "Huésped que repite": lambda: dict(
            lead_time=entre(3, 45), stays_in_weekend_nights=entre(0, 2), stays_in_week_nights=entre(1, 3),
            market_segment="Direct", agent=elegir(["Sin agencia", "14"]), is_repeated_guest=1,
            previous_bookings_not_canceled=entre(2, 8), adr=float(entre(80, 140)), n_solicitudes=entre(1, 2)),
        "Cliente que ya canceló antes": lambda: dict(
            lead_time=entre(120, 320), stays_in_weekend_nights=entre(1, 2), stays_in_week_nights=entre(2, 4),
            previous_cancellations=entre(1, 2), agent=elegir(["9", "240"]), adr=float(entre(110, 180)),
            n_solicitudes=0),
        "Reserva no reembolsable": lambda: dict(
            lead_time=entre(100, 300), stays_in_weekend_nights=1, stays_in_week_nights=entre(1, 3),
            market_segment="Offline TA/TO", agent=elegir(["1", "6", "28"]), deposit_type="Non Refund",
            adr=float(entre(70, 110)), n_solicitudes=0),
    }
    pesos = np.array([30, 12, 8, 12, 10, 10, 8, 10], dtype=float)
    perfil = list(perfiles)[int(rng.choice(len(perfiles), p=pesos / pesos.sum()))]
    datos = {**base, **perfiles[perfil]()}
    n = datos.pop("n_solicitudes")
    solicitudes = [SOLICITUDES[i] for i in sorted(rng.choice(len(SOLICITUDES), size=n, replace=False))]
    if datos["children"] == 0:
        solicitudes = [s for s in solicitudes if s != "Cuna para bebé"]
    datos["total_of_special_requests"] = len(solicitudes)
    return perfil, datos, solicitudes


def _agencia(valor):
    """Convierte el código de agencia del sistema (9, 9.0, '9', vacío o 'NULL') al formato del modelo."""
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return "Sin agencia"
    texto = str(valor).strip()
    if texto in ("", "NULL", "nan", "NaN", "Sin agencia", "-1"):
        return "Sin agencia"
    if texto == "Otra agencia":
        return texto
    try:
        return str(int(float(texto)))
    except ValueError:
        return texto


def preparar_reservas(datos, config):
    """Aplica a reservas nuevas las mismas reglas fijas de la parte 4.

    No aprende nada de las reservas nuevas: usa solo reglas del negocio y lo que se guardó del
    entrenamiento (las 10 agencias más frecuentes y las categorías conocidas).

    Devuelve la tabla lista para el modelo y una columna `motivo` que explica por qué una reserva
    no se puede predecir (vacía si se puede).
    """
    num_cols, cat_cols = config["num_cols"], config["cat_cols"]
    d = datos.copy()
    d.columns = [str(c).strip() for c in d.columns]

    faltan = [c for c in num_cols + cat_cols if c not in d.columns and c != "children"]
    if faltan:
        raise ValueError("Al archivo le faltan estas columnas: " + ", ".join(faltan))
    if "children" not in d.columns:
        d["children"] = np.nan

    # Tipos: numéricas a número; categóricas a texto sin espacios
    for c in num_cols:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["agent"] = d["agent"].map(_agencia)
    for c in cat_cols:
        if c != "agent":
            d[c] = d[c].astype(str).str.strip().replace({"nan": np.nan, "": np.nan})

    # Agencias: las 10 más frecuentes del entrenamiento; las demás pasan a "Otra agencia"
    conservar = config["top_agencias"] + ["Sin agencia"]
    d["agent"] = np.where(d["agent"].isin(conservar), d["agent"], "Otra agencia")

    # Undefined en meal significa SC (sin plan de comidas)
    d["meal"] = d["meal"].replace("Undefined", "SC")

    # Reglas de calidad (las mismas de la parte 4): estas reservas no se predicen, se mandan a revisar
    motivos = pd.Series("", index=d.index, dtype=object)

    def marcar(condicion, texto):
        condicion = condicion.fillna(False)
        motivos.loc[condicion] = motivos.loc[condicion] + texto + "; "

    noches = d["stays_in_weekend_nights"] + d["stays_in_week_nights"]
    obligatorias = [c for c in num_cols if c != "children"]
    marcar(d[obligatorias].isna().any(axis=1), "falta un dato numérico")
    marcar(d[cat_cols].isna().any(axis=1), "falta un dato de texto")
    marcar((d["adults"] < 1) | (d["adults"] > 4), "adultos fuera de 1 a 4")
    marcar(d["children"] > 3, "más de 3 niños")
    marcar(noches == 0, "estadía de 0 noches")
    marcar(noches > 30, "estadía de más de 30 noches")
    marcar(d["lead_time"] < 0, "anticipación negativa")
    marcar((d["adr"] < 0) | (d["adr"] > 1000), "tarifa fuera de 0 a 1.000 €")
    marcar((d["adr"] == 0) & (d["market_segment"] != "Complementary"), "tarifa 0 sin ser cortesía")
    marcar(d["market_segment"] == "Undefined", "segmento Undefined")
    for c in ["is_repeated_guest"]:
        marcar(~d[c].isin([0, 1]) & d[c].notna(), f"{c} debe ser 0 o 1")

    # Valores exagerados pero posibles: se recortan al límite, como en el entrenamiento
    d["lead_time"] = d["lead_time"].clip(upper=730)
    d["previous_cancellations"] = d["previous_cancellations"].clip(upper=20)
    d["previous_bookings_not_canceled"] = d["previous_bookings_not_canceled"].clip(upper=100)

    # Categorías que el modelo nunca vio: se avisa (el One Hot las deja en ceros)
    avisos = pd.Series("", index=d.index, dtype=object)
    for c in cat_cols:
        nuevas = ~d[c].isin(config["categorias"][c]) & d[c].notna()
        avisos.loc[nuevas] = (avisos.loc[nuevas] + c + " = " + d.loc[nuevas, c].astype(str)
                              + " no estaba en el entrenamiento; ")

    d["motivo"] = motivos.str.rstrip("; ")
    d["aviso"] = avisos.str.rstrip("; ")
    d["valida"] = d["motivo"] == ""
    return d


def cortes_de(config):
    """Cortes de las bandas de riesgo.

    La banda Bajo es todo lo que queda por debajo del umbral de decisión (el modelo dice que la reserva llega).
    Lo que queda por encima del umbral se parte en tres tramos del mismo ancho: Medio, Alto y Muy alto.
    Si el modelo no trae umbral, se usan los cortes fijos de CORTES.
    """
    if config is None or "umbral" not in config:
        return list(CORTES)
    u = float(config["umbral"])
    paso = (1 - u) / 3
    return [round(u, 2), round(u + paso, 2), round(u + 2 * paso, 2)]


def umbral_de(config):
    """Umbral de decisión elegido con validación cruzada en la parte 4 (0,5 si no se guardó)."""
    return float(config.get("umbral", 0.5)) if config is not None else 0.5


def banda(probabilidad, cortes=None):
    """Banda de riesgo para una probabilidad entre 0 y 1."""
    for corte, nombre in zip(cortes or CORTES, BANDAS):
        if probabilidad < corte:
            return nombre
    return BANDAS[-1]


def predecir(modelo, preparadas, config):
    """Probabilidad de cancelar, predicción con el umbral del modelo, banda e ingreso en riesgo."""
    salida = preparadas.copy()
    salida["probabilidad"] = np.nan
    validas = salida["valida"]
    if validas.any():
        X = salida.loc[validas, config["num_cols"] + config["cat_cols"]]
        salida.loc[validas, "probabilidad"] = modelo.predict_proba(X)[:, 1]
    salida["prediccion"] = np.where(salida["probabilidad"].isna(), "Revisar datos",
                                    np.where(salida["probabilidad"] >= umbral_de(config), "Cancela", "Llega"))
    cortes = cortes_de(config)
    salida["banda"] = [banda(p, cortes) if pd.notna(p) else "Revisar datos" for p in salida["probabilidad"]]
    noches = salida["stays_in_weekend_nights"] + salida["stays_in_week_nights"]
    salida["ingreso_reserva"] = (salida["adr"] * noches).round(2)
    salida["ingreso_en_riesgo"] = (salida["probabilidad"] * salida["ingreso_reserva"]).round(2)
    return salida


def _pct(x):
    return f"{x * 100:.1f}".replace(".", ",") + " %"


def recomendar(fila, evidencia, maximo=4):
    """Acciones sugeridas para una reserva, cada una con el dato histórico que la respalda.

    Primero va la acción de la banda de riesgo y después las que dependen de los datos de la reserva,
    de la que más separa en el histórico a la que menos. Se muestran como mucho `maximo` acciones.

    Las tasas de `evidencia` salen del conjunto de entrenamiento (y las de las bandas, de la prueba).
    Son asociaciones, no causas: sirven para priorizar a quién contactar y con qué argumento,
    no para prometer un efecto exacto.
    """
    b = fila["banda"]
    e = evidencia
    acciones = []

    # Depósito no reembolsable: el ingreso ya está asegurado si se cobró; no tiene sentido ofrecer beneficios
    if fila["deposit_type"] == "Non Refund":
        acciones.append(("Verificar que el pago no reembolsable ya se cobró",
                         f"En el histórico, el {_pct(e['deposito']['Non Refund'])} de las reservas no reembolsables "
                         "se canceló. Si el cobro está hecho, el ingreso queda asegurado aunque el huésped no llegue."))
        if b in ("Alto", "Muy alto"):
            acciones.append(("Contar esta habitación en la sobreventa controlada de esa fecha",
                             "Si la reserva se cancela, la habitación queda libre para venderla otra vez."))
        return acciones[:maximo]

    if b == "Muy alto":
        acciones.append(("Llamada personal de confirmación entre 30 y 15 días antes de la llegada; si el huésped no "
                         "puede venir, ofrecer cambio de fecha sin penalidad en lugar de cancelar",
                         f"En la prueba, las reservas de esta banda se cancelaron el {_pct(e['bandas']['Muy alto'])} "
                         "de las veces. Mover la estadía conserva el ingreso; una cancelación lo pierde."))
        acciones.append(("Contar esta habitación en la sobreventa controlada de esa fecha",
                         "Con este nivel de riesgo, lo más probable es que la habitación quede libre."))
    elif b == "Alto":
        acciones.append(("Mensaje por WhatsApp o correo 2 a 3 semanas antes, con un beneficio por confirmar",
                         f"Por ejemplo desayuno incluido, salida tarde o mejora de habitación según disponibilidad. "
                         f"En la prueba, esta banda se canceló el {_pct(e['bandas']['Alto'])} de las veces."))
    elif b == "Medio":
        acciones.append(("Recordatorio automático 7 días antes y registro (check-in) en línea",
                         f"Riesgo intermedio: en la prueba esta banda se canceló el {_pct(e['bandas']['Medio'])} de "
                         "las veces. Un contacto de bajo costo basta."))
    else:
        acciones.append(("Correo de bienvenida estándar, sin seguimiento especial",
                         f"En la prueba, esta banda se canceló solo el {_pct(e['bandas']['Bajo'])} de las veces."))

    if b in ("Medio", "Alto", "Muy alto"):
        if fila["previous_cancellations"] > 0:
            acciones.append(("Pedir garantía con tarjeta de crédito para sostener la reserva",
                             f"Quien ya había cancelado antes volvió a cancelar el {_pct(e['cancelo_antes'])} de las "
                             f"veces, contra {_pct(e['no_cancelo_antes'])} del resto."))
        if fila["market_segment"] == "Online TA":
            acciones.append(("Ofrecer un beneficio por gestionar la reserva directo con el hotel",
                             f"Las reservas de agencias en línea se cancelaron el {_pct(e['segmento']['Online TA'])}; "
                             f"las directas, el {_pct(e['segmento']['Direct'])}."))
        if fila["agent"] in e["agencias_riesgosas"]:
            acciones.append((f"Revisar las condiciones de cancelación con {nombre_agencia_corto(fila['agent'])} "
                             f"(agencia {fila['agent']})",
                             f"Sus reservas se cancelaron el {_pct(e['agencias'][fila['agent']])} de las veces, "
                             f"contra {_pct(e['tasa_base'])} del total."))
        if fila["total_of_special_requests"] == 0:
            acciones.append(("Invitar al huésped a personalizar su estadía (tipo de cama, piso, celebración, traslado)",
                             f"Las reservas sin solicitudes especiales se cancelaron el {_pct(e['solicitudes_0'])} de "
                             f"las veces; las que tenían al menos una, el {_pct(e['solicitudes_1'])}."))
        if fila["lead_time"] > 90:
            acciones.append(("Recordatorios escalonados a 60, 30 y 7 días de la llegada",
                             f"Con más de 90 días de anticipación se canceló el {_pct(e['anticipacion_90'])}; "
                             f"con 30 días o menos, el {_pct(e['anticipacion_30'])}."))
        if fila["market_segment"] == "Groups":
            acciones.append(("Confirmar con el organizador la lista de huéspedes y liberar a tiempo las habitaciones "
                             "sobrantes",
                             f"Las reservas de grupo se cancelaron el {_pct(e['segmento']['Groups'])} de las veces."))
        if fila["customer_type"] == "Transient" and fila["market_segment"] not in ("Groups", "Corporate"):
            acciones.append(("Ofrecer un paquete (alojamiento con desayuno o una actividad) para aumentar el compromiso",
                             f"Los clientes individuales sin contrato (Transient) se cancelaron el "
                             f"{_pct(e['cliente']['Transient'])}; los de contrato, el {_pct(e['cliente']['Contract'])}."))
    if fila["is_repeated_guest"] == 1:
        acciones.append(("Reconocer la fidelidad del huésped (mensaje personal o detalle a la llegada)",
                         f"Los huéspedes que repiten se cancelaron el {_pct(e['repite'])} de las veces, "
                         f"contra {_pct(e['no_repite'])} de los nuevos."))
    return acciones[:maximo]


def accion_principal(fila, evidencia):
    acciones = recomendar(fila, evidencia)
    return acciones[0][0] if acciones else ""


def calcular_evidencia(train_x, train_y, prob_test, y_test, cortes=None):
    """Tasas de cancelación del entrenamiento que respaldan las recomendaciones,
    y tasa real de cancelación por banda en la prueba (para interpretar las bandas)."""
    t = train_x.assign(y=train_y.values)
    tasa = lambda m: float(t.loc[m, "y"].mean())
    agencias = t.groupby("agent")["y"].agg(["mean", "count"])
    base = float(t["y"].mean())
    bandas_prueba = pd.Series([banda(p, cortes) for p in prob_test])
    tasas_banda = pd.Series(np.asarray(y_test)).groupby(bandas_prueba.values).mean()
    tamano_banda = bandas_prueba.value_counts(normalize=True)
    return {
        "tasa_base": base,
        "solicitudes_0": tasa(t["total_of_special_requests"] == 0),
        "solicitudes_1": tasa(t["total_of_special_requests"] >= 1),
        "anticipacion_30": tasa(t["lead_time"] <= 30),
        "anticipacion_90": tasa(t["lead_time"] > 90),
        "segmento": t.groupby("market_segment")["y"].mean().to_dict(),
        "cliente": t.groupby("customer_type")["y"].mean().to_dict(),
        "deposito": t.groupby("deposit_type")["y"].mean().to_dict(),
        "cancelo_antes": tasa(t["previous_cancellations"] > 0),
        "no_cancelo_antes": tasa(t["previous_cancellations"] == 0),
        "repite": tasa(t["is_repeated_guest"] == 1),
        "no_repite": tasa(t["is_repeated_guest"] == 0),
        "agencias": agencias["mean"].to_dict(),
        "agencias_riesgosas": [a for a, r in agencias.iterrows()
                               if r["mean"] >= base + 0.10 and r["count"] >= 500 and a not in ("Otra agencia",)],
        "bandas": {b: float(tasas_banda.get(b, np.nan)) for b in BANDAS},
        "bandas_tamano": {b: float(tamano_banda.get(b, 0)) for b in BANDAS},
    }
