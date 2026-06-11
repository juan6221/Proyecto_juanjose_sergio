import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored
from sklearn.model_selection import train_test_split

# ------------------------------
# Título de la aplicación
# ------------------------------

st.title("Predicción de Riesgo de Clientes")
st.write("Modelo de supervivencia usando Random Survival Forest")

# ------------------------------
# Generación de datos
# ------------------------------

np.random.seed(42)
n = 80

datos = pd.DataFrame({
    "edad": np.random.randint(22, 65, n),
    "antiguedad": np.random.randint(1, 48, n),
    "plan": np.random.choice(["Basico", "Premium"], n),
    "incidencias": np.random.randint(0, 6, n),
    "uso_horas": np.random.randint(5, 100, n),
    "pagos_atrasados": np.random.randint(0, 5, n),
})

datos["evento"] = (
    datos["incidencias"] + datos["pagos_atrasados"] > 3
)

datos["tiempo"] = np.random.randint(3, 48, n)

# ------------------------------
# Preparación del modelo
# ------------------------------

X = pd.get_dummies(datos.drop(columns=["evento", "tiempo"]))

y = Surv.from_arrays(
    event=datos["evento"],
    time=datos["tiempo"]
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

modelo = RandomSurvivalForest(
    n_estimators=100,
    min_samples_leaf=5,
    random_state=42
)

modelo.fit(X_train, y_train)

# ------------------------------
# Métrica
# ------------------------------

scores_test = modelo.predict(X_test)

eventos = np.array([e[0] for e in y_test])
tiempos = np.array([e[1] for e in y_test])

c_idx = concordance_index_censored(
    eventos,
    tiempos,
    scores_test
)[0]

st.success(f"C-index del modelo: {c_idx:.4f}")

# ------------------------------
# Formulario
# ------------------------------

st.header("Ingrese los datos del cliente")

edad = st.slider("Edad", 22, 65, 33)

antiguedad = st.slider(
    "Antigüedad (meses)",
    1,
    48,
    10
)

plan = st.selectbox(
    "Plan",
    ["Basico", "Premium"]
)

incidencias = st.slider(
    "Incidencias",
    0,
    5,
    2
)

uso_horas = st.slider(
    "Uso de horas",
    5,
    100,
    30
)

pagos_atrasados = st.slider(
    "Pagos atrasados",
    0,
    4,
    1
)

# ------------------------------
# Predicción
# ------------------------------

if st.button("Calcular riesgo"):

    nuevo_cliente = pd.DataFrame({
        "edad": [edad],
        "antiguedad": [antiguedad],
        "incidencias": [incidencias],
        "uso_horas": [uso_horas],
        "pagos_atrasados": [pagos_atrasados],
        "plan_Basico": [1 if plan == "Basico" else 0],
        "plan_Premium": [1 if plan == "Premium" else 0],
    })

    riesgo = modelo.predict(nuevo_cliente)

    st.subheader("Resultado")

    st.write("Puntaje de riesgo:")

    st.write(riesgo[0])

    curva = modelo.predict_survival_function(nuevo_cliente)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(curva[0].x, curva[0].y)

    ax.set_title("Curva de supervivencia")

    ax.set_xlabel("Tiempo")

    ax.set_ylabel("Probabilidad")

    ax.grid(True)

    st.pyplot(fig)