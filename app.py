import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ── Configuración ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="Predictor de Casas", page_icon="🏠", layout="centered")

st.title("🏠 Predictor de Valor de Casas")
st.markdown("Entrena cada modelo y luego úsalo para predecir el valor de una vivienda.")

DATA_PATH = "Dataset_viviendas.csv"
FEATURES  = ["metros_cuadrados", "num_habitaciones", "num_banos",
             "antiguedad", "distancia_centro", "estrato", "garaje", "zona"]
TARGET    = "valor_casa"

MODELOS_CONFIG = {
    "KNN": {
        "path": "modelo_knn.pkl",
        "pipeline": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("modelo", KNeighborsRegressor(n_neighbors=5, metric="euclidean", n_jobs=-1))
        ])
    },
    "Regresión Múltiple": {
        "path": "modelo_regresion.pkl",
        "pipeline": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("modelo", LinearRegression())
        ])
    },
    "Árbol de Decisión": {
        "path": "modelo_arbol.pkl",
        "pipeline": lambda: Pipeline([
            ("modelo", DecisionTreeRegressor(max_depth=8, min_samples_split=10,
                                              min_samples_leaf=5, random_state=42))
        ])
    },
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def modelo_entrenado(nombre):
    return os.path.exists(MODELOS_CONFIG[nombre]["path"])

def entrenar_modelo(nombre):
    data = pd.read_csv(DATA_PATH)
    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=42
    )
    modelo = MODELOS_CONFIG[nombre]["pipeline"]()
    modelo.fit(X_train, y_train)
    joblib.dump(modelo, MODELOS_CONFIG[nombre]["path"])
    y_pred = modelo.predict(X_test)
    return modelo, {
        "R2":  round(r2_score(y_test, y_pred), 4),
        "MAE": round(mean_absolute_error(y_test, y_pred), 0),
        "MSE": round(mean_squared_error(y_test, y_pred), 0),
    }

def cargar_modelo(nombre):
    return joblib.load(MODELOS_CONFIG[nombre]["path"])

# ── SECCIÓN 1: Entrenamiento ──────────────────────────────────────────────────
st.divider()
st.subheader("⚙️ Paso 1 — Entrenar modelos")
st.markdown("Entrena cada modelo antes de usarlo para predecir.")

col1, col2, col3 = st.columns(3)

for col, nombre in zip([col1, col2, col3], MODELOS_CONFIG.keys()):
    with col:
        st.markdown(f"**{nombre}**")

        if modelo_entrenado(nombre):
            st.success("✅ Ya entrenado")
            if st.button("🔁 Reentrenar", key=f"re_{nombre}", use_container_width=True):
                with st.spinner(f"Reentrenando {nombre}..."):
                    _, m = entrenar_modelo(nombre)
                st.success("¡Listo!")
                st.metric("R²", m["R2"])
                st.metric("MAE", f"${m['MAE']:,.0f}")
        else:
            st.warning("⚠️ Sin entrenar")
            if st.button("🚀 Entrenar", key=f"tr_{nombre}", use_container_width=True):
                with st.spinner(f"Entrenando {nombre}..."):
                    _, m = entrenar_modelo(nombre)
                st.success("¡Modelo entrenado!")
                st.metric("R²", m["R2"])
                st.metric("MAE", f"${m['MAE']:,.0f}")
                st.rerun()

# ── SECCIÓN 2: Predicción ─────────────────────────────────────────────────────
st.divider()
st.subheader("🔮 Paso 2 — Predecir valor de una casa")

modelos_listos = [n for n in MODELOS_CONFIG if modelo_entrenado(n)]

if not modelos_listos:
    st.info("⬆️ Primero entrena al menos un modelo en el Paso 1.")
else:
    modelo_elegido = st.selectbox("Selecciona el modelo a usar:", modelos_listos)

    with st.form("form_pred"):
        col_a, col_b = st.columns(2)

        with col_a:
            metros       = st.number_input("Metros cuadrados",         min_value=10,  max_value=1000, value=120, step=1)
            habitaciones = st.number_input("Núm. habitaciones",        min_value=1,   max_value=20,   value=3,   step=1)
            banos        = st.number_input("Núm. baños",               min_value=1,   max_value=10,   value=2,   step=1)
            antiguedad   = st.number_input("Antigüedad (años)",        min_value=0,   max_value=100,  value=10,  step=1)

        with col_b:
            distancia    = st.number_input("Distancia al centro (km)", min_value=0,   max_value=100,  value=5,   step=1)
            estrato      = st.number_input("Estrato",                  min_value=1,   max_value=6,    value=3,   step=1)
            garaje       = st.number_input("Garajes",                  min_value=0,   max_value=10,   value=1,   step=1)
            zona         = st.selectbox("Zona", options=[(0, "Urbana (0)"), (1, "Rural (1)")],
                                        format_func=lambda x: x[1])

        submitted = st.form_submit_button("💰 Predecir", use_container_width=True)

    if submitted:
        nuevo = pd.DataFrame(
            [[metros, habitaciones, banos, antiguedad, distancia, estrato, garaje, zona[0]]],
            columns=FEATURES
        )
        pred = cargar_modelo(modelo_elegido).predict(nuevo)[0]
        st.success(f"### 💵 Valor estimado: ${pred:,.0f} COP")
        st.caption(f"Modelo usado: **{modelo_elegido}**")

# ── Pie ───────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Proyecto ML · Dataset de Viviendas · Streamlit Cloud")