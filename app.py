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

# ── Configuración de la página ──────────────────────────────────────────────
st.set_page_config(
    page_title="Predictor de Valor de Casas",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 Predictor de Valor de Casas")
st.markdown("Modelos de Machine Learning entrenados con el dataset de viviendas.")

# ── Constantes ───────────────────────────────────────────────────────────────
DATA_PATH = "Dataset_viviendas.csv"
FEATURES  = ["metros_cuadrados", "num_habitaciones", "num_banos",
             "antiguedad", "distancia_centro", "estrato", "garaje", "zona"]
TARGET    = "valor_casa"

MODELOS_CONFIG = {
    "KNN": {
        "path": "modelo_knn.pkl",
        "pipeline": Pipeline([
            ("scaler", StandardScaler()),
            ("modelo", KNeighborsRegressor(n_neighbors=5, metric="euclidean", n_jobs=-1))
        ])
    },
    "Regresión Múltiple": {
        "path": "modelo_regresion.pkl",
        "pipeline": Pipeline([
            ("scaler", StandardScaler()),
            ("modelo", LinearRegression())
        ])
    },
    "Árbol de Decisión": {
        "path": "modelo_arbol.pkl",
        "pipeline": Pipeline([
            ("modelo", DecisionTreeRegressor(max_depth=8, min_samples_split=10,
                                              min_samples_leaf=5, random_state=42))
        ])
    },
}

# ── Entrenamiento / carga de modelos ─────────────────────────────────────────
@st.cache_resource(show_spinner="Entrenando modelos, un momento...")
def cargar_modelos():
    data = pd.read_csv(DATA_PATH)
    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=42
    )

    resultados = {}
    for nombre, config in MODELOS_CONFIG.items():
        pkl = config["path"]
        if os.path.exists(pkl):
            modelo = joblib.load(pkl)
        else:
            modelo = config["pipeline"]
            modelo.fit(X_train, y_train)
            joblib.dump(modelo, pkl)

        y_pred = modelo.predict(X_test)
        resultados[nombre] = {
            "modelo": modelo,
            "R2":  round(r2_score(y_test, y_pred), 4),
            "MAE": round(mean_absolute_error(y_test, y_pred), 0),
            "MSE": round(mean_squared_error(y_test, y_pred), 0),
        }
    return resultados

resultados = cargar_modelos()

# ── Métricas de los modelos ───────────────────────────────────────────────────
st.subheader("📊 Comparación de modelos")

col1, col2, col3 = st.columns(3)
cols = [col1, col2, col3]
colores = {"KNN": "🔵", "Regresión Múltiple": "🟢", "Árbol de Decisión": "🟠"}

for i, (nombre, res) in enumerate(resultados.items()):
    with cols[i]:
        st.markdown(f"**{colores[nombre]} {nombre}**")
        st.metric("R²",  res["R2"])
        st.metric("MAE", f"${res['MAE']:,.0f}")

st.divider()

# ── Formulario de predicción ──────────────────────────────────────────────────
st.subheader("🔮 Hacer una predicción")

modelo_elegido = st.selectbox(
    "Selecciona el modelo:",
    list(resultados.keys())
)

with st.form("form_prediccion"):
    col_a, col_b = st.columns(2)

    with col_a:
        metros      = st.number_input("Metros cuadrados",    min_value=10,  max_value=1000, value=120, step=1)
        habitaciones= st.number_input("Num. habitaciones",   min_value=1,   max_value=20,   value=3,   step=1)
        banos       = st.number_input("Num. baños",          min_value=1,   max_value=10,   value=2,   step=1)
        antiguedad  = st.number_input("Antigüedad (años)",   min_value=0,   max_value=100,  value=10,  step=1)

    with col_b:
        distancia   = st.number_input("Distancia al centro (km)", min_value=0, max_value=100, value=5,  step=1)
        estrato     = st.number_input("Estrato",              min_value=1,   max_value=6,    value=3,   step=1)
        garaje      = st.number_input("Garajes",              min_value=0,   max_value=10,   value=1,   step=1)
        zona        = st.selectbox("Zona", options=[(0, "Urbana (0)"), (1, "Rural (1)")], format_func=lambda x: x[1])

    submitted = st.form_submit_button("💰 Predecir valor", use_container_width=True)

if submitted:
    nuevo = pd.DataFrame(
        [[metros, habitaciones, banos, antiguedad, distancia, estrato, garaje, zona[0]]],
        columns=FEATURES
    )
    modelo = resultados[modelo_elegido]["modelo"]
    pred   = modelo.predict(nuevo)[0]

    st.success(f"### 💵 Valor estimado: ${pred:,.0f} COP")
    st.caption(f"Modelo usado: **{modelo_elegido}** · R² = {resultados[modelo_elegido]['R2']}")

# ── Pie de página ─────────────────────────────────────────────────────────────
st.divider()
st.caption("Proyecto ML · Dataset de Viviendas · Streamlit Cloud")