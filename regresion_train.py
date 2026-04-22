import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

MODELO_PATH = "modelo_regresion_casas.pkl"

try:
    modelo = joblib.load(MODELO_PATH)
    print("Modelo de Regresión Múltiple cargado correctamente...\n")

except:
    print("Entrenando modelo de Regresión Múltiple por primera vez...\n")

    data = pd.read_csv("Dataset_viviendas.csv")

    X = data[["metros_cuadrados", "num_habitaciones", "num_banos",
              "antiguedad", "distancia_centro", "estrato", "garaje", "zona"]]
    y = data["valor_casa"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=42
    )

    modelo = Pipeline([
        ("scaler", StandardScaler()),
        ("modelo", LinearRegression())
    ])
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)

    # Coeficientes del modelo
    coef = modelo.named_steps["modelo"].coef_
    intercepto = modelo.named_steps["modelo"].intercept_
    columnas = X.columns.tolist()

    print("=== Evaluación del modelo de Regresión Múltiple ===")
    print(f"MSE : {round(mean_squared_error(y_test, y_pred), 2)}")
    print(f"MAE : {round(mean_absolute_error(y_test, y_pred), 2)}")
    print(f"R²  : {round(r2_score(y_test, y_pred), 4)}")

    print("\n--- Coeficientes del modelo ---")
    print(f"Intercepto: {round(intercepto, 2):,.0f}")
    for col, c in zip(columnas, coef):
        print(f"  {col}: {round(c, 2):,.2f}")

    joblib.dump(modelo, MODELO_PATH)
    print("\nModelo guardado en:", MODELO_PATH)