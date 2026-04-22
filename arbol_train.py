import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

MODELO_PATH = "modelo_arbol_casas.pkl"

try:
    modelo = joblib.load(MODELO_PATH)
    print("Modelo de Árbol de Decisión cargado correctamente...\n")

except:
    print("Entrenando modelo de Árbol de Decisión por primera vez...\n")

    data = pd.read_csv("Dataset_viviendas.csv")

    X = data[["metros_cuadrados", "num_habitaciones", "num_banos",
              "antiguedad", "distancia_centro", "estrato", "garaje", "zona"]]
    y = data["valor_casa"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=42
    )

    # El árbol de decisión no requiere escalado
    modelo = Pipeline([
        ("modelo", DecisionTreeRegressor(max_depth=8, min_samples_split=10,
                                          min_samples_leaf=5, random_state=42))
    ])
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)

    # Importancia de variables
    importancias = modelo.named_steps["modelo"].feature_importances_
    columnas = X.columns.tolist()

    print("=== Evaluación del modelo Árbol de Decisión ===")
    print(f"MSE : {round(mean_squared_error(y_test, y_pred), 2)}")
    print(f"MAE : {round(mean_absolute_error(y_test, y_pred), 2)}")
    print(f"R²  : {round(r2_score(y_test, y_pred), 4)}")

    print("\n--- Importancia de variables ---")
    for col, imp in sorted(zip(columnas, importancias), key=lambda x: -x[1]):
        print(f"  {col}: {round(imp * 100, 2)}%")

    joblib.dump(modelo, MODELO_PATH)
    print("\nModelo guardado en:", MODELO_PATH)