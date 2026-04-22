import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

MODELO_PATH = "modelo_knn_casas.pkl"

try:
    modelo = joblib.load(MODELO_PATH)
    print("Modelo KNN cargado correctamente...\n")

except:
    print("Entrenando modelo KNN por primera vez...\n")

    data = pd.read_csv("Dataset_viviendas.csv")

    X = data[["metros_cuadrados", "num_habitaciones", "num_banos",
              "antiguedad", "distancia_centro", "estrato", "garaje", "zona"]]
    y = data["valor_casa"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=42
    )

    # KNN requiere escalado de variables
    modelo = Pipeline([
        ("scaler", StandardScaler()),
        ("modelo", KNeighborsRegressor(n_neighbors=5, metric="euclidean", n_jobs=-1))
    ])
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)

    print("=== Evaluación del modelo KNN ===")
    print(f"MSE : {round(mean_squared_error(y_test, y_pred), 2)}")
    print(f"MAE : {round(mean_absolute_error(y_test, y_pred), 2)}")
    print(f"R²  : {round(r2_score(y_test, y_pred), 4)}")

    joblib.dump(modelo, MODELO_PATH)
    print("\nModelo KNN guardado en:", MODELO_PATH)