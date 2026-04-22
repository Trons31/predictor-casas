import pandas as pd
import joblib

MODELO_PATH = "modelo_knn_casas.pkl"

try:
    modelo = joblib.load(MODELO_PATH)
    print("Modelo KNN cargado correctamente...\n")
except:
    print("Error: primero debes ejecutar knn_train.py para entrenar el modelo.\n")
    exit()

print("=== Predicción de valor de casa (KNN) ===\n")

metros_cuadrados  = float(input("metros_cuadrados   : "))
num_habitaciones  = float(input("num_habitaciones   : "))
num_banos         = float(input("num_banos          : "))
antiguedad        = float(input("antiguedad (años)  : "))
distancia_centro  = float(input("distancia_centro   : "))
estrato           = float(input("estrato            : "))
garaje            = float(input("garaje (cantidad)  : "))
zona              = float(input("zona (0=urbana/1=rural): "))

nuevo = pd.DataFrame(
    [[metros_cuadrados, num_habitaciones, num_banos,
      antiguedad, distancia_centro, estrato, garaje, zona]],
    columns=["metros_cuadrados", "num_habitaciones", "num_banos",
             "antiguedad", "distancia_centro", "estrato", "garaje", "zona"]
)

pred = modelo.predict(nuevo)
print(f"\nValor estimado de la casa (KNN): ${round(pred[0], 2):,.0f}")