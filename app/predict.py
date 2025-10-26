
import pandas as pd
import joblib

MODEL_PATH = "app/artifacts/model.pkl"
DATA_PATH = "app/data/processed/mmasd_features.csv"

model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH)

# ejemplo: predecir últimas 5 filas (simula nuevos casos)
X = df.drop(columns=["y"]).tail(5)
preds = model.predict(X)
print("Predicciones últimas 5 filas:", preds.tolist())
