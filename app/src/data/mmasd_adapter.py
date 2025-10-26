
import pandas as pd
from pathlib import Path

RAW = Path("app/data/raw/MMASD")
OUT = Path("app/data/processed")
OUT.mkdir(parents=True, exist_ok=True)

def build_features():
    # TODO: reemplazar con columnas reales de MMASD
    # Ejemplo mínimo con columnas hipotéticas: participant_id, timestamp, success, time, score
    try:
        df = pd.read_csv(RAW / "sessions.csv", parse_dates=["timestamp"])
    except FileNotFoundError:
        # Mock simple si no hay datos: crea 3 personas con 20 sesiones cada una
        import numpy as np
        n = 60
        df = pd.DataFrame({
            "participant_id": np.repeat([1,2,3], n//3),
            "timestamp": pd.date_range("2025-01-01", periods=n, freq="D"),
            "success": np.random.randint(0,2,size=n),
            "time": np.random.normal(30, 5, size=n).clip(5,None),
            "score": np.random.normal(50, 10, size=n).clip(0,100),
        })

    df = df.sort_values(["participant_id","timestamp"])

    def fe(g):
        g = g.copy()
        g["success_rate_3"] = g["success"].rolling(3, min_periods=1).mean()
        g["time_median_5"] = g["time"].rolling(5, min_periods=1).median()
        g["delta_score"] = g["score"].diff()
        # target: mejora próxima
        g["y_cont_next"] = g["score"].shift(-1) - g["score"]
        g["y"] = (g["y_cont_next"] > 0).astype(int)
        return g

    feats = df.groupby("participant_id", group_keys=False).apply(fe)
    feats = feats.dropna(subset=["success_rate_3","time_median_5","delta_score","y"])

    feats = feats.rename(columns={"participant_id":"persona_id","timestamp":"fecha"})
    cols = ["persona_id","fecha","success_rate_3","time_median_5","delta_score","y"]
    feats[cols].to_csv(OUT / "mmasd_features.csv", index=False)
    print("OK → app/data/processed/mmasd_features.csv")

if __name__ == "__main__":
    build_features()
