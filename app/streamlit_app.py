
import streamlit as st
import pandas as pd
import joblib
from src.explainer import shap_topk_for_rows
from src.rag.recommender import recomendaciones_automatizadas

st.set_page_config(page_title="SICE — MVP", layout="wide")

st.title("SICE — MVP (XGBoost + SHAP + RAG automático)")

rol = st.sidebar.selectbox("Rol", ["familia","docente","terapeuta"])
perfil = {"edad": st.sidebar.slider("Edad", 3, 18, 9), "id": "demo-001"}

MODEL_PATH = "app/artifacts/model.pkl"
DATA_PATH = "app/data/processed/mmasd_features.csv"

# Carga de datos
df = pd.read_csv(DATA_PATH) if (DATA_PATH) else None

# Carga modelo
model = joblib.load(MODEL_PATH)

st.subheader("Predicción")
if df is not None and len(df) > 0:
    X = df.drop(columns=[c for c in ["y"] if c in df.columns])
    X_case = X.tail(1)
    proba = getattr(model, "predict_proba", None)
    if proba:
        score = proba(X_case)[:,1][0]
        label = int(score >= 0.5)
        st.metric("Score (riesgo)", f"{score:.3f}", help="Umbral 0.5 para demo")
        st.write("Label (>=0.5):", label)
    else:
        pred = model.predict(X_case)[0]
        score = float(pred)
        st.write("Pred:", pred)
else:
    st.warning("No hay datos procesados. Ejecuta el adapter y el entrenamiento.")

st.subheader("Explicación (SHAP)")
try:
    top = shap_topk_for_rows(MODEL_PATH, DATA_PATH, k=5, n_rows=1)
    st.write("Top-5 drivers:", top)
except Exception as e:
    st.error(f"SHAP error: {e}")

st.subheader("Recomendaciones automáticas (RAG)")
try:
    rec = recomendaciones_automatizadas(rol, score, top if 'top' in locals() else [], perfil)
    st.write(rec["texto"])
    st.caption("Citas: " + ", ".join([f"{c['doc']} p.{c.get('page','?')}" for c in rec["citas"]]))
    st.info("Aviso: Esto no reemplaza evaluación profesional.")
except Exception as e:
    st.error(f"RAG error: {e}")

st.divider()
st.caption("MVP demostrativo — datos proxy (MMASD adaptado).")
