
# SICE — MVP Cloud (XGBoost + SHAP + RAG automático)

Prototipo 100% cloud del sistema clínico-educativo con:
- **XGBoost (baseline)** para predicción.
- **SHAP** para explicabilidad.
- **RAG automático** (Hugging Face + Qdrant) que genera recomendaciones **sin preguntas del usuario**, disparadas por `score` y `drivers SHAP`.
- **Streamlit** como UI de demo por rol (familia, docente, terapeuta).

## Estructura
```
app/
  streamlit_app.py
  train.py
  predict.py
  configs/xgb_baseline.yaml
  src/data/mmasd_adapter.py
  src/explainer.py
  src/rag/{ingest.py,retrieve.py,recommender.py,prompts.py,generate.py}
  data/raw/MMASD/        # dataset proxy crudo
  data/processed/        # mmasd_features.csv
  artifacts/             # model.pkl/json, metrics.csv, shap_*
  .github/workflows/ci.yml
Makefile
requirements.txt
```

## Uso rápido
```bash
# 1) Adaptar MMASD → features
python app/src/data/mmasd_adapter.py

# 2) Entrenar baseline
python app/train.py

# 3) Ejecutar demo Streamlit
streamlit run app/streamlit_app.py
```
Configurar secretos (HF/Qdrant) en el provider cloud.
