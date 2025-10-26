
import shap
import joblib
import pandas as pd

def shap_topk_for_rows(model_path, data_path, k=5, n_rows=1):
    model = joblib.load(model_path)
    df = pd.read_csv(data_path)
    X = df.drop(columns=[c for c in ["y"] if c in df.columns])
    X_case = X.tail(n_rows)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_case)
    # Para XGBClassifier, shap_values puede ser array 2D si es binary (prob class 1)
    if isinstance(shap_values, list):
        shap_arr = shap_values[1]
    else:
        shap_arr = shap_values
    vals = abs(shap_arr).mean(axis=0)
    order = vals.argsort()[::-1][:k]
    features = X_case.columns[order]
    return list(zip(features, vals[order]))

if __name__ == "__main__":
    top = shap_topk_for_rows("app/artifacts/model.pkl","app/data/processed/mmasd_features.csv")
    print(top)
