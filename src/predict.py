import joblib
import pandas as pd

from src.config import FEATURES, MODEL_PATH, THRESHOLD


def load_model(model_path=MODEL_PATH):
    return joblib.load(model_path)


def predict(input_df, model=None, threshold=THRESHOLD):
    if model is None:
        model = load_model()
    proba = model.predict_proba(input_df[FEATURES])[:, 1]
    pred = (proba >= threshold).astype(int)
    return proba, pred


def get_feature_importances(model, top_n=10):
    names = model.named_steps["prep"].get_feature_names_out()
    clean_names = [n.split("__", 1)[-1] for n in names]
    importances = model.named_steps["model"].feature_importances_
    imp_df = pd.DataFrame({"feature": clean_names, "importance": importances})
    return imp_df.sort_values("importance", ascending=False).head(top_n).sort_values("importance", ascending=True)
