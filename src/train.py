import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CAT_COLS, DATA_PATH, FEATURES, MODEL_PATH, NUM_COLS
from src.data import load_afghan_lakes


def build_pipeline():
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_COLS),
        ("num", StandardScaler(), NUM_COLS),
    ])
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([("prep", prep), ("model", model)])


def train_and_save(shp_path=DATA_PATH, model_path=MODEL_PATH):
    df = load_afghan_lakes(shp_path)
    X = df[FEATURES]
    y = df["target"]

    pipe = build_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(pipe, X, y, cv=cv, scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
    print(
        f"5-Fold CV -> Acc: {scores['test_accuracy'].mean():.4f}, "
        f"Prec: {scores['test_precision'].mean():.4f}, "
        f"Rec: {scores['test_recall'].mean():.4f}, "
        f"F1: {scores['test_f1'].mean():.4f}, "
        f"AUC: {scores['test_roc_auc'].mean():.4f}"
    )

    pipe.fit(X, y)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path)
    print(f"Saved model to {model_path}")
    return pipe


if __name__ == "__main__":
    train_and_save()
