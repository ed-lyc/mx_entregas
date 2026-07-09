"""Arboles XGBoost (RGBoost) para predecir `retraso` (experimento entregas).

Variable objetivo: `retraso`, convertida a BOOLEANA (True = retraso, False = a
tiempo). Variables explicativas: todas las demas (distancia_km, hora_dia y, en
one-hot, vehiculo_tipo y clima, que son categoricas).

Metodologia:
  - Split 70% entrenamiento / 30% validacion, aleatorio y ESTRATIFICADO por la
    clase (la base ya viene balanceada ~50/50).

Entrega (en esta carpeta), ambos en formato imagen:
  - `matriz_confusion.png` -> matriz de confusion sobre validacion.
  - `arbol_decision.png`   -> diagrama del arbol 0 del ensemble.
Ademas guarda el modelo en `model/modelo_xgboost.pkl` y registra todo en MLflow
(experimento "entregas").

Uso:
    ./.conda/python.exe experiments/entregas/train/rgboost/run.py
"""
import argparse
import os
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.xgboost
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
# train/rgboost/ -> ../../datos/entregas_candidatos.csv
DEFAULT_DATA = BASE_DIR.parent.parent / "datos" / "entregas_candidatos.csv"
GRAPHVIZ_BIN = r"C:\Program Files\Graphviz\bin"

TARGET = "retraso"
CATEGORICAS = ["vehiculo_tipo", "clima"]

XGB_PARAMS = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.1,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "eval_metric": "logloss",
    "random_state": 42,
}


def _asegurar_graphviz_en_path():
    """xgboost.plot_tree necesita el binario `dot`; lo agregamos al PATH."""
    if os.path.isdir(GRAPHVIZ_BIN) and GRAPHVIZ_BIN not in os.environ.get("PATH", ""):
        os.environ["PATH"] = GRAPHVIZ_BIN + os.pathsep + os.environ.get("PATH", "")


def cargar_datos(data_path):
    df = pd.read_csv(data_path)
    print(f"Datos: {df.shape[0]} filas x {df.shape[1]} columnas desde {data_path}")
    return df


def construir_features(df):
    """X = todas las columnas menos el target; categoricas en one-hot. y = bool."""
    y = df[TARGET].astype(bool)  # variable objetivo BOOLEANA
    X = df.drop(columns=[TARGET])
    X = pd.get_dummies(X, columns=CATEGORICAS)  # one-hot de vehiculo_tipo y clima
    feature_cols = X.columns.tolist()
    print(f"Features ({len(feature_cols)}): {feature_cols}")
    return X, y, feature_cols


def dividir_datos(X, y):
    return train_test_split(
        X, y, test_size=0.30, random_state=42, shuffle=True, stratify=y
    )


def calcular_metricas(y_true, y_pred, y_proba):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def guardar_matriz_confusion(y_true, y_pred):
    ruta = BASE_DIR / "matriz_confusion.png"
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    disp = ConfusionMatrixDisplay(cm, display_labels=["A tiempo", "Retraso"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Oranges", colorbar=False, values_format="d")
    ax.set_title("Matriz de confusion - validacion (XGBoost)")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return ruta


def guardar_imagen_arbol(model):
    ruta = BASE_DIR / "arbol_decision.png"
    fig, ax = plt.subplots(figsize=(28, 16))
    xgb.plot_tree(model.get_booster(), ax=ax)
    ax.set_title("XGBoost - arbol 0 - retraso", fontsize=16)
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return ruta


def entrenar(X_tr, y_tr):
    # y booleana -> int (0/1) para XGBoost
    model = xgb.XGBClassifier(**XGB_PARAMS)
    model.fit(X_tr, y_tr.astype(int))
    return model


def run(args):
    _asegurar_graphviz_en_path()

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    df = cargar_datos(args.data_path)
    X, y, feature_cols = construir_features(df)
    print(f"Distribucion de clase (retraso): {y.value_counts().to_dict()}")

    X_tr, X_val, y_tr, y_val = dividir_datos(X, y)
    print(f"Train: {len(X_tr)}  Val: {len(X_val)}")

    with mlflow.start_run(run_name="entregas_rgboost"):
        model = entrenar(X_tr, y_tr)

        y_val_int = y_val.astype(int)
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]
        metricas = calcular_metricas(y_val_int, y_pred, y_proba)

        mlflow.log_params(XGB_PARAMS)
        mlflow.log_param("algoritmo", "xgboost")
        mlflow.log_param("features", ", ".join(feature_cols))
        mlflow.log_param("n_train", len(X_tr))
        mlflow.log_param("n_val", len(X_val))
        mlflow.log_param("train_pct", 0.70)
        mlflow.log_param("val_pct", 0.30)
        mlflow.log_metrics(metricas)

        mlflow.xgboost.log_model(
            model, artifact_path="model", registered_model_name="entregas_rgboost"
        )
        MODEL_DIR.mkdir(exist_ok=True)
        ruta_pkl = MODEL_DIR / "modelo_xgboost.pkl"
        joblib.dump(model, ruta_pkl)
        mlflow.log_artifact(str(ruta_pkl), artifact_path="modelo_pkl")

        ruta_cm = guardar_matriz_confusion(y_val_int, y_pred)
        ruta_arbol = guardar_imagen_arbol(model)
        mlflow.log_artifact(str(ruta_cm), artifact_path="imagenes")
        mlflow.log_artifact(str(ruta_arbol), artifact_path="imagenes")

        print("\n[entregas/rgboost] " + "  ".join(f"{k}={v:.3f}" for k, v in metricas.items()))
        print(f"\nMatriz confusion: {ruta_cm}")
        print(f"Arbol decision:   {ruta_arbol}")
        print(f"Modelo:           {ruta_pkl}")

    print(f"\nListo. Revisa el experimento '{args.experiment}' en {args.tracking_uri}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XGBoost para predecir retraso (entregas).")
    parser.add_argument("--data_path", type=str, default=str(DEFAULT_DATA))
    parser.add_argument(
        "--tracking_uri",
        type=str,
        default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"),
    )
    parser.add_argument("--experiment", type=str, default="entregas")
    run(parser.parse_args())
