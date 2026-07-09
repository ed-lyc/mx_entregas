"""Regresion logistica (scikit-learn) para predecir `retraso` (experimento entregas).

Variable objetivo: `retraso` (1 = retraso, 0 = a tiempo). Variables explicativas:
todas las demas (distancia_km, hora_dia y, en one-hot, vehiculo_tipo y clima).

Metodologia:
  - Split 70% entrenamiento / 30% validacion, aleatorio y ESTRATIFICADO por la
    clase. La base ya viene balanceada (~50/50), asi que no se aplican tecnicas
    de balanceo.
  - Se estandarizan las features (StandardScaler) dentro de un Pipeline: mejor
    convergencia y pesos comparables entre variables.

Entrega (en esta carpeta):
  - `matriz_confusion.png` -> matriz de confusion sobre validacion.
  - `pesos_variables.csv`  -> tabla de pesos (coeficientes) para evaluar los parametros.
  - `model/modelo_regresion_logistica.pkl` -> modelo entrenado.
Todo se registra ademas en MLflow (experimento "entregas").

Uso:
    ./.conda/python.exe experiments/entregas/train/regresion_log/run.py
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
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
# train/regresion_log/ -> ../../datos/entregas_candidatos.csv
DEFAULT_DATA = BASE_DIR.parent.parent / "datos" / "entregas_candidatos.csv"

TARGET = "retraso"
CATEGORICAS = ["vehiculo_tipo", "clima"]


def cargar_datos(data_path):
    df = pd.read_csv(data_path)
    print(f"Datos: {df.shape[0]} filas x {df.shape[1]} columnas desde {data_path}")
    return df


def construir_features(df):
    """X = todas las columnas menos el target; categoricas en one-hot."""
    y = df[TARGET].astype(int)
    X = pd.get_dummies(df.drop(columns=[TARGET]), columns=CATEGORICAS)
    feature_cols = X.columns.tolist()
    print(f"Features ({len(feature_cols)}): {feature_cols}")
    return X, y, feature_cols


def dividir_datos(X, y):
    return train_test_split(
        X, y, test_size=0.30, random_state=42, shuffle=True, stratify=y
    )


def entrenar(X_tr, y_tr):
    """Pipeline StandardScaler + LogisticRegression (base balanceada)."""
    modelo = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    modelo.fit(X_tr, y_tr)
    return modelo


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
    disp.plot(ax=ax, cmap="Greens", colorbar=False, values_format="d")
    ax.set_title("Matriz de confusion - validacion (Regresion logistica)")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return ruta


def tabla_pesos(modelo, feature_cols):
    """Tabla de pesos (coeficientes) por variable, ordenada por magnitud.

    Coeficientes en escala estandarizada (comparables entre variables). Se agrega
    el odds ratio = exp(coef) para interpretar el efecto sobre la probabilidad.
    """
    clf = modelo.named_steps["clf"]
    coefs = clf.coef_[0]
    tabla = pd.DataFrame(
        {
            "variable": feature_cols,
            "peso": coefs,
            "odds_ratio": np.exp(coefs),
            "peso_abs": np.abs(coefs),
        }
    ).sort_values("peso_abs", ascending=False).reset_index(drop=True)
    intercepto = float(clf.intercept_[0])
    return tabla, intercepto


def run(args):
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    df = cargar_datos(args.data_path)
    X, y, feature_cols = construir_features(df)
    print(f"Distribucion de clase (retraso): {y.value_counts().to_dict()}")

    X_tr, X_val, y_tr, y_val = dividir_datos(X, y)
    print(f"Train: {len(X_tr)}  Val: {len(X_val)}")

    with mlflow.start_run(run_name="entregas_regresion_logistica"):
        modelo = entrenar(X_tr, y_tr)

        y_pred = modelo.predict(X_val)
        y_proba = modelo.predict_proba(X_val)[:, 1]
        metricas = calcular_metricas(y_val, y_pred, y_proba)

        mlflow.log_param("algoritmo", "logistic_regression")
        mlflow.log_param("features", ", ".join(feature_cols))
        mlflow.log_param("scaler", "StandardScaler")
        mlflow.log_param("n_train", len(X_tr))
        mlflow.log_param("n_val", len(X_val))
        mlflow.log_param("train_pct", 0.70)
        mlflow.log_param("val_pct", 0.30)
        mlflow.log_metrics(metricas)

        mlflow.sklearn.log_model(
            modelo, artifact_path="model", registered_model_name="entregas_regresion_logistica"
        )
        MODEL_DIR.mkdir(exist_ok=True)
        ruta_pkl = MODEL_DIR / "modelo_regresion_logistica.pkl"
        joblib.dump(modelo, ruta_pkl)
        mlflow.log_artifact(str(ruta_pkl), artifact_path="modelo_pkl")

        ruta_cm = guardar_matriz_confusion(y_val, y_pred)
        mlflow.log_artifact(str(ruta_cm), artifact_path="imagenes")

        tabla, intercepto = tabla_pesos(modelo, feature_cols)
        ruta_pesos = BASE_DIR / "pesos_variables.csv"
        tabla.to_csv(ruta_pesos, index=False)
        mlflow.log_artifact(str(ruta_pesos), artifact_path="pesos")
        mlflow.log_param("intercepto", round(intercepto, 6))

        print("\n[entregas/regresion_log] " + "  ".join(f"{k}={v:.3f}" for k, v in metricas.items()))
        print(f"\nTabla de pesos:\n{tabla.to_string(index=False)}")
        print(f"\nIntercepto: {intercepto:.4f}")
        print(f"\nMatriz confusion: {ruta_cm}")
        print(f"Tabla de pesos:   {ruta_pesos}")
        print(f"Modelo:           {ruta_pkl}")

    print(f"\nListo. Revisa el experimento '{args.experiment}' en {args.tracking_uri}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regresion logistica para retraso (entregas).")
    parser.add_argument("--data_path", type=str, default=str(DEFAULT_DATA))
    parser.add_argument(
        "--tracking_uri",
        type=str,
        default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"),
    )
    parser.add_argument("--experiment", type=str, default="entregas")
    run(parser.parse_args())
