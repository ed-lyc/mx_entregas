"""Entrenamiento de modelos XGBoost para clasificar `Machine failure`.

Se entrena un modelo por cada tipo de maquina (columna `Type`), de forma
RECURSIVA: la funcion `entrenar_por_tipo` procesa el primer tipo y se llama a
si misma con el resto de la lista hasta vaciarla.

Para cada tipo, los datos se dividen 70% entrenamiento / 30% validacion de forma
aleatoria y estratificada por la clase, y el desbalanceo se corrige con
`scale_pos_weight` en XGBoost.

Cada modelo, sus metricas y una imagen de su arbol se registran en MLflow
(servidor en http://localhost:5001, experimento "mmt"). Las imagenes tambien se
guardan en la subcarpeta ./imagenes/.

Uso:
    ./.conda/python.exe experiments/mch/train/RGBoost/run.py
    # o con datos/servidor personalizados:
    python run.py --data_path ../../datos/maq.csv --tracking_uri http://localhost:5001

Nota: las columnas TWF/HDF/PWF/OSF/RNF se DESCARTAN como features: son los modos
de fallo que componen el target (Machine failure ~ OR de esas 5), por lo que
incluirlas provoca data leakage (metricas triviales de 1.0). El modelo aprende
solo de sensores reales (temperaturas, velocidad, torque, desgaste).
"""
import argparse
import os
import sys
from pathlib import Path

# MLflow imprime emojis (URLs de runs); la consola de Windows usa cp1252 y falla.
# Forzamos UTF-8 en la salida para evitar UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import joblib
import matplotlib
matplotlib.use("Agg")  # backend sin ventana, para guardar PNGs
import matplotlib.pyplot as plt
import mlflow
import mlflow.xgboost
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
IMG_DIR = BASE_DIR / "imagenes"
MODELS_DIR = BASE_DIR / "modelos"
# train/RGBoost -> ../../datos/maq.csv
DEFAULT_DATA = BASE_DIR.parent.parent / "datos" / "maq.csv"

TARGET = "Machine failure"
SPLIT_COL = "Type"                 # clave de particion: un modelo por cada valor
# Columnas excluidas de las features:
#  - identificadores (no aportan senal)
#  - modos de fallo que COMPONEN el target -> provocan data leakage
DROP_COLS = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]
GRAPHVIZ_BIN = r"C:\Program Files\Graphviz\bin"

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


def guardar_imagen_arbol(model, tipo):
    """Genera y guarda el PNG del arbol 0 del ensemble para un tipo de maquina."""
    IMG_DIR.mkdir(exist_ok=True)
    ruta = IMG_DIR / f"arbol_Type_{tipo}.png"
    fig, ax = plt.subplots(figsize=(30, 18))
    xgb.plot_tree(model.get_booster(), ax=ax)
    ax.set_title(f"XGBoost - arbol 0 - maquina tipo {tipo}", fontsize=16)
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return ruta


def _calcular_metricas(y_true, y_pred, y_proba):
    metricas = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    # roc_auc solo tiene sentido si el set de test tiene ambas clases
    if y_true.nunique() > 1:
        metricas["roc_auc"] = roc_auc_score(y_true, y_proba)
    return metricas


def entrenar_tipo(df_tipo, tipo, feature_cols):
    """Entrena un XGBClassifier para un tipo de maquina y lo registra en MLflow.

    Particion 70% entrenamiento / 30% validacion, aleatoria (shuffle) y
    ESTRATIFICADA por la clase para que ambos conjuntos conserven la misma
    proporcion de fallos. El desbalanceo de clases se corrige dentro del modelo
    con `scale_pos_weight` (reponderacion de la clase positiva en la perdida),
    sin descartar ni duplicar muestras.
    """
    X = df_tipo[feature_cols]
    y = df_tipo[TARGET]
    # estratificar solo si hay ambas clases con al menos 2 muestras cada una
    estratificar = y if (y.nunique() > 1 and y.value_counts().min() >= 2) else None
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.30, random_state=42, shuffle=True, stratify=estratificar
    )

    # Balanceo: peso de la clase positiva = negativos/positivos (en entrenamiento)
    n_pos = int((y_tr == 1).sum())
    n_neg = int((y_tr == 0).sum())
    scale_pos_weight = (n_neg / n_pos) if n_pos > 0 else 1.0
    params = {**XGB_PARAMS, "scale_pos_weight": scale_pos_weight}

    with mlflow.start_run(run_name=f"Type_{tipo}", nested=True):
        model = xgb.XGBClassifier(**params)
        model.fit(X_tr, y_tr)

        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]
        metricas = _calcular_metricas(y_val, y_pred, y_proba)

        mlflow.log_params(params)
        mlflow.log_param("machine_type", tipo)
        mlflow.log_param("n_muestras", len(df_tipo))
        mlflow.log_param("n_train", len(X_tr))
        mlflow.log_param("n_val", len(X_val))
        mlflow.log_param("train_pct", 0.70)
        mlflow.log_param("val_pct", 0.30)
        mlflow.log_param("split_estratificado", estratificar is not None)
        mlflow.log_param("pos_train", n_pos)
        mlflow.log_param("neg_train", n_neg)
        mlflow.log_param("features", ", ".join(feature_cols))
        mlflow.log_metrics(metricas)
        mlflow.set_tag("machine_type", tipo)
        # Registrar cada modelo en el Model Registry: un modelo versionado por tipo
        mlflow.xgboost.log_model(
            model,
            artifact_path="model",
            registered_model_name=f"maquina_{tipo}",
        )

        # Guardar el modelo entrenado como .pkl (uno por tipo) en ./modelos/
        MODELS_DIR.mkdir(exist_ok=True)
        ruta_pkl = MODELS_DIR / f"maquina_{tipo}.pkl"
        joblib.dump(model, ruta_pkl)
        mlflow.log_artifact(str(ruta_pkl), artifact_path="modelo_pkl")

        ruta_img = guardar_imagen_arbol(model, tipo)
        mlflow.log_artifact(str(ruta_img), artifact_path="imagenes")

        print(
            f"[Type {tipo}] muestras={len(df_tipo)}  "
            + "  ".join(f"{k}={v:.3f}" for k, v in metricas.items())
        )
    return metricas


def entrenar_por_tipo(df, tipos, feature_cols, resultados=None):
    """RECURSIVA: entrena un modelo por cada tipo de maquina de la lista `tipos`.

    Caso base: la lista queda vacia. Paso recursivo: entrena el primer tipo y se
    invoca de nuevo con el resto de la lista.
    """
    if resultados is None:
        resultados = {}
    if not tipos:  # caso base
        return resultados
    tipo, resto = tipos[0], tipos[1:]
    df_tipo = df[df[SPLIT_COL] == tipo]
    resultados[tipo] = entrenar_tipo(df_tipo, tipo, feature_cols)
    return entrenar_por_tipo(df, resto, feature_cols, resultados)  # recursion


def run(args):
    _asegurar_graphviz_en_path()

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    df = pd.read_csv(args.data_path)
    print(f"Datos: {df.shape[0]} filas x {df.shape[1]} columnas desde {args.data_path}")

    # XGBoost no admite nombres de features con [ ] < ni espacios; los saneamos.
    def _sanitizar(nombre):
        for ch in "[]<> ":
            nombre = nombre.replace(ch, "_")
        return nombre.strip("_")

    df = df.rename(columns={c: _sanitizar(c) for c in df.columns
                            if c not in DROP_COLS + [TARGET, SPLIT_COL]})

    feature_cols = [c for c in df.columns if c not in DROP_COLS + [TARGET, SPLIT_COL]]
    tipos = sorted(df[SPLIT_COL].unique().tolist())
    print(f"Tipos de maquina: {tipos}")
    print(f"Features: {feature_cols}")

    with mlflow.start_run(run_name="RGBoost_all_types"):
        mlflow.log_param("tipos_maquina", ", ".join(map(str, tipos)))
        mlflow.log_param("n_modelos", len(tipos))
        resultados = entrenar_por_tipo(df, tipos, feature_cols)
        # metricas promedio a nivel del run padre, para comparar de un vistazo
        for metrica in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            valores = [r[metrica] for r in resultados.values() if metrica in r]
            if valores:
                mlflow.log_metric(f"avg_{metrica}", sum(valores) / len(valores))

    print(f"\nListo. Revisa el experimento '{args.experiment}' en {args.tracking_uri}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena XGBoost por tipo de maquina.")
    parser.add_argument("--data_path", type=str, default=str(DEFAULT_DATA))
    parser.add_argument(
        "--tracking_uri",
        type=str,
        default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"),
    )
    parser.add_argument("--experiment", type=str, default="mmt")
    run(parser.parse_args())
