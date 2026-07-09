"""Experimento "wine": clasificacion del dataset Wine con RandomForest.

Entrena varios RandomForest sobre el dataset Wine (incluido en scikit-learn, sin
descargas externas) y registra parametros, metricas y una grafica en el servidor
MLflow compartido, bajo el experimento "wine".

Ejecutar:
    docker compose run --rm lab python src/experiment.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mlflow
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

# MLFLOW_TRACKING_URI y MLFLOW_EXPERIMENT_NAME vienen del entorno (docker-compose).
mlflow.set_experiment("wine")

data = load_wine(as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, random_state=42
)

print(f"Tracking URI: {mlflow.get_tracking_uri()}")

for n_estimators in (50, 100, 200):
    with mlflow.start_run(run_name=f"rf_{n_estimators}"):
        clf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")

        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("model", "RandomForestClassifier")
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_macro", f1)

        # Grafica de importancia de features como artifact.
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(data.feature_names, clf.feature_importances_)
        ax.set_title(f"Importancia de features (n_estimators={n_estimators})")
        ax.set_ylabel("importancia")
        plt.xticks(rotation=90)
        plt.tight_layout()
        mlflow.log_figure(fig, "feature_importance.png")
        plt.close(fig)

        print(f"n_estimators={n_estimators}  accuracy={acc:.3f}  f1_macro={f1:.3f}")

print("Listo. Revisa los runs en http://localhost:5001 (experimento 'wine').")
