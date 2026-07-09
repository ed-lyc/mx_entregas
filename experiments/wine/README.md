# Experimento: `wine`

**Objetivo:** clasificar la variedad de vino del dataset [Wine](https://scikit-learn.org/stable/datasets/toy_dataset.html#wine-recognition-dataset)
(incluido en scikit-learn) con un **RandomForest**, comparando distintos valores de
`n_estimators`.

**Experimento MLflow:** `wine` — los runs se registran en el servidor compartido y son
comparables con los demás experimentos (ej. `titanic`) en una sola UI.

## Definición del experimento

| | |
|---|---|
| **Dataset** | Wine (178 muestras, 13 features, 3 clases) — sin descargas externas |
| **Modelo** | `RandomForestClassifier` |
| **Variable estudiada** | `n_estimators` ∈ {50, 100, 200} |
| **Métricas** | `accuracy`, `f1_macro` |
| **Artefactos** | Gráfica de importancia de features por run |

## Requisitos

Docker Desktop. El **servidor compartido debe estar corriendo** antes de usar este experimento:

```bash
cd ../../mlflow-server
docker compose up -d          # servidor + UI en http://localhost:5001
```

## Uso

```bash
# Construir la imagen (primera vez o al cambiar dependencias)
docker compose build

# Opción A — Ejecutar el experimento (script)
docker compose run --rm lab python src/experiment.py

# Opción B — Jupyter Lab interactivo
docker compose up -d lab      # abrir http://localhost:8888  (sin token)
# notebook: notebooks/analisis.ipynb

# Detener
docker compose down
```

## La conexión a MLflow

La conexión se inyecta por variables de entorno en [`docker-compose.yml`](docker-compose.yml):

- `MLFLOW_TRACKING_URI=http://host.docker.internal:5001` → a qué servidor loguear.
- `MLFLOW_EXPERIMENT_NAME=wine` → experimento por defecto.

En el código no hace falta configurar la URL; basta con usar `mlflow` normalmente:

```python
import mlflow
mlflow.set_experiment("wine")
with mlflow.start_run(run_name="mi_prueba"):
    mlflow.log_param("n_estimators", 150)
    mlflow.log_metric("accuracy", 0.97)
    mlflow.log_figure(fig, "grafica.png")
```

Los runs aparecen en **http://localhost:5001**.

## Contenido

```
wine/
├── Dockerfile              # Python 3.11 + jupyterlab, pandas, numpy, scikit-learn, matplotlib, seaborn, mlflow
├── docker-compose.yml      # Servicio 'lab' (Jupyter + ejecución de scripts)
├── requirements.txt
├── notebooks/
│   └── analisis.ipynb      # Notebook de arranque que loguea al servidor
└── src/
    └── experiment.py       # Experimento reproducible (RandomForest sobre Wine)
```

> **Nota de seguridad:** Jupyter Lab arranca sin token/contraseña para comodidad local. No
> expongas el puerto 8888 fuera de tu máquina sin agregar autenticación.
