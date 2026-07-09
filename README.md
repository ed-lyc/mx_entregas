# Workspace de experimentos MLflow

Colección de experimentos de Machine Learning que comparten un **servidor MLflow central**,
de modo que todas las métricas, parámetros y gráficas quedan en un mismo lugar y se pueden
**comparar entre experimentos** desde una única UI.

## Estructura

```
MX/
├── mlflow-server/          # Servidor MLflow CENTRAL (infraestructura, no es un experimento)
│                           #   UI/API en http://localhost:5001
└── experiments/            # Un subdirectorio por experimento (carpeta = experimento)
    ├── titanic/            # Experimento "titanic": pipeline multi-paso (LogisticRegression)
    └── wine/               # Experimento "wine": RandomForest sobre dataset Wine
```

**Convención:** el **nombre de la carpeta coincide con el nombre del experimento en MLflow**.
Cada carpeta de experimento es autónoma (su propio `Dockerfile`, `docker-compose.yml`, código y
README) y se conecta al servidor compartido vía `MLFLOW_TRACKING_URI`.

## Puesta en marcha

```bash
# 1. Servidor compartido (encenderlo SIEMPRE primero)
cd mlflow-server
docker compose up -d                     # UI: http://localhost:5001

# 2. Ejecutar un experimento (ejemplos)
cd ../experiments/titanic
docker compose run --rm pipeline         # pipeline Titanic completo

cd ../wine
docker compose build
docker compose run --rm lab python src/experiment.py   # experimento Wine
# o Jupyter: docker compose up -d lab   ->  http://localhost:8888
```

Todos los experimentos aparecen juntos en **http://localhost:5001** para comparar.

## Experimentos

| Carpeta | Experimento MLflow | Descripción | Puerto extra |
|---|---|---|---|
| `experiments/titanic` | `titanic` | Pipeline multi-paso (descarga → limpieza → entrenamiento) sobre el dataset Titanic con Regresión Logística | — (repo git: `ed-lyc/prb1`) |
| `experiments/wine` | `wine` | Clasificación del dataset Wine con RandomForest; entorno de análisis con Jupyter | 8888 (Jupyter Lab) |

## Cómo agregar un experimento nuevo

1. Crear la carpeta `experiments/<nombre>/`.
2. Copiar la estructura base de un experimento existente:
   ```
   experiments/<nombre>/
   ├── Dockerfile
   ├── docker-compose.yml     # con MLFLOW_TRACKING_URI y MLFLOW_EXPERIMENT_NAME=<nombre>
   ├── requirements.txt
   ├── src/                   # código del experimento
   └── README.md              # definición del experimento
   ```
3. En `docker-compose.yml`, apuntar al servidor compartido:
   ```yaml
   environment:
     MLFLOW_TRACKING_URI: http://host.docker.internal:5001
     MLFLOW_EXPERIMENT_NAME: <nombre>
   extra_hosts:
     - "host.docker.internal:host-gateway"
   ```
4. En el código, `mlflow.set_experiment("<nombre>")` y loguear con `mlflow.log_*`.

## Notas

- El servidor y sus datos (base de datos SQLite + artefactos) persisten en `mlflow-server/store/`.
- El experimento `titanic` es un repositorio git propio (publicado en `ed-lyc/prb1`); el resto del
  workspace se maneja por separado.
