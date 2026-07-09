# Dockerización del experimento `entregas`

**Fecha:** 2026-07-09
**Estado:** diseño aprobado, pendiente de plan de implementación

## Objetivo

Ejecutar todo el ciclo del experimento `entregas` en Docker —sin instalar Python ni
dependencias en el host— logueando a MLflow y sirviendo la API web con el panel de
visualización de datos. Reutiliza el patrón ya establecido en el repo:

- **`mlflow-server/`** (raíz): servidor de tracking MLflow central y compartido, SQLite +
  artefactos servidos, UI en `http://localhost:5001`.
- **`experiments/titanic/`**: dockeriza su pipeline y loguea al servidor compartido vía
  `http://host.docker.internal:5001`.

## Principios

- **No se modifica ningún script existente.** Los scripts (`datos/data.py`,
  `etl/eda_sweetviz.py`, `train/*/run.py`, `serve/app.py`) ya son portables: usan rutas
  relativas a `__file__` y los de train respetan `MLFLOW_TRACKING_URI` del entorno. Solo se
  agregan archivos de infraestructura.
- **Graphviz funciona sin cambios:** el chequeo `_asegurar_graphviz_en_path()` de rgboost
  solo agrega la ruta de Windows si existe; en Linux, `dot` instalado por `apt` ya está en el
  `PATH`, así que `xgb.plot_tree` genera `arbol_decision.png` normalmente.
- **YAGNI:** una sola imagen para todo el experimento (train + serve), reutilizada por los
  servicios. Sin orquestación de MLflow Projects (innecesaria aquí).

## Arquitectura

Una sola imagen Docker; `docker-compose.yml` con dos servicios principales y uno opcional.

```
mlflow-server (compartido, :5001)  ◄──log── pipeline (one-shot)
        ▲                                        │ escribe CSV + .pkl (bind mount)
        │  UI: todos los runs juntos             ▼
        └───────────────────────────────── serve (:8000, API + panel histórico)

(opcional, profile local-mlflow)  mlflow  ──► UI local :5001 si no hay servidor compartido
```

### Servicios

| Servicio | Tipo | Comando | Puerto |
|---|---|---|---|
| `pipeline` | one-shot | `python run_pipeline.py` | — |
| `serve` | long-running | `uvicorn app:app --host 0.0.0.0 --port 8000` | `8000:8000` |
| `mlflow` (opcional, `profile: local-mlflow`) | long-running | `mlflow server ...` | `5001:5000` |

- **`pipeline`**: ejecuta `run_pipeline.py` (orquestador). Env
  `MLFLOW_TRACKING_URI=http://host.docker.internal:5001`, `MLFLOW_EXPERIMENT_NAME=entregas`,
  `extra_hosts: ["host.docker.internal:host-gateway"]`. Escribe `datos/entregas_candidatos.csv`,
  los `.pkl` de ambos modelos, PNGs y CSV de pesos en el bind mount `.:/app`, visibles para
  `serve`. Se invoca con `docker compose run --rm pipeline`.
- **`serve`**: FastAPI con `working_dir: /app/serve`. Es "el servidor para visualizar los
  datos": pestaña de predicción (individual + masiva CSV) y panel histórico con histogramas.
  Funciona de inmediato con el `.pkl` y CSV ya versionados en el repo, aunque no se haya
  corrido el pipeline. Expone `/health` (usado por el hub para descubrimiento).
- **`mlflow`** (opcional): servicio de conveniencia bajo `profile: local-mlflow` para que un
  clon fresco funcione de punta a punta sin levantar el servidor compartido aparte. Réplica
  mínima del `mlflow-server` (SQLite + `--serve-artifacts`) persistiendo en `./mlflow-store`
  (git-ignored). La ruta **principal** sigue siendo el `mlflow-server` compartido; este
  servicio solo arranca si se pide explícitamente con `--profile local-mlflow`.

### Archivos nuevos (todos en `experiments/entregas/`)

| Archivo | Contenido |
|---|---|
| `Dockerfile` | `FROM python:3.11-slim`; `apt-get install -y --no-install-recommends graphviz`; `pip install -r requirements-docker.txt`; `WORKDIR /app`; `COPY . .`. Patrón de `mlflow-server/Dockerfile`. |
| `requirements-docker.txt` | Unión de los requirements: `fastapi`, `uvicorn[standard]`, `python-multipart`, `pandas`, `numpy`, `joblib`, `scikit-learn>=1.9`, `xgboost>=3.2`, `mlflow>=2.19`, `matplotlib`, `graphviz`, `sweetviz`. |
| `run_pipeline.py` | Orquestador con `argparse`: `--steps datos,eda,regresion_log,rgboost` (default: todos). Cada paso corre vía `subprocess.run` con el `cwd` correcto (`datos/` para `data.py`, que escribe en su CWD; los demás son portables por `__file__`). Reemplaza el "orden de ejecución manual" del README. |
| `docker-compose.yml` | Los 2 servicios + el opcional, con la imagen construida desde `Dockerfile` (context = carpeta del experimento). Bind mount `.:/app`. |
| `.dockerignore` | Excluye `__pycache__/`, `.git/`, `*.pyc`, `mlflow-store/`, HTML de EDA generados. |

### `run_pipeline.py` — pasos

1. **`datos`**: `python data.py` con `cwd=datos/` → genera `entregas_candidatos.csv`.
2. **`eda`**: `python eda_sweetviz.py` con `cwd=etl/` → genera los 2 HTML de Sweetviz.
3. **`regresion_log`**: `python train/regresion_log/run.py` → modelo + matriz + pesos, log a MLflow.
4. **`rgboost`**: `python train/rgboost/run.py` → modelo XGBoost + matriz + árbol, log a MLflow.

Los pasos 3 y 4 heredan `MLFLOW_TRACKING_URI` del entorno del contenedor. Un paso que falla
detiene el pipeline (`check=True`) con un mensaje claro de qué paso falló.

## Flujo de uso

```bash
# 1. Servidor MLflow compartido (una vez, desde la raíz del repo)
cd mlflow-server && docker compose up -d          # UI en http://localhost:5001

# 2. (Opcional) regenerar datos, EDA y re-entrenar ambos modelos, logueando a MLflow
cd experiments/entregas
docker compose build
docker compose run --rm pipeline                  # datos → eda → regresión → xgboost

# 3. Levantar la API + panel de visualización
docker compose up -d serve                         # http://localhost:8000

# Alternativa self-contained (sin el servidor compartido):
#   docker compose --profile local-mlflow up -d mlflow serve
#   MLFLOW_TRACKING_URI ya apunta a host.docker.internal:5001, que resuelve al servicio local.
```

## Documentación

- Se agrega una sección **"Ejecución con Docker"** al `experiments/entregas/README.md`
  (flujo de uso, servicios, puertos), siguiendo el estilo del README de titanic.

## Fuera de alcance

- Modificar los scripts de datos/entrenamiento/serving existentes.
- Cambiar el `mlflow-server` compartido.
- Publicar imágenes a un registry; orquestación multi-host; CI.
