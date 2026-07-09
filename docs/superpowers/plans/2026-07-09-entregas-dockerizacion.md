# Dockerización del experimento `entregas` — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ejecutar el ciclo completo del experimento `entregas` (datos → EDA → entrenamiento de ambos modelos → serving) en Docker, logueando al `mlflow-server` compartido y sirviendo la API/panel en `:8000`.

**Architecture:** Una sola imagen Docker (`python:3.11-slim` + graphviz + todas las dependencias) reutilizada por dos servicios de `docker-compose`: `pipeline` (one-shot, corre el orquestador) y `serve` (FastAPI long-running). Un servicio `mlflow` opcional bajo profile permite operar self-contained. No se modifica ningún script Python existente; solo se agregan archivos de infraestructura.

**Tech Stack:** Docker, docker-compose, Python 3.11, MLflow 2.19, FastAPI/uvicorn, XGBoost, scikit-learn, Sweetviz, Graphviz.

## Global Constraints

- **No modificar** ningún script existente: `datos/data.py`, `etl/eda_sweetviz.py`, `train/regresion_log/run.py`, `train/rgboost/run.py`, `serve/app.py`.
- Imagen base: `python:3.11-slim` (igual que `mlflow-server/Dockerfile`).
- Tracking por defecto: `MLFLOW_TRACKING_URI=http://host.docker.internal:5001`, experimento `entregas`.
- `extra_hosts: ["host.docker.internal:host-gateway"]` en los servicios que loguean a MLflow.
- Bind mount `.:/app` para que los artefactos del `pipeline` sean visibles por `serve`.
- Todos los archivos nuevos van en `experiments/entregas/`.
- Los scripts de train ya respetan `MLFLOW_TRACKING_URI` del entorno; `data.py` escribe el CSV en su CWD (por eso corre con `cwd=datos/`); Graphviz `dot` viene del paquete apt (no requiere la ruta Windows del script).

---

### Task 1: Imagen Docker (Dockerfile + requirements + dockerignore)

**Files:**
- Create: `experiments/entregas/requirements-docker.txt`
- Create: `experiments/entregas/.dockerignore`
- Create: `experiments/entregas/Dockerfile`

**Interfaces:**
- Consumes: nada (primer task).
- Produces: imagen construible desde `experiments/entregas/` con Python 3.11, todas las libs del experimento, el binario `dot` de Graphviz, y `WORKDIR /app`. La usan los servicios de la Task 3.

- [ ] **Step 1: Crear `requirements-docker.txt`**

Unión de los requirements de serve + ambos train + EDA:

```
fastapi
uvicorn[standard]
python-multipart
pandas
numpy
joblib
scikit-learn>=1.9
xgboost>=3.2
mlflow>=2.19
matplotlib
graphviz
sweetviz
```

- [ ] **Step 2: Crear `.dockerignore`**

```
__pycache__/
**/__pycache__/
*.pyc
.git/
.gitignore
mlflow-store/
etl/*.html
```

- [ ] **Step 3: Crear `Dockerfile`**

```dockerfile
# Imagen única del experimento entregas: entrenamiento (datos, EDA, ambos
# modelos) y serving de la API. Patrón basado en mlflow-server/Dockerfile.
FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

# graphviz: binario `dot` que necesita xgboost.plot_tree para arbol_decision.png.
RUN apt-get update \
    && apt-get install -y --no-install-recommends graphviz \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

COPY . .
```

- [ ] **Step 4: Construir la imagen para verificar**

Run:
```bash
cd experiments/entregas
docker build -t entregas-exp .
```
Expected: build termina con `naming to docker.io/library/entregas-exp` / `writing image` sin errores. La instalación de pip completa las 12 dependencias.

- [ ] **Step 5: Verificar que `dot` (Graphviz) quedó instalado en la imagen**

Run:
```bash
docker run --rm entregas-exp dot -V
```
Expected: imprime `dot - graphviz version ...` en stderr/stdout (exit 0).

- [ ] **Step 6: Commit**

```bash
git add experiments/entregas/Dockerfile experiments/entregas/requirements-docker.txt experiments/entregas/.dockerignore
git commit -m "feat(entregas): imagen Docker del experimento (deps + graphviz)"
```

---

### Task 2: Orquestador `run_pipeline.py`

**Files:**
- Create: `experiments/entregas/run_pipeline.py`

**Interfaces:**
- Consumes: la imagen `entregas-exp` de la Task 1 (para correrlo dentro del contenedor) y los scripts existentes `datos/data.py`, `etl/eda_sweetviz.py`, `train/regresion_log/run.py`, `train/rgboost/run.py`.
- Produces: script ejecutable `python run_pipeline.py [--steps datos,eda,regresion_log,rgboost]` que ejecuta cada paso vía subprocess con el CWD correcto y hereda `MLFLOW_TRACKING_URI` del entorno. Lo invoca el servicio `pipeline` de la Task 3.

- [ ] **Step 1: Escribir `run_pipeline.py`**

```python
"""Orquestador del pipeline del experimento entregas.

Ejecuta, en orden, los pasos del ciclo completo reutilizando los scripts
existentes SIN modificarlos. Cada paso corre como un subproceso Python en el
directorio de trabajo que el script espera:

  datos          -> datos/data.py            (escribe entregas_candidatos.csv en su CWD)
  eda            -> etl/eda_sweetviz.py       (reportes HTML de Sweetviz)
  regresion_log  -> train/regresion_log/run.py (loguea a MLflow)
  rgboost        -> train/rgboost/run.py       (loguea a MLflow; genera arbol_decision.png)

Los pasos de entrenamiento heredan MLFLOW_TRACKING_URI del entorno (lo fija el
contenedor). Un paso que falla detiene el pipeline con un mensaje claro.

Uso:
    python run_pipeline.py                       # todos los pasos
    python run_pipeline.py --steps datos,rgboost # solo algunos
"""
import argparse
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# nombre_paso -> (script a ejecutar, directorio de trabajo)
PASOS = {
    "datos": (BASE_DIR / "datos" / "data.py", BASE_DIR / "datos"),
    "eda": (BASE_DIR / "etl" / "eda_sweetviz.py", BASE_DIR / "etl"),
    "regresion_log": (BASE_DIR / "train" / "regresion_log" / "run.py", BASE_DIR),
    "rgboost": (BASE_DIR / "train" / "rgboost" / "run.py", BASE_DIR),
}
ORDEN = ["datos", "eda", "regresion_log", "rgboost"]


def ejecutar(paso: str) -> None:
    script, cwd = PASOS[paso]
    print(f"\n=== [pipeline] paso '{paso}': {script.name} (cwd={cwd}) ===", flush=True)
    resultado = subprocess.run([sys.executable, str(script)], cwd=str(cwd))
    if resultado.returncode != 0:
        raise SystemExit(f"[pipeline] el paso '{paso}' fallo (codigo {resultado.returncode}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline del experimento entregas.")
    parser.add_argument(
        "--steps",
        type=str,
        default=",".join(ORDEN),
        help=f"Pasos separados por coma (default: todos). Opciones: {ORDEN}",
    )
    args = parser.parse_args()

    pedidos = [s.strip() for s in args.steps.split(",") if s.strip()]
    invalidos = [s for s in pedidos if s not in PASOS]
    if invalidos:
        raise SystemExit(f"[pipeline] pasos invalidos: {invalidos}. Validos: {ORDEN}")

    # respeta el orden canonico aunque se pidan desordenados
    seleccion = [s for s in ORDEN if s in pedidos]
    print(f"[pipeline] ejecutando pasos: {seleccion}", flush=True)
    for paso in seleccion:
        ejecutar(paso)
    print("\n[pipeline] completado.", flush=True)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verificar el manejo de argumentos (sin MLflow, rápido)**

Run:
```bash
docker run --rm entregas-exp python run_pipeline.py --steps noexiste
```
Expected: FALLA con `[pipeline] pasos invalidos: ['noexiste']. Validos: ['datos', 'eda', 'regresion_log', 'rgboost']` y exit code distinto de 0.

- [ ] **Step 3: Verificar el paso `datos` aislado (no requiere MLflow)**

Run:
```bash
docker run --rm entregas-exp python run_pipeline.py --steps datos
```
Expected: imprime el encabezado del paso `datos`, corre `data.py` (muestra el `df.head()` de pandas) y termina con `[pipeline] completado.` (exit 0).

- [ ] **Step 4: Commit**

```bash
git add experiments/entregas/run_pipeline.py
git commit -m "feat(entregas): orquestador run_pipeline.py (datos, eda, ambos modelos)"
```

---

### Task 3: `docker-compose.yml` (pipeline + serve + mlflow opcional)

**Files:**
- Create: `experiments/entregas/docker-compose.yml`
- Modify: `experiments/entregas/.gitignore` (crear si no existe) — ignorar `mlflow-store/`

**Interfaces:**
- Consumes: la imagen construida desde `Dockerfile` (Task 1) y `run_pipeline.py` (Task 2).
- Produces: servicios `pipeline` (one-shot), `serve` (`:8000`) y `mlflow` (opcional, profile `local-mlflow`, `:5001`).

- [ ] **Step 1: Crear `docker-compose.yml`**

```yaml
# Dockeriza el ciclo completo del experimento entregas.
#
#   docker compose build
#   docker compose run --rm pipeline     # datos -> eda -> regresion -> xgboost (loguea a MLflow)
#   docker compose up -d serve           # API + panel en http://localhost:8000
#
# Loguea al mlflow-server compartido (../../mlflow-server, UI en :5001). Para operar
# self-contained (sin ese servidor), usar el profile local-mlflow:
#   docker compose --profile local-mlflow up -d mlflow serve

services:
  # Servicio one-shot: corre el pipeline completo de entrenamiento.
  pipeline:
    build: .
    image: entregas-exp
    working_dir: /app
    volumes:
      - .:/app
    environment:
      MLFLOW_TRACKING_URI: http://host.docker.internal:5001
      MLFLOW_EXPERIMENT_NAME: entregas
    extra_hosts:
      - "host.docker.internal:host-gateway"
    command: ["python", "run_pipeline.py"]

  # API FastAPI: predicción individual/masiva + panel histórico de datos.
  serve:
    build: .
    image: entregas-exp
    working_dir: /app/serve
    volumes:
      - .:/app
    ports:
      - "8000:8000"
    extra_hosts:
      - "host.docker.internal:host-gateway"
    command: ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
    restart: unless-stopped

  # OPCIONAL (profile local-mlflow): servidor MLflow propio para operar sin el
  # servidor compartido. Réplica mínima de ../../mlflow-server. Persiste en ./mlflow-store.
  mlflow:
    profiles: ["local-mlflow"]
    image: entregas-exp
    working_dir: /app
    volumes:
      - ./mlflow-store:/mlflow
    ports:
      - "5001:5000"
    command:
      - mlflow
      - server
      - --host
      - 0.0.0.0
      - --port
      - "5000"
      - --backend-store-uri
      - sqlite:////mlflow/mlflow.db
      - --artifacts-destination
      - /mlflow/artifacts
      - --serve-artifacts
    restart: unless-stopped
```

- [ ] **Step 2: Crear/actualizar `.gitignore` del experimento**

Añadir (crear el archivo si no existe) la línea para el store del MLflow opcional:

```
# Store del servidor MLflow local opcional (profile local-mlflow)
mlflow-store/
```

- [ ] **Step 3: Asegurar el servidor MLflow compartido y validar `config`**

Run (desde la raíz del repo):
```bash
cd mlflow-server && docker compose up -d && cd ../experiments/entregas
docker compose config
```
Expected: `docker compose config` imprime la config resuelta de los 3 servicios sin errores de sintaxis; `mlflow-server` queda corriendo (`docker ps` lo muestra en `0.0.0.0:5001->5000`).

- [ ] **Step 4: Correr el pipeline y verificar el run en MLflow**

Run:
```bash
docker compose build
docker compose run --rm pipeline
```
Expected: los 4 pasos corren en orden y termina con `[pipeline] completado.`. Verificar que el experimento quedó logueado:
```bash
curl -s "http://localhost:5001/api/2.0/mlflow/experiments/get-by-name?experiment_name=entregas"
```
Expected: JSON con un objeto `experiment` (campo `name` = `entregas`), no un error 404 `RESOURCE_DOES_NOT_EXIST`.

- [ ] **Step 5: Levantar `serve` y verificar `/health` y la home**

Run:
```bash
docker compose up -d serve
curl -s http://localhost:8000/health
```
Expected: JSON `{"status":"ok","modelo_cargado":true, ...}`.

Run:
```bash
curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/
```
Expected: `200`.

- [ ] **Step 6: Verificar una predicción end-to-end**

Run:
```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"distancia_km":80,"vehiculo_tipo":"moto","hora_dia":18,"clima":"lluvia"}'
```
Expected: JSON con `"retraso":true`, `"estimacion":"Se retrasará"` y un objeto `"recomendacion"` no nulo.

- [ ] **Step 7: Bajar `serve` (limpieza) y commit**

```bash
docker compose down
git add experiments/entregas/docker-compose.yml experiments/entregas/.gitignore
git commit -m "feat(entregas): docker-compose (pipeline + serve + mlflow opcional)"
```

---

### Task 4: Documentación — sección Docker en el README

**Files:**
- Modify: `experiments/entregas/README.md`

**Interfaces:**
- Consumes: los servicios y flujo de las Tasks 1-3.
- Produces: sección "Ejecución con Docker" en el README que documenta build, pipeline, serve y el profile self-contained.

- [ ] **Step 1: Insertar la sección Docker en el README**

Insertar, justo después del bloque de "Flujo" (tras la línea que describe los dos insumos del servidor, antes de `## Scripts`), esta sección:

```markdown
---

## Ejecución con Docker

Corre el ciclo completo (datos → EDA → ambos modelos → serving) sin instalar Python
en el host. Loguea al servidor MLflow compartido (`../../mlflow-server`, UI en
`http://localhost:5001`) y sirve la API/panel en `http://localhost:8000`.

```bash
# 1. Servidor MLflow compartido (una vez, desde la raíz del repo)
cd mlflow-server && docker compose up -d          # UI en http://localhost:5001

# 2. (Opcional) regenerar datos, EDA y re-entrenar ambos modelos
cd experiments/entregas
docker compose build
docker compose run --rm pipeline                  # datos → eda → regresión → xgboost

# 3. Levantar la API + panel de visualización de datos
docker compose up -d serve                         # http://localhost:8000
```

**Servicios** (`docker-compose.yml`):

| Servicio | Descripción | Puerto |
|---|---|---|
| `pipeline` | One-shot; corre `run_pipeline.py` (todos los pasos, o `--steps a,b`). Loguea a MLflow. | — |
| `serve` | FastAPI: predicción individual/masiva + panel histórico. | `8000` |
| `mlflow` | Opcional (`--profile local-mlflow`); MLflow propio para operar sin el servidor compartido. | `5001` |

**Modo self-contained** (sin el `mlflow-server` compartido):

```bash
docker compose --profile local-mlflow up -d mlflow serve
docker compose run --rm pipeline
```

> El paso `rgboost` genera `arbol_decision.png` con Graphviz, ya incluido en la imagen
> (`apt install graphviz`); no requiere instalar nada en el host.
```

- [ ] **Step 2: Verificar el render y los enlaces**

Run:
```bash
grep -n "Ejecución con Docker" experiments/entregas/README.md
```
Expected: una coincidencia. Revisar visualmente que la tabla y los bloques de código quedaron bien formados y que `## Scripts` sigue justo después.

- [ ] **Step 3: Commit**

```bash
git add experiments/entregas/README.md
git commit -m "docs(entregas): sección de ejecución con Docker"
```

---

## Self-Review

**Spec coverage:**
- Imagen única + graphviz → Task 1 ✓
- Orquestador datos/EDA/ambos modelos (`--steps`) → Task 2 ✓
- Servicios `pipeline`, `serve`, `mlflow` opcional; bind mount; host-gateway → Task 3 ✓
- Reuso del `mlflow-server` compartido y verificación de run logueado → Task 3 Step 4 ✓
- `.dockerignore`, `.gitignore` (mlflow-store) → Task 1 / Task 3 ✓
- Sección README → Task 4 ✓
- "No modificar scripts existentes" → ningún task toca los `.py` de datos/train/serve ✓

**Placeholder scan:** sin TBD/TODO; todo el contenido de archivos está completo y literal.

**Type/nombre consistency:** nombres de pasos (`datos`, `eda`, `regresion_log`, `rgboost`) consistentes entre `run_pipeline.py`, el `command` del compose y el README; imagen `entregas-exp` consistente entre Task 1 y Task 3; puertos `8000`/`5001` consistentes con los scripts (`app.py` implícito `:8000`, tracking `:5001`).
