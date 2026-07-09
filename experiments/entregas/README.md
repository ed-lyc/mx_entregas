# Experimento `entregas` — Predicción de retraso en entregas

Clasificación binaria que predice si una entrega se **retrasará** (`retraso = 1`) o
**llegará a tiempo** (`retraso = 0`) a partir de la distancia, el tipo de vehículo, la
hora del día y el clima. El experimento cubre todo el ciclo: **generación de datos →
EDA → entrenamiento (dos modelos) → serving** con una API web.

Todo el entrenamiento se registra en **MLflow** (experimento `entregas`,
`http://localhost:5001`), y el servidor sirve el modelo XGBoost.

---

## Flujo

```mermaid
flowchart LR
    D["datos/data.py"] -->|entregas_candidatos.csv| E["etl/eda_sweetviz.py"]
    D --> R1["train/regresion_log/run.py"]
    D --> R2["train/rgboost/run.py"]
    R2 -->|modelo_xgboost.pkl| S["serve/app.py"]
    D -->|entregas_candidatos.csv<br/>(histórico)| S
    R1 -.-> ML[("MLflow")]
    R2 -.-> ML
```

El servidor consume **dos** insumos: el `modelo_xgboost.pkl` (predicción + recomendación) y
el CSV `entregas_candidatos.csv` (histórico auditable del panel de datos).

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

---

## Scripts

### `datos/data.py` — Generación del dataset sintético

**Qué hace:** genera 800 eventos de entrega aleatorios (semilla fija `42`) y produce
[`entregas_candidatos.csv`](datos/entregas_candidatos.csv) con las columnas
`distancia_km`, `vehiculo_tipo`, `hora_dia`, `clima` y el objetivo `retraso`.

**Cómo se define `retraso`:** una regla determinista marca la entrega como retrasada (1)
si se cumple **cualquiera** de estas condiciones:
- distancia > 60 km, **o**
- hora entre 17 y 20 **y** clima con lluvia, **o**
- vehículo `moto` **y** distancia > 40 km.

**Por qué:** al ser una regla conocida, el dataset queda balanceado (~50/50) y sirve como
*ground truth* para comprobar que los modelos recuperan la lógica (sobre todo el peso de
`distancia_km`).

```bash
cd datos
../../../.conda/python.exe data.py   # escribe entregas_candidatos.csv en esta carpeta
```

### `etl/eda_sweetviz.py` — Análisis exploratorio (EDA)

**Qué hace:** carga el CSV y genera con **Sweetviz** dos reportes HTML en `etl/`:
- `eda_entregas_report.html` — reporte completo con `retraso` como objetivo.
- `eda_entregas_retraso_vs_atiempo.html` — comparativo retraso vs. a tiempo.

**Hallazgo clave:** `distancia_km` es la variable más determinante (correlación ≈0.76 con
`retraso`); las demás pesan mucho menos. Detalle completo en
[`etl/README.md`](etl/README.md).

```bash
cd etl
../../../.conda/python.exe eda_sweetviz.py
```

### `train/regresion_log/run.py` — Modelo 1: Regresión logística

**Qué hace:** entrena una **regresión logística** (scikit-learn) dentro de un `Pipeline`
con `StandardScaler`. Objetivo `retraso` (int 0/1); categóricas (`vehiculo_tipo`, `clima`)
en one-hot.

- Split 70/30 **estratificado** por clase (base ya balanceada → sin técnicas de balanceo).
- Estandariza las features para mejor convergencia y **pesos comparables** entre variables.

**Entrega (en esta carpeta):**
- `matriz_confusion.png` — matriz de confusión sobre validación.
- `pesos_variables.csv` — coeficientes por variable + `odds_ratio = exp(coef)`, ordenados
  por magnitud, para interpretar el efecto de cada parámetro.
- `model/modelo_regresion_logistica.pkl` — modelo entrenado.

Todo se loguea además en MLflow (params, métricas — accuracy, precision, recall, f1,
roc_auc — y artefactos).

```bash
./.conda/python.exe experiments/entregas/train/regresion_log/run.py
```

### `train/rgboost/run.py` — Modelo 2: XGBoost (árboles)

**Qué hace:** entrena un **XGBoost** (`XGBClassifier`, 200 árboles, `max_depth=4`,
`learning_rate=0.1`). Objetivo `retraso` como booleano; mismas features one-hot.

- Split 70/30 estratificado por clase.
- Sin escalado (los árboles no lo necesitan).

**Entrega (en esta carpeta):**
- `matriz_confusion.png` — matriz de confusión sobre validación.
- `arbol_decision.png` — diagrama del árbol 0 del ensemble (requiere el binario `dot` de
  **Graphviz** en el PATH; el script lo agrega desde `C:\Program Files\Graphviz\bin`).
- `model/modelo_xgboost.pkl` — modelo entrenado (**es el que sirve la API**).

Todo se loguea en MLflow igual que el modelo de regresión, para poder compararlos
(ver `train/Comparativa dos modelos.png`).

```bash
./.conda/python.exe experiments/entregas/train/rgboost/run.py
```

> Requiere el paquete `graphviz` **y** el binario del sistema. En Windows:
> `winget install --id Graphviz.Graphviz`

### `serve/app.py` — API de serving (FastAPI)

**Qué hace:** servidor **FastAPI** (un solo proceso/puerto) que al arrancar carga el modelo
`train/rgboost/model/modelo_xgboost.pkl` **y** el CSV histórico
`datos/entregas_candidatos.csv`, y expone una interfaz web con **dos pestañas**:

- **🔮 Predicción** — individual (JSON) y masiva (CSV), con **validación** de entradas y una
  **recomendación** de camino alterno cuando se predice retraso.
- **📊 Histórico** — panel de **auditoría** sobre las entregas: dos columnas (con retraso /
  sin retraso), histogramas por vehículo, hora y clima, filtros de búsqueda y responsivo.

**Endpoints (resumen):**
| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/` | Interfaz web (2 pestañas). |
| `POST` | `/predict` | Predicción individual + recomendación. |
| `POST` | `/predict/batch` · `/predict/batch/csv` | Predicción masiva desde CSV (JSON / descarga). |
| `GET` | `/historico` | Dataset histórico + resumen (fuente del panel de auditoría). |
| `GET` | `/health` | Estado del servicio (lo descubre el hub). |

Umbral `0.5`. Entradas validadas con Pydantic; en batch se **descartan** las filas
inválidas y se reporta cuántas. Detalle completo (validación, recomendación, panel histórico
y flujo) en **[`serve/README.md`](serve/README.md)**.

```bash
cd serve
../../../.conda/python.exe -m uvicorn app:app --port 8000   # http://localhost:8000
```

---

## Estructura

```
entregas/
├── datos/
│   ├── data.py                     # Genera el dataset sintético
│   └── entregas_candidatos.csv     # 800 filas (generado) — entrena modelos y alimenta el histórico
├── etl/
│   ├── eda_sweetviz.py             # EDA con Sweetviz
│   ├── eda_entregas_report.html    # Reporte (generado)
│   ├── eda_entregas_retraso_vs_atiempo.html
│   └── README.md                   # Hallazgos del EDA
├── train/
│   ├── regresion_log/              # Modelo 1 — regresión logística
│   │   ├── run.py
│   │   ├── matriz_confusion.png
│   │   ├── pesos_variables.csv
│   │   ├── model/modelo_regresion_logistica.pkl
│   │   └── requirements.txt
│   ├── rgboost/                    # Modelo 2 — XGBoost (sirve la API)
│   │   ├── run.py
│   │   ├── matriz_confusion.png
│   │   ├── arbol_decision.png
│   │   ├── model/modelo_xgboost.pkl
│   │   └── requirements.txt
│   └── Comparativa dos modelos.png # Comparación de ambos modelos
└── serve/
    ├── app.py                      # API FastAPI: predicción + recomendación + histórico
    ├── README.md                   # Endpoints, validación, recomendación, panel y flujo
    └── requirements.txt
```

---

## Variables

| Variable | Tipo | Descripción |
|---|---|---|
| `distancia_km` | numérica | Distancia de la entrega en km (1–100) |
| `vehiculo_tipo` | categórica | `camion` / `furgoneta` / `moto` |
| `hora_dia` | numérica | Hora del día (6–21) |
| `clima` | categórica | `normal` / `lluvia` |
| `retraso` | objetivo (0/1) | 1 = retraso, 0 = a tiempo |

---

## Orden de ejecución típico

```bash
# 1. Generar datos
cd datos && ../../../.conda/python.exe data.py && cd ..

# 2. (Opcional) EDA
cd etl && ../../../.conda/python.exe eda_sweetviz.py && cd ..

# 3. Entrenar ambos modelos (registra en MLflow)
./.conda/python.exe experiments/entregas/train/regresion_log/run.py
./.conda/python.exe experiments/entregas/train/rgboost/run.py

# 4. Servir el modelo XGBoost
cd serve && ../../../.conda/python.exe -m uvicorn app:app --port 8000
```

---

## Dependencias y comando de ejecución

**Dependencias** (`requirements-docker.txt`): `fastapi`, `uvicorn[standard]`,
`python-multipart`, `pandas`, `numpy`, `joblib`, `scikit-learn>=1.9`, `xgboost>=3.2`,
`mlflow>=2.19,<3`, `matplotlib`, `graphviz`, `sweetviz`. Requiere además el binario
**Graphviz** del sistema (solo para generar `arbol_decision.png`).

**Ejecutar la solución** (la API de serving, que es la entrega principal):

```bash
# Local (entorno .conda del workspace)
cd experiments/entregas/serve
../../../.conda/python.exe -m uvicorn app:app --port 8000      # http://localhost:8000

# Con Docker (docker-compose.yml del experimento)
cd experiments/entregas
docker compose build
docker compose up -d serve        # API + panel en http://localhost:8000
```

El modelo XGBoost ya viene entrenado en `train/rgboost/model/modelo_xgboost.pkl`, así que
la API arranca sin necesidad de reentrenar. Para regenerar datos/modelos, ver el
*Orden de ejecución típico* de arriba.

---

## Cómo funciona y camino a producción

La solución predice si una entrega se **retrasará** a partir de distancia, tipo de vehículo,
hora y clima. Un dataset sintético con regla conocida alimenta el entrenamiento de dos
modelos (regresión logística y XGBoost, ambos registrados en MLflow para comparar); el
XGBoost es el que sirve la API FastAPI. Ante cada predicción de retraso, el servicio emite
una **alerta**: una recomendación accionable (p.ej. cambiar de vehículo o reprogramar la
hora) para evitar el retraso, y expone además un panel histórico auditable de las entregas.

**Para llevarla a producción** priorizaría: entrenar con datos **reales** (no sintéticos) y
versionar el modelo en el Model Registry de MLflow; sustituir los `.pkl` en el repo por
artefactos servidos desde MLflow; agregar autenticación, validación estricta y rate-limiting
a la API; monitoreo de *data/model drift* y reentrenamiento programado; y despliegue en
contenedor con health-checks, logging estructurado y CI/CD.
