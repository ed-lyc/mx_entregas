# Experimento `entregas` — Predicción de retraso en entregas

Clasificación binaria que predice si una entrega se **retrasará** (`retraso = 1`) o
**llegará a tiempo** (`retraso = 0`) a partir de la distancia, el tipo de vehículo, la
hora del día y el clima. El experimento cubre todo el ciclo: **generación de datos →
EDA → entrenamiento (dos modelos) → serving** con una API web.

Todo el entrenamiento se registra en **MLflow** (experimento `entregas`,
`http://localhost:5001`), y el servidor sirve el modelo XGBoost.

---

## Cobertura de la prueba técnica

Esta solución responde a la prueba *"Predicción de retrasos y automatización de alertas"*.
Mapa de cada actividad y dónde está resuelta:

| # | Actividad | Dónde se resuelve | Evidencia |
|---|---|---|---|
| 1 | Datos y validación | [`datos/data.py`](datos/data.py), [`etl/eda_sweetviz.py`](etl/eda_sweetviz.py); validación de entradas en [`serve/app.py`](serve/app.py) (`EntregaInput`, `_validar_limpiar`) | Dataset de 800 filas, EDA HTML, split X/y en train |
| 2 | Modelo + métricas + `.pkl` | [`train/regresion_log/run.py`](train/regresion_log/run.py) (Regresión Logística) y [`train/rgboost/run.py`](train/rgboost/run.py) (XGBoost) | 5 métricas (accuracy, precision, recall, f1, roc_auc) en MLflow; `model/*.pkl` en cada carpeta |
| 3 | Predicción reutilizable | [`serve/app.py`](serve/app.py) → `POST /predict` (+ `/predict/batch`) con validación Pydantic | Ejemplo `curl` en [`serve/README.md`](serve/README.md) |
| 4 | Automatización de alertas | [`alertas/generar_alertas.py`](alertas/generar_alertas.py) → [`alertas/alertas_entregas.csv`](alertas/alertas_entregas.csv) | Regla `prob ≥ 0.70 → ALERTA` + recomendación por caso |
| 5 | Documentación | Este README + [`serve/README.md`](serve/README.md) + [`etl/README.md`](etl/README.md) | Ejecución, dependencias, supuestos, riesgos |
| 6 | Criterio de negocio | Sección [Criterio de negocio](#criterio-de-negocio-actividad-6) (abajo) | Qué hacer con alto riesgo, métrica de seguimiento, Python vs Power Automate vs IA generativa |
| Bono | Docker | [`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml), [`requirements-docker.txt`](requirements-docker.txt) | API + pipeline dockerizados (ver [Ejecución con Docker](#ejecución-con-docker)) |

> **Nota Actividad 3 (formato):** el endpoint se llama `/predict` (equivalente al `/predecir`
> sugerido). Devuelve `probabilidad` + `estimacion` + `recomendacion`; el mapeo al formato del
> enunciado es directo: `probabilidad → probabilidad_retraso`, `estimacion → clasificacion`.
> La regla de **ALERTA (≥0.70)** vive en el módulo de alertas, separada del umbral de
> clasificación del serving (`0.5`), porque son dos decisiones de negocio distintas.

### Alertas — cómo se ejecuta (Actividad 4)

```bash
cd experiments/entregas/alertas
../../../.conda/python.exe generar_alertas.py       # usa entregas_nuevas.csv -> alertas_entregas.csv
# o dentro de Docker:
#   docker compose run --rm --entrypoint python pipeline alertas/generar_alertas.py
```

Procesa el lote [`entregas_nuevas.csv`](alertas/entregas_nuevas.csv), predice con el modelo
XGBoost, marca **ALERTA** los casos con `probabilidad_retraso ≥ 0.70` y escribe
`alertas_entregas.csv` solo con esos casos críticos, cada uno con una recomendación accionable
(reasignar vehículo, adelantar salida o priorizar despacho / contactar cliente).

**Automatización del envío (cómo lo llevaría al día a día):** el `alertas_entregas.csv` es el
punto de integración. Un job programado (cron / Programador de tareas / GitHub Actions) corre
`generar_alertas.py` sobre el lote del día y luego:
- **Correo:** un paso SMTP (`smtplib`) o **Power Automate** que vigila la carpeta/OneDrive y
  envía el CSV a despacho.
- **Teams / Slack:** un *incoming webhook* que publica un resumen ("N entregas en alerta") con
  el archivo adjunto.
- **Power Automate:** flujo "cuando se crea un archivo en la carpeta → enviar correo + tarjeta
  a Teams", sin código, ideal para el equipo de operaciones.

### Cómo funciona, riesgos y camino a producción (Actividad 5)

**Cómo funciona (resumen):** `data.py` genera el dataset sintético con una regla de negocio
conocida; el EDA confirma que `distancia_km` es la variable más determinante. Dos modelos
(Regresión Logística y XGBoost) se entrenan con split 70/30 estratificado y se registran en
MLflow con sus métricas y artefactos. El servidor FastAPI carga el XGBoost y expone `/predict`
(individual y por CSV) más un panel histórico de auditoría. Para operaciones,
`generar_alertas.py` convierte las predicciones en un `alertas_entregas.csv` accionable con la
regla `prob ≥ 0.70`. Todo corre en Docker contra un MLflow compartido.

**Qué mejoraría para producción:** datos reales con validación de esquema y monitoreo de
*data drift*; reentrenamiento y versionado del modelo desde el *registry* de MLflow;
calibración del umbral según el costo real de un falso positivo vs. un retraso no detectado;
autenticación y *rate limiting* en la API; y observabilidad (logs estructurados + métricas).

**Riesgos (≥3):**
1. **Datos incompletos o sucios** — nulos, categorías nuevas (p. ej. un vehículo no visto) o
   unidades distintas rompen la predicción. Mitigación: validación estricta (ya presente) y
   alertas de calidad de datos.
2. **Cambio de comportamiento (drift)** — la relación distancia/clima/retraso cambia con el
   tiempo; el modelo se degrada en silencio. Mitigación: monitorear métricas y reentrenar.
3. **Errores de integración** — el job de alertas falla, el CSV no se genera o no se envía y
   nadie se entera. Mitigación: logs, reintentos y una alerta de "el proceso no corrió".
4. **Seguridad/monitoreo** — una API sin auth expone predicciones internas. Mitigación:
   autenticación, control de acceso y trazabilidad.

### Criterio de negocio (Actividad 6)

- **Qué hacer con una entrega de alto riesgo:** actuar *antes* de que salga — reasignar a un
  vehículo más apropiado, adelantar la salida para esquivar hora pico con lluvia, o priorizar
  el despacho y avisar al cliente para gestionar expectativas. La recomendación del modelo
  indica **qué variable accionable** cambia más la probabilidad.
- **Métrica de seguimiento:** **% de retrasos reales** entre las entregas que se marcaron
  ALERTA vs. las que no (¿la alerta anticipa el retraso?), junto con **alertas atendidas a
  tiempo** y **tasa de falsos positivos** (alertas que igual llegaron a tiempo) para no saturar
  a operaciones.
- **Reparto de responsabilidades:**
  - **Python:** datos, modelo, predicción y generación del CSV de alertas (lo de este repo).
  - **Power Automate:** orquestación *sin código* del envío/notificación y la ruta de
    aprobación (correo, Teams, registro en SharePoint).
  - **IA generativa:** redactar el mensaje al cliente o un resumen ejecutivo de las alertas —
    **siempre** sobre los datos ya calculados y con validación humana antes de enviarse.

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
