# Workspace de experimentos MLflow

Colección de experimentos de Machine Learning que comparten un **servidor MLflow central**,
de modo que todas las métricas, parámetros y gráficas quedan en un mismo lugar y se pueden
**comparar entre experimentos** desde una única UI.

> **Prueba técnica — Analista de Datos.** El experimento **`entregas`** resuelve el caso
> *"Predicción de retrasos y automatización de alertas"* de punta a punta: preparación y
> validación de datos, pipeline y entrenamiento (Regresión Logística + XGBoost), API de
> predicción, automatización de alertas (`alertas_entregas.csv`, regla `prob ≥ 0.70`),
> documentación, criterio de negocio y el bono de Docker. El mapa completo de cada actividad
> está en **[`experiments/entregas/README.md` → Cobertura de la prueba técnica](experiments/entregas/README.md#cobertura-de-la-prueba-técnica)**.
>
> **Entregables:** datos + modelos ([`train/`](experiments/entregas/train/)), modelos `.pkl`
> guardados, API reutilizable ([`serve/app.py`](experiments/entregas/serve/app.py)),
> [`alertas_entregas.csv`](experiments/entregas/alertas/alertas_entregas.csv), READMEs y
> [`Dockerfile`](experiments/entregas/Dockerfile) / [`requirements-docker.txt`](experiments/entregas/requirements-docker.txt).

## Estructura

```
MX/
├── mlflow-server/          # Servidor MLflow CENTRAL (infraestructura, no es un experimento)
│                           #   UI/API en http://localhost:5001
├── hub/                    # Hub: descubre y levanta las apps de serving + MLflow (ver hub/README.md)
└── experiments/            # Un subdirectorio por experimento (carpeta = experimento)
    └── entregas/           # Experimento "entregas": predicción de retraso en entregas (XGBoost + API)
```

**Convención:** el **nombre de la carpeta coincide con el nombre del experimento en MLflow**.
Cada carpeta de experimento es autónoma (su propio código, `Dockerfile`, dependencias y
README) y se conecta al servidor compartido vía `MLFLOW_TRACKING_URI`.

## Puesta en marcha

```bash
# 1. Servidor compartido (encenderlo SIEMPRE primero)
cd mlflow-server
docker compose up -d                     # UI: http://localhost:5001

# 2. Levantar el experimento + su app de serving (vía el hub, desde la raíz)
./.conda/python.exe hub/run.py --only entregas
# Hub índice: http://127.0.0.1:8080 · API entregas: http://127.0.0.1:8001
```

Para ejecutar el experimento paso a paso (generación de datos → EDA → entrenamiento →
serving) consulta **[`experiments/entregas/README.md`](experiments/entregas/README.md)**.

Todos los experimentos aparecen juntos en **http://localhost:5001** para comparar.

## Experimentos

| Carpeta | Experimento MLflow | Descripción | Serving |
|---|---|---|---|
| `experiments/entregas` | `entregas` | Clasificación binaria de **retraso en entregas** (distancia, vehículo, hora, clima) con Regresión Logística y XGBoost; API FastAPI con predicción y panel histórico | app en `serve/app.py` (puerto asignado por el hub) |

## Cómo agregar un experimento nuevo

1. Crear la carpeta `experiments/<nombre>/`.
2. Copiar la estructura base de un experimento existente (`entregas` como referencia):
   ```
   experiments/<nombre>/
   ├── datos/                 # generación / carga de datos
   ├── etl/                   # EDA
   ├── train/                 # entrenamiento (registra en MLflow)
   ├── serve/app.py           # app FastAPI (el hub la descubre por convención)
   └── README.md              # definición del experimento
   ```
3. En el código de entrenamiento, apuntar al servidor compartido y nombrar el experimento:
   ```python
   mlflow.set_tracking_uri("http://localhost:5001")
   mlflow.set_experiment("<nombre>")
   ```
4. El hub detecta `experiments/<nombre>/serve/app.py` automáticamente y le asigna puerto en
   el siguiente arranque (ver [`hub/README.md`](hub/README.md)).

## Notas

- El servidor y sus datos (base de datos SQLite + artefactos) persisten en `mlflow-server/store/`.
