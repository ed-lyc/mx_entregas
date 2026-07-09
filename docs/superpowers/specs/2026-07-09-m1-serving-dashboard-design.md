# m1 — App FastAPI: serving del árbol + dashboard de mantenimiento

Fecha: 2026-07-09

## Objetivo

Servir el modelo de árbol de m1 (`Machine failure`, `Type` como predictor) mediante
una app FastAPI que: (1) carga el modelo al arrancar, (2) predice de forma
individual (JSON validado) y masiva (CSV), y (3) ofrece un dashboard de
mantenimiento con dos secciones: **Predicción** y **Mantenimiento preventivo**.

## Stack

FastAPI + Jinja2 (server-rendered) + JS vanilla + Chart.js (CDN). Sigue el patrón
de `experiments/mch/serve`.

## Estructura

```
experiments/m1/serve/
├── app.py              # FastAPI: lifespan (carga modelo + csv) + endpoints
├── analytics.py        # lógica sobre maq.csv (overview + drill-down por modo)
├── requirements.txt
├── static/styles.css
└── templates/
    ├── base.html         # layout con sidebar izq: Predicción | Mantenimiento
    ├── prediccion.html    # formulario individual + subida CSV
    └── mantenimiento.html # analítica de modos de fallo
```

## Contrato del modelo

Un solo `.pkl` en `../train/arbol/model/modelo_machine_failure.pkl`.
Features en orden exacto (verificado del booster):
`[Type_H, Type_L, Type_M, Air_temperature__K, Process_temperature__K,
Rotational_speed__rpm, Torque__Nm, Tool_wear__min]`.
La app arma el one-hot de `type` (H/L/M) internamente y sanea nombres de sensores.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| POST | `/predict` | JSON individual (Pydantic) → `{type, fallo, probabilidad, nivel_riesgo}` |
| POST | `/predict/batch` | CSV → predicciones fila a fila + resumen; permite descargar CSV resultante |
| GET | `/health` | estado del modelo cargado |
| GET | `/` → `/prediccion` | página de predicción |
| GET | `/mantenimiento` | página de mantenimiento preventivo |
| GET | `/api/analytics/overview` | conteos de Machine failure y de cada modo, y por Type |
| GET | `/api/analytics/failure/{modo}` | máquinas + condiciones donde ocurrió ese modo |

`modo` ∈ `{TWF, HDF, PWF, OSF, RNF}`.

## Validación

- Individual: Pydantic `MaquinaInput` (`type` H/L/M + 5 sensores float). Tipo
  inválido → 422.
- Masivo: pandas + chequeo explícito de columnas (`Type` + 5 sensores). Faltantes
  → 400 con detalle. Encabezados se sanean para casar con el modelo.
- Modelo no cargado → 503.

## Nivel de riesgo

Sobre la probabilidad de fallo: Bajo `<0.3` · Medio `0.3–0.7` · Alto `≥0.7`.
Fallo binario con umbral 0.5.

## Pestaña 1 — Predicción

- **Individual:** formulario (type + 5 sensores) → tarjeta con fallo sí/no,
  probabilidad y badge de riesgo con color.
- **Masivo:** subir CSV → tabla de resultados + resumen (total, fallos, tasa, por
  Type) + descarga del CSV con columnas `prediccion`, `probabilidad`,
  `nivel_riesgo`.

## Pestaña 2 — Mantenimiento preventivo

Fuente: `experiments/m1/datos/maq.csv` (histórico etiquetado).

- **KPIs:** total máquinas, total fallos, tasa de fallo.
- **Gráfica A:** barras con el conteo de cada modo `TWF/HDF/PWF/OSF/RNF`.
- **Gráfica B:** fallos por `Type` (agrupado por modo).
- **Selector de modo:** al elegir un modo muestra
  - tabla de máquinas con ese fallo (`UDI`, `Product ID`, `Type` + sensores),
  - condiciones: min/máx/promedio de cada sensor para ese modo vs. global.

## Manejo de errores

422 (tipo inválido), 400 (CSV inválido / columnas faltantes), 503 (modelo no
cargado).

## Verificación

Levantar `uvicorn` y probar `/health`, `/predict` (ejemplo), `/predict/batch`
(CSV de muestra) y los endpoints de analítica antes de dar por completado.

## Arranque

```
cd experiments/m1/serve
../../../.conda/python.exe -m uvicorn app:app --port 8000
```
