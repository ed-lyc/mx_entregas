# Serving — API FastAPI del experimento `entregas`

Servidor **FastAPI** (un único proceso, un único puerto) que reúne **todo** lo que necesita
el usuario final del experimento:

1. **Predicción** de retraso (individual y masiva por CSV) con el modelo **XGBoost**.
2. **Recomendación** de un camino alterno para evitar la demora cuando se predice retraso.
3. **Histórico de datos** — panel de auditoría sobre el dataset de entregas.

Al arrancar carga dos cosas **una sola vez**:
- El modelo `../train/rgboost/model/modelo_xgboost.pkl` (predicción + recomendación).
- El CSV `../datos/entregas_candidatos.csv` (histórico auditable).

```bash
cd serve
../../../.conda/python.exe -m uvicorn app:app --port 8000   # http://localhost:8000
```

Si el modelo o el CSV no están, el servidor **igual arranca**: `/health` reporta
`sin_modelo` y el panel histórico avisa que no hay datos. Umbral de decisión: `0.5`.

---

## Flujo del servidor

```mermaid
flowchart TB
    subgraph startup["Arranque (lifespan)"]
      M[["modelo_xgboost.pkl"]] --> ST["app.state.model + orden/pesos accionables"]
      C[["entregas_candidatos.csv"]] --> STH["app.state.historico"]
    end

    subgraph pred["Pestaña Prediccion"]
      UI1["Formulario o CSV"] -->|"POST /predict, /predict/batch"| V{"Validacion"}
      V -->|invalido| ERR["400 / 422 con detalle"]
      V -->|valido| P["predict_proba y estimacion"]
      P -->|si hay retraso| REC["recomendacion (camino alterno)"]
      P --> OUT["respuesta JSON / tabla / CSV"]
      REC --> OUT
    end

    subgraph hist["Pestaña Historico"]
      UI2["Filtros: vehiculo, clima, hora, distancia"] -->|"GET /historico (1 vez)"| STH
      STH --> AGG["Filtro e histogramas en el navegador"]
      AGG --> COLS["2 columnas: con retraso / sin retraso"]
    end

    ST --> P
    ST --> REC
```

---

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `GET`  | `/` | Interfaz web (HTML embebido) con 2 pestañas: **Predicción** e **Histórico**. |
| `POST` | `/predict` | Predicción individual (JSON). Devuelve estimación, probabilidad y — si hay retraso — una **recomendación**. |
| `POST` | `/predict/batch` | Predicción masiva desde CSV. Devuelve **resumen** + filas (con recomendación) en JSON. |
| `POST` | `/predict/batch/csv` | Igual que `batch` pero descarga el resultado como CSV. |
| `GET`  | `/historico` | Dataset histórico + resumen (`total`, `con_retraso`, `sin_retraso`). Fuente del panel de auditoría. |
| `GET`  | `/health` | Estado del servicio (lo usa el hub para descubrirlo): `modelo_cargado`, `orden_accionables`, `pesos_accionables`. |

### Ejemplo — `/predict`

```bash
curl -s http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"distancia_km": 80, "vehiculo_tipo": "moto", "hora_dia": 19, "clima": "lluvia"}'
```
```json
{
  "prediccion": 1, "retraso": true, "estimacion": "Se retrasará", "probabilidad": 0.98,
  "recomendacion": {
    "variable": "vehiculo_tipo", "de": "moto", "a": "furgoneta",
    "probabilidad_estimada": 0.12, "evita_demora": true,
    "mensaje": "Cambia vehículo de 'moto' a 'furgoneta': la entrega llegaría a tiempo (prob. de retraso 12%)."
  },
  "entrada": { "distancia_km": 80.0, "vehiculo_tipo": "moto", "hora_dia": 19, "clima": "lluvia" }
}
```

> **Mapeo con la prueba técnica (Actividad 3).** El enunciado sugiere un endpoint `/predecir`;
> aquí se llama `/predict` (mismo contrato). Correspondencia de campos con el formato del
> enunciado:
> - `probabilidad` → `probabilidad_retraso`
> - `estimacion` (`"Se retrasará"` / `"Llega a tiempo"`) → `clasificacion`
> - `recomendacion.mensaje` → `recomendacion`
>
> La clasificación **ALERTA** (regla de negocio `prob ≥ 0.70`) no vive en la API sino en el
> módulo de alertas ([`../alertas/generar_alertas.py`](../alertas/generar_alertas.py)), que
> produce `alertas_entregas.csv`. El umbral de la API (`0.5`) y el de alerta (`0.70`) son
> decisiones distintas a propósito.

---

## Validación de entradas

El servidor **solo predice sobre datos válidos** y reporta con transparencia qué descartó.

### Predicción individual (`/predict`)

Validada con **Pydantic** (`EntregaInput`):
- `distancia_km`: número.
- `hora_dia`: entero **0–23**.
- `vehiculo_tipo`: `camion` / `furgoneta` / `moto` (se normaliza a minúsculas y sin espacios).
- `clima`: `normal` / `lluvia` (idem).

Una entrada fuera de rango o con categoría desconocida devuelve **422** con el detalle del
campo. Internamente se reconstruye el one-hot en el **orden exacto** que espera el booster.

### Predicción masiva (`/predict/batch`, `/predict/batch/csv`)

Función `_validar_limpiar`:

1. **Columnas requeridas**: `distancia_km, vehiculo_tipo, hora_dia, clima`.
   Si falta alguna → **400** indicando cuáles.
2. **Descarta filas vacías** (`dropna(how="all")`).
3. **Coacciona tipos**: `distancia_km` y `hora_dia` a numérico (`coerce`); `vehiculo_tipo` y
   `clima` a minúsculas sin espacios.
4. **Conserva solo filas válidas**: numéricos no nulos y categorías dentro de los valores
   esperados. Si **ninguna** fila es válida → **422**.
5. **Reporta** en el `resumen`: `total_archivo`, `validas`, `descartadas` (además de
   `total`, `retrasos`, `a_tiempo`, `tasa_retraso`). La UI muestra el aviso
   *"Se predijo sobre N válidas de M (K descartadas)"*.

> Diseño: la predicción se hace **solo sobre las filas realmente cargadas y válidas**; nunca
> se inventan ni imputan valores para poder predecir.

---

## Recomendación (camino alterno)

Cuando se predice **retraso**, el servidor sugiere cambiar **una sola** variable
**accionable** para evitar la demora. La `distancia_km` **no** se toca (no es accionable).

- Variables accionables: `vehiculo_tipo`, `clima`, `hora_dia`.
- Se prioriza la variable de **mayor peso en el modelo** (importancia agregada del booster,
  expuesta en `/health` como `orden_accionables` / `pesos_accionables`).
- Si el mejor cambio de la variable de mayor peso **ya evita** la demora (prob. < 0.5), se
  recomienda esa. Si no, se prueba la siguiente por peso.
- Si **ninguna** variable evita la demora por sí sola, se recomienda el cambio que **más
  reduce** la probabilidad, avisando que aún hay riesgo (`evita_demora: false`).

En batch, la recomendación se agrega como columnas `recomendacion`, `recomendacion_prob` y
`recomendacion_evita_demora`, solo en las filas con retraso previsto.

---

## Panel Histórico de datos (auditoría)

Segunda pestaña de la UI. Fuente: `GET /historico` (los 800 registros del dataset, cargados
una sola vez). El **filtrado y los histogramas se calculan en el navegador** — no hay más
llamadas al servidor al mover los filtros.

- **Búsqueda / filtros**: `vehiculo_tipo`, `clima`, rango de `hora_dia` y rango de
  `distancia_km`. Botones **Aplicar** / **Limpiar** y contador *"N de 800 entregas"*.
- **Dos columnas** — **⚠️ Con retraso** y **✅ Sin retraso** — cada una con su total y
  **3 histogramas**: por **tipo de vehículo**, por **hora del día** (buckets de 3 h) y por
  **clima**.
- Ambas columnas comparten la escala por dimensión, así se comparan de un vistazo.
- **Responsivo**: las columnas se apilan y la barra lateral pasa arriba en pantallas
  angostas.

> Uso típico de auditoría: filtrar `moto` + `lluvia` y ver cuántas de esas entregas se
> retrasaron vs. llegaron a tiempo, con su distribución por hora.

---

## Validación realizada

Comprobado con el servidor arriba (`uvicorn app:app`):

- **Arranque**: carga el modelo y las **800** entregas del histórico.
- `GET /health` → `200`, `modelo_cargado: true`.
- `GET /historico` → `total=800`, `con_retraso=402`, `sin_retraso=398`.
- `GET /` → sirve la página con las 2 pestañas y todo el markup del panel (filtros,
  contadores, contenedores de histogramas).
- **Agregación auditada** contra los datos reales: filtro `moto`+`lluvia` → **50** entregas
  (**39** con retraso / **11** sin), y en todos los cortes se cumple
  `con_retraso + sin_retraso = total_filtrado`.

---

## Dependencias

Ver [`requirements.txt`](requirements.txt): `fastapi`, `uvicorn[standard]`,
`python-multipart`, `pandas`, `joblib`, `scikit-learn`, `xgboost`.
