"""Servidor FastAPI del experimento entregas.

Sirve el modelo rgboost (XGBoost, .pkl) para predecir `retraso`. Interfaz con
menu de pestanas en el LATERAL DERECHO; la primera pestana es "Prediccion" y
permite:
  - Prediccion individual: entradas distancia_km, vehiculo_tipo, hora_dia, clima.
  - Prediccion masiva: carga de un CSV con esas columnas.

El modelo se carga al arrancar desde ../train/rgboost/model/modelo_xgboost.pkl.
Expone /health para que el hub de experimentos lo descubra.

Arranque (desde experiments/entregas/serve):
    ../../../.conda/python.exe -m uvicorn app:app --port 8000
"""
import io
import json
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

BASE_DIR = Path(__file__).resolve().parent
# serve/ -> ../train/rgboost/model/modelo_xgboost.pkl
DEFAULT_MODEL = BASE_DIR.parent / "train" / "rgboost" / "model" / "modelo_xgboost.pkl"
# serve/ -> ../datos/entregas_candidatos.csv (historico auditable de entregas)
DEFAULT_DATA = BASE_DIR.parent / "datos" / "entregas_candidatos.csv"

# Orden EXACTO de features que espera el modelo (verificado del booster)
FEATURES = [
    "distancia_km", "hora_dia",
    "vehiculo_tipo_camion", "vehiculo_tipo_furgoneta", "vehiculo_tipo_moto",
    "clima_lluvia", "clima_normal",
]
VEHICULOS = ["camion", "furgoneta", "moto"]
CLIMAS = ["normal", "lluvia"]
UMBRAL = 0.5

# Variables ACCIONABLES para recomendar un camino alterno y evitar la demora.
# La distancia NO se considera (no se puede cambiar). Cada variable con sus
# valores candidatos.
ACCIONABLES = {
    "vehiculo_tipo": VEHICULOS,
    "clima": CLIMAS,
    "hora_dia": list(range(24)),
}
ETIQUETA = {"vehiculo_tipo": "vehículo", "clima": "clima", "hora_dia": "hora"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(DEFAULT_MODEL) if DEFAULT_MODEL.exists() else None
    app.state.orden = list(ACCIONABLES)  # fallback
    app.state.pesos = {}
    if app.state.model is not None:
        app.state.orden, app.state.pesos = _orden_accionables(app.state.model)
        print(f"Modelo rgboost cargado desde {DEFAULT_MODEL}")
        print(f"Orden de variables accionables (por peso): {app.state.orden}")
    else:
        print(f"ADVERTENCIA: no se encontro el modelo en {DEFAULT_MODEL}")

    # Historico auditable: dataset de entregas cargado una sola vez al arrancar.
    app.state.historico = _cargar_historico()
    print(f"Historico cargado: {len(app.state.historico)} entregas desde {DEFAULT_DATA}")
    yield


def _cargar_historico() -> list:
    """Carga el CSV historico como lista de registros para auditoria.

    Devuelve [] si el archivo no existe (el panel avisa que no hay datos). Solo
    se conservan las columnas conocidas y `retraso` se normaliza a int 0/1.
    """
    if not DEFAULT_DATA.exists():
        print(f"ADVERTENCIA: no se encontro el historico en {DEFAULT_DATA}")
        return []
    df = pd.read_csv(DEFAULT_DATA)
    cols = ["distancia_km", "vehiculo_tipo", "hora_dia", "clima", "retraso"]
    df = df[[c for c in cols if c in df.columns]].copy()
    df["vehiculo_tipo"] = df["vehiculo_tipo"].astype(str).str.strip().str.lower()
    df["clima"] = df["clima"].astype(str).str.strip().str.lower()
    df["retraso"] = pd.to_numeric(df["retraso"], errors="coerce").fillna(0).astype(int)
    df["hora_dia"] = pd.to_numeric(df["hora_dia"], errors="coerce")
    df["distancia_km"] = pd.to_numeric(df["distancia_km"], errors="coerce")
    df = df.dropna(subset=["hora_dia", "distancia_km"])
    return json.loads(df.to_json(orient="records"))


app = FastAPI(title="entregas - Prediccion de retraso", lifespan=lifespan)


def _modelo(request: Request):
    m = request.app.state.model
    if m is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible en el servidor.")
    return m


def _construir_X(distancia_km, hora_dia, vehiculo_tipo, clima) -> pd.DataFrame:
    """Fila con one-hot de vehiculo/clima en el orden exacto de FEATURES."""
    fila = {f: 0 for f in FEATURES}
    fila["distancia_km"] = distancia_km
    fila["hora_dia"] = hora_dia
    fila[f"vehiculo_tipo_{vehiculo_tipo}"] = 1
    fila[f"clima_{clima}"] = 1
    return pd.DataFrame([fila], columns=FEATURES)


def _proba(modelo, distancia_km, hora_dia, vehiculo_tipo, clima) -> float:
    X = _construir_X(distancia_km, hora_dia, vehiculo_tipo, clima)
    return float(modelo.predict_proba(X)[0, 1])


def _orden_accionables(modelo):
    """Ordena las variables accionables (sin distancia) por su peso en el modelo.

    Agrega las importancias one-hot de cada variable y las devuelve de mayor a
    menor peso, junto con el diccionario de pesos.
    """
    imp = dict(zip(modelo.get_booster().feature_names, modelo.feature_importances_))
    pesos = {
        "vehiculo_tipo": float(sum(imp.get(f"vehiculo_tipo_{v}", 0) for v in VEHICULOS)),
        "clima": float(sum(imp.get(f"clima_{c}", 0) for c in CLIMAS)),
        "hora_dia": float(imp.get("hora_dia", 0)),
    }
    orden = sorted(pesos, key=lambda k: pesos[k], reverse=True)
    return orden, {k: round(pesos[k], 4) for k in pesos}


def _recomendar(modelo, distancia_km, hora_dia, vehiculo_tipo, clima, orden):
    """Sugiere cambiar UNA variable accionable para evitar la demora.

    Prioriza la variable de MAYOR peso: si el mejor cambio de la variable con más
    peso ya evita la demora, se recomienda esa; si no, se prueba la siguiente por
    peso. Si ninguna evita la demora por si sola, se recomienda el cambio que mas
    reduce la probabilidad (best-effort), avisando que aun hay riesgo.
    """
    actual = {"vehiculo_tipo": vehiculo_tipo, "clima": clima, "hora_dia": int(hora_dia)}
    mejores = {}  # variable -> (mejor_valor, menor_proba)
    for var in orden:
        best_val, best_p = None, None
        for cand in ACCIONABLES[var]:
            if cand == actual[var]:
                continue
            v = dict(actual)
            v[var] = cand
            p = _proba(modelo, distancia_km, v["hora_dia"], v["vehiculo_tipo"], v["clima"])
            if best_p is None or p < best_p:
                best_p, best_val = p, cand
        mejores[var] = (best_val, best_p)

    # 1) variable de mayor peso (orden) cuyo mejor cambio evita la demora
    for var in orden:
        val, p = mejores[var]
        if p is not None and p < UMBRAL:
            return _rec_dict(var, actual[var], val, p, True)

    # 2) ninguna evita la demora sola: el mejor cambio disponible
    var_best = min(mejores, key=lambda v: mejores[v][1] if mejores[v][1] is not None else 1.0)
    val, p = mejores[var_best]
    return _rec_dict(var_best, actual[var_best], val, p, False)


def _rec_dict(var, de, a, p, evita):
    etq = ETIQUETA[var]
    if evita:
        msg = f"Cambia {etq} de '{de}' a '{a}': la entrega llegaría a tiempo (prob. de retraso {p*100:.0f}%)."
    else:
        msg = f"Mejor alternativa: cambia {etq} de '{de}' a '{a}' (baja la prob. de retraso a {p*100:.0f}%, aún con riesgo)."
    return {
        "variable": var,
        "de": de,
        "a": a,
        "probabilidad_estimada": round(float(p), 4),
        "evita_demora": bool(evita),
        "mensaje": msg,
    }


def _agregar_recomendaciones(modelo, out: pd.DataFrame, orden) -> pd.DataFrame:
    """Agrega columnas de recomendacion solo a las filas con retraso previsto."""
    msgs, probs, evita = [], [], []
    for _, r in out.iterrows():
        if int(r["prediccion"]) == 1:
            rec = _recomendar(modelo, r["distancia_km"], r["hora_dia"], r["vehiculo_tipo"], r["clima"], orden)
            msgs.append(rec["mensaje"]); probs.append(rec["probabilidad_estimada"]); evita.append(rec["evita_demora"])
        else:
            msgs.append(""); probs.append(""); evita.append("")
    out = out.copy()
    out["recomendacion"] = msgs
    out["recomendacion_prob"] = probs
    out["recomendacion_evita_demora"] = evita
    return out


class EntregaInput(BaseModel):
    distancia_km: float = Field(..., description="Distancia en km")
    vehiculo_tipo: str = Field(..., description="camion / furgoneta / moto")
    hora_dia: int = Field(..., ge=0, le=23, description="Hora del dia (0-23)")
    clima: str = Field(..., description="normal / lluvia")

    @field_validator("vehiculo_tipo")
    @classmethod
    def _veh(cls, v):
        v = v.strip().lower()
        if v not in VEHICULOS:
            raise ValueError(f"vehiculo_tipo debe ser uno de {VEHICULOS}")
        return v

    @field_validator("clima")
    @classmethod
    def _clima(cls, v):
        v = v.strip().lower()
        if v not in CLIMAS:
            raise ValueError(f"clima debe ser uno de {CLIMAS}")
        return v


def _estimacion(proba: float) -> dict:
    pred = int(proba >= UMBRAL)
    return {
        "prediccion": pred,
        "retraso": bool(pred),
        "estimacion": "Se retrasará" if pred else "Llega a tiempo",
        "probabilidad": round(proba, 4),
    }


@app.post("/predict")
def predict(entrada: EntregaInput, request: Request):
    modelo = _modelo(request)
    proba = _proba(modelo, entrada.distancia_km, entrada.hora_dia, entrada.vehiculo_tipo, entrada.clima)
    est = _estimacion(proba)
    # Si hay riesgo de demora, sugerir un camino alterno (variable de mayor peso)
    recomendacion = None
    if est["retraso"]:
        recomendacion = _recomendar(
            modelo, entrada.distancia_km, entrada.hora_dia,
            entrada.vehiculo_tipo, entrada.clima, request.app.state.orden,
        )
    return {**est, "recomendacion": recomendacion, "entrada": entrada.model_dump()}


REQ_COLS = ["distancia_km", "vehiculo_tipo", "hora_dia", "clima"]


def _validar_limpiar(df: pd.DataFrame):
    """Valida columnas y descarta filas no utilizables.

    Se predice SOLO sobre las filas realmente cargadas y validas: se quitan las
    filas vacias, las que tengan faltantes en las columnas requeridas y las que
    traigan categorias fuera de lo esperado. Devuelve (df_valido, info) donde
    info reporta cuantas filas trae el archivo, cuantas son validas y cuantas se
    descartaron.
    """
    faltantes = [c for c in REQ_COLS if c not in df.columns]
    if faltantes:
        raise HTTPException(
            status_code=400,
            detail=f"Faltan columnas requeridas: {faltantes}. Se necesita {REQ_COLS}.",
        )
    n_total = int(len(df))
    df = df.dropna(how="all").copy()  # descarta filas totalmente vacias
    df["distancia_km"] = pd.to_numeric(df["distancia_km"], errors="coerce")
    df["hora_dia"] = pd.to_numeric(df["hora_dia"], errors="coerce")
    df["vehiculo_tipo"] = df["vehiculo_tipo"].astype(str).str.strip().str.lower()
    df["clima"] = df["clima"].astype(str).str.strip().str.lower()

    valido = (
        df["distancia_km"].notna()
        & df["hora_dia"].notna()
        & df["vehiculo_tipo"].isin(VEHICULOS)
        & df["clima"].isin(CLIMAS)
    )
    df_ok = df[valido].reset_index(drop=True)
    if df_ok.empty:
        raise HTTPException(
            status_code=422,
            detail=("El CSV no contiene filas válidas. Revisa que distancia_km y hora_dia "
                    "sean numéricos y que vehiculo_tipo/clima tengan valores válidos."),
        )
    info = {
        "total_archivo": n_total,
        "validas": int(len(df_ok)),
        "descartadas": n_total - int(len(df_ok)),
    }
    return df_ok, info


def _predecir_df(modelo, df_ok: pd.DataFrame) -> pd.DataFrame:
    """Predice sobre un DataFrame ya validado/limpio."""
    dummies = pd.get_dummies(df_ok[["vehiculo_tipo", "clima"]], columns=["vehiculo_tipo", "clima"])
    X = pd.concat([df_ok[["distancia_km", "hora_dia"]], dummies], axis=1)
    X = X.reindex(columns=FEATURES, fill_value=0)  # one-hot alineado a FEATURES
    proba = modelo.predict_proba(X)[:, 1]
    out = df_ok.copy()
    out["probabilidad"] = proba.round(4)
    out["prediccion"] = (proba >= UMBRAL).astype(int)
    out["estimacion"] = out["prediccion"].map({1: "Se retrasará", 0: "Llega a tiempo"})
    return out


@app.post("/predict/batch")
async def predict_batch(request: Request, file: UploadFile = File(...)):
    modelo = _modelo(request)
    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"No se pudo leer el CSV: {exc}")
    df_ok, info = _validar_limpiar(df)
    out = _predecir_df(modelo, df_ok)
    out = _agregar_recomendaciones(modelo, out, request.app.state.orden)
    total = int(len(out))
    retrasos = int((out["prediccion"] == 1).sum())
    resumen = {
        **info,  # total_archivo, validas, descartadas
        "total": total,
        "retrasos": retrasos,
        "a_tiempo": total - retrasos,
        "tasa_retraso": round(retrasos / total, 4) if total else 0.0,
    }
    return {"resumen": resumen, "filas": json.loads(out.to_json(orient="records"))}


@app.post("/predict/batch/csv")
async def predict_batch_csv(request: Request, file: UploadFile = File(...)):
    modelo = _modelo(request)
    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"No se pudo leer el CSV: {exc}")
    df_ok, _ = _validar_limpiar(df)
    out = _predecir_df(modelo, df_ok)
    out = _agregar_recomendaciones(modelo, out, request.app.state.orden)
    buffer = io.StringIO()
    out.to_csv(buffer, index=False)
    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=predicciones_entregas.csv"},
    )


@app.get("/historico")
def historico(request: Request):
    """Historico auditable de entregas para el panel de datos.

    Entrega todos los registros; el filtrado por vehiculo/hora/clima/distancia y
    el calculo de histogramas se hace en el navegador (son pocos registros).
    """
    registros = getattr(request.app.state, "historico", [])
    total = len(registros)
    return {
        "total": total,
        "con_retraso": sum(1 for r in registros if r.get("retraso") == 1),
        "sin_retraso": sum(1 for r in registros if r.get("retraso") != 1),
        "vehiculos": VEHICULOS,
        "climas": CLIMAS,
        "registros": registros,
    }


@app.get("/health")
def health(request: Request):
    m = request.app.state.model
    return {
        "status": "ok" if m is not None else "sin_modelo",
        "modelo_cargado": m is not None,
        "orden_accionables": getattr(request.app.state, "orden", []),
        "pesos_accionables": getattr(request.app.state, "pesos", {}),
    }


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_HTML


INDEX_HTML = """<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>entregas - Predicción de retraso</title>
  <style>
    :root { --bg:#f4f6fb; --panel:#fff; --ink:#1f2937; --muted:#6b7280; --line:#e5e7eb;
            --brand:#ea580c; --brand-ink:#c2410c; --good:#16a34a; --bad:#dc2626;
            --shadow:0 1px 3px rgba(0,0,0,.08); }
    * { box-sizing:border-box; }
    body { margin:0; font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
           color:var(--ink); background:var(--bg); }
    .layout { display:flex; min-height:100vh; align-items:stretch; }
    /* contenido a la izquierda, menu de pestañas al lateral DERECHO */
    .content { flex:1 1 auto; min-width:0; padding:28px 34px; order:1; }
    /* el contenido interno se centra y limita su ancho para que siga legible en
       pantallas anchas, sin dejar hueco entre el contenido y la barra lateral */
    .content-inner { max-width:1100px; margin:0 auto; }
    .sidebar { width:250px; flex-shrink:0; background:#0f172a; color:#cbd5e1; padding:22px 16px;
               display:flex; flex-direction:column; order:2; }
    .brand { margin-bottom:24px; }
    .brand-title { font-size:19px; font-weight:700; color:#fff; }
    .brand-sub { font-size:12px; color:#94a3b8; margin-top:2px; }
    .nav-item { display:flex; align-items:center; gap:10px; padding:11px 14px; border-radius:10px;
                color:#cbd5e1; text-decoration:none; font-size:15px; cursor:pointer; border:none;
                background:none; width:100%; text-align:left; }
    .nav-item.active { background:var(--brand); color:#fff; font-weight:600; }
    .sidebar-foot { margin-top:auto; display:flex; align-items:center; gap:8px; font-size:13px; color:#94a3b8; }
    .dot { width:9px; height:9px; border-radius:50%; background:#64748b; }
    .dot.ok { background:var(--good); } .dot.bad { background:var(--bad); }
    h1 { margin:0; font-size:26px; } .subtitle { color:var(--muted); margin:4px 0 22px; }
    .grid-2 { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:22px; }
    @media (max-width:900px){ .grid-2{grid-template-columns:1fr;} }
    /* en pantallas angostas la barra lateral pasa arriba y el layout se apila */
    @media (max-width:720px){
      .layout { flex-direction:column; }
      .content { order:2; padding:22px 18px; }
      .sidebar { order:1; width:100%; flex-direction:row; flex-wrap:wrap; align-items:center; gap:12px; padding:14px 18px; }
      .brand { margin-bottom:0; }
      .sidebar nav { display:flex; gap:8px; }
      .nav-item { width:auto; }
      .sidebar-foot { margin-top:0; margin-left:auto; }
    }
    .card { background:var(--panel); border:1px solid var(--line); border-radius:14px;
            padding:20px 22px; box-shadow:var(--shadow); margin-bottom:22px; }
    .card h2 { margin:0 0 4px; font-size:18px; }
    .muted { color:var(--muted); font-size:14px; }
    .form { display:flex; flex-direction:column; gap:12px; margin-top:12px; }
    .form label { display:flex; flex-direction:column; gap:5px; font-size:13px; color:var(--muted); }
    .form input, .form select { padding:9px 11px; border:1px solid var(--line); border-radius:9px;
                                 font-size:15px; background:#fff; }
    .btn { align-self:flex-start; cursor:pointer; background:var(--brand); color:#fff; border:none;
           padding:10px 18px; border-radius:9px; font-size:15px; font-weight:600; }
    .btn:hover { background:var(--brand-ink); }
    .btn-ghost { background:#fff; color:var(--brand); border:1px solid var(--brand); }
    .result { margin-top:16px; padding:16px; border-radius:11px; background:#f8fafc; border:1px solid var(--line); }
    .verdict { font-size:18px; font-weight:700; margin-bottom:10px; }
    .verdict.bad { color:var(--bad); } .verdict.good { color:var(--good); }
    .metrics { display:flex; gap:26px; flex-wrap:wrap; }
    .metrics .k { display:block; font-size:12px; color:var(--muted); } .metrics .v { font-size:20px; font-weight:700; }
    .table-wrap { overflow-x:auto; margin-top:10px; }
    table { border-collapse:collapse; width:100%; font-size:13px; }
    th,td { padding:8px 10px; text-align:left; border-bottom:1px solid var(--line); white-space:nowrap; }
    th { background:#f8fafc; color:var(--muted); }
    tr.row-bad { background:#fef2f2; }
    .alert { margin-top:14px; padding:12px 16px; border-radius:10px; background:#fef2f2;
             border:1px solid #fecaca; color:#991b1b; font-size:14px; }
    .reco { margin-top:14px; padding:12px 14px; border-radius:10px; font-size:14px; }
    .reco.ok { background:#f0fdf4; border:1px solid #bbf7d0; color:#166534; }
    .reco.warn { background:#fffbeb; border:1px solid #fde68a; color:#854d0e; }
    .reco-title { font-weight:700; margin-bottom:4px; }
    /* --- Panel de historico --- */
    .filters { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; align-items:end; }
    .filters label { display:flex; flex-direction:column; gap:5px; font-size:13px; color:var(--muted); }
    .filters input, .filters select { padding:8px 10px; border:1px solid var(--line); border-radius:9px;
                                       font-size:14px; background:#fff; }
    .filters .range { display:flex; gap:6px; }
    .filters .range input { width:100%; }
    .filters-actions { display:flex; gap:10px; margin-top:14px; flex-wrap:wrap; }
    .cuenta-badge { display:inline-block; padding:4px 10px; border-radius:999px; font-size:13px;
                    font-weight:600; background:#eef2ff; color:#3730a3; }
    .col-head { display:flex; align-items:center; justify-content:space-between; gap:10px; margin-bottom:4px; }
    .col-head .big { font-size:30px; font-weight:800; line-height:1; }
    .card.retraso { border-top:3px solid var(--bad); }
    .card.atiempo { border-top:3px solid var(--good); }
    .hist { margin-top:16px; }
    .hist h3 { margin:0 0 8px; font-size:14px; color:var(--muted); font-weight:600; }
    .bar-row { display:grid; grid-template-columns:78px 1fr 44px; align-items:center; gap:8px; margin-bottom:6px; }
    .bar-row .lbl { font-size:12px; color:var(--ink); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    .bar-track { background:#f1f5f9; border-radius:6px; height:16px; overflow:hidden; }
    .bar-fill { display:block; height:100%; border-radius:6px; }
    .card.retraso .bar-fill { background:var(--bad); }
    .card.atiempo .bar-fill { background:var(--good); }
    .bar-row .val { font-size:12px; color:var(--muted); text-align:right; }
    .empty { color:var(--muted); font-size:14px; padding:8px 0; }
    .hidden { display:none; }
  </style>
</head>
<body>
  <div class="layout">
    <main class="content">
     <div class="content-inner">
      <section id="tab-prediccion" class="tab">
      <header><h1>Predicción</h1>
        <p class="subtitle">Modelo rgboost (XGBoost). Estima si una entrega se retrasará.</p></header>
      <div class="grid-2">
        <section class="card">
          <h2>Individual</h2>
          <p class="muted">Ingresa los datos de una entrega.</p>
          <form id="form-single" class="form">
            <label>distancia_km <input type="number" step="any" name="distancia_km" value="45" required></label>
            <label>vehiculo_tipo
              <select name="vehiculo_tipo">
                <option value="camion">camion</option>
                <option value="furgoneta">furgoneta</option>
                <option value="moto">moto</option>
              </select></label>
            <label>hora_dia <input type="number" name="hora_dia" min="0" max="23" value="15" required></label>
            <label>clima
              <select name="clima"><option value="normal">normal</option><option value="lluvia">lluvia</option></select></label>
            <button class="btn" type="submit">Predecir</button>
          </form>
          <div id="single-result" class="result hidden"></div>
        </section>

        <section class="card">
          <h2>Masiva (CSV)</h2>
          <p class="muted">Sube un CSV con columnas
            <code>distancia_km, vehiculo_tipo, hora_dia, clima</code>.</p>
          <form id="form-batch" class="form">
            <input type="file" name="file" accept=".csv" required>
            <button class="btn" type="submit">Predecir lote</button>
            <button type="button" id="btn-dl" class="btn btn-ghost hidden">Descargar CSV</button>
          </form>
          <div id="batch-summary" class="result hidden"></div>
          <div id="batch-table" class="table-wrap"></div>
        </section>
      </div>
      <div id="alert" class="alert hidden"></div>
      </section>

      <section id="tab-historico" class="tab hidden">
        <header><h1>Histórico de datos</h1>
          <p class="subtitle">Total de entregas registradas, accesible para auditoría.
            Filtra por vehículo, hora, clima o distancia; los histogramas se recalculan.</p></header>

        <section class="card">
          <h2>Búsqueda / filtros</h2>
          <div class="filters">
            <label>vehiculo_tipo
              <select id="f-veh"><option value="">todos</option>
                <option value="camion">camion</option>
                <option value="furgoneta">furgoneta</option>
                <option value="moto">moto</option></select></label>
            <label>clima
              <select id="f-clima"><option value="">todos</option>
                <option value="normal">normal</option>
                <option value="lluvia">lluvia</option></select></label>
            <label>hora_dia (min–max)
              <span class="range"><input id="f-hmin" type="number" min="0" max="23" placeholder="0">
                <input id="f-hmax" type="number" min="0" max="23" placeholder="23"></span></label>
            <label>distancia_km (min–max)
              <span class="range"><input id="f-dmin" type="number" step="any" placeholder="0">
                <input id="f-dmax" type="number" step="any" placeholder="∞"></span></label>
          </div>
          <div class="filters-actions">
            <button id="btn-filtrar" class="btn" type="button">Aplicar</button>
            <button id="btn-limpiar" class="btn btn-ghost" type="button">Limpiar</button>
            <span id="hist-cuenta" class="cuenta-badge">–</span>
          </div>
        </section>

        <div class="grid-2">
          <section class="card retraso">
            <div class="col-head"><h2>⚠️ Entregas con retraso</h2>
              <span id="c-retraso" class="big">0</span></div>
            <p class="muted">Distribución de las entregas retrasadas del subconjunto filtrado.</p>
            <div class="hist"><h3>Por tipo de vehículo</h3><div id="h-veh-1"></div></div>
            <div class="hist"><h3>Por hora del día</h3><div id="h-hora-1"></div></div>
            <div class="hist"><h3>Por clima</h3><div id="h-clima-1"></div></div>
          </section>
          <section class="card atiempo">
            <div class="col-head"><h2>✅ Entregas sin retraso</h2>
              <span id="c-atiempo" class="big">0</span></div>
            <p class="muted">Distribución de las entregas a tiempo del subconjunto filtrado.</p>
            <div class="hist"><h3>Por tipo de vehículo</h3><div id="h-veh-0"></div></div>
            <div class="hist"><h3>Por hora del día</h3><div id="h-hora-0"></div></div>
            <div class="hist"><h3>Por clima</h3><div id="h-clima-0"></div></div>
          </section>
        </div>
        <div id="hist-alert" class="alert hidden"></div>
      </section>
     </div>
    </main>

    <aside class="sidebar">
      <div class="brand"><div class="brand-title">📦 entregas</div>
        <div class="brand-sub">Predicción de retraso</div></div>
      <nav>
        <button class="nav-item active" data-tab="prediccion">🔮 Predicción</button>
        <button class="nav-item" data-tab="historico">📊 Histórico</button>
      </nav>
      <div class="sidebar-foot"><span id="hdot" class="dot"></span><span id="htxt">verificando…</span></div>
    </aside>
  </div>

  <script>
    fetch('/health').then(r=>r.json()).then(h=>{
      document.getElementById('hdot').className = 'dot ' + (h.modelo_cargado?'ok':'bad');
      document.getElementById('htxt').textContent = h.modelo_cargado?'modelo cargado':'sin modelo';
    }).catch(()=>{document.getElementById('htxt').textContent='sin conexión';});

    const alertBox = document.getElementById('alert');
    const showAlert = m => { alertBox.textContent = m; alertBox.classList.remove('hidden'); };
    const clearAlert = () => alertBox.classList.add('hidden');

    document.getElementById('form-single').addEventListener('submit', async e => {
      e.preventDefault(); clearAlert();
      const fd = new FormData(e.target);
      const payload = { distancia_km: parseFloat(fd.get('distancia_km')),
        vehiculo_tipo: fd.get('vehiculo_tipo'), hora_dia: parseInt(fd.get('hora_dia')),
        clima: fd.get('clima') };
      const res = await fetch('/predict', { method:'POST',
        headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload) });
      const d = await res.json();
      if (!res.ok) { showAlert(JSON.stringify(d.detail)); return; }
      const box = document.getElementById('single-result'); box.className='result';
      let rec = '';
      if (d.recomendacion) {
        const r = d.recomendacion;
        rec = `<div class="reco ${r.evita_demora?'ok':'warn'}">
          <div class="reco-title">🛈 Camino alterno para evitar la demora</div>
          <div>${r.mensaje}</div></div>`;
      }
      box.innerHTML = `<div class="verdict ${d.retraso?'bad':'good'}">${d.retraso?'⚠️ '+d.estimacion:'✅ '+d.estimacion}</div>
        <div class="metrics"><div><span class="k">Probabilidad de retraso</span>
        <span class="v">${(d.probabilidad*100).toFixed(1)}%</span></div></div>${rec}`;
    });

    let lastFile = null;
    document.getElementById('form-batch').addEventListener('submit', async e => {
      e.preventDefault(); clearAlert();
      lastFile = e.target.querySelector('input[type=file]').files[0];
      const fd = new FormData(); fd.append('file', lastFile);
      const res = await fetch('/predict/batch', { method:'POST', body:fd });
      const d = await res.json();
      if (!res.ok) { showAlert(JSON.stringify(d.detail)); return; }
      const r = d.resumen, s = document.getElementById('batch-summary'); s.className='result';
      const aviso = r.descartadas > 0
        ? `<p class="muted">Se predijo sobre <b>${r.validas}</b> filas válidas de ${r.total_archivo} en el archivo (${r.descartadas} descartadas por estar vacías o con datos inválidos).</p>`
        : `<p class="muted">Se predijo sobre las <b>${r.validas}</b> filas cargadas.</p>`;
      s.innerHTML = `<div class="metrics">
        <div><span class="k">Válidas</span><span class="v">${r.total}</span></div>
        <div><span class="k">Retrasos</span><span class="v">${r.retrasos}</span></div>
        <div><span class="k">A tiempo</span><span class="v">${r.a_tiempo}</span></div>
        <div><span class="k">Tasa retraso</span><span class="v">${(r.tasa_retraso*100).toFixed(1)}%</span></div></div>${aviso}`;
      const filas = d.filas.slice(0,200), cols = Object.keys(filas[0]||{});
      let html = '<table><thead><tr>'+cols.map(c=>`<th>${c}</th>`).join('')+'</tr></thead><tbody>';
      for (const f of filas) html += `<tr class="${f.prediccion===1?'row-bad':''}">`+cols.map(c=>`<td>${f[c]??''}</td>`).join('')+'</tr>';
      html += '</tbody></table>';
      if (d.filas.length>200) html += `<p class="muted">Mostrando 200 de ${d.filas.length}.</p>`;
      document.getElementById('batch-table').innerHTML = html;
      document.getElementById('btn-dl').classList.remove('hidden');
    });

    document.getElementById('btn-dl').addEventListener('click', async () => {
      if (!lastFile) return;
      const fd = new FormData(); fd.append('file', lastFile);
      const res = await fetch('/predict/batch/csv', { method:'POST', body:fd });
      const url = URL.createObjectURL(await res.blob());
      const a = document.createElement('a'); a.href=url; a.download='predicciones_entregas.csv'; a.click();
      URL.revokeObjectURL(url);
    });

    /* ===== Panel Histórico de datos ===== */
    let HIST = null;  // registros cargados una sola vez desde /historico
    const VEHS = ['camion','furgoneta','moto'];
    const CLIMAS_H = ['normal','lluvia'];
    // Buckets de 3 horas para el histograma por hora del día
    const HORAS = [[0,2],[3,5],[6,8],[9,11],[12,14],[15,17],[18,20],[21,23]];
    const histAlert = document.getElementById('hist-alert');

    async function cargarHistorico() {
      if (HIST) return HIST;
      const res = await fetch('/historico');
      if (!res.ok) throw new Error('historico');
      const d = await res.json();
      HIST = d.registros || [];
      return HIST;
    }

    function leerFiltros() {
      const num = v => (v === '' || v == null) ? null : parseFloat(v);
      return {
        veh: document.getElementById('f-veh').value,
        clima: document.getElementById('f-clima').value,
        hmin: num(document.getElementById('f-hmin').value),
        hmax: num(document.getElementById('f-hmax').value),
        dmin: num(document.getElementById('f-dmin').value),
        dmax: num(document.getElementById('f-dmax').value),
      };
    }

    function pasaFiltro(r, f) {
      if (f.veh && r.vehiculo_tipo !== f.veh) return false;
      if (f.clima && r.clima !== f.clima) return false;
      if (f.hmin != null && r.hora_dia < f.hmin) return false;
      if (f.hmax != null && r.hora_dia > f.hmax) return false;
      if (f.dmin != null && r.distancia_km < f.dmin) return false;
      if (f.dmax != null && r.distancia_km > f.dmax) return false;
      return true;
    }

    function contarCat(rows, key, cats) {
      const m = Object.fromEntries(cats.map(c => [c, 0]));
      for (const r of rows) if (r[key] in m) m[r[key]]++;
      return cats.map(c => ({ lbl: c, val: m[c] }));
    }
    function contarHora(rows) {
      return HORAS.map(([a, b]) => ({
        lbl: `${a}-${b}h`,
        val: rows.filter(r => r.hora_dia >= a && r.hora_dia <= b).length,
      }));
    }

    // dibuja barras CSS; `max` (compartido entre ambas columnas) las hace comparables
    function barras(datos, max) {
      if (!datos.some(d => d.val > 0)) return '<div class="empty">Sin datos en este corte.</div>';
      const m = max || Math.max(1, ...datos.map(d => d.val));
      // piso de 3% para que un conteo bajo (pero >0) siga siendo visible
      const w = v => v > 0 ? Math.max(3, v / m * 100).toFixed(1) : 0;
      return datos.map(d => `<div class="bar-row"><span class="lbl">${d.lbl}</span>
        <span class="bar-track"><span class="bar-fill" style="width:${w(d.val)}%"></span></span>
        <span class="val">${d.val}</span></div>`).join('');
    }

    function pintarDim(con, sin, key, cats, id1, id0) {
      const dc = cats ? contarCat(con, key, cats) : contarHora(con);
      const ds = cats ? contarCat(sin, key, cats) : contarHora(sin);
      const max = Math.max(1, ...dc.concat(ds).map(d => d.val));
      document.getElementById(id1).innerHTML = barras(dc, max);
      document.getElementById(id0).innerHTML = barras(ds, max);
    }

    function renderHistorico() {
      if (!HIST) return;
      const f = leerFiltros();
      const rows = HIST.filter(r => pasaFiltro(r, f));
      const con = rows.filter(r => r.retraso === 1);
      const sin = rows.filter(r => r.retraso !== 1);
      document.getElementById('hist-cuenta').textContent = `${rows.length} de ${HIST.length} entregas`;
      document.getElementById('c-retraso').textContent = con.length;
      document.getElementById('c-atiempo').textContent = sin.length;
      pintarDim(con, sin, 'vehiculo_tipo', VEHS, 'h-veh-1', 'h-veh-0');
      pintarDim(con, sin, null, null, 'h-hora-1', 'h-hora-0');
      pintarDim(con, sin, 'clima', CLIMAS_H, 'h-clima-1', 'h-clima-0');
    }

    // Cambio de pestañas (lateral derecho). El histórico se carga al abrirlo.
    const navItems = document.querySelectorAll('.nav-item');
    navItems.forEach(btn => btn.addEventListener('click', async () => {
      navItems.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const tab = btn.dataset.tab;
      document.getElementById('tab-prediccion').classList.toggle('hidden', tab !== 'prediccion');
      document.getElementById('tab-historico').classList.toggle('hidden', tab !== 'historico');
      if (tab === 'historico') {
        try {
          await cargarHistorico();
          if (HIST.length === 0) {
            histAlert.textContent = 'No hay datos históricos disponibles en el servidor.';
            histAlert.classList.remove('hidden');
          } else {
            histAlert.classList.add('hidden');
            renderHistorico();
          }
        } catch (e) {
          histAlert.textContent = 'No se pudo cargar el histórico de datos.';
          histAlert.classList.remove('hidden');
        }
      }
    }));

    document.getElementById('btn-filtrar').addEventListener('click', renderHistorico);
    document.getElementById('btn-limpiar').addEventListener('click', () => {
      ['f-veh', 'f-clima', 'f-hmin', 'f-hmax', 'f-dmin', 'f-dmax']
        .forEach(id => document.getElementById(id).value = '');
      renderHistorico();
    });
  </script>
</body>
</html>
"""
