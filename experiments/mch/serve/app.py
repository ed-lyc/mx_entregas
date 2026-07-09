"""Servidor FastAPI para consumir los modelos RGBoost (uno por tipo de maquina).

Expone:
  - POST /predict          -> prediccion individual (JSON, una fila)
  - POST /predict/batch    -> prediccion masiva (subida de CSV, ruteo por Type)
  - GET  /dashboard/single -> dashboard de prediccion individual
  - GET  /dashboard/batch  -> dashboard de prediccion masiva
  - GET  /health           -> estado y modelos cargados

Los modelos .pkl se cargan al arranque desde ../train/RGBoost/modelos/.

Arranque (desde experiments/mch/serve):
    ../../../.conda/python.exe -m uvicorn app:app --port 8000
"""
import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
# serve/ -> ../train/RGBoost/modelos
DEFAULT_MODELS_DIR = BASE_DIR.parent / "train" / "RGBoost" / "modelos"
MODELS_DIR = Path(os.environ.get("MODELS_DIR", DEFAULT_MODELS_DIR))

SPLIT_COL = "Type"
# Features en el orden que espera el modelo (nombres saneados, ver run.py)
FEATURES = [
    "Air_temperature__K",
    "Process_temperature__K",
    "Rotational_speed__rpm",
    "Torque__Nm",
    "Tool_wear__min",
]
# Campos del JSON individual -> feature del modelo
FIELD_TO_FEATURE = {
    "air_temperature": "Air_temperature__K",
    "process_temperature": "Process_temperature__K",
    "rotational_speed": "Rotational_speed__rpm",
    "torque": "Torque__Nm",
    "tool_wear": "Tool_wear__min",
}


def sanitizar(nombre: str) -> str:
    """Mismo saneo de nombres que usa el entrenamiento (run.py)."""
    for ch in "[]<> ":
        nombre = nombre.replace(ch, "_")
    return nombre.strip("_")


def cargar_modelos(directorio: Path) -> dict:
    """Carga maquina_<T>.pkl -> {tipo: modelo}."""
    modelos = {}
    for pkl in sorted(directorio.glob("maquina_*.pkl")):
        tipo = pkl.stem.replace("maquina_", "")
        modelos[tipo] = joblib.load(pkl)
    return modelos


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = cargar_modelos(MODELS_DIR)
    if not app.state.models:
        print(f"ADVERTENCIA: no se encontraron modelos en {MODELS_DIR}")
    else:
        print(f"Modelos cargados: {sorted(app.state.models)} desde {MODELS_DIR}")
    yield


app = FastAPI(title="RGBoost - Mantenimiento predictivo", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


# --------------------------------------------------------------------------- #
# Esquema de entrada individual
# --------------------------------------------------------------------------- #
class MaquinaInput(BaseModel):
    type: str = Field(..., description="Tipo de maquina (H, L, M)")
    air_temperature: float = Field(..., description="Air temperature [K]")
    process_temperature: float = Field(..., description="Process temperature [K]")
    rotational_speed: float = Field(..., description="Rotational speed [rpm]")
    torque: float = Field(..., description="Torque [Nm]")
    tool_wear: float = Field(..., description="Tool wear [min]")

    model_config = {
        "json_schema_extra": {
            "example": {
                "type": "M",
                "air_temperature": 298.1,
                "process_temperature": 308.6,
                "rotational_speed": 1551,
                "torque": 42.8,
                "tool_wear": 108,
            }
        }
    }


# --------------------------------------------------------------------------- #
# Endpoints de prediccion
# --------------------------------------------------------------------------- #
@app.post("/predict")
def predict(entrada: MaquinaInput, request: Request):
    modelos = request.app.state.models
    tipo = entrada.type.strip().upper()
    if tipo not in modelos:
        raise HTTPException(
            status_code=422,
            detail=f"No hay modelo para el tipo '{tipo}'. Disponibles: {sorted(modelos)}",
        )
    fila = {FIELD_TO_FEATURE[k]: getattr(entrada, k) for k in FIELD_TO_FEATURE}
    X = pd.DataFrame([fila], columns=FEATURES)
    modelo = modelos[tipo]
    proba = float(modelo.predict_proba(X)[0, 1])
    pred = int(proba >= 0.5)
    return {
        "type": tipo,
        "prediccion": pred,
        "fallo": bool(pred),
        "probabilidad": round(proba, 4),
    }


@app.post("/predict/batch")
async def predict_batch(request: Request, file: UploadFile = File(...)):
    modelos = request.app.state.models
    contenido = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contenido))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"No se pudo leer el CSV: {exc}")

    # Saneo de encabezados para casar con los nombres del modelo
    df = df.rename(columns={c: sanitizar(c) for c in df.columns})

    faltantes = [c for c in [SPLIT_COL, *FEATURES] if c not in df.columns]
    if faltantes:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Faltan columnas requeridas: {faltantes}. "
                f"Se necesita '{SPLIT_COL}' y los 5 sensores."
            ),
        )

    df["prediccion"] = pd.NA
    df["probabilidad"] = pd.NA
    tipos_sin_modelo = []

    # Prediccion vectorizada: un predict por grupo de tipo
    for tipo, grupo in df.groupby(SPLIT_COL):
        tipo_norm = str(tipo).strip().upper()
        if tipo_norm not in modelos:
            tipos_sin_modelo.append(str(tipo))
            continue
        modelo = modelos[tipo_norm]
        X = grupo[FEATURES]
        proba = modelo.predict_proba(X)[:, 1]
        df.loc[grupo.index, "probabilidad"] = proba.round(4)
        df.loc[grupo.index, "prediccion"] = (proba >= 0.5).astype(int)

    total = int(len(df))
    fallos = int((df["prediccion"] == 1).sum())
    con_pred = int(df["prediccion"].notna().sum())
    por_tipo = {
        str(t): {
            "total": int(len(g)),
            "fallos": int((g["prediccion"] == 1).sum()),
        }
        for t, g in df.groupby(SPLIT_COL)
    }
    resumen = {
        "total": total,
        "con_prediccion": con_pred,
        "fallos": fallos,
        "tasa_fallo": round(fallos / con_pred, 4) if con_pred else 0.0,
        "por_tipo": por_tipo,
        "sin_modelo": sorted(set(tipos_sin_modelo)),
    }
    # to_json convierte NaN/NA -> null (JSON valido)
    filas = json.loads(df.to_json(orient="records"))
    return {"resumen": resumen, "filas": filas}


# --------------------------------------------------------------------------- #
# Vistas / dashboards
# --------------------------------------------------------------------------- #
@app.get("/health")
def health(request: Request):
    return {"status": "ok", "modelos": sorted(request.app.state.models)}


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/dashboard/single", response_class=HTMLResponse)
def dashboard_single(request: Request):
    tipos = sorted(request.app.state.models)
    return templates.TemplateResponse(request, "single.html", {"tipos": tipos})


@app.get("/dashboard/batch", response_class=HTMLResponse)
def dashboard_batch(request: Request):
    return templates.TemplateResponse(request, "batch.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
