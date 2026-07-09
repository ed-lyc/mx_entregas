"""Actividad 4 de la prueba — Automatización de alertas de retraso.

Procesa un lote de entregas NUEVAS, calcula la probabilidad de retraso con el
modelo XGBoost entrenado y aplica una regla de negocio:

    probabilidad_retraso >= UMBRAL_ALERTA (0.70)  ->  clasificacion = "ALERTA"

Genera `alertas_entregas.csv` SOLO con los casos críticos (los que disparan
alerta), cada uno con una recomendación accionable (reasignar vehículo,
adelantar salida o priorizar despacho / contactar cliente).

Importante: el umbral de ALERTA (0.70) es una regla de NEGOCIO, independiente
del umbral de clasificación del serving (0.5). Un pedido puede clasificarse como
"se retrasará" (prob >= 0.5) y aun así NO disparar alerta si su probabilidad
está entre 0.5 y 0.70; así el equipo operativo se concentra en lo más crítico.

Uso:
    python generar_alertas.py                          # lote por defecto (entregas_nuevas.csv)
    python generar_alertas.py --lote otro_lote.csv     # otro lote de entregas nuevas
    python generar_alertas.py --umbral 0.60            # ajustar el umbral de alerta
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent
# alertas/ -> ../train/rgboost/model/modelo_xgboost.pkl (el modelo que sirve la API)
DEFAULT_MODEL = BASE_DIR.parent / "train" / "rgboost" / "model" / "modelo_xgboost.pkl"
DEFAULT_LOTE = BASE_DIR / "entregas_nuevas.csv"
DEFAULT_SALIDA = BASE_DIR / "alertas_entregas.csv"
UMBRAL_ALERTA = 0.70  # regla de negocio: >= 0.70 -> ALERTA

# Orden EXACTO de features que espera el booster (idéntico al del serving).
FEATURES = [
    "distancia_km", "hora_dia",
    "vehiculo_tipo_camion", "vehiculo_tipo_furgoneta", "vehiculo_tipo_moto",
    "clima_lluvia", "clima_normal",
]
REQ_COLS = ["distancia_km", "vehiculo_tipo", "hora_dia", "clima"]
VEHICULOS = ["camion", "furgoneta", "moto"]
CLIMAS = ["normal", "lluvia"]


def cargar_modelo(ruta: Path):
    if not ruta.exists():
        raise SystemExit(
            f"[alertas] No se encontró el modelo en {ruta}. "
            f"Entrena primero (train/rgboost/run.py) o corre el pipeline Docker."
        )
    return joblib.load(ruta)


def validar_limpiar(df: pd.DataFrame) -> pd.DataFrame:
    """Misma lógica de validación que el serving: solo procesa filas válidas."""
    faltantes = [c for c in REQ_COLS if c not in df.columns]
    if faltantes:
        raise SystemExit(f"[alertas] Faltan columnas requeridas: {faltantes}. Se necesita {REQ_COLS}.")
    df = df.dropna(how="all").copy()
    df["distancia_km"] = pd.to_numeric(df["distancia_km"], errors="coerce")
    df["hora_dia"] = pd.to_numeric(df["hora_dia"], errors="coerce")
    df["vehiculo_tipo"] = df["vehiculo_tipo"].astype(str).str.strip().str.lower()
    df["clima"] = df["clima"].astype(str).str.strip().str.lower()
    valido = (
        df["distancia_km"].notna()
        & df["hora_dia"].between(0, 23)
        & df["vehiculo_tipo"].isin(VEHICULOS)
        & df["clima"].isin(CLIMAS)
    )
    df_ok = df[valido].reset_index(drop=True)
    if df_ok.empty:
        raise SystemExit("[alertas] El lote no contiene filas válidas.")
    return df_ok


def predecir_proba(modelo, df_ok: pd.DataFrame):
    dummies = pd.get_dummies(df_ok[["vehiculo_tipo", "clima"]], columns=["vehiculo_tipo", "clima"])
    X = pd.concat([df_ok[["distancia_km", "hora_dia"]], dummies], axis=1)
    X = X.reindex(columns=FEATURES, fill_value=0)  # one-hot alineado al booster
    return modelo.predict_proba(X)[:, 1]


def recomendar(fila) -> str:
    """Recomendación accionable simple según por qué es crítica la entrega."""
    if fila["distancia_km"] > 60:
        return "Priorizar despacho y contactar al cliente (ruta larga)."
    if fila["vehiculo_tipo"] == "moto" and fila["distancia_km"] > 40:
        return "Reasignar a furgoneta o camión (moto en ruta larga)."
    if fila["clima"] == "lluvia" and 17 <= int(fila["hora_dia"]) <= 20:
        return "Adelantar la salida fuera de la hora pico con lluvia."
    return "Priorizar despacho y notificar al cliente."


def generar_alertas(lote: Path, modelo_path: Path, salida: Path, umbral: float) -> pd.DataFrame:
    modelo = cargar_modelo(modelo_path)
    df = pd.read_csv(lote)
    df_ok = validar_limpiar(df)

    df_ok["probabilidad_retraso"] = predecir_proba(modelo, df_ok).round(4)
    df_ok["clasificacion"] = df_ok["probabilidad_retraso"].apply(
        lambda p: "ALERTA" if p >= umbral else "OK"
    )

    alertas = df_ok[df_ok["clasificacion"] == "ALERTA"].copy()
    alertas["recomendacion"] = alertas.apply(recomendar, axis=1)
    cols = REQ_COLS + ["probabilidad_retraso", "clasificacion", "recomendacion"]
    alertas = alertas[cols].sort_values("probabilidad_retraso", ascending=False)
    alertas.to_csv(salida, index=False)

    print(f"[alertas] Lote: {len(df_ok)} entregas válidas | umbral ALERTA: {umbral}")
    print(f"[alertas] Casos críticos (ALERTA): {len(alertas)} -> {salida}")
    if not alertas.empty:
        print(alertas.to_string(index=False))
    return alertas


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera alertas de retraso (Actividad 4).")
    parser.add_argument("--lote", type=str, default=str(DEFAULT_LOTE))
    parser.add_argument("--model_path", type=str, default=str(DEFAULT_MODEL))
    parser.add_argument("--salida", type=str, default=str(DEFAULT_SALIDA))
    parser.add_argument("--umbral", type=float, default=UMBRAL_ALERTA)
    args = parser.parse_args()
    generar_alertas(Path(args.lote), Path(args.model_path), Path(args.salida), args.umbral)


if __name__ == "__main__":
    main()
