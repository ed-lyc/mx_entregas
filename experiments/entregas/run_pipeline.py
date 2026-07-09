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
