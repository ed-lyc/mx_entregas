"""EDA de maq.csv con Sweetviz.

Genera reportes HTML de análisis exploratorio y los guarda en esta misma
carpeta (etl). Uso:

    pip install pandas sweetviz
    python eda_sweetviz.py
"""
from pathlib import Path

import pandas as pd
import sweetviz as sv

# Rutas relativas al experimento: etl/ -> ../datos/maq.csv, salidas en etl/
ETL_DIR = Path(__file__).resolve().parent
CSV_PATH = ETL_DIR.parent / "datos" / "maq.csv"

TARGET = "Machine failure"

def main() -> None:
    df = pd.read_csv(CSV_PATH)
    print(f"Datos cargados: {df.shape[0]} filas x {df.shape[1]} columnas")

    # Reporte completo del dataset (con target para análisis por clase)
    report = sv.analyze(df, target_feat=TARGET)
    report_path = ETL_DIR / "eda_maq_report.html"
    report.show_html(str(report_path), open_browser=False)
    print(f"Reporte generado: {report_path}")

    # Reporte comparando fallo vs no-fallo (subpoblaciones)
    compare = sv.compare_intra(df, df[TARGET] == 1, ["Fallo", "Sin fallo"], target_feat=TARGET)
    compare_path = ETL_DIR / "eda_maq_fallo_vs_sinfallo.html"
    compare.show_html(str(compare_path), open_browser=False)
    print(f"Reporte comparativo generado: {compare_path}")


if __name__ == "__main__":
    main()
