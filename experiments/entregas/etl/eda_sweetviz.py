"""EDA de entregas_candidatos.csv con Sweetviz (experimento entregas).

Dataset de entregas (800 filas, 5 columnas): distancia_km, vehiculo_tipo,
hora_dia, clima y `retraso` (1 = la entrega se retraso, 0 = a tiempo). La clase
esta balanceada (~50/50).

Genera los reportes HTML en esta misma carpeta (etl).

Uso:
    pip install pandas sweetviz
    python eda_sweetviz.py
"""
from pathlib import Path

import pandas as pd
import sweetviz as sv

# Rutas relativas: etl/ -> ../datos/entregas_candidatos.csv, salidas en etl/
ETL_DIR = Path(__file__).resolve().parent
CSV_PATH = ETL_DIR.parent / "datos" / "entregas_candidatos.csv"

TARGET = "retraso"  # 1 = retraso, 0 = a tiempo


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    print(f"Datos cargados: {df.shape[0]} filas x {df.shape[1]} columnas")

    # Reporte completo del dataset (con target para analisis por clase)
    report = sv.analyze(df, target_feat=TARGET)
    report_path = ETL_DIR / "eda_entregas_report.html"
    report.show_html(str(report_path), open_browser=False)
    print(f"Reporte generado: {report_path}")

    # Reporte comparando entregas retrasadas vs. a tiempo
    compare = sv.compare_intra(df, df[TARGET] == 1, ["Retraso", "A tiempo"], target_feat=TARGET)
    compare_path = ETL_DIR / "eda_entregas_retraso_vs_atiempo.html"
    compare.show_html(str(compare_path), open_browser=False)
    print(f"Reporte comparativo generado: {compare_path}")


if __name__ == "__main__":
    main()
