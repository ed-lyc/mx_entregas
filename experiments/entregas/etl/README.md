# EDA — experimento entregas

Análisis exploratorio de `../datos/entregas_candidatos.csv` (800 filas, 5 columnas)
con Sweetviz. La variable a clasificar es **`retraso`** (1 = la entrega se
retrasó, 0 = a tiempo).

## Cómo generar los reportes

```bash
../../../.conda/python.exe eda_sweetviz.py
```

Genera en esta carpeta:
- `eda_entregas_report.html` — reporte completo (con `retraso` como objetivo).
- `eda_entregas_retraso_vs_atiempo.html` — comparativo retraso vs. a tiempo.

## Hallazgos

- **Base balanceada en la variable a clasificar.** `retraso` está repartida
  ~50/50 (≈49.8% a tiempo / ≈50.2% con retraso), por lo que no hará falta
  aplicar técnicas de balanceo al modelar.

- **Correlación con `distancia_km`.** Es la variable más determinante: las
  entregas **a tiempo se concentran a pocos kilómetros** y las que tienen
  **retraso están más lejos**. La correlación con `retraso` es alta (≈0.76);
  distancia media ≈29 km cuando llega a tiempo vs. ≈72 km cuando se retrasa.

- **Las demás variables parecen tener un peso similar entre sí** y mucho menor
  que la distancia (`hora_dia`, `vehiculo_tipo`, `clima`). Ninguna domina la
  predicción como lo hace `distancia_km`.

- **Calidad de datos: no se imputan nulos ni vacíos.** El dataset no contiene
  valores faltantes en ninguna columna, así que no se aplica ninguna imputación.

## Variables

| Variable | Tipo | Descripción |
|---|---|---|
| `distancia_km` | numérica | Distancia de la entrega en km |
| `vehiculo_tipo` | categórica | camión / furgoneta / moto |
| `hora_dia` | numérica | Hora del día (0–23) |
| `clima` | categórica | normal / lluvia |
| `retraso` | objetivo (0/1) | 1 = retraso, 0 = a tiempo |
