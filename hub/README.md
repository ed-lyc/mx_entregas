# Hub de experimentos

Punto único para levantar y abrir todas las apps de serving del workspace, más el
servidor MLflow central. Evita levantar cada servicio a mano.

## Cómo funciona

- **Descubrimiento por convención:** detecta cualquier `experiments/<nombre>/serve/app.py`
  (una app FastAPI que exponga `app`, idealmente con `GET /health`).
- **Puertos estables:** asigna `8001, 8002, ...` en orden alfabético del nombre del
  experimento. Agregar un experimento nuevo no requiere configuración.
- **Hub (página índice):** en `http://127.0.0.1:8080`, muestra una tarjeta por
  experimento con su estado en vivo (en línea / caído) y enlaces, más MLflow.
  El estado se verifica del lado del servidor (sin problemas de CORS).

## Uso

Desde la raíz del repo:

```powershell
# Windows / PowerShell
.\hub\hub.ps1                 # MLflow + todas las apps + hub
.\hub\hub.ps1 --no-mlflow     # sin MLflow
.\hub\hub.ps1 --only entregas # solo un experimento
```

```bash
# Directo con el python del entorno
./.conda/python.exe hub/run.py --hub-port 9000
```

Abre `http://127.0.0.1:8080` y desde ahí entra a cada app. `Ctrl+C` apaga el hub y,
con él, todos los subprocesos que levantó.

## Agregar un experimento al hub

No hay que tocar el hub. Basta con crear `experiments/<nombre>/serve/app.py` que
exponga una app FastAPI `app` (idealmente con `GET /health`). El hub lo detecta y
le asigna puerto automáticamente en el siguiente arranque.
