"""Hub transversal: pagina indice + estado de las apps de serving.

Lista los experimentos descubiertos y verifica, DEL LADO DEL SERVIDOR (sin
problemas de CORS), si cada app responde en su puerto. Tambien enlaza el
servidor MLflow central.

Se puede correr solo (para ver el indice) con:
    ./.conda/python.exe -m uvicorn app:app --port 8080   # desde hub/
Pero normalmente se levanta junto con todo el stack via run.py.
"""
import concurrent.futures
import urllib.error
import urllib.request

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from discovery import discover

MLFLOW_URL = "http://127.0.0.1:5001"


def _reachable(url: str, timeout: float = 1.5) -> bool:
    """True si el servidor responde algo (cualquier codigo < 500)."""
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status < 500
    except urllib.error.HTTPError as e:
        return e.code < 500  # responde, aunque sea 4xx -> esta vivo
    except Exception:
        return False


def create_app() -> FastAPI:
    experiments = discover()
    app = FastAPI(title="Hub de experimentos")

    @app.get("/api/status")
    def status():
        # Chequeos en paralelo para que el poll sea rapido
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            checks = {e.name: ex.submit(_reachable, e.url + "/health") for e in experiments}
            mlflow_fut = ex.submit(_reachable, MLFLOW_URL)
            data = [
                {"name": e.name, "port": e.port, "url": e.url, "up": checks[e.name].result()}
                for e in experiments
            ]
            mlflow = {"url": MLFLOW_URL, "up": mlflow_fut.result()}
        return {"experiments": data, "mlflow": mlflow}

    @app.get("/", response_class=HTMLResponse)
    def index():
        return INDEX_HTML

    return app


INDEX_HTML = """<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Hub de experimentos</title>
  <style>
    :root { --bg:#0f172a; --panel:#111c34; --line:#243049; --ink:#e2e8f0; --muted:#94a3b8;
            --brand:#3b82f6; --good:#22c55e; --bad:#ef4444; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
           background:var(--bg); color:var(--ink); min-height:100vh; }
    header { padding:38px 40px 10px; }
    header h1 { margin:0; font-size:28px; }
    header p { margin:6px 0 0; color:var(--muted); }
    .wrap { padding:20px 40px 48px; }
    .section-title { font-size:13px; text-transform:uppercase; letter-spacing:.08em;
                     color:var(--muted); margin:26px 0 12px; }
    .grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(280px,1fr)); gap:18px; }
    .card { background:var(--panel); border:1px solid var(--line); border-radius:14px;
            padding:20px; display:flex; flex-direction:column; gap:10px; text-decoration:none;
            color:inherit; transition:border-color .15s, transform .1s; }
    .card:hover { border-color:var(--brand); transform:translateY(-2px); }
    .card-top { display:flex; align-items:center; justify-content:space-between; }
    .card-name { font-size:19px; font-weight:700; }
    .port { font-size:12px; color:var(--muted); }
    .status { display:flex; align-items:center; gap:8px; font-size:14px; }
    .dot { width:10px; height:10px; border-radius:50%; background:#64748b; }
    .up .dot { background:var(--good); box-shadow:0 0 0 4px rgba(34,197,94,.18); }
    .down .dot { background:var(--bad); }
    .up .status-text { color:var(--good); } .down .status-text { color:var(--bad); }
    .open { margin-top:6px; font-size:14px; color:var(--brand); font-weight:600; }
    .mlflow { border-color:#f59e0b33; }
    .mlflow:hover { border-color:#f59e0b; }
    .foot { margin-top:34px; color:var(--muted); font-size:13px; }
    .refresh { color:var(--muted); font-size:12px; margin-left:8px; }
  </style>
</head>
<body>
  <header>
    <h1>🧪 Hub de experimentos</h1>
    <p>Punto único para abrir las apps de serving y MLflow. <span class="refresh" id="refresh"></span></p>
  </header>
  <div class="wrap">
    <div class="section-title">Experimentos</div>
    <div class="grid" id="experimentos"></div>

    <div class="section-title">Infraestructura</div>
    <div class="grid" id="infra"></div>

    <div class="foot">El estado se actualiza cada 3 s. Si un experimento aparece caído, verifica que su
      servicio esté levantado.</div>
  </div>

  <script>
    function card(item, tipo) {
      const cls = item.up ? 'up' : 'down';
      const extra = tipo === 'mlflow' ? 'mlflow' : '';
      const txt = item.up ? 'en línea' : 'caído';
      return `<a class="card ${cls} ${extra}" href="${item.url}" target="_blank">
        <div class="card-top">
          <span class="card-name">${item.name}</span>
          <span class="port">:${item.port ?? item.url.split(':').pop()}</span>
        </div>
        <div class="status"><span class="dot"></span><span class="status-text">${txt}</span></div>
        <div class="open">Abrir ↗</div>
      </a>`;
    }

    async function refresh() {
      try {
        const r = await fetch('/api/status');
        const d = await r.json();
        document.getElementById('experimentos').innerHTML =
          d.experiments.map(e => card(e, 'exp')).join('') ||
          '<p style="color:#94a3b8">No se encontraron experimentos con serve/app.py</p>';
        document.getElementById('infra').innerHTML =
          card({ name: 'MLflow', url: d.mlflow.url, up: d.mlflow.up }, 'mlflow');
        const now = new Date().toLocaleTimeString();
        document.getElementById('refresh').textContent = 'actualizado ' + now;
      } catch (e) {
        document.getElementById('refresh').textContent = 'sin conexión con el hub';
      }
    }
    refresh();
    setInterval(refresh, 3000);
  </script>
</body>
</html>
"""

app = create_app()
