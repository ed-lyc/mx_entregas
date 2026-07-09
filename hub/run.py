"""Levanta TODO el stack de una sola vez: MLflow + apps de experimentos + hub.

Descubre los experimentos por convencion (ver discovery.py), levanta cada app en
su puerto como un proceso uvicorn aislado, opcionalmente arranca el servidor
MLflow central (docker compose) y sirve el hub (pagina indice) al frente.

Uso (desde la raiz del repo):
    ./.conda/python.exe hub/run.py                  # MLflow + todas las apps + hub
    ./.conda/python.exe hub/run.py --no-mlflow      # sin MLflow
    ./.conda/python.exe hub/run.py --only m1        # solo un experimento
    ./.conda/python.exe hub/run.py --hub-port 9000  # hub en otro puerto

Ctrl+C para apagar el hub y, con el, todos los subprocesos que se levantaron.
"""
import argparse
import socket
import subprocess
import sys

import uvicorn

from discovery import REPO_ROOT, discover

MLFLOW_DIR = REPO_ROOT / "mlflow-server"
HUB_PORT_DEFAULT = 8090


def _puerto_disponible(port: int) -> bool:
    """True si se puede enlazar 127.0.0.1:port ahora mismo."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def resolver_puerto_hub(preferido: int) -> int:
    """Usa el puerto preferido si está libre; si no, cae a uno libre del SO."""
    if _puerto_disponible(preferido):
        return preferido
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))  # 0 -> el SO asigna un puerto libre
        libre = s.getsockname()[1]
    print(f"  [aviso] el puerto {preferido} está ocupado; usando {libre} para el hub.")
    return libre


def lanzar_experimentos(experiments):
    """Arranca cada app de experimento como proceso uvicorn en su puerto."""
    procs = []
    for e in experiments:
        cmd = [sys.executable, "-m", "uvicorn", "app:app", "--port", str(e.port)]
        # cwd = serve/ para que la app resuelva sus imports/plantillas/estaticos
        p = subprocess.Popen(cmd, cwd=str(e.serve_dir))
        procs.append(p)
        print(f"  {e.name:<14} -> {e.url}")
    return procs


def lanzar_mlflow():
    """Levanta el servidor MLflow central (idempotente). Ignora si no hay Docker."""
    try:
        subprocess.run(
            ["docker", "compose", "up", "-d"],
            cwd=str(MLFLOW_DIR),
            check=True,
            capture_output=True,
        )
        print("  mlflow         -> http://127.0.0.1:5001")
    except FileNotFoundError:
        print("  [aviso] Docker no está disponible; levanta MLflow aparte si lo necesitas.")
    except subprocess.CalledProcessError as exc:
        detalle = (exc.stderr or b"").decode(errors="replace").strip().splitlines()[-1:] or [""]
        print(f"  [aviso] no se pudo levantar MLflow: {detalle[0]}")


def main():
    parser = argparse.ArgumentParser(description="Levanta el stack de experimentos + hub.")
    parser.add_argument("--no-mlflow", action="store_true", help="No arrancar MLflow.")
    parser.add_argument("--only", nargs="+", metavar="EXP", help="Levantar solo estos experimentos.")
    parser.add_argument("--hub-port", type=int, default=HUB_PORT_DEFAULT, help="Puerto del hub.")
    args = parser.parse_args()

    experiments = discover()
    if args.only:
        pedidos = set(args.only)
        experiments = [e for e in experiments if e.name in pedidos]
        desconocidos = pedidos - {e.name for e in experiments}
        if desconocidos:
            print(f"[aviso] experimentos no encontrados: {sorted(desconocidos)}")

    if not experiments:
        print("No se encontraron experimentos con serve/app.py. Nada que levantar.")

    hub_port = resolver_puerto_hub(args.hub_port)

    print("\nLevantando servicios:")
    if not args.no_mlflow:
        lanzar_mlflow()
    procs = lanzar_experimentos(experiments)

    print(f"\n  hub            -> http://127.0.0.1:{hub_port}   (abre este)\n")

    # El hub corre en primer plano; al cerrarlo (Ctrl+C) apagamos los subprocesos.
    from app import app as hub_app

    config = uvicorn.Config(hub_app, host="127.0.0.1", port=hub_port, log_level="warning")
    server = uvicorn.Server(config)
    try:
        server.run()
    finally:
        print("\nApagando subprocesos...")
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
