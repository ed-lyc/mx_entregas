"""Descubre las apps de serving de los experimentos por convencion.

Convencion: `experiments/<nombre>/serve/app.py` que exponga `app` (FastAPI) y,
idealmente, un endpoint `GET /health`. El nombre del experimento es el de la
carpeta. Los puertos se asignan de forma DETERMINISTA (8001, 8002, ...) segun el
orden alfabetico del nombre, para que sean estables entre arranques.

Agregar un experimento nuevo NO requiere configuracion: basta con que tenga su
`serve/app.py`.
"""
from dataclasses import dataclass
from pathlib import Path

BASE_PORT = 8001
REPO_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = REPO_ROOT / "experiments"


@dataclass
class Experiment:
    name: str
    serve_dir: Path
    port: int

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def discover(experiments_dir: Path = EXPERIMENTS_DIR):
    """Devuelve la lista de experimentos con app de serving, con puerto asignado."""
    encontrados = []
    for serve_app in experiments_dir.glob("*/serve/app.py"):
        nombre = serve_app.parent.parent.name
        encontrados.append((nombre, serve_app.parent))
    encontrados.sort(key=lambda t: t[0])  # orden estable por nombre
    return [
        Experiment(name=nombre, serve_dir=serve_dir, port=BASE_PORT + i)
        for i, (nombre, serve_dir) in enumerate(encontrados)
    ]
