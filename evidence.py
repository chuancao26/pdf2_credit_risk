"""Registro y empaquetado de una ejecución; no requiere librerías científicas."""

import atexit
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone


def save_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_directory(directory):
    """Actualizar inventario y ZIP, también después de baselines/agentes."""
    directory = Path(directory).resolve()
    if not (directory / "ejecucion.json").is_file():
        raise ValueError("La carpeta no contiene ejecucion.json")
    manifest = {str(p.relative_to(directory)): {"sha256": sha256(p), "bytes": p.stat().st_size}
                for p in sorted(directory.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    save_json(directory / "manifest.json", manifest)
    return shutil.make_archive(str(directory), "zip", root_dir=directory)


class Tee:
    def __init__(self, original, log):
        self.original, self.log = original, log

    def write(self, text):
        self.original.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.original.flush()
        self.log.flush()

    def isatty(self):
        return False


class EvidenceRun:
    def __init__(self, output_dir, source, config):
        self.started = time.perf_counter()
        self.source = Path(source).resolve()
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        self.directory = Path(output_dir).resolve() / run_id
        self.directory.mkdir(parents=True, exist_ok=False)
        self.log = (self.directory / "ejecucion.log").open("w", encoding="utf-8")
        self.stdout, self.stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(sys.stdout, self.log), Tee(sys.stderr, self.log)
        self.metadata = {
            "run_id": run_id, "inicio_utc": datetime.now(timezone.utc).isoformat(),
            "estado": "en_progreso", "configuracion": config,
            "python": sys.version, "plataforma": platform.platform(),
            "comando": sys.argv, "directorio_origen": str(Path.cwd()),
        }
        for name in ("model.py", "evidence.py", "baseline.py", "orquestador_xai.py", "requirements.txt"):
            path = self.source.parent / name
            if path.exists():
                shutil.copy2(path, self.directory / name)
        try:
            self.metadata["git_commit"] = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=self.source.parent, text=True, stderr=subprocess.DEVNULL
            ).strip()
            self.metadata["git_status"] = subprocess.check_output(
                ["git", "status", "--short"], cwd=self.source.parent, text=True
            )
        except (OSError, subprocess.CalledProcessError):
            self.metadata["git_commit"] = None
        packages = sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())
        (self.directory / "entorno_instalado.txt").write_text("\n".join(packages) + "\n", encoding="utf-8")
        self.update()
        self.old_hook = sys.excepthook
        sys.excepthook = self._exception
        atexit.register(self.finish)

    def _exception(self, kind, value, tb):
        self.metadata["estado"] = "fallo"
        self.metadata["error"] = "".join(traceback.format_exception(kind, value, tb))
        self.old_hook(kind, value, tb)

    def update(self, **values):
        self.metadata.update(values)
        save_json(self.directory / "ejecucion.json", self.metadata)

    def complete(self):
        self.update(estado="completado")

    def finish(self):
        if self.log.closed:
            return
        if self.metadata["estado"] == "en_progreso":
            self.metadata["estado"] = "incompleto"
        self.update(fin_utc=datetime.now(timezone.utc).isoformat(),
                    duracion_segundos=time.perf_counter() - self.started)
        sys.stdout, sys.stderr = self.stdout, self.stderr
        sys.excepthook = self.old_hook
        self.log.flush()
        self.log.close()
        archive = package_directory(self.directory)
        print(f"\nEvidencias: {self.directory}\nPaquete descargable: {archive}")
        print("El ZIP también se genera si hay un error de Python. Una desconexión forzada puede impedirlo.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Actualizar ZIP e inventario de una ejecución")
    parser.add_argument("--pack", required=True, type=Path)
    print(package_directory(parser.parse_args().pack))
