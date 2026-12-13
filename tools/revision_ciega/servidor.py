"""Sirve la ficha de revisión ciega y guarda cada etiqueta en una copia local."""

import argparse
from copy import deepcopy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from threading import Lock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credit_xai.generation.deepseek_profile import read_json
from credit_xai.generation.profile_protocol import PROFILE_ERROR_TYPES, strict_json
from credit_xai.profile_cross.audit import save
from credit_xai.profile_cross.protocol import json_bytes

SCHEMA = "profile-867-blind-review/1"
ERRORS = tuple(kind for kind in PROFILE_ERROR_TYPES if kind != "None")
DEFAULT_INPUT = ROOT / "experiments/runs/profile_867_review.json"
PAGE_FILES = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/estilo.css": ("estilo.css", "text/css"),
}
NO_ERROR_NOTE = "El CoT y la narrativa concuerdan con la evidencia original."


class Review:
    def __init__(self, source, output):
        self.source = source.resolve()
        self.output = output.resolve()
        self.lock = Lock()
        if self.source == self.output or (self.output.exists() and self.source.samefile(self.output)):
            raise ValueError("La ficha original y la copia de trabajo deben ser archivos distintos.")
        self.original = read_json(self.source)
        if self.original["schema"] != SCHEMA or not self.original["cases"]:
            raise ValueError("Selecciona una ficha válida de revisión ciega del perfil 867.")
        self.load()

    def load(self):
        if not self.output.exists():
            return deepcopy(self.original)
        packet = read_json(self.output)
        if (packet["schema"] != SCHEMA or packet["evidence"] != self.original["evidence"]
                or packet["cases"].keys() != self.original["cases"].keys()):
            raise ValueError("La copia de trabajo corresponde a otra ficha.")
        for case_id, original in self.original["cases"].items():
            entry = packet["cases"][case_id]
            if any(entry[key] != original[key] for key in ("cot", "narrative")):
                raise ValueError(f"El texto del caso {case_id} difiere de la ficha original.")
        return packet

    def submit(self, request):
        packet = self.load()
        if not isinstance(request, dict) or set(request) != {"id", "action", "error_type", "notes"}:
            raise ValueError("El envío tiene un formato inválido.")
        case_id = request["id"]
        if not isinstance(case_id, str) or case_id not in packet["cases"]:
            raise ValueError("El caso no existe en esta ficha.")
        action = request["action"]
        notes = request["notes"]
        if not isinstance(notes, str):
            raise ValueError("La nota debe ser texto.")
        notes = notes.strip()
        if action == "clean":
            label = {"error_type": "None", "notes": NO_ERROR_NOTE, "needs_discussion": False}
        elif action == "doubt":
            if not notes:
                raise ValueError("Escribe una nota breve sobre la duda.")
            label = {"error_type": None, "notes": notes, "needs_discussion": True}
        elif action == "error":
            kind = request["error_type"]
            if kind not in ERRORS or not notes:
                raise ValueError("Selecciona un error y escribe una nota breve.")
            label = {"error_type": kind, "notes": notes, "needs_discussion": False}
        else:
            raise ValueError("La acción no es válida.")
        packet["cases"][case_id].update(label)
        save(self.output, packet)
        return packet["cases"][case_id]


class ReviewHandler(BaseHTTPRequestHandler):
    def send_bytes(self, status, body, media_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", f"{media_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, payload):
        self.send_bytes(status, json_bytes(payload))

    def do_GET(self):
        if self.path in PAGE_FILES:
            filename, media_type = PAGE_FILES[self.path]
            self.send_bytes(HTTPStatus.OK, (HERE / filename).read_bytes(), media_type)
        elif self.path == "/api/revision":
            review = self.server.review
            try:
                self.send_json(HTTPStatus.OK, {
                    "packet": review.load(), "error_types": ERRORS, "output_file": review.output.name,
                })
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
        else:
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "Ruta desconocida."})

    def do_POST(self):
        if self.path != "/api/revision":
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "Ruta desconocida."})
            return
        origin = self.headers.get("Origin")
        if origin and origin != f"http://127.0.0.1:{self.server.server_port}":
            self.send_json(HTTPStatus.FORBIDDEN, {"error": "Abre la dirección local que muestra el servidor."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < size <= 65536:
                raise ValueError("El envío debe ser un objeto JSON de hasta 64 KiB.")
            request = strict_json(self.rfile.read(size).decode("utf-8"))
            with self.server.review.lock:
                entry = self.server.review.submit(request)
        except ValueError as exc:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except (OSError, KeyError, TypeError) as exc:
            self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"No se pudo guardar. {exc}"})
        else:
            self.send_json(HTTPStatus.OK, {"case": entry})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Ficha ciega que se abre en modo lectura")
    parser.add_argument("--output", type=Path, help="Ruta del JSON que recibe los veredictos")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    output = args.output or args.input.with_name(f"{args.input.stem}_labeled.json")
    try:
        review = Review(args.input, output)
        with ThreadingHTTPServer(("127.0.0.1", args.port), ReviewHandler) as server:
            server.review = review
            print(f"Abre http://127.0.0.1:{server.server_port}", flush=True)
            print(f"Los veredictos se guardan en {review.output}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        return
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Error. {exc}\n")


if __name__ == "__main__":
    main()
