"""Persistencia por solicitud, reanudación y copia local verificable."""

import os
from pathlib import Path
import tempfile
import time

from credit_xai.generation.deepseek_profile import read_json
from credit_xai.profile_cross.protocol import digest, json_bytes
from credit_xai.generation.experiment import sha256


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def save(path, data):
    atomic_write(path, json_bytes(data))


def record_path(root, phase, key):
    return root / "records" / phase / f"{key}.json"


def record_reader(root):
    def read(phase, key):
        path = record_path(root, phase, key)
        return read_json(path) if path.is_file() else None
    return read


def pending_requests(root, phase, requests):
    read = record_reader(root)
    pending = []
    for request in requests:
        record = read(phase, request["id"])
        if record is None:
            pending.append(request)
        elif record["request"] != request:
            raise ValueError(f"La solicitud persistida difiere: {phase}/{request['id']}")
    return pending


def execute_batches(root, phase, requests, infer, commit, attempt, batch_sizes, is_oom, stop_after=None):
    """Escribe resultados y cronometraje antes de entregar el control al cliente."""
    from credit_xai.profile_cross.protocol import interpret

    pending = pending_requests(root, phase, requests)
    completed = 0
    batch_number = 0
    sizes = iter(batch_sizes)
    size = next(sizes)
    while pending:
        batch_number += 1
        batch = pending[:size]
        started = time.perf_counter()
        try:
            outputs = infer(batch)
        except Exception as error:
            if not is_oom(error):
                raise
            replacement = next(sizes, None)
            save(root / "batches" / attempt / f"{batch_number:04d}.json",
                 {"phase": phase, "active": size, "outcome": "oom",
                  "seconds": time.perf_counter() - started, "requests": [r["id"] for r in batch]})
            commit()
            if replacement is None:
                raise
            size = replacement
            continue
        if len(outputs) != len(batch):
            raise RuntimeError("El motor devolvió un número inesperado de respuestas")
        seconds = time.perf_counter() - started
        for request, output in zip(batch, outputs):
            record = interpret(request, output)
            record["batch"] = {"attempt": attempt, "number": batch_number}
            save(record_path(root, phase, request["id"]), record)
        save(root / "batches" / attempt / f"{batch_number:04d}.json",
             {"phase": phase, "active": size, "outcome": "completed", "seconds": seconds,
              "requests": [r["id"] for r in batch]})
        commit()
        del pending[:len(batch)]
        completed += len(batch)
        if stop_after is not None and completed >= stop_after and pending:
            return {"completed": completed, "remaining": len(pending), "interrupted": True}
    return {"completed": completed, "remaining": 0, "interrupted": False}


def inventory(root):
    files = [root / "plan.json"]
    for directory in ("records", "attempts", "batches", "reservations", "events"):
        files.extend((root / directory).rglob("*.json"))
    return {path.relative_to(root).as_posix(): {"sha256": sha256(path.read_bytes()),
                                                   "bytes": path.stat().st_size}
            for path in sorted(files)}


def seal_export(root):
    result = {"schema": "profile-867-cross-export/1", "files": inventory(root)}
    save(root / "integrity.json", result)
    return result


def check_export(root):
    manifest = read_json(root / "integrity.json")
    if manifest["schema"] != "profile-867-cross-export/1" or manifest["files"] != inventory(root):
        raise ValueError("Los archivos de auditoría difieren del manifiesto de integridad")
    plan = read_json(root / "plan.json")
    return plan, digest(manifest)
