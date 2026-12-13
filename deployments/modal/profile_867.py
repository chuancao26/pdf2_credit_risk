"""Ejecución efímera por fases del protocolo del perfil 867."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import sys
import time
from uuid import uuid4

import modal
from modal.exception import NotFoundError
from modal.volume import FileEntryType

if modal.is_local():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from credit_xai.generation.deepseek_profile import DEFAULT_SOURCE, read_json
from credit_xai.profile_cross.audit import (
    atomic_write, check_export, execute_batches, pending_requests, record_reader, save, seal_export,
)
from credit_xai.profile_cross.protocol import (
    IMAGE, MODELS, PACKAGES, RESOURCE, RATES, ROOT, digest, json_bytes, make_plan, phase_requests,
)

APP_NAME = "credit-xai-profile-867"
app = modal.App(APP_NAME)
weights = modal.Volume.from_name("credit-xai-model-cache", create_if_missing=True)
audit = modal.Volume.from_name("credit-xai-profile-867-audit", create_if_missing=True)
leases = modal.Dict.from_name("credit-xai-profile-867-leases", create_if_missing=True)
GPU_TIMEOUT = 840
STARTUP = 60
PRELOAD_TIMEOUT = 1800
BUDGET = 5.0
BUDGET_MARGIN = 0.45
BILLABLE_GRACE = 30
CACHE = Path("/weights/profile-867-cross")
AUDIT = Path("/audit")

download_image = (modal.Image.debian_slim(python_version="3.11").pip_install(PACKAGES[1])
                  .add_local_python_source("credit_xai"))
gpu_image = (modal.Image.from_registry(IMAGE, add_python="3.11").pip_install(*PACKAGES)
             .env({"HF_HUB_OFFLINE": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
             .add_local_python_source("credit_xai"))


def checkpoint_path(checkpoint):
    return CACHE / checkpoint["revision"]


def stage_rate(gpu):
    mib = RESOURCE["memory_mib"] if gpu else RESOURCE["preload_memory_mib"]
    return ((RATES["gpu_per_sec"] if gpu else 0) + RATES["physical_cpu_per_sec"] * RESOURCE["vcpus"] / 2
            + RATES["gib_per_sec"] * mib / 1024)


def reservation_cost(gpu):
    return (STARTUP + BILLABLE_GRACE + (GPU_TIMEOUT if gpu else PRELOAD_TIMEOUT)) * stage_rate(gpu)


@contextmanager
def remote_lease(key):
    owner = modal.current_function_call_id()
    if not leases.put(key, owner, skip_if_exists=True):
        raise RuntimeError(f"Ya hay una llamada activa o pendiente de recuperación: {key}")
    try:
        yield
    finally:
        if leases.get(key) == owner:
            leases.pop(key, None)


def reap_lease(key):
    """Una interrupción abrupta puede impedir el finally del contenedor."""
    owner = leases.get(key)
    if owner is None:
        return
    call = modal.FunctionCall.from_id(owner)
    try:
        call.get(timeout=0)
    except TimeoutError:
        raise RuntimeError(f"La llamada previa sigue activa: {owner}. Espera a que termine.") from None
    except (modal.exception.RemoteError, modal.exception.FunctionTimeoutError, NotFoundError):
        pass
    except Exception as error:
        # Un error de la función indica resultado terminal; un error de transporte no.
        if getattr(error, "__notes__", None) is None:
            raise
    if leases.get(key) == owner:
        leases.pop(key, None)


@app.function(image=download_image, cpu=(4.0, 4.0), memory=(16384, 16384),
              volumes={"/weights": weights, "/audit": audit}, retries=0,
              timeout=PRELOAD_TIMEOUT, startup_timeout=STARTUP, single_use_containers=True,
              max_containers=1)
def preload(run_key, attempt):
    from huggingface_hub import snapshot_download

    with remote_lease("preload"):
        audit.reload()
        weights.reload()
        base = AUDIT / run_key
        attempt_file = base / "attempts" / f"{attempt}.json"
        if attempt_file.exists():
            raise RuntimeError("Intento de precarga ya iniciado")
        started = time.perf_counter()
        call_id = modal.current_function_call_id()
        stats = {"phase": "preload", "modal_function_call_id": call_id, "state": "running"}
        save(attempt_file, stats)
        audit.commit()
        try:
            for name, checkpoint in MODELS.items():
                path = checkpoint_path(checkpoint)
                if not (path / "prepared.json").exists():
                    model_started = time.perf_counter()
                    snapshot_download(checkpoint["repo"], revision=checkpoint["revision"],
                                      local_dir=path, max_workers=4,
                                      allow_patterns=["model*.safetensors", "*.json", "*.jinja", "*.txt"])
                    if not list(path.glob("model*.safetensors")) or not (path / "config.json").is_file():
                        raise RuntimeError(f"Faltan los pesos o la configuración de {name}")
                    save(path / "prepared.json", checkpoint)
                    weights.commit()
                    stats[name] = time.perf_counter() - model_started
            stats["state"] = "completed"
        finally:
            stats["wall_seconds"] = time.perf_counter() - started
            save(attempt_file, stats)
            audit.commit()
        return stats


def run_phase(run_key, phase, requests, attempt, checkpoint_after, image_id):
    from credit_xai.profile_cross.engine import Engine, memory_error

    with remote_lease("gpu"):
        audit.reload()
        base = AUDIT / run_key
        plan = read_json(base / "plan.json")
        model = phase.split("-")[1]
        expected = phase_requests(plan, phase, record_reader(base))
        if requests != pending_requests(base, phase, expected):
            raise RuntimeError("Las solicitudes recibidas difieren del plan persistido o cambió su estado")
        checkpoint = MODELS[model]
        path = checkpoint_path(checkpoint)
        if read_json(path / "prepared.json") != checkpoint:
            raise RuntimeError("La revisión precargada no coincide")
        attempt_file = base / "attempts" / f"{attempt}.json"
        if attempt_file.exists():
            raise RuntimeError("Intento de GPU ya iniciado")
        call_id = modal.current_function_call_id()
        started = time.perf_counter()
        stats = {"phase": phase, "modal_function_call_id": call_id, "modal_image_id": image_id,
                 "state": "running", "loads": []}
        save(attempt_file, stats)
        audit.commit()
        engine = None
        try:
            sizes = plan["settings"]["engine"]["batch_sizes"]
            last_error = None
            for active in sizes:
                load_started = time.perf_counter()
                try:
                    engine = Engine(model, checkpoint, path, active)
                except Exception as error:
                    if not memory_error(error):
                        raise
                    last_error = str(error)
                    stats["loads"].append({"active": active, "seconds": time.perf_counter() - load_started,
                                           "status": "oom", "error": last_error})
                else:
                    stats["loads"].append({"active": active, "seconds": time.perf_counter() - load_started,
                                           "status": "completed"})
                    stats["environment"] = engine.versions
                    break
            if engine is None:
                raise RuntimeError(f"Falló la carga en todos los tamaños: {last_error}")
            save(attempt_file, stats)
            audit.commit()
            result = execute_batches(base, phase, requests, lambda batch: engine.infer(batch, call_id),
                                     audit.commit, attempt, [n for n in sizes if n <= engine.active],
                                     memory_error, stop_after=checkpoint_after)
            stats.update(result, state="interrupted" if result["interrupted"] else "completed")
        finally:
            if engine is not None:
                engine.close()
            stats["wall_seconds"] = time.perf_counter() - started
            save(attempt_file, stats)
            audit.commit()
        return stats


gpu_options = dict(image=gpu_image, gpu=RESOURCE["gpu"],
                   cpu=(4.0, 4.0), memory=(32768, 32768),
                   volumes={"/weights": weights.with_mount_options(read_only=True), "/audit": audit},
                   retries=0, startup_timeout=STARTUP, single_use_containers=True, max_containers=1)


@app.function(timeout=GPU_TIMEOUT, **gpu_options)
def technical_phase(run_key, phase, requests, attempt, checkpoint_after, image_id):
    return run_phase(run_key, phase, requests, attempt, checkpoint_after, image_id)


@app.function(timeout=14400, **gpu_options)
def main_phase(run_key, phase, requests, attempt, image_id):
    return run_phase(run_key, phase, requests, attempt, None, image_id)


def put_json(remote, value):
    with audit.batch_upload() as batch:
        batch.put_file(BytesIO(json_bytes(value)), remote)


def export(run_key, root):
    prefix = PurePosixPath(run_key)
    entries = [
        entry for entry in audit.iterdir(run_key, recursive=True)
        if entry.type == FileEntryType.FILE and entry.path.endswith(".json")
    ]

    def copy(entry):
        relative = PurePosixPath(entry.path.lstrip("/")).relative_to(prefix)
        if ".." in relative.parts:
            raise ValueError("Ruta no válida en el volumen")
        target = root / relative
        if not target.exists() or relative.parts[0] in ("attempts", "events"):
            atomic_write(target, b"".join(audit.read_file(entry.path)))
        if target.stat().st_size != entry.size:
            raise ValueError(f"Tamaño de descarga incorrecto: {relative}")
        return relative.as_posix()

    with ThreadPoolExecutor(max_workers=12) as pool:
        downloaded = set(pool.map(copy, entries))
    manifest = seal_export(root)
    if set(manifest["files"]) != downloaded:
        raise ValueError("El inventario local difiere del volumen")
    return manifest


def technical_spend():
    # El tope cubre también los intentos de versiones anteriores del ejecutor.
    directories = [entry.path for entry in audit.iterdir("/", recursive=False)
                   if entry.type == FileEntryType.DIRECTORY and
                   PurePosixPath(entry.path).name.startswith("technical-")]
    total = 0.0
    for directory in directories:
        try:
            entries = list(audit.iterdir(f"{directory}/reservations", recursive=False))
        except (FileNotFoundError, NotFoundError):
            continue
        for entry in entries:
            if entry.type != FileEntryType.FILE:
                continue
            reservation = json.loads(b"".join(audit.read_file(entry.path)))
            reserved = reservation["reserved_usd"]
            attempt = PurePosixPath(entry.path).stem
            try:
                receipt = json.loads(b"".join(audit.read_file(f"{directory}/events/{attempt}-client.json")))
            except (FileNotFoundError, NotFoundError):
                receipt = {}
            if receipt.get("finished"):
                measured_bound = (receipt["elapsed_seconds"] + BILLABLE_GRACE) * stage_rate(
                    reservation["phase"] != "preload")
                reserved = min(reserved, measured_bound)
            total += reserved
    return total


def reserve(run_key, phase):
    gpu = phase != "preload"
    usd = reservation_cost(gpu)
    total = technical_spend()
    if total + usd + BUDGET_MARGIN > BUDGET:
        raise RuntimeError("La reserva acumularía más de USD 5 en la prueba técnica")
    attempt = f"{phase}-{uuid4().hex[:12]}"
    put_json(f"{run_key}/reservations/{attempt}.json", {"phase": phase, "reserved_usd": usd})
    return attempt


def invoke(run_key, root, phase, remote, arguments, attempt, suffix=(), deadline=None):
    started = time.time()
    call = remote.spawn(run_key, *arguments, attempt, *suffix)
    receipt = {"phase": phase, "attempt": attempt, "modal_function_call_id": call.object_id,
               "submitted_at": started}
    put_json(f"{run_key}/events/{attempt}-submitted.json", receipt)
    finished = False
    try:
        result = call.get(timeout=deadline)
        finished = True
    except TimeoutError:
        call.cancel(terminate_containers=True)
        raise
    finally:
        put_json(f"{run_key}/events/{attempt}-client.json",
                 receipt | {"elapsed_seconds": time.time() - started, "finished": finished})
        export(run_key, root)
    print(phase, result["state"], flush=True)
    return result


def ensure_plan(run_key, plan):
    target = f"{run_key}/plan.json"
    try:
        previous = json.loads(b"".join(audit.read_file(target)))
    except (FileNotFoundError, NotFoundError):
        put_json(target, plan)
    else:
        if previous != plan:
            raise ValueError("Se requiere el mismo plan, prompts y revisiones para reanudar")


def import_technical_base(run_key, root, plan, base):
    """Reutiliza las fases cuyos mensajes y parámetros coinciden exactamente."""
    prior, manifest_id = check_export(base)
    if prior["mode"] != "technical" or any(prior[k] != plan[k] for k in
                                            ("evidence", "synthetic_inputs", "cases", "audit_order")):
        raise ValueError("La base debe corresponder a la misma muestra técnica")
    for key in prior["settings"]:
        if key != "source_sha256" and prior["settings"][key] != plan["settings"][key]:
            raise ValueError(f"La base técnica usa otra configuración: {key}")
    phases = [phase for phase in plan["phase_order"] if phase != "verifier-deepseek"]
    for phase in phases:
        requests = phase_requests(plan, phase, record_reader(base))
        if pending_requests(base, phase, requests):
            raise ValueError(f"La base técnica no completó {phase}")
    attempts = {path.stem for path in (base / "attempts").glob("*.json")
                if read_json(path)["phase"] in ("preload", *phases)}
    files = [path for phase in phases for path in (base / "records" / phase).glob("*.json")]
    for attempt in attempts:
        files.append(base / "attempts" / f"{attempt}.json")
        files.extend((base / "batches" / attempt).glob("*.json"))
        files.extend((base / "events").glob(f"{attempt}-*.json"))
    marker = "events/technical-base.json"
    if (root / marker).exists():
        if read_json(root / marker)["source_manifest_sha256"] != manifest_id:
            raise ValueError("La reanudación exige la misma base técnica")
        return
    with audit.batch_upload() as batch:
        for path in files:
            relative = path.relative_to(base)
            if (root / relative).exists():
                if (root / relative).read_bytes() != path.read_bytes():
                    raise ValueError(f"El archivo heredado difiere: {relative}")
            else:
                batch.put_file(path, f"{run_key}/{relative.as_posix()}")
        batch.put_file(BytesIO(json_bytes({"source_manifest_sha256": manifest_id, "phases": phases})),
                       f"{run_key}/{marker}")
    export(run_key, root)


def new_attempt(run_key, mode, phase):
    return reserve(run_key, phase) if mode == "technical" else f"{phase}-{uuid4().hex[:12]}"


@app.local_entrypoint()
def main(mode: str = "technical", output_dir: str = "", source: str = str(DEFAULT_SOURCE),
         approval: str = "", export_only: bool = False, technical_base: str = ""):
    from credit_xai.profile_cross.report import check_approval, technical_report

    if mode not in ("technical", "main"):
        raise ValueError("Usa technical o main")
    if technical_base and mode != "technical":
        raise ValueError("La base heredada se usa solo en la prueba técnica")
    root = Path(output_dir or ROOT / "experiments" / "runs" / f"profile_867_cross_{mode}")
    plan = make_plan(mode, Path(source))
    run_key = f"{mode}-{digest(plan)[:24]}"
    if mode == "main" and not export_only:
        if not approval:
            raise ValueError("La corrida principal requiere una proyección técnica aprobada")
        check_approval(Path(approval), plan, gpu_image.object_id)
    # Un controlador por usuario para todas las exportaciones y ejecuciones locales.
    with Path(f"/tmp/credit-xai-profile-867-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ensure_plan(run_key, plan)
        export(run_key, root)
        if export_only:
            return
        if technical_base:
            import_technical_base(run_key, root, plan, Path(technical_base))
        reap_lease("preload")
        reap_lease("gpu")
        if not any(read_json(path)["state"] == "completed" for path in (root / "attempts").glob("preload-*.json")):
            if mode == "technical":
                attempt = reserve(run_key, "preload")
                invoke(run_key, root, "preload", preload, (), attempt, deadline=PRELOAD_TIMEOUT + STARTUP + 120)
        for phase in plan["phase_order"]:
            while requests := pending_requests(root, phase, phase_requests(plan, phase, record_reader(root))):
                attempt = new_attempt(run_key, mode, phase)
                if mode == "technical":
                    # Parada intencional tras persistir el primer lote de ocho.
                    first = phase == "explainer-qwen" and len(requests) == 9
                    invoke(run_key, root, phase, technical_phase, (phase, requests), attempt,
                           (8 if first else None, gpu_image.object_id), deadline=GPU_TIMEOUT + STARTUP + 120)
                else:
                    invoke(run_key, root, phase, main_phase, (phase, requests), attempt, (gpu_image.object_id,))
        if mode == "technical":
            result = technical_report(root)
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
            if not result["passed"]:
                raise RuntimeError("La prueba técnica dejó comprobaciones pendientes; consulta technical.json")
