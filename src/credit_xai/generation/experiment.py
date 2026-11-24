"""Registro reanudable del Explicador. No importa SDKs ni ejecuta inferencia al cargar."""

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import time

STAGES = ("00_manifest", "01_inputs", "02_narratives", "03_verifications",
          "04_refinements", "05_evaluation", "06_reports")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_configs(model, experiment):
    if model.get("schema_version") != "global-explainer-model/1" or experiment.get("schema_version") != "global-explainer-experiment/1":
        raise ValueError("Versión de configuración desconocida")
    if not isinstance(model.get("model_id"), str) or not model["model_id"]:
        raise ValueError("Falta model_id")
    if not re.fullmatch(r"[a-f0-9]{40}", model.get("revision", "")):
        raise ValueError("La revisión del modelo debe ser un commit fijo de 40 caracteres")
    if model.get("enable_thinking") is not False:
        raise ValueError("El piloto requiere enable_thinking=false")
    if model.get("engine") != "vllm" or not isinstance(model.get("engine_version"), str):
        raise ValueError("Motor no admitido")
    if model.get("dtype") != "bfloat16" or model.get("quantization") is not None:
        raise ValueError("El piloto usa BF16 sin cuantización")
    for key, low, high in (("max_model_len", 1024, 8192), ("max_tokens", 1, 1024), ("top_k", 1, 100)):
        if type(model.get(key)) is not int or not low <= model[key] <= high:
            raise ValueError(f"Límite de piloto inválido: {key}")
    for key, low, high in (("temperature", 0, 2), ("top_p", 0.0001, 1), ("gpu_memory_utilization", 0.1, 0.95)):
        value = model.get(key)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"Parámetro inválido: {key}")
    if model["max_tokens"] >= model["max_model_len"]:
        raise ValueError("La salida debe dejar espacio para el prompt")
    seeds = experiment.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds) or len(seeds) != len(set(seeds)):
        raise ValueError("Las semillas deben ser enteros distintos")
    if type(experiment.get("max_requests")) is not int or not 1 <= experiment["max_requests"] <= 3 or len(seeds) > experiment["max_requests"]:
        raise ValueError("El piloto admite como máximo tres solicitudes")
    budget = experiment.get("max_total_output_tokens")
    if type(budget) is not int or not 1 <= budget <= 3072 or len(seeds) * model["max_tokens"] > budget:
        raise ValueError("Se excede el límite de tokens de salida del piloto")
    if experiment.get("scope") != "global" or not isinstance(experiment.get("system_prompt"), str) or not experiment["system_prompt"].strip():
        raise ValueError("Falta el alcance global o el system prompt")


def read_preparation(directory):
    directory = Path(directory)
    evidence_bytes = (directory / "global_evidence.json").read_bytes()
    prompt_bytes = (directory / "explainer_prompt.txt").read_bytes()
    prep = json.loads((directory / "preparation.json").read_text(encoding="utf-8"))
    evidence = json.loads(evidence_bytes)
    if prep.get("prompt_sha256") != sha256(prompt_bytes):
        raise ValueError("El prompt no coincide con su preparación")
    # La evidencia debe ser exactamente la incrustada en el prompt ya registrado.
    prompt = prompt_bytes.decode("utf-8")
    marker = "EVIDENCIA GLOBAL:\n"
    if marker not in prompt or json.loads(prompt.rsplit(marker, 1)[1]) != evidence:
        raise ValueError("La evidencia no coincide con el prompt")
    if evidence.get("scope") != "global" or evidence.get("schema_version") != "global-narrative-evidence/1":
        raise ValueError("Se requiere evidencia global de versión 1")
    if prep.get("predictive_run_id") != evidence.get("provenance", {}).get("predictive_run_id"):
        raise ValueError("La procedencia no coincide")
    return evidence, prompt, prep, evidence_bytes


class GenerationRun:
    """Una ejecución local; el backend recibe solo mensajes y parámetros de inferencia."""

    def __init__(self, prepared_dir, output_dir, model, experiment, resume=False):
        validate_configs(model, experiment)
        evidence, prompt, prep, evidence_bytes = read_preparation(prepared_dir)
        self.directory = Path(output_dir)
        self.model = json.loads(json.dumps(model))
        self.experiment = json.loads(json.dumps(experiment))
        self.messages = [{"role": "system", "content": experiment["system_prompt"]}, {"role": "user", "content": prompt}]
        identity = {"model": model, "experiment": experiment, "evidence_sha256": sha256(evidence_bytes),
                    "prompt_sha256": prep["prompt_sha256"]}
        identity_hash = sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        self.manifest_path = self.directory / "00_manifest/run.json"
        if resume:
            self.metadata = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if self.metadata.get("identity_sha256") != identity_hash:
                raise ValueError("No se puede reanudar con otros datos, prompts o parámetros")
            for name, expected in self.metadata["snapshot_sha256"].items():
                if sha256((self.directory / name).read_bytes()) != expected:
                    raise ValueError(f"Snapshot alterado: {name}")
        else:
            self.directory.mkdir(parents=True, exist_ok=False)
            for stage in STAGES:
                (self.directory / stage).mkdir()
            snapshots = {"01_inputs/global_evidence.json": evidence_bytes,
                         "01_inputs/explainer_prompt.txt": prompt.encode("utf-8"),
                         "01_inputs/preparation.json": (Path(prepared_dir) / "preparation.json").read_bytes()}
            for name, data in snapshots.items():
                (self.directory / name).write_bytes(data)
            self.metadata = {"schema_version": "global-explainer-run/1", "run_id": self.directory.name,
                             "identity_sha256": identity_hash, "created_at": now(), "status": "prepared",
                             "model": model, "experiment": experiment,
                             "predictive_run_id": evidence["provenance"]["predictive_run_id"],
                             "snapshot_sha256": {name: sha256(data) for name, data in snapshots.items()},
                             "requests": {}}
            self.save()
        self.requests = []
        for repetition, seed in enumerate(experiment["seeds"], 1):
            request_id = f"rep_{repetition:03d}_seed_{seed}"
            self.requests.append({"request_id": request_id, "repetition": repetition, "seed": seed,
                                  "messages": self.messages, "prompt_sha256": prep["prompt_sha256"]})

    def save(self):
        self.metadata["updated_at"] = now()
        write_json(self.manifest_path, self.metadata)

    def pending(self):
        pending = []
        for request in self.requests:
            previous = self.metadata["requests"].get(request["request_id"], {})
            if previous.get("status") in {"completed", "truncated", "empty"}:
                path = self.directory / previous["result_file"]
                if sha256(path.read_bytes()) != previous["result_sha256"]:
                    raise ValueError("Resultado previo alterado")
            else:
                pending.append(request)
        return pending

    def record_result(self, request, response):
        if response.get("request_id") != request["request_id"] or response.get("model_id") != self.model["model_id"] or response.get("revision") != self.model["revision"]:
            raise ValueError("Respuesta de otro modelo, revisión o solicitud")
        if response.get("seed") != request["seed"]:
            raise ValueError("Semilla de respuesta incompatible")
        text = response.get("text")
        if not isinstance(text, str):
            raise ValueError("Respuesta sin texto")
        usage = response.get("usage", {})
        for field in ("prompt_tokens", "completion_tokens"):
            if type(usage.get(field)) is not int or usage[field] < 0:
                raise ValueError("Uso de tokens inválido")
        if usage["completion_tokens"] > self.model["max_tokens"]:
            raise ValueError("El backend excedió el límite de salida")
        finish = response.get("finish_reason")
        if finish not in {"stop", "length"}:
            raise ValueError(f"Finalización desconocida: {finish}")
        status = "empty" if not text.strip() else "truncated" if finish == "length" else "completed"
        result = {"schema_version": "global-narrative-generation/1", "scope": "global",
                  "request": request, "response": response, "status": status,
                  "verification_status": "not_evaluated", "recorded_at": now()}
        result_file = f"02_narratives/{request['request_id']}.json"
        path = self.directory / result_file
        write_json(path, result)
        # Texto literal del modelo: no se corrige ni se eliminan frases o etiquetas.
        (self.directory / "02_narratives" / f"{request['request_id']}.txt").write_text(text, encoding="utf-8")
        self.metadata["requests"][request["request_id"]] = {"status": status, "result_file": result_file,
                "result_sha256": sha256(path.read_bytes()), "usage": usage,
                "finish_reason": finish, "verification_status": "not_evaluated"}
        self.save()

    def execute(self, backend):
        """backend(pending, model) produce una respuesta por solicitud, sin reintentos ocultos."""
        pending = self.pending()
        if not pending:
            return self.summarize()
        self.metadata["status"] = "running"
        self.metadata["last_started_at"] = now()
        self.save()
        by_id = {r["request_id"]: r for r in pending}
        seen = set()
        started = time.perf_counter()
        try:
            for response in backend(pending, self.model):
                request_id = response.get("request_id")
                if request_id not in by_id or request_id in seen:
                    raise ValueError("Respuesta duplicada o inesperada")
                self.record_result(by_id[request_id], response)
                seen.add(request_id)
            if seen != set(by_id):
                raise RuntimeError("El backend terminó sin responder todas las solicitudes")
        except BaseException as error:
            self.metadata["status"] = "interrupted"
            self.metadata["last_error"] = {"type": type(error).__name__, "message": str(error)}
            self.save()
            raise
        finally:
            self.metadata["last_client_seconds"] = time.perf_counter() - started
            self.save()
        self.metadata.pop("last_error", None)
        return self.summarize()

    def summarize(self):
        records = list(self.metadata["requests"].values())
        complete = len(records) == len(self.requests) and all(r["status"] == "completed" for r in records)
        terminal = len(records) == len(self.requests) and all(r["status"] in {"completed", "truncated", "empty"} for r in records)
        self.metadata["status"] = "completed" if complete else "finished_with_issues" if terminal else "prepared"
        summary = {"run_id": self.metadata["run_id"], "status": self.metadata["status"],
                   "verification_status": "not_evaluated", "requested": len(self.requests),
                   "completed": sum(r["status"] == "completed" for r in records),
                   "truncated": sum(r["status"] == "truncated" for r in records),
                   "empty": sum(r["status"] == "empty" for r in records),
                   "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in records),
                   "completion_tokens": sum(r["usage"]["completion_tokens"] for r in records),
                   "billing": "Consultar Modal; los tiempos de inferencia no equivalen al tiempo total facturado."}
        write_json(self.directory / "06_reports/generation_summary.json", summary)
        self.save()
        return summary


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Prepara un piloto global sin llamar a Modal ni a un LLM")
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--experiment-config", type=Path, required=True)
    args = parser.parse_args()
    run = GenerationRun(args.prepared_dir, args.output_dir,
                        json.loads(args.model_config.read_text()), json.loads(args.experiment_config.read_text()))
    print(json.dumps({"status": "prepared_without_inference", "output_dir": str(run.directory),
                      "pending_requests": len(run.pending()), "max_output_tokens": run.experiment["max_total_output_tokens"]}, indent=2))


if __name__ == "__main__":
    main()
