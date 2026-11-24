"""Verificación reanudable: etiquetas solo en evaluación local, nunca en mensajes."""

import json
from pathlib import Path
import re
import time

from credit_xai.evaluation.detection import report
from credit_xai.generation.experiment import STAGES, now, sha256, write_json, validate_configs
from credit_xai.verification.rules import verify_rules
from credit_xai.verification.schema import DIMENSIONS, parse_verdict


def read_benchmark(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("schema_version") != "global-verifier-benchmark/1" or manifest.get("split") != "development":
        raise ValueError("Este piloto solo admite benchmark development de versión 1")
    for name in ("cases.json", "labels.json", "global_evidence.json"):
        if sha256((directory / name).read_bytes()) != manifest["files_sha256"].get(name):
            raise ValueError(f"Benchmark alterado: {name}")
    cases = json.loads((directory / "cases.json").read_text())
    labels = json.loads((directory / "labels.json").read_text())
    evidence = json.loads((directory / "global_evidence.json").read_text())
    if not isinstance(cases, list) or not 1 <= len(cases) <= 20 or len(cases) != manifest["n_cases"]:
        raise ValueError("Tamaño de benchmark inválido")
    ids = [c["case_id"] for c in cases]
    if len(ids) != len(set(ids)) or set(ids) != set(labels):
        raise ValueError("Casos y etiquetas incompatibles")
    for case in cases:
        if set(case) != {"case_id", "narrative"} or not re.fullmatch(r"case_\d{3}", case["case_id"]) or not isinstance(case["narrative"], str) or not case["narrative"].strip():
            raise ValueError("Formato de caso inválido")
    for label in labels.values():
        if type(label.get("has_error")) is not bool or set(label.get("dimensions", {})) != set(DIMENSIONS) or any(type(v) is not bool for v in label["dimensions"].values()):
            raise ValueError("Etiquetas inválidas")
        if label["has_error"] != any(label["dimensions"].values()) or not isinstance(label.get("mutation"), str):
            raise ValueError("Etiquetas inconsistentes")
    return evidence, cases, labels, manifest


def natural_cases(run_dir, evidence):
    if run_dir is None:
        return []
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "00_manifest/run.json").read_text())
    source_evidence = run_dir / "01_inputs/global_evidence.json"
    if sha256(source_evidence.read_bytes()) != manifest["snapshot_sha256"]["01_inputs/global_evidence.json"] or json.loads(source_evidence.read_text()) != evidence:
        raise ValueError("Las narrativas naturales no corresponden a esta evidencia")
    cases = []
    for i, (request_id, record) in enumerate(sorted(manifest["requests"].items()), 1):
        path = run_dir / record["result_file"]
        if sha256(path.read_bytes()) != record["result_sha256"]:
            raise ValueError("Narrativa natural alterada")
        data = json.loads(path.read_text())
        text = data["response"]["text"]
        if path.with_suffix(".txt").read_text() != text:
            raise ValueError("El texto natural difiere de la respuesta registrada")
        cases.append({"case_id": f"natural_{i:03d}", "narrative": text,
                      "source_request_id": request_id, "source_run_id": manifest["run_id"]})
    if len(cases) > 3:
        raise ValueError("Máximo tres narrativas naturales en este piloto")
    return cases


def validate_model(model):
    validate_configs(model, {"schema_version": "global-explainer-experiment/1", "scope": "global", "seeds": [42],
                            "max_requests": 1, "max_total_output_tokens": 1024, "system_prompt": "verifier"})
    if model["temperature"] != 0 or model["max_tokens"] > 768:
        raise ValueError("Verificador piloto: temperatura cero y máximo 768 tokens")


class VerificationRun:
    def __init__(self, benchmark_dir, output_dir, model, prompt_path, natural_run=None, resume=False):
        validate_model(model)
        evidence, controlled, self.labels, benchmark = read_benchmark(benchmark_dir)
        natural = natural_cases(natural_run, evidence)
        self.cases = controlled + natural
        self.model = model
        prompt = Path(prompt_path).read_text()
        self.requests = [{"request_id": c["case_id"], "seed": 42, "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps({"evidence": evidence, "narrative": c["narrative"]}, ensure_ascii=False)}
        ]} for c in self.cases]
        # La identidad incluye etiquetas para no evaluar una reanudación contra otro gold.
        identity = {"model": model, "requests": self.requests, "labels": self.labels, "benchmark": benchmark}
        identity_hash = sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode())
        self.directory = Path(output_dir)
        self.path = self.directory / "00_manifest/run.json"
        if resume:
            self.metadata = json.loads(self.path.read_text())
            if identity_hash != self.metadata["identity_sha256"]:
                raise ValueError("No se puede reanudar con entradas, etiquetas, prompt o parámetros diferentes")
            for name, digest in self.metadata["snapshot_sha256"].items():
                if sha256((self.directory / name).read_bytes()) != digest:
                    raise ValueError(f"Snapshot alterado: {name}")
        else:
            self.directory.mkdir(parents=True, exist_ok=False)
            for stage in STAGES:
                (self.directory / stage).mkdir()
            snapshots = {"01_inputs/global_evidence.json": evidence, "01_inputs/cases.json": self.cases,
                         "05_evaluation/labels.json": self.labels, "01_inputs/benchmark_manifest.json": benchmark,
                         "01_inputs/requests.json": self.requests}
            for name, value in snapshots.items():
                write_json(self.directory / name, value)
            (self.directory / "01_inputs/verifier_prompt.txt").write_text(prompt)
            names = list(snapshots) + ["01_inputs/verifier_prompt.txt"]
            # Copia el código usado; no depende de un commit limpio ni guarda credenciales.
            root = Path(__file__).resolve().parents[3]
            sources = sorted((root / "src/credit_xai").rglob("*.py")) + [root / "deployments/modal/verifier.py", root / "deployments/modal/requirements.txt"]
            for source in sources:
                if source.exists():
                    name = "00_manifest/source/" + str(source.relative_to(root))
                    destination = self.directory / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(source.read_bytes())
                    names.append(name)
            self.metadata = {"schema_version": "global-verifier-run/1", "run_id": self.directory.name,
                             "identity_sha256": identity_hash, "status": "prepared", "created_at": now(),
                             "model": model, "role": "verifier", "seed": 42, "benchmark_split": "development",
                             "requested": len(self.requests), "max_total_output_tokens": len(self.requests) * model["max_tokens"],
                             "snapshot_sha256": {name: sha256((self.directory / name).read_bytes()) for name in names},
                             "requests": {}, "pairing": "Qwen3-8B explainer / Qwen3-8B verifier; same-model development pilot"}
            self.save()
        self.rules = {c["case_id"]: {"validation_status": "valid", "verdict": verify_rules(c["narrative"], evidence)} for c in self.cases}
        write_json(self.directory / "03_verifications/rules.json", self.rules)
        write_json(self.directory / "05_evaluation/rules_metrics.json", report(self.labels, self.rules))

    def save(self):
        self.metadata["updated_at"] = now()
        write_json(self.path, self.metadata)

    def pending(self):
        pending = []
        for request in self.requests:
            previous = self.metadata["requests"].get(request["request_id"])
            if previous:
                if sha256((self.directory / previous["file"]).read_bytes()) != previous["sha256"]:
                    raise ValueError("Resultado previo alterado")
            else:
                pending.append(request)
        return pending

    def record(self, request, response):
        if response.get("request_id") != request["request_id"] or response.get("model_id") != self.model["model_id"] or response.get("revision") != self.model["revision"] or response.get("seed") != request["seed"]:
            raise ValueError("Respuesta de otro modelo, revisión o solicitud")
        usage = response.get("usage", {})
        if any(type(usage.get(k)) is not int or usage[k] < 0 for k in ("prompt_tokens", "completion_tokens")) or usage["completion_tokens"] > self.model["max_tokens"]:
            raise ValueError("Tokens de respuesta inválidos")
        if not isinstance(response.get("text"), str) or response.get("finish_reason") not in {"stop", "length"}:
            raise ValueError("Formato de backend inválido")
        narrative = next(c["narrative"] for c in self.cases if c["case_id"] == request["request_id"])
        result = {"request_id": request["request_id"], "response": response, "recorded_at": now()}
        try:
            if response["finish_reason"] == "length":
                raise ValueError("Salida truncada")
            result["verdict"] = parse_verdict(response["text"], narrative)
            result["validation_status"] = "valid"
        except (ValueError, TypeError) as error:
            result.update(validation_status="invalid", parse_error=str(error))
        name = f"03_verifications/{request['request_id']}.json"
        write_json(self.directory / name, result)
        (self.directory / name).with_suffix(".txt").write_text(response["text"])
        self.metadata["requests"][request["request_id"]] = {"file": name, "sha256": sha256((self.directory / name).read_bytes()),
                                                           "validation_status": result["validation_status"], "usage": usage}
        self.save()

    def execute(self, backend):
        pending = self.pending()
        if not pending:
            return self.summarize()
        self.metadata["status"] = "running"
        self.save()
        expected = {r["request_id"]: r for r in pending}
        seen = set()
        started = time.perf_counter()
        try:
            for response in backend(pending, self.model):
                key = response.get("request_id")
                if key not in expected or key in seen:
                    raise ValueError("Respuesta duplicada o inesperada")
                self.record(expected[key], response)
                seen.add(key)
            if seen != set(expected):
                raise RuntimeError("Faltan respuestas del backend")
        except BaseException as error:
            self.metadata.update(status="interrupted", last_error={"type": type(error).__name__, "message": str(error)})
            self.save()
            raise
        finally:
            self.metadata["last_client_seconds"] = time.perf_counter() - started
            self.save()
        self.metadata.pop("last_error", None)
        return self.summarize()

    def summarize(self):
        if self.pending():
            raise ValueError("Ejecución incompleta: no se publica una tabla parcial como evaluación completa")
        results = {key: json.loads((self.directory / record["file"]).read_text()) for key, record in self.metadata["requests"].items()}
        evaluation = {"split": "development", "llm": report(self.labels, results), "rules": report(self.labels, self.rules),
                      "natural_narratives": {c["case_id"]: {"source_run_id": c["source_run_id"], "source_request_id": c["source_request_id"],
                         "validation_status": results[c["case_id"]]["validation_status"],
                         "verdict": results[c["case_id"]].get("verdict"), "gold_label": None}
                          for c in self.cases if c["case_id"] not in self.labels}}
        write_json(self.directory / "05_evaluation/detection_metrics.json", evaluation)
        invalid = sum(r["validation_status"] != "valid" for r in results.values())
        summary = {"run_id": self.directory.name, "status": "completed" if not invalid else "finished_with_issues",
                   "requested": len(self.requests), "received": len(results), "invalid": invalid,
                   "prompt_tokens": sum(r["response"]["usage"]["prompt_tokens"] for r in results.values()),
                   "completion_tokens": sum(r["response"]["usage"]["completion_tokens"] for r in results.values()),
                   "split": "development", "llm_detection": evaluation["llm"]["overall"],
                   "billing": "Consultar Modal; los tiempos y tokens no equivalen a la factura."}
        self.metadata["status"] = summary["status"]
        self.save()
        write_json(self.directory / "06_reports/verification_summary.json", summary)
        return summary


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Prepara verificación y baseline local, sin red ni inferencia")
    parser.add_argument("--benchmark-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-config", default="configs/models/qwen3_8b_verifier_pilot.json")
    parser.add_argument("--prompt-path", default="prompts/verifier/global_v1.txt")
    parser.add_argument("--natural-run")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run = VerificationRun(args.benchmark_dir, args.output_dir, json.loads(Path(args.model_config).read_text()),
                          args.prompt_path, natural_run=args.natural_run, resume=args.resume)
    print(json.dumps({"status": "prepared_without_inference", "pending": len(run.pending()),
                      "max_output_tokens": run.metadata["max_total_output_tokens"]}, indent=2))


if __name__ == "__main__":
    main()
