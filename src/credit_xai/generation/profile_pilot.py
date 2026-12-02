"""Preparación y ejecución reanudable del piloto v2 con un backend inyectado."""

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path

from credit_xai.evaluation.detection import divide, report
from credit_xai.generation.experiment import sha256, write_json
from credit_xai.generation.prepare_profile import load_profile
from credit_xai.generation.profile_protocol import (
    PROFILE_DIMENSIONS,
    build_messages,
    evidence_for_agents,
    explainer_evidence,
    parse_profile_verdict,
    strict_json,
    validate_explanation,
)
from credit_xai.mutations.profile_benchmark import build_cases

ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "configs/experiments/profile_prompt_v2.json"
SOURCE_PATHS = (
    "deployments/modal/profile_pilot.py",
    "deployments/modal/requirements.txt",
    "src/credit_xai/generation/experiment.py",
    "src/credit_xai/generation/prepare_global.py",
    "src/credit_xai/generation/prepare_profile.py",
    "src/credit_xai/generation/profile_pilot.py",
    "src/credit_xai/generation/profile_protocol.py",
    "src/credit_xai/generation/reasoning_response.py",
    "src/credit_xai/mutations/profile_benchmark.py",
    "src/credit_xai/evaluation/detection.py",
    "src/credit_xai/verification/schema.py",
)


class ProfilePilot:
    def __init__(self, output_dir, size, resume=False):
        if size not in {"smoke", "pilot"}:
            raise ValueError("Tamaño desconocido, usar smoke o pilot")
        self.output = Path(output_dir)
        self.size = size
        self.resume = resume
        self.config = strict_json(CONFIG_PATH.read_text(encoding="utf-8"))
        self.models = self.config["models"]
        self.prompts = {
            role: (ROOT / path).read_text(encoding="utf-8")
            for role, path in self.config["prompts"].items()
        }
        self.evidence = load_profile(ROOT / self.config["source"], self.config["profile"])
        self.model_evidence = evidence_for_agents(self.evidence)
        self.explainer_evidence = explainer_evidence(self.evidence)
        self.cases, self.labels = build_cases(self.evidence)
        if size == "smoke":
            selected = [k for k, v in self.labels.items() if v["base"] == 1
                        and v["mutation"] in {"clean", "unsupported_local_effect"}]
            self.labels = {k: self.labels[k] for k in selected}
            self.cases = {k: self.cases[k] for k in selected}
        self.seeds = list(range(42, 43 if size == "smoke" else 52))
        n_models = len(self.models)
        n_initial = n_models * len(self.seeds)
        n_pairs = n_initial * (n_models - 1)
        self.plan = {
            "size": size, "config": self.config, "seeds": self.seeds,
            "source_sha256": {p: sha256((ROOT / p).read_bytes()) for p in SOURCE_PATHS},
            "requested_initial_explanations": n_initial,
            "planned_initial_cross_verifications": n_pairs,
            "planned_synthetic_verifications": n_models * len(self.cases),
            "max_requests": n_initial + n_pairs + n_models * len(self.cases)
            + (2 * n_pairs if size == "pilot" else 0),
        }
        self.inputs = {"evidence": self.evidence, "prompts": self.prompts,
                       "cases": self.cases, "labels": self.labels, "plan": self.plan}

    def run(self, backend=None):
        """Con backend=None guarda las entradas y comprueba el plan sin inferencia."""
        self.output.mkdir(parents=True, exist_ok=self.resume)
        with (self.output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            inputs = self.output / "inputs.json"
            if self.resume:
                if not inputs.is_file() or strict_json(inputs.read_text(encoding="utf-8")) != self.inputs:
                    raise ValueError("La reanudación exige el mismo plan, código, prompts y evidencia")
            else:
                write_json(inputs, self.inputs)
            if backend is None:
                return self.plan
            self.backend = backend
            self.responses = self.output / "responses"
            self.responses.mkdir(exist_ok=True)
            summary = self.execute()
            write_json(self.output / "report.json", summary)
            return summary

    def job(self, identifier, role, family, seed, draft=None, feedback=None):
        request = {
            "request_id": identifier, "seed": seed,
            "messages": build_messages(role, family, self.evidence, draft,
                                       instructions=self.prompts[role], feedback=feedback),
        }
        evidence = self.explainer_evidence if role == "explainer" else self.model_evidence
        return request, (draft if role == "verifier" else None, evidence)

    def validate(self, response, draft, evidence):
        try:
            if response.get("finish_reason") != "stop":
                raise ValueError(f"Finalización incompleta: {response.get('finish_reason')}")
            if response.get("protocol_error"):
                raise ValueError(response["protocol_error"])
            if not response.get("reasoning", "").strip():
                raise ValueError("Falta razonamiento nativo")
            final = response.get("final", "")
            if not final.strip():
                raise ValueError("Falta respuesta final")
            if draft is None:
                parsed = {"explanation": validate_explanation(strict_json(final), evidence)}
            else:
                parsed = {"verdict": parse_profile_verdict(final, draft, evidence)}
        except (ValueError, TypeError) as error:
            return {"validation_status": "invalid", "validation_error": str(error)}
        return {"validation_status": "valid", **parsed}

    def batch(self, family, jobs):
        contexts = {request["request_id"]: context for request, context in jobs}
        results, pending = {}, {}
        for request, _ in jobs:
            identifier = request["request_id"]
            saved = self.responses / f"{identifier}.json"
            if saved.is_file():
                record = strict_json(saved.read_text(encoding="utf-8"))
                if record["request"] != request or record["family"] != family:
                    raise ValueError(f"La solicitud guardada difiere: {identifier}")
                results[identifier] = record["result"]
            else:
                pending[identifier] = request
        if not pending:
            return results
        print(f"{family}: {len(pending)} solicitudes pendientes ({next(iter(pending))})", flush=True)
        for response in self.backend(family, list(pending.values()), self.config):
            identifier = response.get("request_id")
            if identifier not in pending or identifier in results:
                raise ValueError(f"Respuesta remota inesperada: {identifier}")
            result = self.validate(response, *contexts[identifier])
            write_json(self.responses / f"{identifier}.json", {
                "family": family, "request": pending[identifier], "response": response, "result": result,
            })
            results[identifier] = result
        if set(results) != set(contexts):
            raise RuntimeError("Lote remoto incompleto. Se guardaron las respuestas recibidas.")
        return results

    def execute(self):
        initial = {}
        pairs = []
        for explainer in self.models:
            jobs = [self.job(f"initial_{explainer}_{seed}", "explainer", explainer, seed)
                    for seed in self.seeds]
            initial.update(self.batch(explainer, jobs))
            for seed in self.seeds:
                narrative = f"initial_{explainer}_{seed}"
                for verifier in self.models:
                    if explainer != verifier:
                        pairs.append((explainer, verifier, seed, narrative))

        synthetic = {}
        audits, refinements, final_audits = {}, {}, {}
        for verifier in self.models:
            jobs = [self.job(f"synthetic_{verifier}_{key}", "verifier", verifier, 42, draft=draft)
                    for key, draft in self.cases.items()]
            for explainer, auditor, seed, narrative in pairs:
                if auditor == verifier and "explanation" in initial[narrative]:
                    jobs.append(self.job(f"audit_{explainer}_{verifier}_{seed}", "verifier", verifier,
                                         seed, draft=initial[narrative]["explanation"]))
            audits.update(self.batch(verifier, jobs))
            predictions = {key: audits[f"synthetic_{verifier}_{key}"] for key in self.cases}
            templates = "una plantilla" if self.size == "smoke" else "cinco plantillas"
            synthetic[verifier] = report(self.labels, predictions, PROFILE_DIMENSIONS, templates)
            for row in synthetic[verifier]["dimensions"].values():
                row["positive_support"] = row["tp"] + row["fn"] + row["abstain_positive"]
                if row["positive_support"] == 0:
                    row["f1_conservative"] = None

        if self.size == "pilot":
            for explainer in self.models:
                jobs = []
                for author, verifier, seed, narrative in pairs:
                    key = f"{author}_{verifier}_{seed}"
                    verdict = audits.get(f"audit_{key}", {}).get("verdict", {})
                    if author == explainer and verdict.get("decision") == "reject":
                        jobs.append(self.job(f"refine_{key}", "explainer", explainer, seed,
                                             draft=initial[narrative]["explanation"], feedback=verdict))
                refinements.update(self.batch(explainer, jobs))
            for verifier in self.models:
                jobs = []
                for explainer, auditor, seed, _ in pairs:
                    key = f"{explainer}_{auditor}_{seed}"
                    draft = refinements.get(f"refine_{key}", {}).get("explanation")
                    if auditor == verifier and draft is not None:
                        jobs.append(self.job(f"final_{key}", "verifier", verifier, seed, draft=draft))
                final_audits.update(self.batch(verifier, jobs))

        def decision(run_result):
            return run_result.get("verdict", {}).get("decision", "invalid_output")

        counts, traces = {}, {}
        for explainer, verifier, seed, narrative in pairs:
            key = f"{explainer}_{verifier}_{seed}"
            row = counts.setdefault(f"{explainer}->{verifier}", {
                "initial": Counter(), "final": Counter(), "correction_attempted": 0,
            })
            if f"audit_{key}" not in audits:
                initial_status = "invalid_initial_explanation"
            else:
                initial_status = decision(audits[f"audit_{key}"])
            final_status = initial_status
            if f"refine_{key}" in refinements:
                row["correction_attempted"] += 1
                if f"final_{key}" in final_audits:
                    final_status = decision(final_audits[f"final_{key}"])
                else:
                    final_status = "invalid_refined_explanation"
            row["initial"][initial_status] += 1
            row["final"][final_status] += 1
            traces[key] = {
                "initial_draft": narrative,
                "initial_audit": f"audit_{key}" if f"audit_{key}" in audits else None,
                "refined_draft": f"refine_{key}" if f"refine_{key}" in refinements else None,
                "final_audit": f"final_{key}" if f"final_{key}" in final_audits else None,
                "final_status": final_status,
            }

        for row in counts.values():
            row["planned"] = len(self.seeds)
            for stage in ("initial", "final"):
                outcomes = row[stage]
                row[f"{stage}_acceptance_all_planned"] = divide(outcomes["accept"], len(self.seeds))
                row[f"{stage}_decision_coverage"] = divide(
                    outcomes["accept"] + outcomes["reject"], len(self.seeds),
                )
        accepted_targets = sum(row["final"]["accept"] for row in counts.values())
        return {
            "size": self.size, "status": "completed",
            "planned_max_requests": self.plan["max_requests"],
            "responses_saved": len(initial) + len(audits) + len(refinements) + len(final_audits),
            "synthetic": synthetic, "natural": counts,
            "natural_traces": traces,
            "accepted_pairs": accepted_targets,
            "natural_metric_scope": "Decisiones del verificador; calidad final pendiente de anotación independiente.",
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepara las entradas del piloto v2 sin usar Modal")
    parser.add_argument("--size", choices=("smoke", "pilot"), default="smoke")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    result = ProfilePilot(args.output_dir, args.size).run()
    print(json.dumps({k: v for k, v in result.items() if k not in {"config", "source_sha256"}},
                     indent=2, ensure_ascii=False))
