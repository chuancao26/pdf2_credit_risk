"""Ejecuta los dos agentes con DeepSeek y puntúa veredictos con etiquetas externas."""

import argparse
from collections import Counter
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import random
from statistics import mean, median
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from credit_xai.evaluation.detection import binary_metrics, divide
from credit_xai.generation.experiment import write_json
from credit_xai.generation.prepare_profile import load_profile
from credit_xai.generation.profile_protocol import (
    PROFILE_ERROR_TYPES,
    ROOT,
    build_messages,
    evidence_for_agents,
    parse_explainer_output,
    parse_profile_verdict,
    strict_json,
    validate_explanation,
)

ENDPOINT = "https://api.deepseek.com/chat/completions"
RUN_ID = "20261120T152513_489187Z"
DEFAULT_SOURCE = ROOT / "artifacts" / "predictive" / RUN_ID / f"{RUN_ID}.zip"
DEFAULT_PROFILE = "cliente_riesgo_medio_idx867_xai.json"
EXPLAINER_TRANSPORT = (
    "\n\nEn este transporte, usa el canal nativo de razonamiento para el contenido de <think> "
    "y el canal de respuesta final para la narrativa en texto. El programa agrega las etiquetas "
    "al guardar la salida. Entrega solo la narrativa en el canal final."
)


def read_json(path):
    return strict_json(path.read_text(encoding="utf-8"))


def synthetic_inputs(spec, evidence):
    """Materializa las variantes de entrada sin tocar la evidencia del Verificador."""
    if spec.get("schema_version") != "profile-synthetic-inputs/1":
        raise ValueError("Versión desconocida de las entradas sintéticas")
    if spec["profile_test_position"] != evidence["profile"]["test_position"]:
        raise ValueError("Las alteraciones sintéticas corresponden a otro perfil")
    variants = {}
    for case in spec["cases"]:
        case_id = case["id"]
        if case_id in variants or case["target_error_type"] not in PROFILE_ERROR_TYPES[:-1]:
            raise ValueError(f"Identificador duplicado o categoría inválida en {case_id}")
        altered = deepcopy(evidence)
        for change in case["changes"]:
            path = change["path"]
            section, *parents, key = path
            if section not in ("profile", "global", "prediction", "feature_dictionary"):
                raise ValueError(f"Campo fuera de XAI Content en {case_id}: {path}")
            target = altered[section]
            try:
                for parent in parents:
                    target = target[parent]
                if target[key] != change["before"]:
                    raise ValueError(f"El valor original no coincide en {case_id}: {path}")
                if "after" in change:
                    target[key] = change["after"]
                else:
                    del target[key]
            except (KeyError, IndexError, TypeError):
                raise ValueError(f"Ruta de mutación inexistente en {case_id}: {path}") from None
        if evidence_for_agents(altered) == evidence_for_agents(evidence):
            raise ValueError(f"La variante {case_id} no modifica XAI Content")
        variants[case_id] = altered
    return variants


def request_completion(api_key, messages, settings, role):
    payload = {
        "model": settings["model"],
        "messages": messages,
        "thinking": {"type": "enabled"},
        "reasoning_effort": settings["reasoning_effort"],
        "max_tokens": settings["max_tokens"],
        "stream": False,
    }
    if role == "verifier":
        payload["response_format"] = {"type": "json_object"}
    request = Request(ENDPOINT, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                      headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=settings["timeout"]) as response:
            body = response.read().decode("utf-8")
    except HTTPError as error:
        # La respuesta de error del proveedor se omite para no imprimir secretos.
        raise RuntimeError(f"DeepSeek devolvió HTTP {error.code}. Revisa la clave, el saldo o el límite de la API.") from None
    except (URLError, TimeoutError):
        raise RuntimeError("La conexión con DeepSeek falló o alcanzó el tiempo límite.") from None
    try:
        return strict_json(body)
    except ValueError:
        raise RuntimeError("DeepSeek no devolvió una respuesta JSON de la API.") from None


def evaluate_completion(response, role):
    if not isinstance(response, dict):
        raise ValueError("Respuesta de API inválida")
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("Se esperaba una alternativa en la respuesta de DeepSeek")
    choice = choices[0]
    if choice.get("finish_reason") != "stop":
        raise ValueError(f"Respuesta incompleta de DeepSeek ({choice.get('finish_reason')})")
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ValueError("Falta el mensaje de DeepSeek")
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("Falta el texto de la respuesta de DeepSeek")
    if role == "verifier":
        return {"judgment": parse_profile_verdict(content)}

    reasoning = message.get("reasoning_content")
    if reasoning is not None and not isinstance(reasoning, str):
        raise ValueError("El razonamiento de DeepSeek debe ser texto")
    if reasoning and reasoning.strip() and not content.lstrip().startswith("<think>"):
        draft = validate_explanation({"cot": reasoning.strip(), "narrative": content.strip()})
    else:
        draft = parse_explainer_output(content)
    return {
        "draft": draft,
        "tagged_output": f"<think>\n{draft['cot']}\n</think>\n\n{draft['narrative']}",
    }


def record_stage(path, messages, settings, role, complete):
    if path.is_file():
        record = read_json(path)
        if record["messages"] != messages:
            raise ValueError("El mensaje guardado difiere del mensaje de esta corrida")
        return record
    started = time.perf_counter()
    response = complete(messages, settings, role)
    record = {"latency_seconds": time.perf_counter() - started, "messages": messages, "response": response}
    try:
        record.update(evaluate_completion(response, role), status="valid")
    except ValueError as error:
        record.update(status="invalid", error=str(error))
    write_json(path, record)
    return record


def describe_stage(records, planned):
    latencies = [record["latency_seconds"] for record in records]
    usage = Counter()
    usage_count = 0
    for record in records:
        response = record["response"]
        tokens = response.get("usage") if isinstance(response, dict) else None
        if isinstance(tokens, dict):
            usage_count += 1
            usage.update({key: count for key, count in tokens.items() if type(count) is int and count >= 0})
    valid = sum(record["status"] == "valid" for record in records)
    return {
        "planned": planned,
        "called": len(records),
        "valid": valid,
        "invalid": len(records) - valid,
        "skipped": planned - len(records),
        "valid_share_all_planned": divide(valid, planned),
        "latency_seconds": {
            "mean": mean(latencies) if latencies else None,
            "median": median(latencies) if latencies else None,
            "total": sum(latencies),
        },
        "usage_reports": usage_count,
        "tokens": dict(usage),
    }


def summarize(explanations, verifications, runs):
    judgments = [record["judgment"] for record in verifications.values() if record["status"] == "valid"]
    decisions = Counter(judgment["verdict"] for judgment in judgments)
    paired_latencies = [
        explanations[key]["latency_seconds"] + record["latency_seconds"]
        for key, record in verifications.items()
    ]
    return {
        "runs": runs,
        "explainer": describe_stage(explanations.values(), runs),
        "verifier": describe_stage(verifications.values(), runs),
        "paired_latency_seconds_mean": mean(paired_latencies) if paired_latencies else None,
        "decisions": {"accept": decisions["accept"], "reject": decisions["reject"]},
        "accepted_share_all_planned": divide(decisions["accept"], runs),
        "decision_coverage": divide(len(judgments), runs),
        "reported_error_types": dict(Counter(j["error type"] for j in judgments if j["verdict"] == "reject")),
        "reported_confidence_mean": mean(j["confidence"] for j in judgments) if judgments else None,
        "explanations_missing_cot": sum(
            record["status"] == "valid" and not record["draft"]["cot"] for record in explanations.values()
        ),
        "detection_metrics": "Se calculan con el subcomando score y etiquetas independientes.",
    }


def execute(directory, evidence, settings, complete, resume=False, synthetic_spec=None):
    prompts = {
        role: (ROOT / "prompts" / role / "profile_v2.txt").read_text(encoding="utf-8")
        for role in ("explainer", "verifier")
    }
    identity = {"schema_version": "deepseek-profile/1", "settings": settings,
                "evidence": evidence, "prompts": prompts,
                "explainer_transport_instructions": EXPLAINER_TRANSPORT, "endpoint": ENDPOINT}
    runs = settings["runs"]
    cases = [None] * runs
    variants = {}
    if synthetic_spec is not None:
        variants = synthetic_inputs(synthetic_spec, evidence)
        if not 0 < len(variants) < runs:
            raise ValueError("La corrida debe incluir casos sintéticos y casos con evidencia original")
        by_id = {case["id"]: case for case in synthetic_spec["cases"]}
        cases[:len(variants)] = [by_id[case_id] for case_id in variants]
        random.Random(867).shuffle(cases)
        identity["input_cases"] = {f"case_{i:02d}": case for i, case in enumerate(cases, 1)}
    snapshot = directory / "inputs.json"
    directory.mkdir(parents=True, exist_ok=resume)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            if read_json(snapshot) != identity:
                raise ValueError("La reanudación exige la misma evidencia, prompts y configuración")
        else:
            write_json(snapshot, identity)

        explanations, verifications = {}, {}
        for number, variant in enumerate(cases, 1):
            case = f"case_{number:02d}"
            print(f"{case} · explicación y verificación", flush=True)
            exp_evidence = evidence if variant is None else variants[variant["id"]]
            exp_messages = build_messages("explainer", "deepseek_api", exp_evidence, instructions=prompts["explainer"])
            exp_messages[0]["content"] += EXPLAINER_TRANSPORT
            exp = record_stage(directory / f"{case}_explanation.json", exp_messages, settings, "explainer", complete)
            explanations[case] = exp
            if exp["status"] == "valid":
                messages = build_messages("verifier", "deepseek_api", evidence, exp["draft"], prompts["verifier"])
                verifications[case] = record_stage(
                    directory / f"{case}_verification.json", messages, settings, "verifier", complete,
                )

        metrics = summarize(explanations, verifications, runs)
        if synthetic_spec is not None:
            metrics["by_explainer_input"] = {}
            for name, is_modified in (("original", False), ("synthetic", True)):
                keys = [key for key, variant in identity["input_cases"].items()
                        if (variant is not None) == is_modified]
                metrics["by_explainer_input"][name] = summarize(
                    {key: explanations[key] for key in keys},
                    {key: verifications[key] for key in keys if key in verifications}, len(keys),
                )
        write_json(directory / "metrics.json", metrics)
        review = directory / "review.json"
        if not review.exists():
            write_json(review, {
                "evidence": evidence_for_agents(evidence),
                "cases": {
                    case: {**record["draft"], "expected_error_type": None}
                    for case, record in explanations.items() if record["status"] == "valid"
                },
            })
        return metrics


def score(directory, labels_path):
    review = read_json(labels_path)
    if not isinstance(review, dict) or not isinstance(review.get("cases"), dict):
        raise ValueError("Se requiere un archivo de revisión con el objeto cases")
    metrics = read_json(directory / "metrics.json")
    inputs = read_json(directory / "inputs.json")
    cases = {}
    for number in range(1, metrics["runs"] + 1):
        case = f"case_{number:02d}"
        explanation = read_json(directory / f"{case}_explanation.json")
        if explanation["status"] == "valid":
            cases[case] = explanation["draft"]
    if set(cases) != set(review["cases"]):
        raise ValueError("Las etiquetas deben cubrir todos los casos con narrativa de esta corrida")
    if review.get("evidence") != evidence_for_agents(inputs["evidence"]):
        raise ValueError("La evidencia etiquetada difiere de la evidencia de la corrida")
    labels, predictions = {}, {}
    for case, draft in cases.items():
        label = review["cases"][case]
        if not isinstance(label, dict) or any(label.get(key) != value for key, value in draft.items()):
            raise ValueError(f"La narrativa o el CoT de {case} difieren de la corrida")
        expected = label.get("expected_error_type")
        if expected not in PROFILE_ERROR_TYPES:
            raise ValueError(f"Completa expected_error_type de {case} con una categoría válida")
        verification = read_json(directory / f"{case}_verification.json")
        labels[case] = expected
        predictions[case] = verification["judgment"]["error type"] if verification["status"] == "valid" else None

    positive = [case for case, label in labels.items() if label != "None"]
    exact = sum(labels[case] == predictions[case] for case in labels)
    type_hits = sum(labels[case] == predictions[case] for case in positive)
    per_type = {}
    for kind in PROFILE_ERROR_TYPES:
        if kind == "None":
            continue
        per_type[kind] = binary_metrics([
            (expected == kind, predictions[case] == kind if predictions[case] is not None else None)
            for case, expected in labels.items()
        ])
        per_type[kind]["support"] = sum(expected == kind for expected in labels.values())
        if not per_type[kind]["support"]:
            per_type[kind]["f1_conservative"] = None
    report = {
        "positive_class": "explanation_has_error",
        "planned_cycles": metrics["runs"],
        "scored_cases": len(cases),
        "cycles_without_auditable_explanation": metrics["runs"] - len(cases),
        "overall": binary_metrics([
            (expected != "None", predictions[case] != "None" if predictions[case] is not None else None)
            for case, expected in labels.items()
        ]),
        "by_error_type": per_type,
        "exact_error_type_match_all_cases": divide(exact, len(labels)),
        "exact_error_type_match_positive_cases": divide(type_hits, len(positive)),
    }
    if "input_cases" in inputs:
        propagation = Counter()
        for case, variant in inputs["input_cases"].items():
            if variant is None:
                continue
            if case not in labels:
                propagation["without_auditable_explanation"] += 1
            elif labels[case] == variant["target_error_type"]:
                propagation["target_error_observed"] += 1
            elif labels[case] == "None":
                propagation["no_error_observed"] += 1
            else:
                propagation["different_error_observed"] += 1
        report["synthetic_input_outcomes"] = dict(propagation)
    write_json(directory / "detection_metrics.json", report)
    return report


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Se espera un entero positivo")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="ejecuta el Explicador y el Verificador")
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    run.add_argument("--profile-file", default=DEFAULT_PROFILE)
    run.add_argument("--model", choices=("deepseek-flash", "deepseek-v4-pro"), default="deepseek-flash")
    run.add_argument("--runs", type=positive_int, default=10)
    run.add_argument("--synthetic-inputs", type=Path, help="variantes que solo recibe el Explicador")
    run.add_argument("--reasoning-effort", choices=("low", "high", "max"), default="low")
    run.add_argument("--max-tokens", type=positive_int, default=4096)
    run.add_argument("--timeout", type=positive_int, default=180)
    run.add_argument("--resume", action="store_true")
    scoring = commands.add_parser("score", help="calcula métricas de detección sin red")
    scoring.add_argument("--output-dir", type=Path, required=True)
    scoring.add_argument("--labels", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "score":
            result = score(args.output_dir, args.labels or args.output_dir / "review.json")
        else:
            api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
            if not api_key:
                parser.error("Define DEEPSEEK_API_KEY en la terminal antes de ejecutar run")
            evidence = load_profile(args.source, args.profile_file)
            settings = {key: getattr(args, key) for key in ("runs", "model", "reasoning_effort", "max_tokens", "timeout")}

            def complete(messages, settings, role):
                return request_completion(api_key, messages, settings, role)

            spec = read_json(args.synthetic_inputs) if args.synthetic_inputs else None
            result = execute(args.output_dir, evidence, settings, complete, args.resume, synthetic_spec=spec)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
