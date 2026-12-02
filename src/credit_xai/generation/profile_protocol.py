"""Mensajes y contratos v2. No llama a un LLM ni habilita despliegues v1."""

import json
from pathlib import Path
import re

from credit_xai.verification.schema import unique_object

ROOT = Path(__file__).resolve().parents[3]
PROFILE_DIMENSIONS = ("numeric_accuracy", "attribution_fidelity", "coverage", "grounding",
                      "reasoning_consistency", "scope_compliance")


def strict_json(text):
    def invalid(value):
        raise ValueError(f"Constante no JSON: {value}")
    return json.loads(text, object_pairs_hook=unique_object, parse_constant=invalid)


def resolve(document, pointer):
    if not isinstance(pointer, str) or not pointer.startswith("/") or re.search(r"~(?![01])", pointer):
        raise ValueError("Se requiere JSON Pointer absoluto válido")
    current = document
    try:
        for part in pointer[1:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(current, list):
                if not re.fullmatch(r"0|[1-9]\d*", part):
                    raise ValueError("Índice JSON Pointer inválido")
                current = current[int(part)]
            else:
                current = current[part]
    except (KeyError, IndexError, TypeError):
        raise ValueError(f"Ruta inexistente: {pointer}") from None
    return current


def text(value):
    return isinstance(value, str) and bool(value.strip())


def paths(values, evidence, allow_empty=False):
    if not isinstance(values, list) or (not values and not allow_empty):
        raise ValueError("Se requieren referencias de evidencia")
    for pointer in values:
        resolve(evidence, pointer)


def validate_explanation(data, evidence):
    required = {"schema_version", "scope", "checks_summary", "narrative", "limitations"}
    if not isinstance(data, dict) or set(data) != required or data["schema_version"] != "profile-explanation/2":
        raise ValueError("Contrato del Explicador v2 inválido")
    if data["scope"] != "profile_global_context" or evidence["scope"] != data["scope"]:
        raise ValueError("El alcance debe ser perfil con contexto global, sin SHAP local")
    if not text(data["narrative"]) or not isinstance(data["limitations"], list) or any(not text(x) for x in data["limitations"]):
        raise ValueError("Faltan narrativa o límites válidos")
    if not isinstance(data["checks_summary"], list) or not data["checks_summary"]:
        raise ValueError("Falta resumen de comprobaciones")
    for check in data["checks_summary"]:
        if not isinstance(check, dict) or set(check) != {"check", "status", "evidence_paths", "note"}:
            raise ValueError("Comprobación inválida")
        if check["status"] not in {"consistent", "inconsistent", "unavailable"} or not text(check["check"]) or not text(check["note"]):
            raise ValueError("Estado o nota inválidos")
        paths(check["evidence_paths"], evidence, allow_empty=check["status"] == "unavailable")
    return data


def parse_profile_verdict(raw, draft, evidence):
    data = strict_json(raw)
    if not isinstance(data, dict) or set(data) != {"schema_version", "dimensions"} or data["schema_version"] != "profile-verification/2":
        raise ValueError("Contrato del Verificador v2 inválido")
    dimensions = data["dimensions"]
    if not isinstance(dimensions, dict) or set(dimensions) != set(PROFILE_DIMENSIONS):
        raise ValueError("Faltan criterios de verificación")
    for dimension, result in dimensions.items():
        if not isinstance(result, dict) or set(result) != {"status", "checked_claims", "findings", "missing_evidence"}:
            raise ValueError("Formato de criterio inválido")
        if result["status"] not in {"pass", "fail", "insufficient_evidence"}:
            raise ValueError("Estado desconocido")
        if type(result["checked_claims"]) is not int or result["checked_claims"] < 0:
            raise ValueError("Número de afirmaciones inválido")
        if result["status"] == "pass" and result["checked_claims"] == 0:
            raise ValueError("Un criterio aprobado requiere al menos una comprobación declarada")
        if not isinstance(result["findings"], list) or (result["status"] == "fail") != bool(result["findings"]):
            raise ValueError("Hallazgos incompatibles con estado")
        missing = result["missing_evidence"]
        if not isinstance(missing, list) or any(not text(x) for x in missing) or (result["status"] == "insufficient_evidence") != bool(missing):
            raise ValueError("Evidencia faltante incompatible con estado")
        for finding in result["findings"]:
            required = {"draft_path", "quote", "evidence_paths", "reason", "correction"}
            if not isinstance(finding, dict) or set(finding) != required:
                raise ValueError("Formato de hallazgo inválido")
            field = resolve(draft, finding["draft_path"])
            quote = finding["quote"]
            if not isinstance(field, str) or not isinstance(quote, str) or (quote and quote not in field):
                raise ValueError("Cita inexistente en el campo indicado")
            if not quote and (dimension != "coverage" or finding["draft_path"] != "/narrative"):
                raise ValueError("Cita vacía reservada a omisiones")
            if not text(finding["reason"]) or not text(finding["correction"]):
                raise ValueError("Falta motivo o corrección")
            paths(finding["evidence_paths"], evidence)
    statuses = {r["status"] for r in dimensions.values()}
    decision = "reject" if "fail" in statuses else "accept" if statuses == {"pass"} else "undetermined"
    return {**data, "decision": decision}


def evidence_for_agents(evidence):
    # El nombre histórico del archivo de perfil contiene su categoría de riesgo.
    return {key: value for key, value in evidence.items() if key != "provenance"}


def explainer_evidence(evidence):
    """Selecciona los datos para el Explicador y conserva su precisión."""
    return {
        "scope": evidence["scope"],
        "profile": {"values": evidence["profile"]["values"]},
        "global": {key: evidence["global"][key] for key in ("sample", "aggregation", "ranking")},
        "prediction": {key: evidence["prediction"][key]
                       for key in ("score", "threshold", "predicted_class")},
    }


def render_explainer_instructions(instructions, evidence):
    """Añade el glosario de la evidencia al texto del prompt."""
    if "{columnas}" in instructions:
        columns = ["- ID: identificador de cada cliente. El modelo usa las 23 variables del perfil."]
        payment_codes = None
        for feature, definition in evidence["feature_dictionary"].items():
            line = f"- {feature}: {definition['description']}"
            if unit := definition.get("unit"):
                line += f" ({unit})"
            if codes := definition.get("codes"):
                if feature.startswith("PAY_") and not feature.startswith("PAY_AMT"):
                    payment_codes = codes
                else:
                    line += f". {codes}"
            columns.append(line)
        if payment_codes:
            columns.append(f"Escala común de los estados de pago: {payment_codes}")
        instructions = instructions.replace("{columnas}", "\n".join(columns))
    count = len(evidence["global"]["required_features"])
    return instructions.replace("{n_factores}", str(count))


def build_messages(role, family, evidence, draft=None, instructions=None, feedback=None):
    if role not in {"explainer", "verifier"} or family not in {"qwen3", "deepseek_r1_distill", "gpt_oss"}:
        raise ValueError("Rol o familia desconocidos")
    if evidence.get("scope") != "profile_global_context" or "local" in evidence or "shap_local" in evidence:
        raise ValueError("Esta metodología usa exclusivamente perfil y SHAP global")
    instructions = instructions or (ROOT / "prompts" / role / "profile_v2.txt").read_text(encoding="utf-8")
    if role == "explainer":
        instructions = render_explainer_instructions(instructions, evidence)
        evidence = explainer_evidence(evidence)
    else:
        evidence = evidence_for_agents(evidence)
    payload = {"evidence": evidence}
    if role == "explainer":
        if feedback is not None:
            validate_explanation(draft, evidence)
            if feedback["decision"] != "reject":
                raise ValueError("La corrección requiere un rechazo válido")
            payload.update(draft=draft, feedback=feedback["dimensions"])
            instructions += (
                "\n\nREVISIÓN ÚNICA: conserva el contrato de salida. Revisa el borrador frente "
                "a la evidencia. Usa los hallazgos como observaciones a comprobar. Corrige "
                "solo los errores respaldados por la evidencia y conserva lo que ya es correcto. "
                "Entrega la narrativa completa en español."
            )
        elif draft is not None:
            raise ValueError("La generación inicial zero-shot no recibe borrador ni ejemplos")
    else:
        if feedback is not None:
            raise ValueError("El Verificador recibe únicamente la evidencia y el borrador")
        validate_explanation(draft, evidence)
        payload["draft"] = draft
    content = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    if family == "deepseek_r1_distill":
        # Recomendación oficial R1: instrucciones en user, sin system.
        return [{"role": "user", "content": instructions + "\n\nDATOS JSON:\n" + content}]
    return [{"role": "system", "content": instructions}, {"role": "user", "content": content}]
