"""Contrato estricto de dictámenes, sin corregir respuestas del LLM."""

import json

DIMENSIONS = ("numeric_accuracy", "ranking_fidelity", "coverage", "grounding")
STATUSES = {"pass", "fail", "not_assessable"}


def decision(dimensions):
    statuses = [dimensions[d]["status"] for d in DIMENSIONS]
    return "fail" if "fail" in statuses else "pass" if set(statuses) == {"pass"} else "undetermined"


def unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Clave JSON duplicada: {key}")
        value[key] = item
    return value


def parse_verdict(text, narrative):
    """Rechaza prosa, fences, claves repetidas y citas que no están en el texto."""
    def nonfinite(value):
        raise ValueError(f"Número JSON no finito: {value}")
    data = json.loads(text, object_pairs_hook=unique_object, parse_constant=nonfinite)
    if not isinstance(data, dict) or set(data) != {"dimensions"}:
        raise ValueError("Se requiere exclusivamente dimensions")
    dimensions = data["dimensions"]
    if not isinstance(dimensions, dict) or set(dimensions) != set(DIMENSIONS):
        raise ValueError("Se requieren las cuatro dimensiones")
    for dimension, result in dimensions.items():
        if not isinstance(result, dict) or set(result) != {"status", "findings"}:
            raise ValueError("Formato de dimensión inválido")
        if result["status"] not in STATUSES or not isinstance(result["findings"], list) or len(result["findings"]) > 3:
            raise ValueError("Estado o número de hallazgos inválido")
        if (result["status"] == "fail") != bool(result["findings"]):
            raise ValueError("Solo fail debe contener hallazgos")
        for finding in result["findings"]:
            if not isinstance(finding, dict) or set(finding) != {"quote", "reason"}:
                raise ValueError("Formato de hallazgo inválido")
            quote, reason = finding["quote"], finding["reason"]
            if not isinstance(quote, str) or len(quote) > 600 or (not quote and dimension != "coverage"):
                raise ValueError("Cita vacía o inválida")
            if quote and quote not in narrative:
                raise ValueError("Cita inexistente en la narrativa")
            if not isinstance(reason, str) or not reason.strip() or len(reason) > 600:
                raise ValueError("Justificación inválida")
    return {"dimensions": dimensions, "decision": decision(dimensions)}
