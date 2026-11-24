"""Baseline parcial: analiza formatos explícitos, nunca certifica semántica libre."""

from decimal import Decimal
import re

from credit_xai.verification.schema import DIMENSIONS, decision

FEATURE = r"(?<![A-Za-z0-9_])([A-Z][A-Z0-9_]*)(?![A-Za-z0-9_])"
VALUE = re.compile(FEATURE + r"\s*(?:\(\s*|:\s*magnitud\s+)(0[.,]\d+)")
RANK = re.compile(FEATURE + r"\s*(?:\([^)]*?|:\s*magnitud\s+0[.,]\d+;\s*)posición\s+(\d+)")
SAMPLE = re.compile(r"\b(\d+(?:[.,\u00a0 ]\d{3})*)\s+observaciones\b")


def verify_rules(narrative, evidence):
    dimensions = {d: {"status": "not_assessable", "findings": []} for d in DIMENSIONS}
    lookup = {r["feature"]: r for r in evidence["ranking"]}
    required = set(evidence["required_features"])
    mentions = set(re.findall(FEATURE, narrative))
    values, ranks = set(), set()

    def fail(d, quote, reason):
        result = dimensions[d]
        result["status"] = "fail"
        if len(result["findings"]) < 3:
            result["findings"].append({"quote": quote, "reason": reason})

    for match in VALUE.finditer(narrative):
        feature, stated = match.groups()
        if feature not in lookup:
            continue
        decimals = len(stated.split(",")[-1].split(".")[-1])
        if decimals < 4:
            continue  # No aceptar cifras excesivamente imprecisas como comprobadas.
        values.add(feature)
        expected = Decimal(str(lookup[feature]["mean_abs_shap"]))
        tolerance = Decimal(5).scaleb(-decimals - 1)
        if abs(Decimal(stated.replace(",", ".")) - expected) > tolerance:
            fail("numeric_accuracy", match.group(), f"Magnitud incompatible con {expected} y el redondeo mostrado.")
    sample_matches = list(SAMPLE.finditer(narrative))
    for match in sample_matches:
        stated = int(re.sub(r"[.,\u00a0 ]", "", match.group(1)))
        if stated != evidence["sample"]["n"]:
            fail("numeric_accuracy", match.group(), f"La muestra tiene {evidence['sample']['n']} observaciones.")
    for match in RANK.finditer(narrative):
        feature, rank = match.groups()
        if feature in lookup:
            ranks.add(feature)
            if int(rank) != lookup[feature]["rank"]:
                fail("ranking_fidelity", match.group(), f"La posición de {feature} es {lookup[feature]['rank']}.")
    missing = required - mentions
    if missing:
        fail("coverage", "", "Factores requeridos ausentes: " + ", ".join(sorted(missing)))
    elif required <= values and sample_matches:
        # Solo pasar cobertura si también se reconoce representación del orden.
        if required <= ranks or re.search(r"orden de importancia", narrative, re.IGNORECASE):
            dimensions["coverage"]["status"] = "pass"
    if dimensions["numeric_accuracy"]["status"] != "fail" and required <= values and sample_matches:
        dimensions["numeric_accuracy"]["status"] = "pass"
    if dimensions["ranking_fidelity"]["status"] != "fail" and required <= ranks:
        dimensions["ranking_fidelity"]["status"] = "pass"
    return {"schema_version": "global-rule-verdict/1", "dimensions": dimensions,
            "decision": decision(dimensions), "method": "explicit_formats_only",
            "limitations": "No comprueba sustento semántico ni todos los formatos de prosa; not_assessable no es pass."}
