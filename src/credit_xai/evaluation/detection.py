"""Clase positiva = texto con error; las abstenciones permanecen en denominadores."""

from collections import Counter

from credit_xai.verification.schema import DIMENSIONS


def divide(a, b):
    return a / b if b else None


def binary_metrics(pairs):
    """pairs: (error conocido bool, predicción bool o None)."""
    counts = Counter({k: 0 for k in ("tp", "tn", "fp", "fn", "abstain_positive", "abstain_negative")})
    for actual, predicted in pairs:
        if type(actual) is not bool or (predicted is not None and type(predicted) is not bool):
            raise ValueError("Etiquetas y predicciones deben ser booleanos o abstención")
        key = ("abstain_positive" if actual else "abstain_negative") if predicted is None else (
            "tp" if actual and predicted else "fn" if actual else "fp" if predicted else "tn")
        counts[key] += 1
    n = sum(counts.values())
    tp, tn, fp, fn = (counts[k] for k in ("tp", "tn", "fp", "fn"))
    positive = tp + fn + counts["abstain_positive"]
    negative = tn + fp + counts["abstain_negative"]
    return {**counts, "n": n, "decision_coverage": divide(tp + tn + fp + fn, n),
            "precision_decided": divide(tp, tp + fp),
            "error_recall_all_cases": divide(tp, positive),
            "false_positive_rate_all_controls": divide(fp, negative),
            "specificity_all_controls": divide(tn, negative),
            "strict_accuracy": divide(tp + tn, n),
            "selective_accuracy": divide(tp + tn, tp + tn + fp + fn),
            "f1_conservative": divide(2 * tp, 2 * tp + fp + fn + counts["abstain_positive"])}


def report(labels, verdicts, dimensions=DIMENSIONS, template_description="dos plantillas"):
    if set(labels) - set(verdicts):
        raise ValueError("Faltan predicciones: no se deben omitir casos del denominador")
    def predicted(case_id, dimension=None):
        result = verdicts[case_id]
        if result.get("validation_status") != "valid":
            return None
        status = result["verdict"]["dimensions"][dimension]["status"] if dimension else result["verdict"]["decision"]
        if status in {"fail", "reject"}:
            return True
        if status in {"pass", "accept"}:
            return False
        return None
    overall = binary_metrics([(label["has_error"], predicted(key)) for key, label in labels.items()])
    per_dimension = {d: binary_metrics([(label["dimensions"][d], predicted(key, d)) for key, label in labels.items()])
                     for d in dimensions}
    types = {}
    for kind in sorted({label["mutation"] for label in labels.values()}):
        types[kind] = binary_metrics([(label["has_error"], predicted(key)) for key, label in labels.items() if label["mutation"] == kind])
    exact = sum(verdicts[k].get("validation_status") == "valid" and all(
        predicted(k, d) is label["dimensions"][d] for d in dimensions) for k, label in labels.items())
    return {"positive_class": "narrative_contains_error", "overall": overall, "dimensions": per_dimension,
            "by_mutation": types, "exact_dimension_match_all_cases": divide(exact, len(labels)),
            "invalid_outputs": sum(verdicts[k].get("validation_status") != "valid" for k in labels),
            "note": "Abstenciones/JSON inválidos cuentan como casos no resueltos, nunca como aceptación. "
                    "Recall incluye todos los errores; strict_accuracy incluye todos los casos. "
                    f"Sin intervalos: casos dependientes de {template_description}."}
