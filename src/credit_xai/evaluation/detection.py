"""Métricas binarias que contabilizan las abstenciones."""

from collections import Counter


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
