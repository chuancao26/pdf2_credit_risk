"""Mide la concordancia de los veredictos con las alteraciones programadas."""

from collections import Counter

from credit_xai.evaluation.detection import binary_metrics, divide
from credit_xai.profile_cross.audit import check_export
from credit_xai.profile_cross.report import complete_phases, fraction, latex_table, predicted_error, write_csv

MODEL_NAMES = {"qwen": "Qwen", "gpt": "GPT-OSS", "deepseek": "DeepSeek"}
FAMILY_NAMES = {
    "InsertHallucination": "Afirmación sin respaldo",
    "NegateRelation": "Relación invertida",
    "OmitFeature": "Omisión",
    "SwapMinorFeature": "Factor secundario",
    "SwapTopFeature": "Factor principal",
}
OUTCOMES = ("tp", "tn", "fp", "fn", "abstain_positive", "abstain_negative")
METRICS = ("precision", "recall", "f1_conservative")


def summarize_counts(counts):
    tp, tn, fp, fn, ap, an = (counts[key] for key in OUTCOMES)
    precision_total = tp + fp
    recall_total = tp + fn + ap
    f1_total = 2 * tp + fp + fn + ap
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "abstain_positive": ap, "abstain_negative": an,
        "precision": divide(tp, precision_total), "precision_n": tp, "precision_N": precision_total,
        "recall": divide(tp, recall_total), "recall_n": tp, "recall_N": recall_total,
        "f1_conservative": divide(2 * tp, f1_total),
        "f1_conservative_n": 2 * tp, "f1_conservative_N": f1_total,
    }


def summarize(pairs):
    return summarize_counts(binary_metrics(pairs))


def accuracy_fields(counts, audited):
    correct = counts["tp"] + counts["tn"]
    return {"accuracy": divide(correct, audited), "accuracy_n": correct, "accuracy_N": audited}


def summarize_verifier(verifier, rows):
    counts = summarize_counts({key: sum(r[key] for r in rows) for key in OUTCOMES})
    audited = sum(r["audited"] for r in rows)
    valid = sum(r["valid"] for r in rows)
    return {
        "verifier": verifier,
        "audited": audited, "valid": valid, "abstentions": audited - valid,
        "auditable_original": sum(r["auditable_original"] for r in rows),
        "auditable_altered": sum(r["auditable_altered"] for r in rows),
        **counts,
        **accuracy_fields(counts, audited),
        "decision_coverage": divide(valid, audited),
    }


def input_condition_metrics(root, target):
    plan, _ = check_export(root)
    if plan["mode"] != "main":
        raise ValueError("Se requiere la corrida principal del perfil 867.")

    variants = {case["id"]: case["target_error_type"] for case in plan["synthetic_inputs"]["cases"]}
    families = sorted(set(variants.values()))
    experiments = plan["cases"]
    phases = complete_phases(root, plan)
    models = plan["settings"]["models"]
    by_pair, by_family = [], []
    for explainer in models:
        planned = {
            key: variants[case["variant"]] if case["variant"] is not None else None
            for key, case in experiments.items() if case["explainer"] == explainer
        }
        auditable = {r["request"]["id"] for r in phases[f"explainer-{explainer}"] if "draft" in r}
        planned_counts = Counter(planned.values())
        for verifier in models:
            if verifier == explainer:
                continue
            records = [
                r for r in phases[f"verifier-{verifier}"] if r["request"]["id"] in planned
            ]
            predictions = {r["request"]["id"]: predicted_error(r) for r in records}
            if predictions.keys() != auditable or len(predictions) != len(records):
                raise ValueError(f"Las auditorías de {explainer} y {verifier} difieren de los casos auditables.")

            pair = {"explainer": explainer, "verifier": verifier}
            counts = summarize(
                (planned[key] is not None, value != "None" if value is not None else None)
                for key, value in predictions.items()
            )
            original, altered = planned_counts[None], len(planned) - planned_counts[None]
            audited_altered = counts["recall_N"]
            audited_original = len(records) - audited_altered
            valid = len(records) - counts["abstain_positive"] - counts["abstain_negative"]
            by_pair.append({
                **pair,
                "planned_original": original, "planned_altered": altered,
                "auditable_original": audited_original, "auditable_altered": audited_altered,
                "without_auditable_original": original - audited_original,
                "without_auditable_altered": altered - audited_altered,
                "audited": len(records), "valid": valid, "abstentions": len(records) - valid,
                "truncated": sum(r["status"] == "truncated" for r in records),
                **counts,
                **accuracy_fields(counts, len(records)),
                "decision_coverage": divide(valid, len(records)),
                "end_to_end_coverage": divide(valid, len(planned)),
            })
            for family in families:
                by_family.append({
                    **pair, "target_error_type": family, "planned_positive": planned_counts[family],
                    **summarize(
                        (planned[key] == family, value == family if value is not None else None)
                        for key, value in predictions.items()
                    ),
                })

    by_verifier = [
        summarize_verifier(verifier, [r for r in by_pair if r["verifier"] == verifier])
        for verifier in models
    ]
    recalls = {}
    for family in families:
        for verifier in models:
            rows = [r for r in by_family if r["target_error_type"] == family and r["verifier"] == verifier]
            hits = sum(r["recall_n"] for r in rows)
            support = sum(r["recall_N"] for r in rows)
            recalls[family, verifier] = {
                "target_error_type": family, "verifier": verifier,
                "recall": divide(hits, support), "recall_n": hits, "recall_N": support,
            }

    target.mkdir(parents=True, exist_ok=True)
    write_csv(target / "por_dupla.csv", by_pair)
    write_csv(target / "por_familia.csv", by_family)
    write_csv(target / "por_verificador.csv", by_verifier)
    write_csv(target / "recall_por_familia_y_verificador.csv", list(recalls.values()))

    def pair_name(row):
        return " / ".join(MODEL_NAMES[key] for key in (row["explainer"], row["verifier"]))

    def display_metrics(row):
        return [fraction(row[f"{name}_n"], row[f"{name}_N"]).replace(".", ",") for name in METRICS]

    def percent(value):
        return "--" if value is None else f"{100 * value:.1f}%".replace(".", ",")

    headers = ["Revisadas", "TP", "TN", "FP", "FN", "Abst.", "Precisión", "Recall", "F1", "Accuracy"]
    fields = ("audited", *OUTCOMES[:4], "abstentions")

    def results_row(row):
        return [*(row[key] for key in fields), *(percent(row[key]) for key in (*METRICS, "accuracy"))]

    latex_table(target / "por_dupla.tex", ["Explic. / Verif.", *headers],
                [[pair_name(r), *results_row(r)] for r in by_pair], compact=True)
    latex_table(target / "por_verificador.tex", ["Verificador", *headers],
                [[MODEL_NAMES[r["verifier"]], *results_row(r)] for r in by_verifier], compact=True)
    latex_table(target / "por_familia.tex",
                ["Explic. / Verif.", "Alteración", "Precisión", "Recall", "F1"],
                [[pair_name(r), r["target_error_type"], *display_metrics(r)] for r in by_family], compact=True)

    def display_family_recall(family, verifier):
        row = recalls[family, verifier]
        return fraction(row["recall_n"], row["recall_N"]).replace(".", ",")

    latex_table(target / "recall_por_familia_y_verificador.tex",
                ["Tipo programado", *(MODEL_NAMES[model] for model in models)],
                [[FAMILY_NAMES[family], *(display_family_recall(family, model) for model in models)]
                 for family in families], compact=True)
    return by_pair, by_family
