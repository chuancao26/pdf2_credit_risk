"""Exporta métricas ya calculadas a tablas Markdown/LaTeX, sin inferencia."""

import argparse
import json
from pathlib import Path


def percent(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def export(run_dir):
    run = Path(run_dir)
    data = json.loads((run / "05_evaluation/detection_metrics.json").read_text())
    summary = json.loads((run / "06_reports/verification_summary.json").read_text())
    if summary["received"] != summary["requested"]:
        raise ValueError("No exportar una evaluación incompleta")
    rows = []
    for key, name in (("rules", "Reglas parciales"), ("llm", "Qwen3-8B Verifier")):
        m = data[key]["overall"]
        rows.append([name, str(m["tp"]), str(m["fn"]), str(m["fp"]), str(m["tn"]),
                     str(m["abstain_positive"] + m["abstain_negative"]),
                     percent(m["precision_decided"]), percent(m["error_recall_all_cases"]),
                     percent(m["decision_coverage"])])
    headers = ["Método", "TP", "FN", "FP", "TN", "Abstenciones", "Precisión", "Recall de errores", "Cobertura de decisión"]
    markdown = [f"# Detección de errores: {summary['run_id']}", "", "Conjunto de desarrollo: 20 casos dependientes de dos plantillas y una misma evidencia. No es evaluación final.", "",
                "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    markdown.extend("| " + " | ".join(row) + " |" for row in rows)
    markdown += ["", "Positivo = narrativa con error. TP/FN/FP/TN incluyen solo decisiones; las abstenciones se muestran aparte. Recall = TP / todos los errores conocidos, incluidas abstenciones e inválidos. Precisión = TP / (TP + FP); — indica denominador cero. La cobertura mide decisiones emitidas, no cobertura de factores en la narrativa.", "",
                 "Las reglas no evalúan sustento semántico y pueden abstenerse. Un dictamen del LLM no sustituye la etiqueta de evaluación. Las narrativas naturales no entran en estas métricas.", "",
                 "Coincidencia exacta de las cuatro dimensiones del LLM: " + percent(data["llm"]["exact_dimension_match_all_cases"]) + ". Un rechazo por una razón equivocada puede ser TP binario y fallar esta comprobación.", "",
                 "## Desglose del LLM por dimensión", "", "| Dimensión | TP | FN | FP | TN | Abstenciones |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for dimension, m in data["llm"]["dimensions"].items():
        markdown.append(f"| {dimension} | {m['tp']} | {m['fn']} | {m['fp']} | {m['tn']} | {m['abstain_positive'] + m['abstain_negative']} |")
    markdown += ["", "## Narrativas originales (sin etiqueta independiente)", ""]
    for case_id, natural in data["natural_narratives"].items():
        verdict = natural["verdict"]
        decision = verdict["decision"] if verdict else "invalid"
        markdown.append(f"- {natural['source_request_id']}: {decision}. Ver detalle en `03_verifications/{case_id}.json`.")
    markdown.append("")
    out = run / "06_reports"
    (out / "detection_table.md").write_text("\n".join(markdown))
    latex = [r"\begin{tabular}{lrrrrrrrr}", r"\hline",
             r"Método & TP & FN & FP & TN & Abst. & Precisión & Recall & Cobertura \\", r"\hline"]
    for row in rows:
        latex.append(" & ".join(cell.replace("%", r"\%") for cell in row) + r" \\")
    latex += [r"\hline", r"\end{tabular}", "% Desarrollo: casos dependientes; no usar como evaluación final.", ""]
    (out / "detection_table.tex").write_text("\n".join(latex))
    return out / "detection_table.md"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    print(export(parser.parse_args().run_dir))
