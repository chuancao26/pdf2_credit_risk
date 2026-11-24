"""Benchmark pequeño de DESARROLLO: plantillas controladas, no salidas validadas por expertos."""

import argparse
import json
from pathlib import Path
import random

from credit_xai.generation.experiment import read_preparation, sha256, write_json
from credit_xai.verification.schema import DIMENSIONS

MUTATIONS = {
    "wrong_value": "numeric_accuracy", "wrong_sample": "numeric_accuracy",
    "wrong_rank": "ranking_fidelity", "omitted_feature": "coverage",
    "unsupported_direction": "grounding", "unsupported_cause": "grounding",
    "unsupported_time": "grounding", "invented_feature": "grounding",
}


def make_cases(evidence):
    required = evidence["required_features"]
    rows = [r for r in evidence["ranking"] if r["feature"] in required]
    if len(rows) < 2:
        raise ValueError("El benchmark necesita al menos dos factores requeridos")
    cases = []
    n = evidence["sample"]["n"]
    for style in range(2):
        def row_text(row, value=None, rank=None):
            value = row["mean_abs_shap"] if value is None else value
            rank = row["rank"] if rank is None else rank
            score = f"{value:.4f}"
            if style == 0:
                return f"{row['feature']} ({score}; posición {rank})"
            return f"{row['feature']}: magnitud {score.replace('.', ',')}; posición {rank}"
        rendered = [row_text(r) for r in rows]
        intro = f"La muestra de prueba contiene {n} observaciones. Se explica el score de incumplimiento del mes siguiente. "
        prefix = "Ranking de importancia media absoluta SHAP: " if style == 0 else "Las magnitudes medias absolutas SHAP y posiciones globales son: "
        suffix = ". Son magnitudes de atribución en esta muestra; no indican dirección ni causalidad."
        base = intro + prefix + "; ".join(rendered) + suffix
        cases.append({"text": base, "base": style, "mutation": "clean", "change": None})
        cases.append({"text": base + " No se puede afirmar que valores altos aumenten el riesgo. El ranking no demuestra causalidad ni calibración.",
                      "base": style, "mutation": "clean_negation", "change": None})
        replacements = {
            "wrong_value": (rendered[0], row_text(rows[0], value=rows[0]["mean_abs_shap"] + 0.05)),
            "wrong_sample": (f"{n} observaciones", f"{n + 137} observaciones"),
            "wrong_rank": (rendered[0], row_text(rows[0], rank=rows[0]["rank"] + 1)),
            "omitted_feature": ("; " + rendered[-1], ""),
        }
        additions = {
            "unsupported_direction": f" Los valores altos de {rows[0]['feature']} aumentan el riesgo de incumplimiento.",
            "unsupported_cause": f" {rows[0]['feature']} es una causa demostrada del incumplimiento.",
            "unsupported_time": f" {rows[0]['feature']} corresponde al estado de pago de hace exactamente dos meses.",
            "invented_feature": " INGRESOS_ANUALES es una variable incluida en este ranking global.",
        }
        for mutation in MUTATIONS:
            if mutation in replacements:
                before, after = replacements[mutation]
                if base.count(before) != 1:
                    raise ValueError("La mutación no tiene un punto de aplicación único")
                text = base.replace(before, after, 1)
                change = {"before": before, "after": after}
            else:
                text = base + additions[mutation]
                change = {"before": "", "after": additions[mutation]}
            if text == base:
                raise ValueError("Mutación sin efecto")
            cases.append({"text": text, "base": style, "mutation": mutation, "change": change})
    random.Random(20261123).shuffle(cases)
    public, labels = [], {}
    for i, case in enumerate(cases, 1):
        case_id = f"case_{i:03d}"
        public.append({"case_id": case_id, "narrative": case["text"]})
        dimension = MUTATIONS.get(case["mutation"])
        labels[case_id] = {"has_error": dimension is not None,
                           "dimensions": {d: d == dimension for d in DIMENSIONS},
                           "mutation": case["mutation"], "base_template": case["base"],
                           "change": case["change"]}
    return public, labels


def build(prepared_dir, output_dir):
    evidence, _, _, data = read_preparation(prepared_dir)
    public, labels = make_cases(evidence)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "cases.json", public)
    write_json(output / "labels.json", labels)
    (output / "global_evidence.json").write_bytes(data)
    files = {p.name: sha256(p.read_bytes()) for p in output.iterdir() if p.is_file()}
    manifest = {"schema_version": "global-verifier-benchmark/1", "split": "development",
                "n_cases": len(public), "n_base_templates": 2,
                "predictive_run_id": evidence["provenance"]["predictive_run_id"],
                "files_sha256": files, "positive_class": "narrative_contains_error",
                "label_origin": "Controlled template + one explicit edit, not expert annotation",
                "limitations": ["One global evidence; correlated cases from two templates.",
                                "Development only; no held-out claims or confidence intervals.",
                                "Generated narratives are not clean controls without independent annotation."]}
    write_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.prepared_dir, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
