"""Prepara evidencia y prompt global desde outputs existentes, sin inferencia.

No importa el modelo predictivo ni carga pickle/checkpoints. No llama a APIs.
"""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from string import Template
import zipfile

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TEMPLATE = ROOT / "prompts/explainer/global_v1.txt"


def number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: se esperaba un número")
    if not math.isfinite(value):
        raise ValueError(f"{name}: valor no finito")
    return float(value)


def load_evidence(source, top_k=5):
    """Carga un ZIP predictivo o su carpeta extraída y valida el ranking global."""
    source = Path(source).resolve()
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k debe ser un entero positivo")
    if source.is_dir():
        available = {p.name for p in source.iterdir() if p.is_file()}
        read = lambda name: (source / name).read_bytes()
        archive = None
    else:
        archive = zipfile.ZipFile(source)
        available = set(archive.namelist())
        read = archive.read
    try:
        required = {"shap_global.json", "ejecucion.json"}
        if not required <= available:
            raise ValueError(f"Faltan outputs globales o procedencia: {sorted(required - available)}")
        names = sorted(required | ({"importancia_global.csv"} & available))
        contents = {name: read(name) for name in names}
        hashes = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
        verified = False
        if "manifest.json" in available:
            manifest = json.loads(read("manifest.json"))
            for name, data in contents.items():
                record = manifest.get(name, {})
                if record.get("sha256") != hashes[name] or record.get("bytes") != len(data):
                    raise ValueError(f"No coincide con el manifiesto: {name}")
            verified = True
        shap = json.loads(contents["shap_global.json"])
        run = json.loads(contents["ejecucion.json"])
        if not isinstance(run.get("run_id"), str) or not run["run_id"].strip():
            raise ValueError("Falta run_id de la ejecución predictiva")
        feature_names = shap.get("feature_names")
        scores = shap.get("importancia_global_mean_abs_shap")
        if not isinstance(feature_names, list) or not feature_names or any(not isinstance(n, str) or not n for n in feature_names):
            raise ValueError("feature_names debe ser una lista de nombres")
        if len(set(feature_names)) != len(feature_names):
            raise ValueError("Hay características duplicadas")
        if not isinstance(scores, dict) or set(scores) != set(feature_names):
            raise ValueError("Las características del ranking no coinciden con feature_names")
        scores = {name: number(value, name) for name, value in scores.items()}
        precision = "json_exportado_redondeado"
        if "importancia_global.csv" in contents:
            rows = list(csv.DictReader(io.StringIO(contents["importancia_global.csv"].decode("utf-8-sig"))))
            if not rows or len(rows) != len(feature_names) or {row.get("feature") for row in rows} != set(feature_names):
                raise ValueError("El CSV global tiene características ausentes o repetidas")
            precise = {row["feature"]: number(float(row["mean_abs_shap"]), row["feature"]) for row in rows}
            # El JSON del pipeline actual redondea a cuatro decimales.
            if any(abs(precise[name] - scores[name]) > 0.000050001 for name in feature_names):
                raise ValueError("El CSV y el JSON contienen importancias incompatibles")
            scores = precise
            precision = "csv_sin_redondeo_adicional"
        if any(value < 0 for value in scores.values()) or sum(scores.values()) <= 0:
            raise ValueError("Las importancias absolutas deben ser no negativas y no todas cero")
        count = shap.get("n_muestras_evaluadas")
        if type(count) is not int or count <= 0:
            raise ValueError("n_muestras_evaluadas debe ser un entero positivo")
        if top_k > len(feature_names):
            raise ValueError("top_k excede el número de características")
        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        ranking = []
        last_value, rank = None, 0
        for position, (name, value) in enumerate(ordered, 1):
            if value != last_value:
                rank = position
            ranking.append({"feature": name, "rank": rank, "mean_abs_shap": value})
            last_value = value
        selected = [row["feature"] for row in ranking if row["mean_abs_shap"] >= ranking[top_k - 1]["mean_abs_shap"]]
        return {
            "schema_version": "global-narrative-evidence/1",
            "scope": "global",
            "provenance": {"predictive_run_id": run["run_id"],
                           "checkpoint_sha256": run.get("checkpoint_sha256"),
                           "source_sha256": hashes, "manifest_verified_for_inputs": verified},
            "target": "Incumplimiento del pago el mes siguiente (clase 1)",
            "sample": {"split": "test", "n": count},
            "attribution": {"method": "SHAP", "aggregation": "mean_absolute_shap",
                            "output_scale": "sigmoid_score", "precision": precision,
                            "interpretation": "Magnitud media absoluta de las atribuciones en la muestra evaluada; no dirección ni causalidad."},
            "ranking": ranking,
            "required_features": selected,
            "selection": {"top_k": top_k, "include_boundary_ties": True},
            "limits": ["No contiene atribuciones locales ni perfiles de clientes.",
                       "No permite inferir el efecto de valores altos o bajos de una característica.",
                       "La media absoluta no establece una contribución positiva o negativa.",
                       "No demuestra causalidad, calibración, equidad ni aptitud de concesión de crédito."],
        }
    finally:
        if archive is not None:
            archive.close()


def build_prompt(evidence, template_path=DEFAULT_TEMPLATE):
    template = Path(template_path).read_text(encoding="utf-8")
    return Template(template).substitute(EVIDENCE_JSON=json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False))


def prepare(source, output, top_k=5, template_path=DEFAULT_TEMPLATE):
    evidence = load_evidence(source, top_k)
    prompt = build_prompt(evidence, template_path)
    output = Path(output)
    # Un directorio nuevo evita sustituir silenciosamente otro experimento.
    output.mkdir(parents=True, exist_ok=False)
    (output / "global_evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "explainer_prompt.txt").write_text(prompt, encoding="utf-8")
    record = {"status": "prepared_without_inference", "scope": "global",
              "predictive_run_id": evidence["provenance"]["predictive_run_id"],
              "template_name": Path(template_path).name,
              "template_sha256": hashlib.sha256(Path(template_path).read_bytes()).hexdigest(),
              "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
              "top_k": top_k}
    (output / "preparation.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="ZIP predictivo o carpeta extraída")
    parser.add_argument("--output", type=Path, required=True, help="Directorio nuevo de preparación")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, args.top_k), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
