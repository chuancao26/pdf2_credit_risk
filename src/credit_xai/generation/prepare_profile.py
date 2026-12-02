"""Prepara perfil + SHAP global. No carga SHAP local, pesos ni etiquetas reales."""

import argparse
import csv
import io
import json
import math
from pathlib import Path
import zipfile

from credit_xai.generation.experiment import sha256, write_json
from credit_xai.generation.prepare_global import load_evidence
from credit_xai.generation.profile_protocol import build_messages, render_explainer_instructions

ROOT = Path(__file__).resolve().parents[3]
MONTHS = ("septiembre", "agosto", "julio", "junio", "mayo", "abril")
PAY_MONTHS = dict(zip(("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"), MONTHS))
PAY_CODES = ("−1 = pago puntual, 1 a 8 = número de meses de atraso y 9 = nueve meses o más. "
             "UCI no especifica el significado de 0 y −2. Consérvalos como códigos registrados.")
DEMOGRAPHIC_CODES = {
    "SEX": ("Sexo registrado", "1 = masculino, 2 = femenino."),
    "EDUCATION": ("Nivel educativo registrado",
                  "1 = posgrado, 2 = universidad, 3 = secundaria, 4 = otros. "
                  "Los códigos 5 y 6 se presentan como desconocidos en esta convención."),
    "MARRIAGE": ("Estado civil registrado", "1 = casado, 2 = soltero, 3 = otros."),
}


def finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Valor numérico inválido: {name}")
    return float(value)


def definition(feature):
    """Describe las columnas UCI con las unidades y categorías de la evidencia."""
    if feature in DEMOGRAPHIC_CODES:
        description, codes = DEMOGRAPHIC_CODES[feature]
        return {"description": description, "unit": None, "codes": codes}
    if feature in PAY_MONTHS:
        return {"description": f"Estado de pago en {PAY_MONTHS[feature]} de 2005",
                "unit": "código", "codes": PAY_CODES}
    if feature == "LIMIT_BAL":
        description, unit = "Crédito otorgado, incluido el crédito individual y suplementario familiar", "NT$"
    elif feature == "AGE":
        description, unit = "Edad registrada", "años"
    elif feature.startswith(("BILL_AMT", "PAY_AMT")) and feature[-1] in "123456":
        month = MONTHS[int(feature[-1]) - 1]
        amount = "Importe del estado de cuenta" if feature.startswith("BILL_AMT") else "Importe del pago anterior"
        description, unit = f"{amount} en {month} de 2005", "NT$"
    else:
        description, unit = "Valor o etiqueta exportada para " + feature, None
    return {"description": description, "unit": unit}


def load_profile(source, profile_file, top_k=5):
    if Path(profile_file).name != profile_file or not profile_file.endswith(".json"):
        raise ValueError("profile_file debe ser el nombre de un JSON del paquete")
    global_evidence = load_evidence(source, top_k)
    source = Path(source)
    archive = None if source.is_dir() else zipfile.ZipFile(source)
    read = (lambda name: (source / name).read_bytes()) if archive is None else archive.read
    names = [profile_file, "contexto_explicacion.json", "predicciones_test.csv", "umbral.json"]
    try:
        contents = {n: read(n) for n in names}
        try:
            manifest = json.loads(read("manifest.json"))
        except (FileNotFoundError, KeyError):
            raise ValueError("Se requiere manifest.json para vincular perfil y predicción") from None
        for name, data in contents.items():
            if manifest.get(name, {}).get("sha256") != sha256(data) or manifest[name].get("bytes") != len(data):
                raise ValueError(f"No coincide con el manifiesto: {name}")
    finally:
        if archive is not None:
            archive.close()
    client = json.loads(contents[profile_file])
    context = json.loads(contents["contexto_explicacion.json"])
    threshold_record = json.loads(contents["umbral.json"])
    run_id = global_evidence["provenance"]["predictive_run_id"]
    if client.get("run_id") != run_id:
        raise ValueError("El perfil pertenece a otra ejecución predictiva")
    position = client["indice_cliente_test"]
    if type(position) is not int or position < 0:
        raise ValueError("Índice de test inválido")
    predictions = list(csv.DictReader(io.StringIO(contents["predicciones_test.csv"].decode("utf-8-sig"))))
    matches = [r for r in predictions if r["split"] == "test" and int(r["posicion_split"]) == position]
    if len(matches) != 1:
        raise ValueError("No hay una predicción única para el perfil")
    row = matches[0]
    if int(row["fila_fuente_0based"]) != client["fila_fuente_0based"]:
        raise ValueError("El perfil y la predicción corresponden a filas diferentes")
    score = finite(float(row["score_default"]), "score")
    threshold = finite(float(row["threshold"]), "threshold")
    if not 0 <= score <= 1 or not 0 <= threshold <= 1:
        raise ValueError("Score o umbral fuera de [0, 1]")
    if abs(score - finite(client["probabilidad_default"], "score exportado")) > .000050001:
        raise ValueError("Score del perfil incompatible con el CSV")
    if abs(threshold - finite(threshold_record["threshold"], "threshold registrado")) > 1e-12 or abs(threshold - finite(client["threshold_clasificacion"], "threshold del perfil")) > 1e-12:
        raise ValueError("Umbrales incompatibles")
    predicted = int(score >= threshold)
    if int(row["clase_predicha"]) != predicted or client["clase_predicha"] != predicted:
        raise ValueError("Clasificación incompatible con score >= umbral")
    if threshold_record.get("calibracion_probabilidades") is not False:
        raise ValueError("Este contrato espera el modelo de score no calibrado")
    values = client["perfil_cliente_real"]
    features = {r["feature"] for r in global_evidence["ranking"]}
    if set(values) != features:
        raise ValueError("Las variables del perfil y el modelo no coinciden")
    for feature, value in values.items():
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("Etiqueta vacía")
        else:
            finite(value, feature)
    stats = context.get("estadisticas_poblacionales_train", {}).get("numericas", {})
    reference, comparisons = {}, {}
    for feature in global_evidence["required_features"]:
        if feature not in stats or not isinstance(values[feature], (int, float)):
            continue
        quartiles = {k: finite(stats[feature][k], k) for k in ("p25", "p50_mediana", "p75")}
        q25, q50, q75 = quartiles.values()
        if not q25 <= q50 <= q75:
            raise ValueError("Cuartiles no ordenados")
        reference[feature] = quartiles
        x = values[feature]
        relation = "below_p25" if x < q25 else "p25_to_p50" if x <= q50 else "p50_to_p75" if x <= q75 else "above_p75"
        comparisons[feature] = {"value": x, "relation": relation, "reference_split": "train",
                                "interpretation": "Comparación descriptiva; no percentil exacto ni efecto individual."}
    return {"schema_version": "profile-global-evidence/2", "scope": "profile_global_context",
            "provenance": {"predictive_run_id": run_id, "profile_file": profile_file,
                           "source_sha256": {**global_evidence["provenance"]["source_sha256"], **{n: sha256(d) for n, d in contents.items()}},
                           "manifest_verified": True},
            "profile": {"test_position": position, "values": values},
            "prediction": {"score": score, "output_scale": "uncalibrated_sigmoid_score", "threshold": threshold,
                           "predicted_class": predicted, "threshold_criterion": threshold_record.get("criterio"),
                           "interpretation": "Clasificación del modelo; no decisión bancaria ni probabilidad calibrada."},
            "global": {"sample": global_evidence["sample"], "aggregation": "mean_absolute_shap",
                       "ranking": global_evidence["ranking"], "required_features": global_evidence["required_features"]},
            "feature_dictionary": {f: definition(f) for f in values},
            "population_reference": {"split": "train", "quartiles": reference},
            "programmatic_checks": {"score_threshold_relation": "at_or_above" if predicted else "below",
                                    "score_minus_threshold": score - threshold,
                                    "classification_consistent": True, "population_comparisons": comparisons},
            "limits": ["No incluye SHAP local: no explica la puntuación individual.",
                       "Importancia global absoluta sin dirección ni causalidad.",
                       "Las etiquetas categóricas se conservan como fueron exportadas, sin revalidar su semántica.",
                       "No incluye clase real, decisiones bancarias ni categoría histórica de riesgo."]}


def prepare(source, profile_file, output, top_k=5):
    evidence = load_profile(source, profile_file, top_k)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "evidence.json", evidence)
    for role in ("explainer", "verifier"):
        template = ROOT / "prompts" / role / "profile_v2.txt"
        instructions = template.read_text(encoding="utf-8")
        if role == "explainer":
            instructions = render_explainer_instructions(instructions, evidence)
        (output / f"{role}_instructions.txt").write_text(instructions, encoding="utf-8")
    for family in ("qwen3", "gpt_oss", "deepseek_r1_distill"):
        write_json(output / f"explainer_{family}_messages.json", build_messages("explainer", family, evidence))
    (output / "model_plan.json").write_bytes((ROOT / "configs/experiments/profile_prompt_v2.json").read_bytes())
    record = {"status": "prepared_without_inference", "scope": evidence["scope"],
              "predictive_run_id": evidence["provenance"]["predictive_run_id"], "profile_file": profile_file,
              "files_sha256": {p.name: sha256(p.read_bytes()) for p in output.iterdir() if p.is_file()}}
    write_json(output / "preparation.json", record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--profile-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.profile_file, args.output, args.top_k), indent=2))
