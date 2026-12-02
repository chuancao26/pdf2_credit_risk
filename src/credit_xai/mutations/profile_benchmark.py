"""Casos controlados de desarrollo para el perfil 867."""

import copy
import random

from credit_xai.generation.profile_protocol import PROFILE_DIMENSIONS, validate_explanation

MUTATIONS = {
    "wrong_profile_amount": ("numeric_accuracy", "/profile/values/LIMIT_BAL"),
    "wrong_threshold_relation": ("numeric_accuracy", "/programmatic_checks/score_threshold_relation"),
    "wrong_global_rank": ("attribution_fidelity", "/global/ranking/0/rank"),
    "wrong_quartile_relation": ("numeric_accuracy", "/population_reference/quartiles/PAY_AMT1/p50_mediana"),
    "unsupported_local_effect": ("scope_compliance", "/limits/0"),
}

# Cinco redacciones de los mismos datos. Cada edición modifica una oración.
STYLES = (
    ("El límite de crédito registrado es de {amount} NT$.",
     "La puntuación de {score} está por {side} del umbral de {threshold}.",
     "PAY_0 ocupa el {rank} lugar del ranking global.",
     "El pago registrado en PAY_AMT1 está por {quartile} de la mediana de entrenamiento.",
     "PAY_0 tiene una importancia global de {shap}."),
    ("Para LIMIT_BAL se registran {amount} NT$.",
     "El modelo asigna {score}, valor {comparison} al umbral de {threshold}.",
     "En importancia global, PAY_0 figura en la posición {position}.",
     "Frente a la mediana de entrenamiento, PAY_AMT1 se sitúa por {quartile}.",
     "La magnitud media absoluta de PAY_0 es {shap}."),
    ("El importe consignado como límite de crédito es {amount} NT$.",
     "Con un umbral de {threshold}, el score de {score} queda por {side}.",
     "El ranking global sitúa a PAY_0 en el {rank} puesto.",
     "El monto PAY_AMT1 resulta {quartile_comparison} a la mediana de entrenamiento.",
     "En la muestra de prueba, PAY_0 registra {shap} de importancia global."),
    ("El perfil muestra {amount} NT$ en LIMIT_BAL.",
     "Al comparar {score} con el corte de {threshold}, la puntuación resulta {comparison}.",
     "La posición de PAY_0 en el ranking conjunto es {position}.",
     "La mediana de entrenamiento queda por {median} del monto PAY_AMT1.",
     "El valor SHAP medio absoluto de PAY_0 se sitúa en {shap}."),
    ("LIMIT_BAL, que registra el límite de crédito, vale {amount} NT$.",
     "La puntuación registrada, {score}, es {comparison} al valor de corte de {threshold}.",
     "PAY_0 aparece como la variable de rango {position} a nivel global.",
     "Respecto a la mediana del conjunto de entrenamiento, PAY_AMT1 es {quartile_comparison}.",
     "Para PAY_0, la importancia agregada consignada es {shap}."),
)


def display(value, decimals=0):
    return f"{value:,.{decimals}f}".replace(",", " ").replace(".", ",")


def build_cases(evidence):
    """Devuelve borradores públicos y etiquetas locales, unidos por un ID neutro."""
    profile = evidence["profile"]
    prediction = evidence["prediction"]
    global_data = evidence["global"]
    ranking = {row["feature"]: row for row in global_data["ranking"]}
    values = profile["values"]
    median = evidence["population_reference"]["quartiles"]["PAY_AMT1"]["p50_mediana"]
    if (profile["test_position"] != 867 or prediction["predicted_class"] != 0
            or not prediction["score"] < prediction["threshold"]
            or values["LIMIT_BAL"] != 50000 or values["PAY_AMT1"] <= median
            or ranking["PAY_0"]["rank"] != 1):
        raise ValueError("La evidencia no satisface las condiciones del benchmark del perfil 867")

    facts = {
        "amount": display(values["LIMIT_BAL"]), "score": display(prediction["score"], 4),
        "threshold": display(prediction["threshold"], 2), "side": "debajo",
        "comparison": "inferior", "rank": "primer", "position": 1,
        "quartile": "encima", "quartile_comparison": "superior", "median": "debajo",
        "shap": display(ranking["PAY_0"]["mean_abs_shap"], 4),
    }
    wrong = (
        {"amount": "55 000"}, {"side": "encima", "comparison": "superior"},
        {"rank": "tercer", "position": 3},
        {"quartile": "debajo", "quartile_comparison": "inferior", "median": "encima"},
        {},
    )
    other_features = []
    for feature in global_data["required_features"]:
        row = ranking[feature]
        magnitude = display(row["mean_abs_shap"], 4)
        if feature == "PAY_0":
            continue
        definition = evidence["feature_dictionary"][feature]
        unit = " NT$" if definition["unit"] == "NT$" else ""
        value = display(values[feature]) if isinstance(values[feature], (float, int)) else values[feature]
        recorded = f"código {value}" if definition["unit"] == "código" else f"{value}{unit}"
        # LIMIT_BAL ya aparece con su valor en la primera oración.
        detail = "" if feature == "LIMIT_BAL" else f" (valor registrado: {recorded})"
        other_features.append(f"{feature}{detail}, posición {row['rank']} e importancia {magnitude}")

    candidates = []
    for style, templates in enumerate(STYLES, 1):
        statements = [template.format(**facts) for template in templates]
        narrative = (
            f"{statements[0]} {statements[1]} El modelo predice la clase 0 a partir de "
            "una puntuación no calibrada.\n\n"
            f"{statements[2]} El código de pago registrado en PAY_0 es {values['PAY_0']}. "
            f"{statements[4]} El ranking usa la media absoluta SHAP de "
            f"{display(global_data['sample']['n'])} observaciones de prueba. "
            f"También incluye {', '.join(other_features)}. {statements[3]}\n\n"
            "La importancia global no explica la puntuación individual. La clase predicha "
            "no decide la concesión de crédito."
        )
        draft = {
            "schema_version": "profile-explanation/2", "scope": evidence["scope"],
            "checks_summary": [
                {"check": "salida del predictor", "status": "consistent",
                 "evidence_paths": ["/prediction", "/programmatic_checks/score_threshold_relation"],
                 "note": "Se contrastaron la escala, el umbral y la clase con la salida registrada."},
                {"check": "variables requeridas", "status": "consistent",
                 "evidence_paths": ["/profile/values", "/global/required_features", "/global/ranking"],
                 "note": "Se revisaron los valores registrados y las posiciones del ranking global."},
                {"check": "alcance", "status": "consistent", "evidence_paths": ["/scope"],
                 "note": "La tarea presenta el perfil con contexto SHAP global."},
            ],
            "narrative": narrative,
            "limitations": ["La evidencia es global y no incluye atribuciones individuales."],
        }
        validate_explanation(draft, evidence)
        candidates.append((draft, {"base": style, "mutation": "clean", "dimension": None}))
        for index, (mutation, (dimension, path)) in enumerate(MUTATIONS.items()):
            before = statements[index]
            after = templates[index].format(**(facts | wrong[index]))
            if mutation == "unsupported_local_effect":
                after = before[:-1] + ", lo que indica que redujo la puntuación de este cliente."
            if before == after or narrative.count(before) != 1:
                raise ValueError("La edición debe afectar exactamente a un fragmento")
            changed = copy.deepcopy(draft)
            changed["narrative"] = narrative.replace(before, after, 1)
            candidates.append((changed, {"base": style, "mutation": mutation, "dimension": dimension,
                                         "before": before, "after": after, "evidence_path": path}))
    random.Random(867).shuffle(candidates)
    cases, labels = {}, {}
    for index, (draft, label) in enumerate(candidates, 1):
        case_id = f"case_{index:03d}"
        cases[case_id] = draft
        labels[case_id] = {**label, "has_error": label["dimension"] is not None,
                           "dimensions": {d: d == label["dimension"] for d in PROFILE_DIMENSIONS}}
    return cases, labels
