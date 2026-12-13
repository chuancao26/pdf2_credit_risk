"""Ensamblaje de mensajes y validación del veredicto para el perfil."""

import json
from pathlib import Path
import re

from credit_xai.generation.reasoning_response import split_thinking
from credit_xai.verification.schema import unique_object

ROOT = Path(__file__).resolve().parents[3]
PROFILE_ERROR_TYPES = (
    "SwapTopFeature", "SwapMinorFeature", "NegateRelation", "OmitFeature",
    "MissingCoT", "InsertHallucination", "None",
)


def strict_json(text):
    def invalid(value):
        raise ValueError(f"Constante no JSON: {value}")
    return json.loads(text, object_pairs_hook=unique_object, parse_constant=invalid)


def validate_explanation(draft):
    if (not isinstance(draft, dict) or set(draft) != {"cot", "narrative"}
            or not isinstance(draft["cot"], str)
            or not isinstance(draft["narrative"], str) or not draft["narrative"].strip()):
        raise ValueError("Se requieren texto CoT y una narrativa")
    # Un CoT vacío llega al Verificador para medir si detecta MissingCoT.
    return draft


def parse_explainer_output(raw):
    """Separa la salida etiquetada para construir la entrada del Verificador."""
    cot, narrative = split_thinking(raw)
    return validate_explanation({"cot": cot, "narrative": narrative})


def parse_profile_verdict(raw):
    data = strict_json(raw)
    if not isinstance(data, dict) or set(data) != {"confidence", "verdict", "justification", "error type"}:
        raise ValueError("Formato del veredicto inválido")
    confidence = data["confidence"]
    if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
        raise ValueError("La confianza debe estar entre 0 y 1")
    error_type = data["error type"]
    verdict = data["verdict"]
    if (verdict not in ("accept", "reject") or error_type not in PROFILE_ERROR_TYPES
            or (verdict == "accept") != (error_type == "None")):
        raise ValueError("Veredicto y tipo de error incompatibles")
    if not isinstance(data["justification"], str) or not data["justification"].strip():
        raise ValueError("Falta la justificación del veredicto")
    return data


def evidence_for_agents(evidence):
    return {
        "profile": {"values": evidence["profile"]["values"]},
        "prediction": {key: evidence["prediction"][key]
                       for key in ("score", "threshold", "predicted_class")},
        "global": {key: evidence["global"][key] for key in ("sample", "aggregation", "ranking")},
        "feature_dictionary": evidence["feature_dictionary"],
    }


def build_messages(role, family, evidence, draft=None, instructions=None):
    if role not in ("explainer", "verifier") or family not in ("qwen3", "deepseek_r1_distill", "gpt_oss", "deepseek_api"):
        raise ValueError("Rol o familia desconocidos")
    if evidence.get("scope") != "profile_global_context" or "local" in evidence or "shap_local" in evidence:
        raise ValueError("Esta metodología usa exclusivamente perfil y SHAP global")
    if instructions is None:
        instructions = (ROOT / "prompts" / role / "profile_v2.txt").read_text(encoding="utf-8")
    rules, separator, sections = instructions.partition("\nXAI Content\n")
    if not separator:
        raise ValueError("La plantilla requiere la sección XAI Content")
    rules = rules.strip().replace("{n_factores}", str(len(evidence["global"]["required_features"])))
    values = {"XAI_CONTENT": json.dumps(evidence_for_agents(evidence), ensure_ascii=False, allow_nan=False)}
    if role == "verifier":
        validate_explanation(draft)
        values.update(COT=draft["cot"], EXPLANATION=draft["narrative"])
    elif draft is not None:
        raise ValueError("La generación zero-shot no recibe un borrador")
    # Sustitución en una sola pasada. Los marcadores que aparezcan en los textos
    # inyectados se conservan como parte de los datos.
    content = "XAI Content\n" + re.sub(r"\{(XAI_CONTENT|COT|EXPLANATION)\}", lambda match: values[match[1]], sections)
    if family == "deepseek_r1_distill":
        return [{"role": "user", "content": rules + "\n\n" + content}]
    return [{"role": "system", "content": rules}, {"role": "user", "content": content}]
