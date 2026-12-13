"""Plan reproducible, solicitudes emparejadas y contratos de salida."""

from collections import Counter
from hashlib import sha256
import json
import random
import re

from credit_xai.generation.deepseek_profile import (
    DEFAULT_PROFILE, DEFAULT_SOURCE, read_json, synthetic_inputs,
)
from credit_xai.generation.prepare_profile import load_profile
from credit_xai.generation.profile_protocol import (
    PROFILE_ERROR_TYPES, ROOT, build_messages, parse_profile_verdict, validate_explanation,
)

MODELS = {
    "qwen": {"repo": "Qwen/Qwen3-30B-A3B-FP8", "revision": "d206ba732169f29bb77fbf80fc2c4b81d4d30782",
             "family": "qwen3", "quantization": "fp8"},
    "gpt": {"repo": "openai/gpt-oss-20b", "revision": "6cee5e81ee83917806bbde320786a8fb61efebee",
            "family": "gpt_oss", "quantization": "mxfp4"},
    "deepseek": {"repo": "casperhansen/deepseek-r1-distill-qwen-14b-awq",
                 "revision": "bc43ec1bbf08de53452630806d5989208b4186db",
                 "family": "deepseek_r1_distill", "quantization": "awq"},
}
IMAGE = "nvidia/cuda@sha256:6617a625f4090c76c545a0e7d63f2e441718ef9af7f4efe7dd1242a29e289fd7"
PACKAGES = ("vllm==0.11.0", "huggingface-hub==0.35.3", "transformers==4.57.1")
ENGINE = {"max_model_len": 16384, "gpu_memory_utilization": 0.92, "enforce_eager": True,
          "enable_prefix_caching": False, "batch_sizes": [8, 4, 2], "reasoning_effort": "medium"}
RESOURCE = {"gpu": "L40S", "vcpus": 4, "memory_mib": 32768, "preload_memory_mib": 16384}
RATES = {"gpu_per_sec": 0.000553, "physical_cpu_per_sec": 0.0000131, "gib_per_sec": 0.00000222,
         "source": "https://modal.com/pricing"}
SAMPLING = {
    "explainer": {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096},
    "verifier": {"temperature": 0.0, "top_p": 1.0, "max_tokens": 2560},
}
DEEPSEEK_FINAL = {"reasoning_max_tokens": 1792, "format": "json_object"}
SEED = 867
VARIANTS = ROOT / "configs/experiments/profile_867_synthetic_inputs.json"
PHASES = tuple(f"{role}-{model}" for role in SAMPLING for model in MODELS)
TRANSPORT = (
    "\n\nUsa el canal nativo de razonamiento para el contenido de <think>. "
    "Entrega solo la narrativa en el canal final, sin escribir etiquetas de razonamiento."
)
DEEPSEEK_VERIFIER_TRANSPORT = (
    "\n\nFORMATO DEL CANAL FINAL\n"
    "Termina tu razonamiento con </think>. Después de </think> escribe directamente "
    "el objeto JSON: el primer carácter del veredicto es { y el último es }. "
    "No escribas comillas invertidas, bloques de código, la palabra json ni prosa fuera del objeto. "
    "Si entre los encabezados CoT y Explanation solo hay espacios o saltos de línea, "
    "el CoT de entrada está vacío y corresponde MissingCoT."
)
HARMONY = re.compile(r"<\|channel\|>(analysis|final)<\|message\|>")
HARMONY_BOUNDARY = re.compile(r"<\|(?:end|return|call|start|channel)\|>")


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def digest(data):
    return sha256(json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def make_plan(mode, source=DEFAULT_SOURCE):
    if mode not in ("technical", "main"):
        raise ValueError("Modo de experimento desconocido")
    evidence = load_profile(source, DEFAULT_PROFILE)
    spec = read_json(VARIANTS)
    variants = synthetic_inputs(spec, evidence)
    expected = set(PROFILE_ERROR_TYPES) - {"MissingCoT", "None"}
    counts = Counter(v["target_error_type"] for v in spec["cases"])
    if counts != Counter({kind: 2 for kind in expected}):
        raise ValueError("Se requieren dos variantes por cada una de las cinco familias")
    prompts = {role: (ROOT / "prompts" / role / "profile_v2.txt").read_text(encoding="utf-8")
               for role in SAMPLING}
    prompts["explainer"] = prompts["explainer"].replace("\nXAI Content\n", TRANSPORT + "\n\nXAI Content\n", 1)
    prompts["verifier_deepseek_transport"] = DEEPSEEK_VERIFIER_TRANSPORT

    rng = random.Random(SEED)
    inputs = [None] * 50 + list(variants) * 5
    rng.shuffle(inputs)
    if mode == "technical":
        inputs = [None, *list(variants)[:7], list(variants)[-1]]
        rng.shuffle(inputs)
    cases = {}
    for model in MODELS:
        count = len(inputs) if mode == "main" or model == "qwen" else 8
        for number, variant in enumerate(inputs[:count], 1):
            key = f"{model}-{number:03d}"
            cases[key] = {"explainer": model, "variant": variant, "seed": rng.randrange(2**31),
                          "verifier_seeds": {v: rng.randrange(2**31) for v in MODELS if v != model}}

    orders = {}
    for model in MODELS:
        order = [key for key, case in cases.items() if case["explainer"] != model]
        rng.shuffle(order)
        orders[model] = order
    settings = {"models": MODELS, "sampling": SAMPLING, "engine": ENGINE,
                "image": IMAGE, "packages": list(PACKAGES), "resource": RESOURCE, "rates": RATES,
                "planning_seed": SEED,
                "deepseek_verifier_final": DEEPSEEK_FINAL,
                "source_sha256": {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in (
                    "deployments/modal/profile_867.py",
                    "src/credit_xai/profile_cross/protocol.py",
                    "src/credit_xai/profile_cross/engine.py",
                    "src/credit_xai/profile_cross/audit.py",
                    "src/credit_xai/generation/profile_protocol.py",
                )}}
    return {"schema": "profile-867-cross/1", "mode": mode, "settings": settings,
            "evidence": evidence, "synthetic_inputs": spec, "prompts": prompts, "cases": cases,
            "phase_order": list(PHASES), "audit_order": orders}


def split_channels(model, raw, prompt_has_open_think=False):
    """Extrae los canales nativos de la decodificación literal de los IDs emitidos."""
    if model == "gpt":
        channels = {}
        for match in HARMONY.finditer(raw):
            name = match[1]
            if name in channels or (name == "analysis" and "final" in channels):
                raise ValueError("Canales Harmony repetidos o desordenados")
            channels[name] = HARMONY_BOUNDARY.split(raw[match.end():], maxsplit=1)[0]
        if not channels:
            raise ValueError("Salida sin canales Harmony")
        return channels.get("analysis", ""), channels.get("final", "")
    reasoning, closed, final = raw.partition("</think>")
    if closed:
        cot = reasoning.lstrip()
        return cot[len("<think>"):] if cot.startswith("<think>") else reasoning, final
    if prompt_has_open_think or raw.lstrip().startswith("<think>"):
        return raw.removeprefix("<think>"), ""
    return "", raw


def interpret(request, response):
    """Conserva el transporte literal incluso si falla la validación."""
    record = {"request": request, "response": response, "status": "invalid"}
    if response["finish_reason"] == "context_limit":
        return record | {"status": "context_limit", "error": "Entrada y salida exceden el contexto"}
    try:
        cot, final = split_channels(request["model"], response["text"], response.get("prompt_has_open_think", False))
        record.update(cot=cot, final=final)
        if response["finish_reason"] == "length":
            # Una narrativa ya separada se puede auditar incluso si está incompleta.
            record["status"] = "truncated"
            if request["role"] == "explainer" and final.strip():
                record["draft"] = validate_explanation({"cot": cot, "narrative": final})
            return record
        if response["finish_reason"] != "stop":
            return record | {"error": "Fin inesperado de la inferencia"}
        if request["role"] == "explainer":
            record["draft"] = validate_explanation({"cot": cot, "narrative": final})
        else:
            record["verdict"] = parse_profile_verdict(final)
        record["status"] = "valid"
    except ValueError as error:
        record["error"] = str(error)
        if response["finish_reason"] == "length":
            record["status"] = "truncated"
    return record


def build_request(plan, role, model, key, evidence, seed, draft=None):
    settings = plan["settings"]
    instructions = plan["prompts"][role]
    if role == "verifier" and model == "deepseek":
        instructions = instructions.replace(
            "\nXAI Content\n", plan["prompts"].get("verifier_deepseek_transport", "") + "\nXAI Content\n", 1,
        )
    request = {"id": key, "role": role, "model": model, "checkpoint": settings["models"][model],
               "seed": seed, "sampling": settings["sampling"][role],
               "messages": build_messages(role, settings["models"][model]["family"], evidence, draft,
                                          instructions)}
    if draft is not None:
        request["draft_sha256"] = digest(draft)
    if role == "verifier" and model == "deepseek" and "deepseek_verifier_final" in settings:
        request["structured_final"] = settings["deepseek_verifier_final"]
    return request


def phase_requests(plan, phase, read_record):
    role, model = phase.split("-")
    evidence = plan["evidence"]
    if role == "explainer":
        variants = synthetic_inputs(plan["synthetic_inputs"], evidence)
        return [
            build_request(plan, role, model, key, variants.get(case["variant"], evidence), case["seed"])
            for key, case in plan["cases"].items() if case["explainer"] == model
        ]
    requests = []
    missing = None
    for key in plan["audit_order"][model]:
        explanation = read_record(f"explainer-{plan['cases'][key]['explainer']}", key)
        if explanation is None:
            raise ValueError(f"Falta la generación {key} para iniciar {phase}")
        draft = explanation.get("draft")
        if draft:
            seed = plan["cases"][key]["verifier_seeds"][model]
            requests.append(build_request(plan, role, model, key, evidence, seed, draft))
            if missing is None and draft["cot"].strip():
                missing = build_request(plan, role, model, f"missing-cot-{model}", evidence, SEED,
                                        {"cot": "", "narrative": draft["narrative"]})
    if plan["mode"] == "technical" and missing is not None:
        requests.append(missing)
    return requests
