"""Ejecuta el piloto del perfil 867 en una aplicación efímera de Modal."""

import json
from pathlib import Path
import sys

import modal

if modal.is_local():
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT / "src"))

app = modal.App("credit-xai-profile-pilot-v2")
cache = modal.Volume.from_name("credit-xai-model-cache", create_if_missing=True)
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install(
        "vllm==0.11.0", "transformers==4.57.6", "huggingface-hub==0.35.3", "openai-harmony==0.0.8",
    )
    .run_commands(
        "mkdir -p /opt/tiktoken",
        "python -c \"from urllib.request import urlretrieve; "
        "urlretrieve('https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken', "
        "'/opt/tiktoken/o200k_base.tiktoken')\"",
        "echo '446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d  "
        "/opt/tiktoken/o200k_base.tiktoken' | sha256sum -c -",
    )
    .env({
        "HF_HOME": "/model-cache/huggingface", "HF_HUB_DISABLE_TELEMETRY": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "TIKTOKEN_ENCODINGS_BASE": "/opt/tiktoken",
    })
    .add_local_python_source("credit_xai")
)


@app.function(
    image=image, gpu="L4", cpu=4, memory=32768, volumes={"/model-cache": cache},
    max_containers=1, min_containers=0, scaledown_window=2, timeout=5400, startup_timeout=600,
)
def infer(family, requests, model, runtime):
    import importlib.metadata
    import platform
    import time
    import torch
    from vllm import LLM, SamplingParams

    from credit_xai.generation.reasoning_response import HarmonyChat, split_thinking

    vllm_version = importlib.metadata.version("vllm")
    if vllm_version != runtime["engine_version"] or not 1 <= len(requests) <= 50:
        raise ValueError("Versión del motor o tamaño de lote incompatible con el piloto")

    started = time.perf_counter()
    harmony = HarmonyChat(model["reasoning_effort"]) if family == "gpt_oss" else None
    llm = LLM(
        model=model["model_id"], revision=model["revision"], tokenizer_revision=model["revision"],
        dtype=runtime["dtype"], max_model_len=runtime["max_model_len"], max_num_seqs=1,
        gpu_memory_utilization=runtime["gpu_memory_utilization"], enforce_eager=True,
        generation_config="vllm", trust_remote_code=False, seed=0,
    )
    load_seconds = time.perf_counter() - started
    cache.commit()
    tokenizer = llm.get_tokenizer()
    environment = {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "vllm": vllm_version, "transformers": importlib.metadata.version("transformers"),
        "openai_harmony": importlib.metadata.version("openai-harmony"),
        "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
        "quantization": llm.llm_engine.model_config.quantization,
    }

    for request in requests:
        settings = model["sampling"].copy()
        if harmony is not None:
            prompt = harmony.render(request["messages"])
            settings["stop_token_ids"] = harmony.stop_tokens
        else:
            template = {"enable_thinking": True} if family == "qwen3" else {}
            prompt = tokenizer.apply_chat_template(
                request["messages"], tokenize=True, add_generation_prompt=True, **template,
            )
        base = {
            "request_id": request["request_id"], "environment": environment,
            "model_id": model["model_id"], "revision": model["revision"],
            "model_load_seconds": load_seconds, "modal_function_call_id": modal.current_function_call_id(),
        }
        if len(prompt) + runtime["max_tokens"] > runtime["max_model_len"]:
            yield {**base, "finish_reason": "context_overflow",
                   "usage": {"prompt_tokens": len(prompt), "completion_tokens": 0}}
            continue
        params = SamplingParams(
            **settings, skip_special_tokens=False, max_tokens=runtime["max_tokens"], seed=request["seed"],
        )
        started = time.perf_counter()
        completion = llm.generate({"prompt_token_ids": prompt}, params, use_tqdm=False)[0].outputs[0]
        seconds = time.perf_counter() - started
        tokens = list(completion.token_ids)
        protocol_error = None
        reasoning, final = "", ""
        try:
            if harmony is None:
                reasoning, final = split_thinking(completion.text)
            elif completion.finish_reason == "stop":
                reasoning, final = harmony.split(tokens)
        except ValueError as error:
            protocol_error = str(error)
        yield {
            **base, "raw": completion.text, "reasoning": reasoning, "final": final,
            "protocol_error": protocol_error, "finish_reason": completion.finish_reason,
            "generation_seconds": seconds, "usage": {"prompt_tokens": len(prompt),
                                                     "completion_tokens": len(tokens)},
        }


@app.local_entrypoint()
def main(size: str = "smoke", output_dir: str = "", resume: bool = False):
    from credit_xai.generation.profile_pilot import ProfilePilot

    output_dir = output_dir or f"experiments/runs/profile_867_{size}_v2"
    pilot = ProfilePilot(output_dir, size, resume)
    print(f"{size}: hasta {pilot.plan['max_requests']} solicitudes, salida en {output_dir}", flush=True)
    result = pilot.run(lambda family, requests, config: infer.remote_gen(
        family, requests, config["models"][family], config["runtime"],
    ))
    print(json.dumps({"responses_saved": result["responses_saved"], "report": f"{output_dir}/report.json"},
                     ensure_ascii=False))
