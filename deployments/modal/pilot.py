"""Piloto efímero: modal run deployments/modal/pilot.py --help.

Solo este entrypoint realiza inferencia remota. No crea un endpoint permanente.
"""

import json
from pathlib import Path
import sys

import modal

if modal.is_local():
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT / "src"))
from credit_xai.generation.experiment import GenerationRun, validate_configs

app = modal.App("credit-xai-global-explainer-pilot")
cache = modal.Volume.from_name("credit-xai-model-cache", create_if_missing=True)
image = (modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
         .pip_install("vllm==0.11.0", "huggingface-hub==0.35.3")
         .env({"HF_HOME": "/model-cache/huggingface", "HF_HUB_DISABLE_TELEMETRY": "1",
               "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
         .add_local_python_source("credit_xai"))


@app.function(image=image, gpu="L4", cpu=4, memory=16384,
              volumes={"/model-cache": cache}, max_containers=1,
              min_containers=0, scaledown_window=2,
              timeout=900, startup_timeout=600)
def generate(requests, config):
    import importlib.metadata
    import platform
    import time
    import torch
    from vllm import LLM, SamplingParams
    from credit_xai.generation.experiment import validate_configs

    # Defensa adicional antes de descargar pesos o reservar caché KV.
    validate_configs(config, {"schema_version": "global-explainer-experiment/1", "scope": "global",
                             "seeds": [r["seed"] for r in requests], "max_requests": 3,
                             "max_total_output_tokens": 3072, "system_prompt": "pilot"})
    if config["model_id"] != "Qwen/Qwen3-8B" or config["revision"] != "b968826d9c46dd6066d109eabc6255188de91218":
        raise ValueError("Este despliegue está acotado a Qwen3-8B y su revisión fijada")
    if importlib.metadata.version("vllm") != config["engine_version"]:
        raise ValueError("Versión vLLM incompatible con la configuración")
    started = time.perf_counter()
    llm = LLM(model=config["model_id"], revision=config["revision"], tokenizer_revision=config["revision"],
              dtype=config["dtype"], max_model_len=config["max_model_len"], max_num_seqs=1,
              gpu_memory_utilization=config["gpu_memory_utilization"], enforce_eager=True,
              generation_config="vllm", trust_remote_code=False, seed=0)
    load_seconds = time.perf_counter() - started
    cache.commit()
    tokenizer = llm.get_tokenizer()
    environment = {"python": platform.python_version(), "torch": str(torch.__version__),
                   "vllm": importlib.metadata.version("vllm"), "gpu": torch.cuda.get_device_name(0),
                   "cuda": torch.version.cuda, "dtype": config["dtype"], "quantization": None,
                   "enforce_eager": True, "max_num_seqs": 1,
                   "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}}
    for request in requests:
        rendered = tokenizer.apply_chat_template(request["messages"], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)
        prompt_tokens = len(tokenizer.encode(rendered, add_special_tokens=False))
        if prompt_tokens + config["max_tokens"] > config["max_model_len"]:
            raise ValueError("El prompt y la salida superan el contexto; no se trunca la evidencia")
        params = SamplingParams(temperature=config["temperature"], top_p=config["top_p"],
                                top_k=config["top_k"], max_tokens=config["max_tokens"], seed=request["seed"])
        started = time.perf_counter()
        results = llm.generate([rendered], params, use_tqdm=False)
        result = results[0]
        completion = result.outputs[0]
        yield {"request_id": request["request_id"], "model_id": config["model_id"],
               "revision": config["revision"], "seed": request["seed"], "text": completion.text,
               "finish_reason": completion.finish_reason,
               "usage": {"prompt_tokens": len(result.prompt_token_ids), "completion_tokens": len(completion.token_ids)},
               "generation_seconds": time.perf_counter() - started,
               "model_load_seconds": load_seconds, "environment": environment,
               "modal_function_call_id": modal.current_function_call_id()}


@app.local_entrypoint()
def main(prepared_dir: str = "data/evidence/global_reference_v1",
         output_dir: str = "experiments/runs/global_qwen3_8b_pilot_v1",
         model_config: str = "configs/models/qwen3_8b_pilot.json",
         experiment_config: str = "configs/experiments/global_explainer_pilot.json",
         resume: bool = False):
    run = GenerationRun(prepared_dir, output_dir,
                        json.loads(Path(model_config).read_text()),
                        json.loads(Path(experiment_config).read_text()), resume=resume)
    summary = run.execute(lambda requests, model: generate.remote_gen(requests, model))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
