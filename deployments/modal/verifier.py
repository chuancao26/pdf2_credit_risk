"""Piloto de desarrollo: 20 casos etiquetados + hasta 3 narrativas naturales."""

import json
from pathlib import Path
import sys

import modal

if modal.is_local():
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT / "src"))
from credit_xai.verification.experiment import VerificationRun, validate_model

app = modal.App("credit-xai-global-verifier-pilot")
cache = modal.Volume.from_name("credit-xai-model-cache", create_if_missing=True)
image = (modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
         .pip_install("vllm==0.11.0", "huggingface-hub==0.35.3")
         .env({"HF_HOME": "/model-cache/huggingface", "HF_HUB_DISABLE_TELEMETRY": "1",
               "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
         .add_local_python_source("credit_xai"))


@app.function(image=image, gpu="L4", cpu=4, memory=16384,
              volumes={"/model-cache": cache}, max_containers=1, min_containers=0,
              scaledown_window=2, timeout=900, startup_timeout=600)
def verify(requests, config):
    import importlib.metadata
    import platform
    import time
    import torch
    from vllm import LLM, SamplingParams

    validate_model(config)
    if not 1 <= len(requests) <= 23 or len(requests) * config["max_tokens"] > 17664:
        raise ValueError("Se excede el piloto de verificación")
    if len({r["request_id"] for r in requests}) != len(requests) or any(r["seed"] != 42 for r in requests):
        raise ValueError("Solicitudes o semillas inválidas")
    if config["model_id"] != "Qwen/Qwen3-8B" or config["revision"] != "b968826d9c46dd6066d109eabc6255188de91218":
        raise ValueError("Modelo no autorizado por este despliegue")
    if importlib.metadata.version("vllm") != config["engine_version"]:
        raise ValueError("Versión vLLM incompatible")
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
        prompt_ids = tokenizer.encode(rendered, add_special_tokens=False)
        if len(prompt_ids) + config["max_tokens"] > config["max_model_len"]:
            raise ValueError("Contexto excedido; no se truncan evidencia ni narrativa")
        params = SamplingParams(temperature=config["temperature"], top_p=config["top_p"],
                                top_k=config["top_k"], max_tokens=config["max_tokens"], seed=request["seed"])
        started = time.perf_counter()
        result = llm.generate([rendered], params, use_tqdm=False)[0]
        completion = result.outputs[0]
        yield {"request_id": request["request_id"], "model_id": config["model_id"],
               "revision": config["revision"], "seed": request["seed"], "text": completion.text,
               "finish_reason": completion.finish_reason,
               "usage": {"prompt_tokens": len(result.prompt_token_ids), "completion_tokens": len(completion.token_ids)},
               "generation_seconds": time.perf_counter() - started, "model_load_seconds": load_seconds,
               "environment": environment, "modal_function_call_id": modal.current_function_call_id()}


@app.local_entrypoint()
def main(benchmark_dir: str = "data/benchmarks/development/global_verifier_v1",
         output_dir: str = "experiments/runs/global_qwen3_8b_verifier_dev_v1",
         model_config: str = "configs/models/qwen3_8b_verifier_pilot.json",
         prompt_path: str = "prompts/verifier/global_v1.txt",
         natural_run: str = "experiments/runs/global_qwen3_8b_pilot_v1",
         resume: bool = False, dry_run: bool = False):
    run = VerificationRun(benchmark_dir, output_dir, json.loads(Path(model_config).read_text()),
                          prompt_path, natural_run=natural_run or None, resume=resume)
    if dry_run:
        print(json.dumps({"status": "prepared_without_inference", "pending": len(run.pending()),
                          "max_output_tokens": run.metadata["max_total_output_tokens"]}, indent=2))
        return
    print(json.dumps(run.execute(lambda requests, model: verify.remote_gen(requests, model)), indent=2))
