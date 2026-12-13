"""Adaptador de vLLM para los tres chat templates fijados."""

import gc
import importlib.metadata
import time

from credit_xai.profile_cross.protocol import ENGINE, PACKAGES


def memory_error(error):
    import torch

    detail = str(error).lower()
    return isinstance(error, torch.cuda.OutOfMemoryError) or any(
        text in detail for text in ("out of memory", "no available memory for the cache blocks",
                                    "cannot allocate memory", "larger than the maximum number of tokens")
    )


class Engine:
    def __init__(self, model, checkpoint, weights, active):
        import torch
        from vllm import LLM

        self.model = model
        self.active = active
        self.versions = {package.split("==")[0]: importlib.metadata.version(package.split("==")[0])
                         for package in PACKAGES}
        self.versions.update(torch=str(torch.__version__), cuda=torch.version.cuda,
                             gpu=torch.cuda.get_device_name(0),
                             gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
        if "L40S" not in self.versions["gpu"]:
            raise RuntimeError(f"GPU inesperada: {self.versions['gpu']}")
        self.llm = LLM(model=str(weights), trust_remote_code=False, generation_config="vllm",
                       dtype="auto", max_num_seqs=active, seed=0,
                       **{key: ENGINE[key] for key in ("max_model_len", "gpu_memory_utilization",
                                                     "enforce_eager", "enable_prefix_caching")})
        self.tokenizer = self.llm.get_tokenizer()
        config = self.llm.llm_engine.model_config.hf_config
        quantization = getattr(config, "quantization_config", None) or {}
        if quantization.get("quant_method") != checkpoint["quantization"]:
            raise RuntimeError(f"Cuantización inesperada: {quantization.get('quant_method')}")
        self.stop_ids = {self.tokenizer.eos_token_id}
        if model == "gpt":
            self.stop_ids.add(self.tokenizer.convert_tokens_to_ids("<|return|>"))
            self.stop_ids.add(self.tokenizer.convert_tokens_to_ids("<|call|>"))

    def render(self, messages):
        options = {}
        if self.model == "qwen":
            options["enable_thinking"] = True
        if self.model == "gpt":
            options["reasoning_effort"] = ENGINE["reasoning_effort"]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **options)
        if self.model == "deepseek":
            prompt += "<think>\n"
        return prompt, prompt.rstrip().endswith("<think>")

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def token_body(self, completion, stop_ids):
        ids = list(completion.token_ids)
        return ids[:-1] if completion.finish_reason == "stop" and ids and ids[-1] in stop_ids else ids

    def structured_final(self, requests, prompts, reasoning):
        """Continúa el mismo turno DeepSeek en su canal final con una gramática JSON."""
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        closing = self.tokenizer.encode("</think>\n\n", add_special_tokens=False)
        stop_ids = self.stop_ids | {closing[0]}
        continued, parameters = [], []
        for request, prompt, result in zip(requests, prompts, reasoning, strict=True):
            step = result.outputs[0]
            continued.append({"prompt_token_ids": prompt["prompt_token_ids"] + self.token_body(step, stop_ids) + closing})
            params = request["sampling"] | {"max_tokens": request["sampling"]["max_tokens"] - len(step.token_ids)}
            parameters.append(SamplingParams(**params, seed=request["seed"], detokenize=False,
                                             stop_token_ids=sorted(self.stop_ids),
                                             structured_outputs=StructuredOutputsParams(json_object=True)))
        final = self.llm.generate(continued, parameters, use_tqdm=False)
        return final, stop_ids

    def infer(self, batch, call_id):
        from vllm import SamplingParams

        prompts, parameters, indices = [], [], []
        outputs = []
        for index, request in enumerate(batch):
            prompt, has_open_think = self.render(request["messages"])
            tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
            output = {"text": "", "token_ids": [], "rendered_prompt": prompt,
                      "prompt_has_open_think": has_open_think, "finish_reason": "context_limit",
                      "usage": {"prompt_tokens": len(tokens), "completion_tokens": 0},
                      "modal_function_call_id": call_id, "engine_versions": self.versions}
            structured = request.get("structured_final")
            # El delimitador insertado pertenece al transporte y se añade al contexto.
            closing = self.tokenizer.encode("</think>\n\n", add_special_tokens=False) if structured else []
            if len(tokens) + request["sampling"]["max_tokens"] + len(closing) <= ENGINE["max_model_len"]:
                prompts.append({"prompt_token_ids": tokens})
                options = request["sampling"]
                if structured:
                    options = options | {"max_tokens": structured["reasoning_max_tokens"]}
                parameters.append(SamplingParams(**options, seed=request["seed"], detokenize=False,
                                                 stop_token_ids=sorted(self.stop_ids | set(closing[:1]))))
                indices.append(index)
            outputs.append(output)
        if not prompts:
            return outputs
        started = time.perf_counter()
        generated = self.llm.generate(prompts, parameters, use_tqdm=False)
        reasoning = None
        if batch[indices[0]].get("structured_final"):
            reasoning = generated
            generated, reasoning_stops = self.structured_final([batch[i] for i in indices], prompts, reasoning)
        seconds = time.perf_counter() - started
        for position, (index, result) in enumerate(zip(indices, generated, strict=True)):
            completion = result.outputs[0]
            ids = list(completion.token_ids)
            body = self.decode(self.token_body(completion, self.stop_ids))
            outputs[index].update(
                text=body, raw_text=self.decode(ids),
                token_ids=ids, finish_reason=completion.finish_reason, stop_reason=completion.stop_reason,
                inference_batch_seconds=seconds, usage={"prompt_tokens": len(result.prompt_token_ids),
                                                         "completion_tokens": len(ids)},
            )
            if reasoning is not None:
                initial = reasoning[position]
                step = initial.outputs[0]
                first_ids = list(step.token_ids)
                outputs[index].update(
                    text=self.decode(self.token_body(step, reasoning_stops)) + "</think>\n\n" + body,
                    reasoning_segment={"raw_text": self.decode(first_ids), "token_ids": first_ids,
                                       "finish_reason": step.finish_reason, "stop_reason": step.stop_reason},
                    usage={"prompt_tokens": len(initial.prompt_token_ids) + len(result.prompt_token_ids),
                           "initial_prompt_tokens": len(initial.prompt_token_ids),
                           "completion_tokens": len(first_ids) + len(ids)},
                )
        return outputs

    def close(self):
        import torch

        engine = self.llm.llm_engine
        shutdown = getattr(getattr(engine, "engine_core", None), "shutdown", None)
        if shutdown is not None:
            shutdown()
        del self.llm
        del engine
        gc.collect()
        torch.cuda.empty_cache()
