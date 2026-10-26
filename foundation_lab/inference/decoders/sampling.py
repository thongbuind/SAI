"""Sampling của lab: temperature, top-k và nucleus (top-p), dùng một đường KV cache."""

from typing import Any
import torch
from SAI.generate import GenerationResult
from foundation_lab.inference.shared.common import SinglePath
from foundation_lab.inference.shared.config import GenerationConfig, validate_generation_config

def sampling_generate(model: torch.nn.Module, tokenizer: Any, prompt: str, config: GenerationConfig) -> GenerationResult:
    """Lấy mẫu từ phân phối đã lọc; seed tạo generator riêng trên cùng device của model."""
    validate_generation_config(config)
    generator = None
    if config.seed is not None:
        generator = torch.Generator(device=model.lm_head.weight.device).manual_seed(config.seed)
    with torch.inference_mode():
        state = SinglePath(model, tokenizer, prompt, config)
        for _ in range(config.max_new_tokens):
            logits = _filter_sampling_logits(state.processed_logits(), config)
            token = int(torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=generator).item())
            if state.append(token):
                break
        return state.result()

def _filter_sampling_logits(logits, config):
    logits = logits / config.temperature
    if config.top_k > 0:
        threshold = torch.topk(logits, min(config.top_k, logits.numel())).values[-1]
        logits = logits.masked_fill(logits < threshold, -torch.inf)
    if config.top_p < 1:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probabilities = torch.softmax(sorted_logits, dim=-1)
        remove = probabilities.cumsum(dim=-1) > config.top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        logits = logits.clone()
        logits[sorted_indices[remove]] = -torch.inf
    return logits
