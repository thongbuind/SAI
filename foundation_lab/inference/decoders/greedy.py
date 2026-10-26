"""Greedy decoding của lab: chọn token điểm cao nhất sau xử lý logits chung."""

from typing import Any
import torch
from SAI.generate import GenerationResult
from foundation_lab.inference.shared.common import SinglePath
from foundation_lab.inference.shared.config import GenerationConfig, validate_generation_config


def greedy_generate(model: torch.nn.Module, tokenizer: Any, prompt: str, config: GenerationConfig) -> GenerationResult:
    """Sinh tất định một đường, không sử dụng beam hoặc lấy mẫu."""
    validate_generation_config(config)
    with torch.inference_mode():
        state = SinglePath(model, tokenizer, prompt, config)
        for _ in range(config.max_new_tokens):
            token = int(torch.argmax(state.processed_logits()).item())
            if state.append(token):
                break
        return state.result()
