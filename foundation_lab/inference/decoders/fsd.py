"""FSD n-gram thử nghiệm trên nền xử lý logits của SAI, chỉ dùng trong lab.

Theo công thức (2) và thuật toán (1) của Yang và cộng sự, LREC-COLING 2024:
https://aclanthology.org/2024.lrec-main.47/.
Chọn trong top-k theo ``p_model - alpha * p_ngram``; alpha ở đây theo công thức
trong bài, không phải hệ số của ``(1-alpha) * p_model`` trong repo tác giả.
Giữ chống lặp, định dạng prompt và điều kiện dừng của SAI; không tái lập nguyên
bộ thí nghiệm trong bài. Thống kê n-gram khởi tạo từ prompt và cập nhật từng token.
"""

from collections import Counter
from dataclasses import dataclass
import math
from typing import Any
import torch
from SAI.generate import GenerationResult
from foundation_lab.core.config import ConfigError
from foundation_lab.inference.shared.common import SinglePath
from foundation_lab.inference.shared.config import GenerationConfig, validate_generation_config


@dataclass
class FSDConfig:
    """Tham số FSD độc lập với cấu hình sinh của bản phát hành."""

    max_ngram_size: int = 3
    candidate_top_k: int = 3
    alpha: float = 1.0
    beta: float = 0.9

    def __post_init__(self) -> None:
        if self.max_ngram_size < 1:
            raise ConfigError("fsd.max_ngram_size phải >= 1")
        if self.candidate_top_k < 1:
            raise ConfigError("fsd.candidate_top_k phải >= 1")
        if not math.isfinite(self.alpha) or self.alpha < 0:
            raise ConfigError("fsd.alpha phải hữu hạn và >= 0")
        if not math.isfinite(self.beta) or not 0 < self.beta <= 1:
            raise ConfigError("fsd.beta phải thuộc (0, 1]")


class _NgramHistory:
    """Đếm gia tăng, tránh quét lại toàn bộ prefix ở mỗi bước sinh."""

    def __init__(self, tokens: list[int], max_ngram_size: int):
        self.tokens: list[int] = []
        self.counts: list[dict[tuple[int, ...], Counter[int]]] = [{} for _ in range(max_ngram_size)]
        self.totals: list[dict[tuple[int, ...], int]] = [{} for _ in range(max_ngram_size)]
        for token in tokens:
            self.update(token)

    def update(self, token: int) -> None:
        for order in range(1, min(len(self.counts), len(self.tokens) + 1) + 1):
            context = tuple(self.tokens[-(order - 1):]) if order > 1 else ()
            counts = self.counts[order - 1].setdefault(context, Counter())
            counts[token] += 1
            totals = self.totals[order - 1]
            totals[context] = totals.get(context, 0) + 1
        self.tokens.append(token)

    def penalty(self, token: int, beta: float) -> float:
        remaining, score = 1.0, 0.0
        for order in range(min(len(self.counts), len(self.tokens) + 1), 1, -1):
            context = tuple(self.tokens[-(order - 1):])
            count = self.counts[order - 1].get(context, {}).get(token, 0)
            if count:
                score += remaining * beta * count / self.totals[order - 1][context]
                remaining *= 1 - beta
        if self.tokens:
            score += remaining * self.counts[0][()].get(token, 0) / len(self.tokens)
        return score


def _select_token(
    logits: torch.Tensor, history: _NgramHistory, tokenizer: Any,
    special_ids: set[int], options: FSDConfig,
) -> int:
    if not torch.isfinite(logits).any():
        raise ValueError("FSD không còn token nào có logit hữu hạn sau xử lý")
    if options.alpha == 0:
        return int(torch.argmax(logits).item())

    values, candidates = torch.topk(logits, min(options.candidate_top_k, logits.numel()))
    # Token bị cấm có p=0; nếu giữ chúng, điểm 0 có thể thắng ứng viên hợp lệ bị phạt âm.
    candidates = candidates[torch.isfinite(values)]
    probabilities = torch.softmax(logits, dim=-1).index_select(0, candidates).tolist()
    candidate_ids = candidates.tolist()
    scores = []
    for token, probability in zip(candidate_ids, probabilities):
        # Không phạt token cấu trúc/dừng và dấu câu, tránh làm hỏng kết thúc hoặc ngữ pháp.
        piece = tokenizer.id_to_piece(token)
        exempt = token in special_ids or not any(character.isalnum() for character in piece)
        penalty = 0.0 if exempt else history.penalty(token, options.beta)
        scores.append(probability - options.alpha * penalty)
    return candidate_ids[max(range(len(scores)), key=scores.__getitem__)]


def fsd_generate(
    model: torch.nn.Module, tokenizer: Any, prompt: str, config: GenerationConfig,
    *, fsd: FSDConfig | None = None,
) -> GenerationResult:
    """Sinh một đường có KV cache; dùng xử lý chung của lab để so sánh cùng điều kiện."""
    validate_generation_config(config)
    if config.strategy not in {"auto", "greedy"}:
        raise ValueError("decoder fsd_ngram chỉ nhận generation.strategy auto hoặc greedy")
    options = fsd if fsd is not None else FSDConfig()
    with torch.inference_mode():
        state = SinglePath(model, tokenizer, prompt, config)
        history = _NgramHistory(state.input_ids, options.max_ngram_size)
        special_ids = set(state.special.values())
        for _ in range(config.max_new_tokens):
            token = _select_token(state.processed_logits(), history, tokenizer, special_ids, options)
            history.update(token)
            if state.append(token):
                break
        return state.result()
