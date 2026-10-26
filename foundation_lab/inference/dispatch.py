"""Phân giải lựa chọn decoder qua registry; auto bám decoder đang phát hành."""

from SAI.generate import DECODER, GenerationResult
from foundation_lab.inference.shared.config import GenerationConfig
from foundation_lab.inference.shared.registry import DECODERS


def decoder_name(name: str, config: GenerationConfig) -> str:
    """Tên implementation thực tế; sai/auto giữ cú pháp spec cũ và lấy mốc từ SAI."""
    if name != "sai":
        return name
    strategy = DECODER if config.strategy == "auto" else config.strategy
    return "sampling" if strategy == "sample" else strategy

@DECODERS.register("sai")
def sai_decoder(model, tokenizer, prompt: str, config: GenerationConfig) -> GenerationResult:
    """Chạy implementation lab; tên sai giữ tương thích với các spec đã có."""
    decode = DECODERS.get(decoder_name("sai", config))
    return decode(model, tokenizer, prompt, config)
