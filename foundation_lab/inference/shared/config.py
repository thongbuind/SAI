"""Cấu hình dùng chung cho decoder và benchmark; mốc kế thừa default phát hành từ SAI."""

from dataclasses import dataclass
from SAI.generate import GenerationConfig as ReleaseGenerationConfig
from SAI.generate import validate_generation_config as validate_release_config


@dataclass(slots=True)
class GenerationConfig(ReleaseGenerationConfig):
    """Thêm lựa chọn thí nghiệm vào cấu hình của bản phát hành; SAI không phụ thuộc lớp này."""

    strategy: str = "auto"
    temperature: float = 0.8
    top_k: int = 0
    top_p: float = 0.95
    seed: int | None = None


def validate_generation_config(config: GenerationConfig) -> None:
    """Kiểm tra trước khi nạp checkpoint; giữ miền cấu hình lab hiện có."""
    validate_release_config(config)
    if config.strategy not in {"auto", "beam", "greedy", "sample"}:
        raise ValueError("strategy must be auto, beam, greedy, or sample")
    if config.temperature <= 0:
        raise ValueError("temperature must be > 0")
    if config.top_k < 0:
        raise ValueError("top_k must be >= 0")
    if not 0 < config.top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
