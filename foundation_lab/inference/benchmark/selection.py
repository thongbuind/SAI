"""Truy xuất phương án được duyệt và kiểm tra bản phát hành khớp bằng chứng của lab.

Test xác nhận cấu hình/code và sự tương đương; việc chọn phương án tốt hơn vẫn
do người dùng quyết định sau benchmark. Không tự chọn theo một metric hay sửa SAI.
"""

import ast
from dataclasses import asdict, dataclass, field
import hashlib
import inspect
from pathlib import Path
from SAI.generate import DECODER, GenerationConfig as ReleaseGenerationConfig
from foundation_lab.core.config import ConfigError, from_dict, read_config_file
from foundation_lab.inference.shared import common
from foundation_lab.inference.shared.config import GenerationConfig
from foundation_lab.inference.dispatch import decoder_name
from foundation_lab.inference.decoders.fsd import FSDConfig
from foundation_lab.inference.shared.registry import DECODERS
from foundation_lab.paths import LAB_DIR, resolve_project_path
from foundation_lab.state.events import EventLog

MANIFEST_FILE = "decoder_manifest.json"
SELECTION_FILE = LAB_DIR / "inference" / "configs" / "selected.yaml"


def implementation_hash(decoder: str) -> str:
    """Băm AST của decoder và tiện ích lab; bỏ vị trí, comment và docstring để sửa tài liệu không đổi mã."""
    source_file = inspect.getsourcefile(DECODERS.get(decoder))
    if source_file is None:
        raise ConfigError(f"Decoder {decoder!r} không có mã Python để ghi bằng chứng")
    digest = hashlib.sha256()
    for path in (Path(common.__file__), Path(source_file)):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                    if isinstance(node.body[0].value.value, str):
                        node.body = node.body[1:]
        digest.update(path.name.encode("utf-8"))
        digest.update(ast.dump(tree, include_attributes=False).encode("utf-8"))
    return digest.hexdigest()


def variant_record(name: str, decoder: str, generation: GenerationConfig, fsd: FSDConfig) -> dict:
    """Cấu hình đã giải quyết auto, đầy đủ default; dùng để đối chiếu cả code lẫn tham số sau này."""
    resolved_decoder = decoder_name(decoder, generation)
    generation_values = asdict(generation)
    generation_values["strategy"] = "sample" if resolved_decoder == "sampling" else (
        "greedy" if resolved_decoder == "fsd_ngram" else resolved_decoder
    )
    return {
        "name": name, "decoder": resolved_decoder, "generation": generation_values,
        "fsd": asdict(fsd) if resolved_decoder == "fsd_ngram" else None,
        "implementation_sha256": implementation_hash(resolved_decoder),
    }


@dataclass
class Evidence:
    """Run và biến thể đã được người dùng chọn; không suy đoán sự đồng ý từ điểm số."""

    run: str
    variant: str


@dataclass
class SelectedGeneration:
    """Bản ghi lựa chọn; inherited chỉ dành cho beam đang tồn tại trước khi tách lab."""

    decoder: str
    implementation_sha256: str
    generation: GenerationConfig
    kind: str = "benchmarked"
    fsd: FSDConfig = field(default_factory=FSDConfig)
    evidence: Evidence | None = None


def validate_selected_release(path: Path = SELECTION_FILE) -> SelectedGeneration:
    """Kiểm cấu hình/code đang phát hành khớp lựa chọn; bằng chứng mới phải là run đã hoàn tất."""
    selected = from_dict(SelectedGeneration, read_config_file(path), "selected_generation")
    if selected.decoder != DECODER:
        raise ConfigError("Decoder phát hành không khớp phương án đã chọn trong lab")
    release_values = asdict(ReleaseGenerationConfig())
    selected_values = asdict(selected.generation)
    if any(selected_values.get(name) != value for name, value in release_values.items()):
        raise ConfigError("Cấu hình phát hành không khớp phương án đã chọn trong lab")
    strategy = "sample" if selected.decoder == "sampling" else (
        "greedy" if selected.decoder == "fsd_ngram" else selected.decoder
    )
    if selected.generation.strategy not in {"auto", strategy}:
        raise ConfigError("Strategy của phương án đã chọn không khớp decoder")
    record = variant_record("selected", selected.decoder, selected.generation, selected.fsd)
    if record["implementation_sha256"] != selected.implementation_sha256:
        raise ConfigError(f"Implementation lab đã đổi; mã hiện tại: {record['implementation_sha256']}")
    if selected.kind == "inherited":
        if selected.evidence is not None:
            raise ConfigError("Mốc kế thừa không được gắn bằng chứng benchmark mới")
        return selected
    if selected.kind != "benchmarked" or selected.evidence is None:
        raise ConfigError("Phương án mới cần evidence.run và evidence.variant đã được người dùng duyệt")
    run = resolve_project_path(selected.evidence.run)
    if not (run / "result.json").is_file():
        raise ConfigError("Run bằng chứng chưa có result.json hoàn tất")
    manifest = read_config_file(run / MANIFEST_FILE)
    result = read_config_file(run / "result.json")
    events = EventLog.read(run / "events.jsonl")
    if manifest.get("format_version") != 1 or result.get("command") != "infer" or not events or events[-1]["kind"] != "finished":
        raise ConfigError("Run bằng chứng chưa hoàn tất hoặc sai định dạng inference")
    candidates = [item for item in manifest["variants"] if item["name"] == selected.evidence.variant]
    if len(candidates) != 1 or not any(row["variant"] == selected.evidence.variant for row in result["records"]):
        raise ConfigError("Run bằng chứng không có đúng biến thể đã chọn")
    expected = {**record, "name": selected.evidence.variant}
    if candidates[0] != expected:
        raise ConfigError("Cấu hình hoặc implementation đã chọn không khớp run bằng chứng")
    return selected
