"""Kiểm tra ranh giới phát hành/lab và phương án đã chọn bằng model tí hon trên CPU."""

import dataclasses
import hashlib
import importlib
import inspect
import json
import pytest
import yaml
from helpers import TINY_MODEL
from test_fsd import TinyTokenizer
from SAI.generate import DECODER, GenerationConfig as ReleaseConfig, generate
from foundation_lab.catalog import build_model
from foundation_lab.core.config import ConfigError
from foundation_lab.inference.decoders.beam import beam_generate
from foundation_lab.inference.shared.config import GenerationConfig
from foundation_lab.inference.dispatch import sai_decoder
from foundation_lab.inference.decoders.fsd import FSDConfig
from foundation_lab.inference.benchmark.selection import MANIFEST_FILE, SELECTION_FILE, validate_selected_release, variant_record


@pytest.mark.parametrize("options", [
    {}, {"max_new_tokens": 1}, {"max_new_tokens": 12, "beam_size": 2, "stable_steps": None},
    {"max_new_tokens": 12, "stable_steps": 1, "length_penalty": 0.0},
    {"max_new_tokens": 12, "repetition_penalty": 1.0, "no_repeat_ngram_size": 0},
    {"max_new_tokens": 12, "stop_sequences": [[5], [6, 7]]},
])
def test_release_matches_independent_lab_beam(options):
    release_config = ReleaseConfig(**options)
    model = build_model({**TINY_MODEL, "max_seq_len": ReleaseConfig().max_new_tokens + 256}).eval()
    tokenizer = TinyTokenizer()
    expected = beam_generate(model, tokenizer, "Xin chào", GenerationConfig(**options))
    actual = generate(model, tokenizer=tokenizer, messages=[{"role": "user", "content": "Xin chào"}], config=release_config, return_result=True)
    assert dataclasses.asdict(actual) == dataclasses.asdict(expected)


def test_lab_baseline_does_not_call_release_generate(tiny_model, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Baseline phải chạy implementation của lab")

    module = importlib.import_module("SAI.generate")
    monkeypatch.setattr(module, "_beam_generate", forbidden)
    monkeypatch.setattr(tiny_model, "generate_response", forbidden)
    result = sai_decoder(tiny_model, TinyTokenizer(), "xin chào", GenerationConfig(max_new_tokens=4))
    assert 1 <= result.completion_tokens <= 4


def test_release_contains_only_the_selected_decoder():
    module = importlib.import_module("SAI.generate")
    fields = {field.name for field in dataclasses.fields(ReleaseConfig)}
    assert not fields.intersection({"strategy", "temperature", "top_k", "top_p", "seed"})
    assert "constraint" not in inspect.signature(generate).parameters
    assert not hasattr(module, "_single_path_generate") and not hasattr(module, "_filter_sampling_logits")
    assert DECODER == "beam"
    for name in ("strategy", "temperature", "top_k", "top_p", "seed"):
        with pytest.raises(TypeError):
            ReleaseConfig(**{name: 1})


def test_selected_release_matches_lab_configuration_and_code():
    selected = validate_selected_release()
    if selected.kind == "inherited":
        # Chỉ mốc trước khi tách lab được miễn bằng chứng. Thay phương án phải chuyển sang benchmarked.
        assert hashlib.sha256(SELECTION_FILE.read_bytes()).hexdigest() == "732a180535dc74d61dd8d0127e678c2cc4185ab8bc4798c6431eccfcc201f786"


def test_selection_requires_a_matching_completed_benchmark(tmp_path):
    selection = yaml.safe_load(SELECTION_FILE.read_text(encoding="utf-8"))
    selection["kind"] = "benchmarked"
    selection["evidence"] = {"run": str(tmp_path), "variant": "approved"}
    path = tmp_path / "selection.yaml"
    path.write_text(yaml.safe_dump(selection), encoding="utf-8")
    record = variant_record("approved", "beam", GenerationConfig(), FSDConfig())
    (tmp_path / MANIFEST_FILE).write_text(json.dumps({"format_version": 1, "variants": [record]}), encoding="utf-8")
    (tmp_path / "result.json").write_text(json.dumps({"command": "infer", "records": [{"variant": "approved"}]}), encoding="utf-8")
    (tmp_path / "events.jsonl").write_text(json.dumps({"seq": 1, "kind": "finished"}) + "\n", encoding="utf-8")
    assert validate_selected_release(path).evidence.variant == "approved"
    record["generation"]["beam_size"] += 1
    (tmp_path / MANIFEST_FILE).write_text(json.dumps({"format_version": 1, "variants": [record]}), encoding="utf-8")
    with pytest.raises(ConfigError, match="không khớp run"):
        validate_selected_release(path)
    (tmp_path / "events.jsonl").write_text(json.dumps({"seq": 1, "kind": "failed"}) + "\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="chưa hoàn tất"):
        validate_selected_release(path)


def test_selected_release_rejects_configuration_drift(tmp_path):
    selection = yaml.safe_load(SELECTION_FILE.read_text(encoding="utf-8"))
    selection["generation"]["beam_size"] += 1
    path = tmp_path / "selection.yaml"
    path.write_text(yaml.safe_dump(selection), encoding="utf-8")
    with pytest.raises(ConfigError, match="Cấu hình phát hành"):
        validate_selected_release(path)
