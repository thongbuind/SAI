"""Kiểm tra FSD bằng logits điều khiển được và model tí hon trên CPU, không nạp checkpoint thật."""

import dataclasses
import pytest
import torch
from foundation_lab.inference.shared.config import GenerationConfig
from foundation_lab.inference.decoders.greedy import greedy_generate
from foundation_lab.inference.decoders.fsd import FSDConfig, _NgramHistory, _select_token, fsd_generate


class TinyTokenizer:
    specials = {"[BOS]": 1, "[EOS]": 2, "<|im_start|>": 3, "<|im_end|>": 4}

    def piece_to_id(self, piece):
        return self.specials.get(piece, -1)

    def id_to_piece(self, token):
        return "." if token == 8 else f"t{token}"

    def encode(self, text, out_type=int):
        return [10 + ord(character) % 50 for character in text]

    def decode(self, tokens):
        return " ".join(self.id_to_piece(token) for token in tokens)


def test_ngram_counts_update_and_back_off_to_unigrams():
    history = _NgramHistory([5, 6, 5, 6, 5], 3)
    # Prefix cuối 6,5 đã theo sau bởi 6 một lần; bigram 5,6 có hai lần.
    assert history.penalty(6, 0.9) == pytest.approx(0.9 + 0.09 + 0.01 * 2 / 5)
    assert history.penalty(7, 0.9) == 0
    history.update(7)
    assert history.penalty(5, 0.9) == pytest.approx(3 / 6)
    assert history.penalty(7, 0.9) == pytest.approx(1 / 6)


def test_short_prefix_and_unigram_only_history():
    history = _NgramHistory([], 3)
    assert history.penalty(5, 0.9) == 0
    history.update(5)
    assert history.penalty(5, 0.9) == 1
    unigram = _NgramHistory([5, 6, 5], 1)
    assert unigram.penalty(5, 0.9) == pytest.approx(2 / 3)


def test_fsd_can_choose_a_less_repetitive_candidate_without_selecting_banned_tokens():
    logits = torch.full((64,), -torch.inf)
    logits[5], logits[6] = torch.log(torch.tensor(0.6)), torch.log(torch.tensor(0.4))
    assert _select_token(logits, _NgramHistory([5], 3), TinyTokenizer(), set(), FSDConfig()) == 6
    # Mọi điểm hợp lệ đều âm; token bị mask vẫn không được phép thắng với điểm 0.
    logits[5], logits[6] = 0, -torch.inf
    assert _select_token(logits, _NgramHistory([5], 3), TinyTokenizer(), set(), FSDConfig(alpha=2)) == 5
    with pytest.raises(ValueError, match="không còn token"):
        _select_token(torch.full((64,), -torch.inf), _NgramHistory([], 3), TinyTokenizer(), set(), FSDConfig())


@pytest.mark.parametrize("token", [2, 4, 8])
def test_stop_tokens_and_punctuation_are_not_penalized(token):
    logits = torch.full((64,), -torch.inf)
    logits[token], logits[6] = 0, -1
    assert _select_token(logits, _NgramHistory([token], 3), TinyTokenizer(), {1, 2, 3, 4}, FSDConfig(alpha=10)) == token


@pytest.mark.parametrize("options", [{"alpha": float("nan")}, {"alpha": float("inf")}, {"beta": 1.1}])
def test_invalid_fsd_options_are_rejected(options):
    with pytest.raises(ValueError, match="fsd"):
        FSDConfig(**options)


@pytest.mark.parametrize("stop_sequences", [[], [[5, 6]]])
def test_zero_alpha_matches_lab_greedy_with_tiny_model(tiny_model, stop_sequences):
    tokenizer = TinyTokenizer()
    config = GenerationConfig(strategy="greedy", max_new_tokens=8, stop_sequences=stop_sequences)
    expected = greedy_generate(tiny_model, tokenizer, "Xin chào", config)
    actual = fsd_generate(tiny_model, tokenizer, "Xin chào", config, fsd=FSDConfig(alpha=0))
    assert dataclasses.asdict(actual) == dataclasses.asdict(expected)


class ScriptedModel(torch.nn.Module):
    """Mỗi bước ưu tiên một token định sẵn; chỉ ghi shape để kiểm hợp đồng cache."""

    def __init__(self, tokens):
        super().__init__()
        self.lm_head = torch.nn.Linear(1, 64, bias=False)
        self.max_seq_len = 128
        self.tokens = iter(tokens)
        self.cache_shape = None
        self.decode_positions = []

    def init_cache(self, batch_size, max_gen_len, device):
        assert device.type == "cpu"
        self.cache_shape = (batch_size, max_gen_len)
        return []

    def next_logits(self):
        logits = torch.full((1, 64), -torch.inf)
        logits[0, next(self.tokens)] = 0
        return logits

    def prefill(self, input_ids, kv_cache):
        assert input_ids.shape[0] == 1 and not torch.is_grad_enabled()
        return self.next_logits(), kv_cache

    def decode_step(self, token_ids, cache, cache_len):
        assert tuple(token_ids.shape) == (1, 1) and not torch.is_grad_enabled()
        self.decode_positions.append(cache_len)
        return self.next_logits()


@pytest.mark.parametrize("tokens, stops, expected, reason, text", [
    ([2], [], [2], "stop", ""),
    ([4], [], [4], "stop", ""),
    ([5, 6], [[5, 6]], [5, 6], "stop", ""),
    ([5, 6, 7], [], [5, 6, 7], "length", "t5 t6 t7"),
])
def test_fsd_uses_one_cache_and_keeps_core_stop_semantics(tokens, stops, expected, reason, text):
    model = ScriptedModel(tokens)
    config = GenerationConfig(strategy="greedy", max_new_tokens=3, stop_sequences=stops)
    result = fsd_generate(model, TinyTokenizer(), "xin chào", config)
    assert result.token_ids == expected and result.finish_reason == reason and result.text == text
    assert result.completion_tokens == len(expected) and result.completed_beams == 0
    assert result.decode_steps == len(expected) - 1
    assert model.cache_shape == (1, result.prompt_tokens + config.max_new_tokens)
    assert model.decode_positions == list(range(result.prompt_tokens, result.prompt_tokens + result.decode_steps))
