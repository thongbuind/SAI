"""Beam search tham chiếu trong lab; không gọi implementation của SAI/generate.py."""

from typing import Any
import torch
from SAI.generate import GenerationResult
from foundation_lab.inference.shared.common import _build_input, _decode, _is_stopped, _process_logits
from foundation_lab.inference.shared.config import GenerationConfig, validate_generation_config


def beam_generate(model: torch.nn.Module, tokenizer: Any, prompt: str, config: GenerationConfig) -> GenerationResult:
    """Chạy beam với cấu hình thí nghiệm; logic tìm kiếm giữ nguyên để tái lập kết quả cũ."""
    validate_generation_config(config)
    input_ids, special = _build_input(
        None, tokenizer, max_seq_len=model.max_seq_len, config=config,
        messages=[{"role": "user", "content": prompt}],
    )
    return _beam_generate(model, input_ids, tokenizer, special, config)


def _beam_score(candidate, length_penalty):
    length = max(len(candidate["generated"]), 1)
    return candidate["log_prob"] / (length ** length_penalty)


def _beam_generate(model, input_ids, tokenizer, special, config):
    device = model.lm_head.weight.device
    stop_ids = {special["eos"], special["im_end"]}
    stop_sequences = [list(sequence) for sequence in config.stop_sequences]
    prompt_len = len(input_ids)
    cache = model.init_cache(
        config.beam_size,
        min(model.max_seq_len, prompt_len + config.max_new_tokens),
        device,
    )
    prompt = torch.tensor([input_ids], dtype=torch.long, device=device)

    with torch.inference_mode():
        first_logits, present = model.prefill(prompt, kv_cache=None)
        for layer, (key, value) in enumerate(present):
            cache[layer][0][:, :, :prompt_len].copy_(key.expand(config.beam_size, -1, -1, -1))
            cache[layer][1][:, :, :prompt_len].copy_(value.expand(config.beam_size, -1, -1, -1))

        first_log_probs = torch.log_softmax(first_logits[0], dim=-1)
        top_log_probs, top_tokens = torch.topk(
            first_log_probs,
            min(config.beam_size, first_log_probs.numel()),
        )
        alive, completed = [], []
        for log_prob, token in zip(top_log_probs.tolist(), top_tokens.tolist()):
            candidate = {"generated": [int(token)], "log_prob": float(log_prob), "source": 0}
            target = completed if _is_stopped(candidate["generated"], stop_ids, stop_sequences) else alive
            target.append(candidate)

        cache_len = prompt_len
        decode_steps = 0
        stable_count = 0
        last_best_completed = None
        finish_reason = "length"

        while alive and max(len(item["generated"]) for item in alive) < config.max_new_tokens:
            last_tokens = torch.tensor(
                [[candidate["generated"][-1]] for candidate in alive],
                dtype=torch.long,
                device=device,
            )
            logits = model.decode_step(last_tokens, cache, cache_len)
            cache_len += 1
            decode_steps += 1

            candidates = []
            for beam_index, candidate in enumerate(alive):
                row = _process_logits(logits[beam_index], candidate["generated"], config)
                log_probs = torch.log_softmax(row, dim=-1)
                values, tokens = torch.topk(log_probs, min(config.beam_size, log_probs.numel()))
                for value, token in zip(values.tolist(), tokens.tolist()):
                    candidates.append({
                        "generated": candidate["generated"] + [int(token)],
                        "log_prob": candidate["log_prob"] + float(value),
                        "source": beam_index,
                    })

            candidates.sort(
                key=lambda item: _beam_score(item, config.length_penalty),
                reverse=True,
            )
            next_alive = []
            for candidate in candidates:
                if _is_stopped(candidate["generated"], stop_ids, stop_sequences):
                    completed.append(candidate)
                elif len(next_alive) < config.beam_size:
                    next_alive.append(candidate)
                if len(next_alive) >= config.beam_size and len(completed) >= config.beam_size:
                    break

            if completed:
                best_completed_score = max(
                    _beam_score(item, config.length_penalty) for item in completed
                )
                if last_best_completed is None or best_completed_score > last_best_completed + 1e-12:
                    last_best_completed = best_completed_score
                    stable_count = 0
                else:
                    stable_count += 1

                if (
                    config.stable_steps is not None
                    and len(completed) >= config.beam_size
                    and stable_count >= config.stable_steps
                ):
                    best_alive_score = max(
                        (_beam_score(item, config.length_penalty) for item in next_alive),
                        default=float("-inf"),
                    )
                    if best_completed_score >= best_alive_score:
                        finish_reason = "stable_beam"
                        alive = next_alive
                        break

            if not next_alive:
                finish_reason = "all_beams_finished"
                break

            sources_list = [candidate["source"] for candidate in next_alive]
            if sources_list != list(range(len(sources_list))):
                sources = torch.tensor(sources_list, dtype=torch.long, device=device)
                for key, value in cache:
                    selected_key = key.index_select(0, sources)[:, :, :cache_len].clone()
                    selected_value = value.index_select(0, sources)[:, :, :cache_len].clone()
                    key[:len(next_alive), :, :cache_len].copy_(selected_key)
                    value[:len(next_alive), :, :cache_len].copy_(selected_value)
            alive = next_alive

    pool = completed + alive
    if not pool:
        return GenerationResult("", [], "empty", prompt_len, 0, decode_steps, len(completed))
    best = max(pool, key=lambda item: _beam_score(item, config.length_penalty))
    return GenerationResult(
        text=_decode(best["generated"], tokenizer, stop_ids, stop_sequences),
        token_ids=list(best["generated"]),
        finish_reason=finish_reason,
        prompt_tokens=prompt_len,
        completion_tokens=len(best["generated"]),
        decode_steps=decode_steps,
        completed_beams=len(completed),
    )
