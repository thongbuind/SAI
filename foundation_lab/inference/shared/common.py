"""Xử lý chung của các decoder lab; độc lập với implementation generate của bản phát hành.

Phần xử lý prompt và logits được giữ làm bản tham chiếu trong lab. Khi đưa một
phương án vào SAI, test phải đối chiếu hai implementation thay vì gọi chung decoder.
"""

from typing import Any
import torch
from SAI.generate import GenerationResult
from foundation_lab.inference.shared.config import GenerationConfig

def _special_ids(tokenizer):
    ids = {
        "bos": tokenizer.piece_to_id("[BOS]"),
        "eos": tokenizer.piece_to_id("[EOS]"),
        "im_start": tokenizer.piece_to_id("<|im_start|>"),
        "im_end": tokenizer.piece_to_id("<|im_end|>"),
    }
    if any(token_id < 0 for token_id in ids.values()):
        raise ValueError(f"Tokenizer is missing required special tokens: {ids}")
    return ids

def _normalise_messages(user_input, system=None, instruction=None, history=None, messages=None):
    if system is not None and instruction is not None:
        raise ValueError("Use either system or instruction, not both")
    system = system if system is not None else instruction
    if messages is not None:
        if user_input not in (None, "") or system is not None or history:
            raise ValueError("Use either messages or user_input/instruction/history, not both")
        source = list(messages)
    else:
        source = []
        if system:
            source.append({"role": "system", "content": system})
        for turn in history or []:
            if "role" in turn:
                source.append(turn)
                continue
            if turn.get("user"):
                source.append({"role": "user", "content": turn["user"]})
            if turn.get("model"):
                source.append({"role": "model", "content": turn["model"]})
        if user_input is not None:
            source.append({"role": "user", "content": user_input})

    result = []
    role_map = {"assistant": "model", "model": "model", "user": "user", "system": "system"}
    for message in source:
        role = role_map.get(str(message.get("role", "")).lower())
        content = str(message.get("content", "")).strip()
        if role is None or not content:
            raise ValueError(f"Invalid chat message: {message!r}")
        result.append({"role": role, "content": content})
    if not result or result[-1]["role"] != "user":
        raise ValueError("The final input message must have role='user'")
    return result

def _build_input(user_input, tokenizer, *, max_seq_len, config, system=None, instruction=None, history=None, messages=None):
    special = _special_ids(tokenizer)
    normalised = _normalise_messages(user_input, system, instruction, history, messages)

    def encode_message(message):
        text = f"{message['role']}\n{message['content']}"
        if config.lowercase:
            text = text.lower()
        return [special["im_start"]] + tokenizer.encode(text, out_type=int) + [special["im_end"]]

    segments = [(message["role"], encode_message(message)) for message in normalised]
    assistant_prefix = [special["im_start"]] + tokenizer.encode("model\n", out_type=int)
    prompt_budget = max_seq_len - config.max_new_tokens
    required = 1 + len(assistant_prefix)
    if prompt_budget < required:
        raise ValueError("max_new_tokens leaves no room for a prompt")

    system_segments = [segment for role, segment in segments if role == "system"]
    latest = segments[-1][1]
    fixed_len = required + len(latest) + sum(map(len, system_segments))
    if fixed_len > prompt_budget:
        raise ValueError(
            f"System + latest user message need {fixed_len} tokens, "
            f"but prompt budget is {prompt_budget}"
        )

    middle = [(role, segment) for role, segment in segments[:-1] if role != "system"]
    turn_groups = []
    index = 0
    while index < len(middle):
        role, segment = middle[index]
        group = [segment]
        if role == "user" and index + 1 < len(middle) and middle[index + 1][0] == "model":
            group.append(middle[index + 1][1])
            index += 1
        turn_groups.append(group)
        index += 1

    kept_groups = []
    used = fixed_len
    for group in reversed(turn_groups):
        group_len = sum(map(len, group))
        if used + group_len <= prompt_budget:
            kept_groups.append(group)
            used += group_len
    kept_groups.reverse()

    input_ids = [special["bos"]]
    for segment in system_segments:
        input_ids.extend(segment)
    for group in kept_groups:
        for segment in group:
            input_ids.extend(segment)
    input_ids.extend(latest)
    input_ids.extend(assistant_prefix)
    return input_ids, special

def _apply_repetition_penalty(logits, generated, penalty):
    if penalty == 1.0 or not generated:
        return logits
    logits = logits.clone()
    token_ids = torch.tensor(list(set(generated)), dtype=torch.long, device=logits.device)
    selected = logits.index_select(-1, token_ids)
    selected = torch.where(selected < 0, selected * penalty, selected / penalty)
    logits.scatter_(-1, token_ids, selected)
    return logits

def _banned_ngram_tokens(generated, n):
    if n <= 0 or len(generated) < n - 1:
        return set()
    if n == 1:
        return set(generated)
    prefix = tuple(generated[-(n - 1):])
    return {
        generated[index + n - 1]
        for index in range(len(generated) - n + 1)
        if tuple(generated[index:index + n - 1]) == prefix
    }

def _is_stopped(generated, stop_ids, stop_sequences):
    if generated and generated[-1] in stop_ids:
        return True
    return any(
        sequence and len(generated) >= len(sequence) and generated[-len(sequence):] == sequence
        for sequence in stop_sequences
    )

def _decode(generated, tokenizer, stop_ids, stop_sequences):
    output = list(generated)
    for sequence in stop_sequences:
        if sequence and len(output) >= len(sequence) and output[-len(sequence):] == sequence:
            del output[-len(sequence):]
            break
    while output and output[-1] in stop_ids:
        output.pop()
    return tokenizer.decode(output)

def _process_logits(logits, generated, config):
    logits = _apply_repetition_penalty(logits, generated, config.repetition_penalty)
    banned = _banned_ngram_tokens(generated, config.no_repeat_ngram_size)
    if banned:
        logits = logits.clone()
        logits[list(banned)] = -torch.inf
    return logits

class SinglePath:
    """Quản lý một cache; decoder gọi append sau khi tự chọn token, không dùng callback.

    Bên gọi phải ở inference_mode và model eval. logits có shape (1, V), token
    nhập decode có shape (1, 1); cache dùng dtype/device của model và không padding.
    """

    def __init__(self, model: torch.nn.Module, tokenizer: Any, prompt: str, config: GenerationConfig):
        self.model, self.tokenizer, self.config = model, tokenizer, config
        self.input_ids, self.special = _build_input(
            None, tokenizer, max_seq_len=model.max_seq_len, config=config,
            messages=[{"role": "user", "content": prompt}],
        )
        self.device = model.lm_head.weight.device
        self.prompt_len = len(self.input_ids)
        self.stop_ids = {self.special["eos"], self.special["im_end"]}
        self.cache = model.init_cache(1, min(model.max_seq_len, self.prompt_len + config.max_new_tokens), self.device)
        prompt_tensor = torch.tensor([self.input_ids], dtype=torch.long, device=self.device)
        self.logits, _ = model.prefill(prompt_tensor, kv_cache=self.cache)
        self.generated: list[int] = []
        self.finish_reason, self.decode_steps = "length", 0

    def processed_logits(self) -> torch.Tensor:
        """Logits của bước hiện tại sau chống lặp chung, shape (V,)."""
        return _process_logits(self.logits[0], self.generated, self.config)

    def append(self, token: int) -> bool:
        """Ghi token; trả True nếu kết thúc, ngược lại cập nhật cache/logits cho bước sau."""
        self.generated.append(token)
        if _is_stopped(self.generated, self.stop_ids, self.config.stop_sequences):
            self.finish_reason = "stop"
            return True
        if len(self.generated) == self.config.max_new_tokens:
            return True
        last = torch.tensor([[token]], dtype=torch.long, device=self.device)
        self.logits = self.model.decode_step(last, self.cache, self.prompt_len + self.decode_steps)
        self.decode_steps += 1
        return False

    def result(self) -> GenerationResult:
        """Văn bản đã bỏ token dừng, nhưng thống kê vẫn tính token đã sinh như SAI."""
        return GenerationResult(
            text=_decode(self.generated, self.tokenizer, self.stop_ids, self.config.stop_sequences),
            token_ids=self.generated, finish_reason=self.finish_reason, prompt_tokens=self.prompt_len,
            completion_tokens=len(self.generated), decode_steps=self.decode_steps, completed_beams=0,
        )
