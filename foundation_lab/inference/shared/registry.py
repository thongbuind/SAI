"""Hợp đồng đăng ký decoder, dùng chung cho implementation và phần điều phối."""

from foundation_lab.core.registry import Registry

# Cách giải mã một câu trả lời từ model đã nạp.
# Hợp đồng: (model eval, tokenizer SentencePiece, prompt str, config.GenerationConfig của lab) -> SAI.GenerationResult.
# fsd_ngram nhận thêm keyword fsd: FSDConfig; decoder sai giữ nguyên bốn đối số.
# Mọi decoder kể cả beam mốc đều có implementation trong lab. Decoder thắng thí nghiệm mới
# được đưa vào ``SAI/generate.py``.
DECODERS = Registry("decoder")
