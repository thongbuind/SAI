"""Phòng Suy luận: nạp checkpoint để sinh câu trả lời, so sánh các cách giải mã về tốc độ và đầu ra.

Cách giải mã đăng ký vào ``DECODERS``; beam, greedy, sampling và FSD thuộc ``decoders/``.
``sai`` là tên giữ cho spec cũ: chọn implementation của lab, không gọi decoder phát hành. Lệnh
``python -m foundation_lab infer <spec>`` chạy một bộ câu hỏi trên nhiều biến thể (decoder + GenerationConfig)
và ghi kết quả vào ``runs/infer/<run_id>/``; xem ``benchmark/bench.py``.

``shared/`` sở hữu cấu hình, registry, xử lý chung và nạp model; độc lập với từng decoder.
``dispatch.py`` phân giải lựa chọn qua registry; ``benchmark/`` sở hữu phép đo và bằng chứng lựa chọn.
Cấu hình thí nghiệm kế thừa default phát hành để luôn có baseline hiện hành. Mỗi run ghi
``decoder_manifest.json`` chứa cấu hình đầy đủ và mã nhận diện implementation.
``configs/selected.yaml`` ghi phương án được duyệt; test so cấu hình và hành vi với
SAI độc lập. Sau benchmark, người dùng chọn run/variant rồi mới chuyển phương án vào SAI.

``fsd_ngram`` là decoder thử nghiệm sinh một đường với điểm phạt n-gram. Tham số
riêng nằm trong ``variants[].fsd``; các quy tắc chống lặp của ``generation`` vẫn áp dụng.
Mặc định ``fsd.alpha=1`` theo điểm ``p_model - alpha * p_ngram`` (không phải hệ số
trộn trong repo tác giả). ``alpha=0`` trở về greedy; ``candidate_top_k`` không tạo beam.
"""

from foundation_lab.inference import decoders, dispatch  # noqa: F401  (đăng ký implementation và alias sai)
from foundation_lab.inference.benchmark.bench import COMMAND, InferenceSpec, VariantSpec, resolve_inference, run_inference, validate_inference
from foundation_lab.inference.shared.loading import load_for_inference
from foundation_lab.inference.shared.registry import DECODERS

__all__ = [
    "COMMAND", "DECODERS", "InferenceSpec", "VariantSpec",
    "load_for_inference", "resolve_inference", "run_inference", "validate_inference",
]
