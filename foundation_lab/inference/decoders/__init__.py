"""Các decoder tùy chọn của lab; mỗi thuật toán tự dùng hạ tầng trong shared.

Import package đăng ký các implementation để dispatch và benchmark chọn qua config.
"""

from foundation_lab.inference.decoders.beam import beam_generate
from foundation_lab.inference.decoders.fsd import fsd_generate
from foundation_lab.inference.decoders.greedy import greedy_generate
from foundation_lab.inference.decoders.sampling import sampling_generate
from foundation_lab.inference.shared.registry import DECODERS

DECODERS.register("beam")(beam_generate)
DECODERS.register("greedy")(greedy_generate)
DECODERS.register("sampling")(sampling_generate)
DECODERS.register("fsd_ngram")(fsd_generate)
