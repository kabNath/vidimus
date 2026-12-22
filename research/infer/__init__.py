"""B8 -- inference performance and quantisation.

bench.py     latency and throughput, synchronised and warmed up, reported as
             a distribution; prefill and decode measured apart because they
             have different arithmetic intensity.
quantize.py  precision variants measured on size, quality AND speed together,
             because a compression ratio alone cannot distinguish a smaller
             model from a worse one.

Every receipt records the device and an explicit on_gpu flag. CPU figures are
labelled as saying nothing about GPU behaviour, rather than being left to be
read as deployment numbers.
"""

from research.infer.bench import (Timing, benchmark_decode, benchmark_prefill,
                                  measure_memory, sweep, time_calls)
from research.infer.quantize import (VARIANTS, VariantResult, compare_variants,
                                     make_variant, parameter_bytes, perplexity)

__all__ = ["Timing", "benchmark_decode", "benchmark_prefill", "measure_memory",
           "sweep", "time_calls", "VARIANTS", "VariantResult",
           "compare_variants", "make_variant", "parameter_bytes", "perplexity"]
