"""Shingle-similarity loop detector and milestone-preserving compressor for reasoning traces."""
from .core import (
    CompressionResult,
    LoopSegment,
    TraceCompressorError,
    TraceStep,
    compress_reasoning_trace,
    shingle_jaccard_similarity,
)

__version__ = "0.1.0"
__all__ = [
    "CompressionResult",
    "LoopSegment",
    "TraceCompressorError",
    "TraceStep",
    "compress_reasoning_trace",
    "shingle_jaccard_similarity",
]
