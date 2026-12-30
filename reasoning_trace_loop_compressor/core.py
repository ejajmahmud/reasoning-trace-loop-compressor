"""Core reasoning trace segmentation, n-gram shingle loop detection, and compaction."""
import re
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple


HESITATION_CUE_RE = re.compile(
    r"^\s*(?:wait\b|hold\s+on\b|let\s+me\s+(?:re-?verify|double[\s-]check|check\s+again|recompute)|actually,?\s+wait|hmm\b)",
    re.IGNORECASE,
)
MILESTONE_CUE_RE = re.compile(
    r"(?:\b(?:therefore|thus|hence|conclude|conclusion|in\s+summary|final\s+answer)\b|<answer>|\\boxed\{)",
    re.IGNORECASE,
)
EQUATION_TRANSITION_RE = re.compile(r"(?:=>|->|=)\s*[-+]?\d+|:=|\bStep\s+\d+\b", re.IGNORECASE)
WORD_TOKEN_RE = re.compile(r"[a-z0-9_]+|[=+\-*/<>]+")


class TraceCompressorError(ValueError):
    """Raised when trace text or compression parameters are invalid."""


@dataclass(frozen=True)
class TraceStep:
    """Single parsed reasoning step with milestone/hesitation classification."""

    index: int
    text: str
    is_hesitation: bool
    is_milestone: bool


@dataclass(frozen=True)
class LoopSegment:
    """Collapsed repetitive reasoning loop span."""

    start_step: int
    end_step: int
    dropped_steps: int
    max_similarity: float
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_step": self.start_step,
            "end_step": self.end_step,
            "dropped_steps": self.dropped_steps,
            "max_similarity": self.max_similarity,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class CompressionResult:
    """Result of compressing repetitive loops in a reasoning trace."""

    original_chars: int
    compressed_chars: int
    compressed_ratio: float
    original_steps: int
    retained_steps: int
    loops_collapsed: int
    preserved_milestones: int
    compressed_text: str
    loops: Tuple[LoopSegment, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_chars": self.original_chars,
            "compressed_chars": self.compressed_chars,
            "compressed_ratio": self.compressed_ratio,
            "original_steps": self.original_steps,
            "retained_steps": self.retained_steps,
            "loops_collapsed": self.loops_collapsed,
            "preserved_milestones": self.preserved_milestones,
            "compressed_text": self.compressed_text,
            "loops": [lp.to_dict() for lp in self.loops],
        }


def _tokenize(text: str) -> List[str]:
    return WORD_TOKEN_RE.findall(text.lower())


def _build_shingles(text: str, shingle_size: int) -> FrozenSet[Tuple[str, ...]]:
    tokens = _tokenize(text)
    if not tokens:
        return frozenset()
    if len(tokens) <= shingle_size:
        return frozenset([tuple(tokens)])
    return frozenset(tuple(tokens[i : i + shingle_size]) for i in range(len(tokens) - shingle_size + 1))


def shingle_jaccard_similarity(text_a: str, text_b: str, shingle_size: int = 3) -> float:
    """Compute Jaccard similarity over word n-gram shingles."""
    if shingle_size < 1:
        raise TraceCompressorError("shingle_size must be >= 1.")
    sa = _build_shingles(text_a, shingle_size)
    sb = _build_shingles(text_b, shingle_size)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return round(inter / float(union), 6)


def _split_trace_steps(trace_text: str) -> List[TraceStep]:
    raw_lines = [ln.strip() for ln in trace_text.strip().splitlines() if ln.strip()]
    if len(raw_lines) == 1:
        # Split single-paragraph trace by sentence boundaries.
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", raw_lines[0]) if p.strip()]
    else:
        parts = raw_lines

    steps: List[TraceStep] = []
    for idx, part in enumerate(parts):
        is_hes = bool(HESITATION_CUE_RE.search(part))
        has_milestone_cue = bool(MILESTONE_CUE_RE.search(part))
        has_transition = bool(EQUATION_TRANSITION_RE.search(part)) and not is_hes
        is_last = idx == len(parts) - 1
        is_mile = has_milestone_cue or has_transition or is_last
        steps.append(TraceStep(index=idx, text=part, is_hesitation=is_hes, is_milestone=is_mile))
    return steps


def compress_reasoning_trace(
    trace_text: str,
    shingle_size: int = 3,
    similarity_threshold: float = 0.52,
    lookback_window: int = 6,
) -> CompressionResult:
    """Detect and compact repetitive self-doubt loops while preserving milestones."""
    if not isinstance(trace_text, str) or not trace_text.strip():
        raise TraceCompressorError("trace_text must be a non-empty string.")
    if shingle_size < 1:
        raise TraceCompressorError("shingle_size must be >= 1.")
    if not (0.05 <= similarity_threshold <= 1.0):
        raise TraceCompressorError("similarity_threshold must be in [0.05, 1.0].")
    if lookback_window < 1:
        raise TraceCompressorError("lookback_window must be >= 1.")

    steps = _split_trace_steps(trace_text)
    retained_lines: List[str] = []
    retained_history: List[str] = []
    loops: List[LoopSegment] = []

    pending_drop_start: Optional[int] = None
    pending_drop_count = 0
    pending_max_sim = 0.0
    pending_reason = ""
    preserved_milestones = 0

    def flush_loop(end_idx: int) -> None:
        nonlocal pending_drop_start, pending_drop_count, pending_max_sim, pending_reason
        if pending_drop_count > 0 and pending_drop_start is not None:
            loops.append(
                LoopSegment(
                    start_step=pending_drop_start,
                    end_step=end_idx,
                    dropped_steps=pending_drop_count,
                    max_similarity=round(pending_max_sim, 4),
                    reason=pending_reason,
                )
            )
            retained_lines.append(
                f"[loop compressed: {pending_drop_count} repeated step(s), sim={pending_max_sim:.2f}]"
            )
        pending_drop_start = None
        pending_drop_count = 0
        pending_max_sim = 0.0
        pending_reason = ""

    for step in steps:
        if step.is_milestone and not step.is_hesitation:
            flush_loop(step.index - 1)
            retained_lines.append(step.text)
            retained_history.append(step.text)
            preserved_milestones += 1
            continue

        window = retained_history[-lookback_window:]
        best_sim = 0.0
        for prev in window:
            sim = shingle_jaccard_similarity(step.text, prev, shingle_size=shingle_size)
            if sim > best_sim:
                best_sim = sim

        # Hesitation steps need a slightly lower overlap bar to qualify as redundant loops.
        effective_thresh = max(0.35, similarity_threshold - 0.12) if step.is_hesitation else similarity_threshold
        is_redundant = bool(window) and (
            best_sim >= effective_thresh or (step.is_hesitation and any(HESITATION_CUE_RE.search(p) for p in window))
        )

        if is_redundant and not (step.index == len(steps) - 1):
            if pending_drop_start is None:
                pending_drop_start = step.index
            pending_drop_count += 1
            pending_max_sim = max(pending_max_sim, best_sim)
            pending_reason = "hesitation_cycle" if step.is_hesitation else "shingle_repeat"
        else:
            flush_loop(step.index - 1)
            retained_lines.append(step.text)
            retained_history.append(step.text)
            if step.is_milestone:
                preserved_milestones += 1

    flush_loop(len(steps) - 1)
    compressed_text = "\n".join(retained_lines)
    orig_chars = len(trace_text)
    comp_chars = len(compressed_text)
    ratio = round(comp_chars / float(max(1, orig_chars)), 6)

    return CompressionResult(
        original_chars=orig_chars,
        compressed_chars=comp_chars,
        compressed_ratio=ratio,
        original_steps=len(steps),
        retained_steps=len(retained_history),
        loops_collapsed=len(loops),
        preserved_milestones=preserved_milestones,
        compressed_text=compressed_text,
        loops=tuple(loops),
    )
