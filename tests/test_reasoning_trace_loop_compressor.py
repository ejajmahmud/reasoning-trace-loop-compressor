import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from reasoning_trace_loop_compressor import (
    TraceCompressorError,
    compress_reasoning_trace,
    shingle_jaccard_similarity,
)
from reasoning_trace_loop_compressor.cli import main


class TestReasoningTraceLoopCompressor(unittest.TestCase):
    def test_shingle_jaccard_similarity_bounds(self):
        self.assertEqual(shingle_jaccard_similarity("a b c d", "a b c d", shingle_size=2), 1.0)
        self.assertEqual(shingle_jaccard_similarity("alpha beta gamma", "one two three", shingle_size=2), 0.0)
        sim = shingle_jaccard_similarity("wait let me check 6 times 7", "hold on let me check 6 times 7", shingle_size=3)
        self.assertGreater(sim, 0.4)

    def test_compresses_hesitation_loops_and_keeps_milestones(self):
        trace = (
            "Step 1: Compute 8 * 9 = 72.\n"
            "Wait, let me re-verify 8 * 9 = 72.\n"
            "Hold on, let me check again 8 * 9 = 72.\n"
            "Actually, wait, let me double-check 8 * 9 = 72.\n"
            "Step 2: Add 8 -> 72 + 8 = 80.\n"
            "Therefore, final answer: 80."
        )
        res = compress_reasoning_trace(trace)
        self.assertGreaterEqual(res.loops_collapsed, 1)
        self.assertLess(res.retained_steps, res.original_steps)
        self.assertIn("Step 1: Compute 8 * 9 = 72.", res.compressed_text)
        self.assertIn("Step 2: Add 8 -> 72 + 8 = 80.", res.compressed_text)
        self.assertIn("Therefore, final answer: 80.", res.compressed_text)
        self.assertIn("[loop compressed:", res.compressed_text)

    def test_single_paragraph_sentence_splitting(self):
        trace = (
            "First compute 2 + 2 = 4. "
            "Wait let me verify 2 + 2 = 4. "
            "Wait let me verify 2 + 2 = 4. "
            "Final answer: 4."
        )
        res = compress_reasoning_trace(trace, shingle_size=2, similarity_threshold=0.5)
        self.assertGreaterEqual(res.loops_collapsed, 1)
        self.assertIn("Final answer: 4.", res.compressed_text)

    def test_preserves_distinct_reasoning_without_false_compression(self):
        trace = (
            "Step 1: Parse the matrix dimensions as 3x3.\n"
            "Step 2: Compute determinant via cofactor expansion.\n"
            "Step 3: Multiply diagonal minors and sum terms.\n"
            "Final answer: 19."
        )
        res = compress_reasoning_trace(trace)
        self.assertEqual(res.loops_collapsed, 0)
        self.assertEqual(res.retained_steps, 4)

    def test_invalid_inputs_raise_error(self):
        with self.assertRaises(TraceCompressorError):
            compress_reasoning_trace("   ")
        with self.assertRaises(TraceCompressorError):
            compress_reasoning_trace("ok", similarity_threshold=1.5)
        with self.assertRaises(TraceCompressorError):
            shingle_jaccard_similarity("a", "b", shingle_size=0)

    def test_cli_demo_and_input(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertGreaterEqual(out["loops_collapsed"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "trace.json"
            p.write_text(json.dumps({"trace_text": "Step 1: x=1.\nFinal answer: 1."}), encoding="utf-8")
            out2 = io.StringIO()
            with redirect_stdout(out2):
                rc2 = main(["--input", str(p), "--json"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(out2.getvalue())["retained_steps"], 2)


if __name__ == "__main__":
    unittest.main()
