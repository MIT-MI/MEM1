import io
import json
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "Mem1" / "inference" / "eval.py"


def trajectory(answer):
    match = int(answer == "yes")
    return {
        "q": "Ready?",
        "r0": f"<answer>{answer}</answer>",
        "Golden_answer": ["yes"],
        "Exact_match": match,
        "Model_estimated_match": match,
        "memories": [],
    }


def evaluate(*rows):
    # Count words so this CLI test doesn't download a tokenizer.
    tokenizer = SimpleNamespace(encoding_for_model=lambda _: SimpleNamespace(encode=str.split))
    output = io.StringIO()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "trajectories.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with patch.dict(sys.modules, {"tiktoken": tokenizer}), redirect_stdout(output):
            with patch.object(sys, "argv", [str(SCRIPT), "--trajectory_jsonl_path", str(path)]):
                runpy.run_path(str(SCRIPT), run_name="__main__")
    return dict(line.split(": ", 1) for line in output.getvalue().splitlines())


class EvalTest(unittest.TestCase):
    def test_no_matches(self):
        result = evaluate(trajectory("no"))
        self.assertEqual(result["EM"], "0.0")
        self.assertEqual(result["Peak Token Compression"], "N/A")
        self.assertEqual(result["Peak Token Non-Compression"], "N/A")
        self.assertEqual(result["Dependency Non-Compression"], "0.0")

    def test_only_matches_contribute_to_peak(self):
        row = trajectory("yes")
        self.assertEqual(evaluate(row)["Peak Token Compression"], "1.0")
        row["memories"] = ["one", "two words"]
        result = evaluate(row, trajectory("no"))
        self.assertEqual(result["EM"], "0.5")
        self.assertEqual(result["Peak Token Compression"], "3.0")
        self.assertEqual(result["Peak Token Non-Compression"], "3.0")

    def test_empty_file(self):
        result = evaluate()
        self.assertEqual(len(result), 8)
        self.assertEqual(set(result.values()), {"N/A"})
