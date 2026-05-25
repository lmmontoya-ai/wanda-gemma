import json
import tempfile
import unittest
from pathlib import Path

from wanda_gemma.data.code_benchmarks import format_code_prompt, write_benchmark_jsonl


class CodeBenchmarkTests(unittest.TestCase):
    def test_format_code_prompt_requests_code_only(self):
        prompt = format_code_prompt("Return x + 1.", prompt_style="code_only")
        self.assertIn("Return only Python code", prompt)
        self.assertIn("Return x + 1.", prompt)

    def test_write_benchmark_jsonl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "rows.jsonl"
            write_benchmark_jsonl([{"prompt": "p", "tests": "assert True"}], path)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(rows, [{"prompt": "p", "tests": "assert True"}])


if __name__ == "__main__":
    unittest.main()
