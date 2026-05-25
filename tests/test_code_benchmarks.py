import json
import tempfile
import unittest
from pathlib import Path

from wanda_gemma.data.code_benchmarks import format_code_prompt, load_mbpp_rows, write_benchmark_jsonl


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

    def test_mbpp_row_includes_tests_and_solution_from_fake_dataset(self):
        import wanda_gemma.data.code_benchmarks as code_benchmarks

        original = code_benchmarks._load_first_available_dataset
        try:
            code_benchmarks._load_first_available_dataset = lambda *_args, **_kwargs: [
                {
                    "task_id": 1,
                    "text": "Write add.",
                    "code": "def add(a, b):\n    return a + b",
                    "test_list": ["assert add(1, 2) == 3"],
                }
            ]
            rows = load_mbpp_rows(limit=1)
        finally:
            code_benchmarks._load_first_available_dataset = original

        self.assertIn("assert add", rows[0]["prompt"])
        self.assertIn("def add", rows[0]["solution"])
        self.assertEqual(rows[0]["question"], "Write add.")


if __name__ == "__main__":
    unittest.main()
