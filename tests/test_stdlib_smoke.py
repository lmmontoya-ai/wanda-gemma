import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from wanda_gemma.adapters.gemma import GemmaAdapter
from wanda_gemma.evaluation.code_eval import extract_code, pass_at_1, run_python_unit_test
from wanda_gemma.evaluation.ood_eval import concept_rubric_score, keyword_rubric_score


class StdlibSmokeTests(unittest.TestCase):
    def test_package_imports_without_ml_dependencies(self):
        import wanda_gemma

        self.assertTrue(wanda_gemma.__version__)

    def test_gemma_adapter_name_filter_without_torch(self):
        class FakeWeight:
            ndim = 2

        class Linear:
            weight = FakeWeight()

        adapter = GemmaAdapter()
        self.assertTrue(adapter.should_prune("model.layers.0.self_attn.q_proj", Linear()))
        self.assertFalse(adapter.should_prune("model.embed_tokens", Linear()))
        self.assertFalse(adapter.should_prune("model.layers.0.input_layernorm", Linear()))

    def test_local_code_eval_runner(self):
        generation = "```python\ndef add(a, b):\n    return a + b\n```"
        tests = "assert add(2, 3) == 5"
        result = run_python_unit_test(extract_code(generation), tests, timeout_s=2.0)
        self.assertTrue(result.passed)
        self.assertEqual(pass_at_1([result]), 1.0)

    def test_extract_code_strips_unmatched_fences(self):
        generation = "def add(a, b):\n    return a + b\n```"
        self.assertEqual(extract_code(generation), "def add(a, b):\n    return a + b")

    def test_eval_code_has_chat_template_flag(self):
        from wanda_gemma.cli.eval_code import build_parser

        args = build_parser().parse_args(
            ["--generations_jsonl", "x.jsonl", "--output_dir", "out", "--use_chat_template"]
        )
        self.assertTrue(args.use_chat_template)

    def test_eval_code_streams_results_for_existing_generations(self):
        from wanda_gemma.cli.eval_code import main

        with tempfile.TemporaryDirectory() as tmpdir:
            generations_path = Path(tmpdir) / "generations_input.jsonl"
            generations_path.write_text(
                json.dumps(
                    {
                        "generation": "def add(a, b):\n    return a + b",
                        "tests": "assert add(2, 3) == 5",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with redirect_stdout(StringIO()) as stdout:
                main(
                    [
                        "--generations_jsonl",
                        str(generations_path),
                        "--output_dir",
                        tmpdir,
                        "--progress_every",
                        "1",
                    ]
                )

            self.assertIn("evaluated 1/1", stdout.getvalue())
            eval_rows = (Path(tmpdir) / "eval_results.jsonl").read_text().splitlines()
            self.assertEqual(len(eval_rows), 1)
            self.assertTrue(json.loads(eval_rows[0])["passed"])
            summary = json.loads((Path(tmpdir) / "summary.json").read_text())
            self.assertEqual(summary["pass_at_1"], 1.0)

    def test_train_pgd_accepts_plain_example_format(self):
        from wanda_gemma.cli.train_pgd import build_parser

        args = build_parser().parse_args(
            [
                "--model_id",
                "model",
                "--mask_path",
                "mask.pt",
                "--train_jsonl",
                "rows.jsonl",
                "--example_format",
                "plain",
                "--output_dir",
                "out",
            ]
        )
        self.assertEqual(args.example_format, "plain")

    def test_keyword_rubric_has_partial_and_correct_range(self):
        score = keyword_rubric_score(
            "Carbon impedes dislocation motion in iron.",
            "Carbon atoms impede dislocation motion in the iron lattice.",
        )
        self.assertIn(score, {1, 2})

    def test_concept_rubric_accepts_materials_paraphrase(self):
        rubric = [
            {"name": "hardening mechanism", "any": ["dislocation", "cementite", "iron carbide"]},
            {"name": "hardness", "any": ["hard", "hardness", "rigid"]},
        ]

        score, matched = concept_rubric_score(
            "Adding carbon creates iron carbide (cementite), which increases hardness.",
            rubric,
        )

        self.assertEqual(score, 2)
        self.assertEqual(matched, ["hardening mechanism", "hardness"])

    def test_concept_rubric_rejects_band_gap_thermal_stability_answer(self):
        rubric = [
            {"name": "electronic transport", "any": ["insulator", "insulating", "semiconductor"]},
        ]

        score, matched = concept_rubric_score("High band gap implies thermal stability.", rubric)

        self.assertEqual(score, 0)
        self.assertEqual(matched, [])

    def test_eval_ood_scores_answers_and_writes_supervised_rows(self):
        from wanda_gemma.cli.eval_ood import main

        with tempfile.TemporaryDirectory() as tmpdir:
            answers_path = Path(tmpdir) / "answers.jsonl"
            answers_path.write_text(
                json.dumps({"answer": "Carbon atoms impede dislocation motion in iron."}) + "\n",
                encoding="utf-8",
            )
            with redirect_stdout(StringIO()):
                main(
                    [
                        "--answers_jsonl",
                        str(answers_path),
                        "--num_eval_examples",
                        "1",
                        "--output_dir",
                        tmpdir,
                    ]
                )
            summary = json.loads((Path(tmpdir) / "summary.json").read_text())
            self.assertEqual(summary["num_eval_examples"], 1)
            self.assertIn("mean_score_normalized", summary)
            ood_rows = (Path(tmpdir) / "ood_examples.jsonl").read_text().splitlines()
            self.assertEqual(len(ood_rows), 1)
            self.assertIn("prompt", json.loads(ood_rows[0]))

    def test_sweep_script_writes_plan(self):
        from wanda_gemma.cli.sweep_sparsity import main

        with tempfile.TemporaryDirectory() as tmpdir:
            with redirect_stdout(StringIO()):
                main(
                    [
                        "--model_id",
                        "google/gemma-2-2b",
                        "--eval_jsonl",
                        "eval.jsonl",
                        "--sparsities",
                        "0.04",
                        "0.1",
                        "--lrs",
                        "1e-6",
                        "3e-6",
                        "--use_chat_template",
                        "--output_dir",
                        tmpdir,
                    ]
                )
            plan = json.loads((Path(tmpdir) / "sweep_plan.json").read_text())
            self.assertIn("dense_command", plan)
            self.assertIn("--use_chat_template", plan["dense_command"])
            self.assertEqual([row["sparsity"] for row in plan["runs"]], [0.04, 0.1])
            self.assertEqual([row["lr"] for row in plan["runs"][0]["pgd_runs"]], [1e-6, 3e-6])
            summary = json.loads((Path(tmpdir) / "sweep_summary.json").read_text())
            self.assertIsNone(summary["best_feasible"])


if __name__ == "__main__":
    unittest.main()
