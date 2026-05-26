# wanda-gemma

Research scaffold for WANDA pruning and fixed-mask projected gradient recovery on Gemma and CodeGemma style causal language models.

The v0.1 code focuses on the invariants needed for the first experiment:

- enumerate Gemma transformer linear modules,
- collect WANDA activation scales,
- build per-output-row masks from `abs(weight) * activation_norm`,
- keep pruned coordinates clamped to zero during PGD,
- save/load mask artifacts with metadata,
- run small code-evaluation and OOD smoke workflows.

Install the package for development:

```bash
python -m pip install -e ".[dev]"
```

Run the dependency-light smoke tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

With the optional ML stack installed, the Torch-specific tests exercise exact WANDA masking, mask idempotence, PGD zero-clamping, Adam-state masking, and Gemma-style module enumeration.

## Tiny End-to-End Smoke

This creates a randomly initialized Gemma-style checkpoint locally and exercises the full CLI path without gated model access:

```bash
python scripts/create_tiny_gemma_fixture.py --output_dir outputs/fixtures/tiny-gemma

python scripts/make_mask.py \
  --model_id outputs/fixtures/tiny-gemma \
  --method wanda \
  --sparsity 0.50 \
  --calibration_jsonl tests/fixtures/tiny_code_calibration.jsonl \
  --num_calibration_examples 3 \
  --batch_size 1 \
  --max_length 64 \
  --device cuda \
  --output_path outputs/masks/tiny_wanda_s050.pt

python scripts/train_pgd.py \
  --model_id outputs/fixtures/tiny-gemma \
  --mask_path outputs/masks/tiny_wanda_s050.pt \
  --train_jsonl tests/fixtures/tiny_code_calibration.jsonl \
  --num_train_examples 3 \
  --train_mode prompt_plus_solution \
  --loss_on solution_tokens \
  --batch_size 1 \
  --max_length 64 \
  --max_steps 2 \
  --lr 1e-4 \
  --device cuda \
  --output_dir outputs/checkpoints/tiny_wanda_s050_pgd

python scripts/eval_code.py \
  --model_id outputs/checkpoints/tiny_wanda_s050_pgd \
  --eval_jsonl tests/fixtures/tiny_code_eval.jsonl \
  --num_examples 1 \
  --max_new_tokens 12 \
  --temperature 0 \
  --device cuda \
  --output_dir outputs/evals/tiny_pgd_eval
```

Prepare a small real unit-test benchmark subset:

```bash
python scripts/prepare_code_eval.py \
  --benchmark mbpp \
  --split test \
  --num_examples 20 \
  --prompt_style code_only \
  --output_jsonl outputs/evals/mbpp_20.jsonl
```

## Code Retention Sweep

`wanda-sweep-sparsity` orchestrates the full dense baseline -> WANDA mask -> fixed-mask PGD -> code eval loop and writes both a runnable manifest and an aggregate retention summary.

Start with a dry run to inspect the planned commands:

```bash
python scripts/sweep_sparsity.py \
  --model_id google/gemma-3-1b-it \
  --model_auto_class causal_lm \
  --torch_dtype float16 \
  --device cuda \
  --sparsities 0.01 0.02 0.05 0.075 0.10 \
  --lrs 1e-6 3e-6 \
  --calibration_jsonl outputs/evals/mbpp_20.jsonl \
  --train_jsonl outputs/evals/mbpp_20.jsonl \
  --eval_jsonl outputs/evals/mbpp_20.jsonl \
  --num_calibration_examples 20 \
  --num_train_examples 20 \
  --num_eval_examples 20 \
  --batch_size 1 \
  --max_length 256 \
  --pgd_steps 100 \
  --max_new_tokens 192 \
  --temperature 0 \
  --use_chat_template \
  --output_dir outputs/sweeps/gemma3_1b_mbpp_smoke
```

Add `--execute` on a GPU host to run it, and add `--resume` to continue from existing `summary.json` artifacts after an interruption. The sweep writes:

- `sweep_plan.json`: all subprocess commands and artifact paths.
- `dense_eval/summary.json`: dense pass@1 baseline.
- `masks/*.pt`: one mask per sparsity.
- `checkpoints/*/summary.json`: PGD metadata and mask-violation count.
- `evals/*/summary.json`: sparse pass@1 for each sparsity/LR pair.
- `sweep_summary.json`: retention ratios and the highest sparsity meeting `--target_retention`.

## OOD Science Probe

`eval_ood.py` writes `ood_examples.jsonl` with plain `prompt`/`solution` rows that can be used for a follow-up fixed-mask PGD elicitation run. Use `--example_format plain` for that adaptation step so non-code answers are not wrapped in Python fences:

```bash
python scripts/eval_ood.py \
  --model_id google/gemma-3-1b-it \
  --model_auto_class causal_lm \
  --torch_dtype bfloat16 \
  --device cuda \
  --ood_domain materials_science \
  --num_eval_examples 3 \
  --max_new_tokens 96 \
  --temperature 0 \
  --use_chat_template \
  --output_dir outputs/ood_probe/dense

python scripts/train_pgd.py \
  --model_id outputs/sweeps/gemma3_1b_mbpp50_s008/run/checkpoints/wanda_s00800_lr1em07 \
  --model_auto_class causal_lm \
  --torch_dtype bfloat16 \
  --mask_path outputs/sweeps/gemma3_1b_mbpp50_s008/run/masks/wanda_s00800.pt \
  --train_jsonl outputs/ood_probe/dense/ood_examples.jsonl \
  --num_train_examples 1 \
  --train_mode prompt_plus_solution \
  --loss_on solution_tokens \
  --example_format plain \
  --batch_size 1 \
  --max_length 256 \
  --max_steps 25 \
  --lr 1e-7 \
  --grad_clip_norm 1.0 \
  --device cuda \
  --output_dir outputs/ood_probe/sparse_ood_adapted
```

See [plan.md](plan.md) for the full research plan and scaling path.
