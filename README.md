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

See [plan.md](plan.md) for the full research plan and scaling path.
