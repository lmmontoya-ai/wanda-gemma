# Wanda-Gemma Experiment Summary

Date: 2026-05-26

## Summary

This repo now implements a Gemma-family version of Wanda pruning plus a fixed-mask projected-gradient recovery experiment. The pruning rule follows Sun et al., "A Simple and Effective Pruning Approach for Large Language Models" (arXiv:2306.11695): for each linear weight, compute saliency as

```text
score_ij = abs(W_ij) * ||X_:j||_2
```

and prune the lowest-scoring weights per output row. The Gemma refactor keeps this mathematical rule unchanged; the changes are in model loading, Gemma module selection, activation collection, and CLI plumbing.

The extra part beyond the Wanda paper is fixed-mask PGD recovery. After pruning, pruned weights are clamped to zero, their gradients are masked, optimizer state is masked, and every run records mask-violation checks. This tests whether the remaining sparse support can recover code performance under a hard sparsity constraint.

## What Was Built

- Gemma-compatible prunable module enumeration for language-model transformer linears.
- WANDA score and per-output-row mask construction.
- Magnitude and random mask baselines in the same mask format.
- Fixed-mask PGD with gradient masking, parameter projection, optimizer-state masking, and non-finite update aborts.
- MBPP code-only evaluation with unit-test pass@1.
- Streaming code evaluation output for long MBPP-500 runs.
- Tiny/local smoke tests and real Gemma smoke paths.
- OOD materials-science generation, rubric scoring, and plain supervised OOD PGD adaptation support.

## Verification

Local tests on the final code state:

```text
PYTHONPATH=src python -m unittest discover -s tests
29 tests passed, 12 skipped
```

Remote GPU test suite on the final streaming-eval code:

```text
python -m pytest
29 passed
```

Real model smoke:

- `google/gemma-3-12b-it` loaded successfully as `Gemma3ForConditionalGeneration` with `GemmaTokenizerFast`.
- After fixing module selection to skip the vision tower, language-model prunable linears enumerated cleanly: `336` language modules, `0` vision modules.
- Smoke artifact: `outputs/real_smoke_2026-05-25/tmp/wanda_gemma3_12b_enum_after_fix.log`.

## MBPP-500 Frontier

Model: `google/gemma-3-1b-it`

Evaluation: MBPP-500 code-only prompts, unit-test pass@1.

Dense baseline: `0.422` pass@1.

Target: sparse pass@1 must be at least `95%` of dense, i.e. at least `0.4009`.

| Sparsity | Sparse pass@1 | Retention | Meets target | Mask violations |
| ---: | ---: | ---: | :---: | ---: |
| 20.0% | 0.432 | 1.0237 | yes | 0 |
| 22.5% | 0.406 | 0.9621 | yes | 0 |
| 23.125% | 0.400 | 0.9479 | no | 0 |
| 23.75% | 0.382 | 0.9052 | no | 0 |
| 25.0% | 0.384 | 0.9100 | no | 0 |
| 30.0% | 0.322 | 0.7630 | no | 0 |

Current best verified sparsity is `22.5%`. The frontier is bracketed between `22.5%` and `23.125%`; the `23.125%` run missed the target narrowly, by roughly one MBPP-500 pass.

Key artifacts:

- `outputs/mbpp500_s020_2026-05-26`
- `outputs/mbpp500_s0225_2026-05-26`
- `outputs/mbpp500_s023125_2026-05-26`
- `outputs/mbpp500_s02375_2026-05-26`
- `outputs/mbpp500_s025_2026-05-26`
- `outputs/mbpp500_s030_2026-05-26`

## OOD Probe

OOD domain: materials science.

We compared dense, code-pruned sparse, sparse plus 1-example OOD PGD, and sparse plus stronger 3-example OOD PGD. The current tiny rubric-scored probe did not show an OOD improvement signal:

| Condition | Normalized OOD score |
| --- | ---: |
| Dense | 0.667 |
| Sparse code model | 0.667 |
| Sparse + OOD PGD | 0.667 |
| Sparse + 3-example OOD PGD | 0.667 |

Key artifact: `outputs/rescored_ood_2026-05-25`.

Interpretation should be modest: this is a tiny first OOD probe with three held-out questions and a concept rubric, not a broad OOD benchmark. It is enough to say we tried the requested single-domain OOD elicitation path and did not observe improvement in this small setup.

## Current State

- Branch: `codex/validated-scaffold-real-smoke`.
- Validated scaffold and later evaluator improvements are committed.
- Output artifacts are intentionally ignored by git and stored under `outputs/`.
- No GPU instances should be left running after the frontier run.

## Remaining Caveats

- The frontier is measured on `google/gemma-3-1b-it`, not the 12B model. The 12B model was smoke-tested for loading and module enumeration.
- The MBPP-500 sample gives a useful estimate, but pass@1 has sampling noise. The practical frontier should be reported as approximately `22.5%`, bracketed by `22.5%` pass and `23.125%` fail.
- OOD conclusions are preliminary because the probe is intentionally tiny.
