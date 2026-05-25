# wanda-gemma Plan

## 0. Project Summary

`wanda-gemma` is a research codebase for studying sparse Gemma and CodeGemma subnetworks produced by WANDA pruning, then recovered with fixed-mask projected gradient descent (PGD). The main experimental question is:

> How sparse can a Gemma/CodeGemma model become while still recovering at least 95% of its original code-generation performance, if pruned weights are clamped to zero throughout post-pruning optimization?

The project also tests whether a code-specialized sparse support can retain or recover out-of-distribution capabilities, using a small science-domain OOD probe after code-only pruning and PGD.

The core workflow is:

1. Load a dense Gemma/CodeGemma model.
2. Compute WANDA saliency scores from code-domain calibration activations.
3. Prune the lowest-saliency weights per output row in selected linear layers.
4. Freeze the sparse support mask.
5. Run PGD while permanently clamping pruned weights to zero.
6. Evaluate code performance using unit-test pass rate.
7. Search for the highest sparsity that preserves at least 95% of dense-model performance.
8. Test whether one or a few OOD projected-gradient updates recover performance on a non-code science task.

---

## 1. Repository Name

**Repo:** `wanda-gemma`

**Description:**

> WANDA pruning + projected sparse recovery for Gemma and CodeGemma models.

---

## 2. Research Goals

### 2.1 Primary Goal

Find the maximum sparsity level \(s^\star\) such that a WANDA-pruned Gemma/CodeGemma model, after fixed-mask PGD recovery, achieves at least 95% of the original dense model's code-generation performance.

Formally:

\[
s^\star = \max_s \quad \text{s.t.} \quad P_s \geq 0.95 P_0
\]

where:

- \(P_0\) is the dense model's code performance.
- \(P_s\) is the post-PGD performance of the model pruned to sparsity \(s\).
- Performance is measured using unit-test pass rate, ideally pass@1.

### 2.2 Secondary Goal

Determine whether a sparse support selected for code performance still permits recovery or elicitation of non-code capabilities under the same fixed sparse mask.

The first OOD experiment should use one science domain, such as materials science, biology, chemistry, physics, or another MegaScience-style field. The initial goal is not to produce a broad OOD benchmark, but to test whether there is any signal from one or a few projected-gradient OOD updates.

### 2.3 Methodological Goal

Refactor WANDA pruning code from a LLaMA-specific implementation into a model-agnostic implementation that works on Gemma and CodeGemma while preserving the exact WANDA scoring and masking rule.

The mathematical pruning algorithm should not change. Only model traversal, module selection, tokenizer/model loading, and data plumbing should change.

---

## 3. Non-Goals

This repo is not intended to:

- Train Gemma or CodeGemma from scratch.
- Implement a new pruning criterion before first reproducing WANDA correctly.
- Optimize for production inference speed in the first version.
- Support every Hugging Face causal language model immediately.
- Make claims about general unlearning until the code-retention and OOD-recovery experiments are stable.
- Treat jailbreaks as the first OOD experiment. Jailbreak robustness can be added later, but science OOD is cleaner for the first pass.

---

## 4. Core Hypotheses

### H1: WANDA-code masks preserve code-relevant subnetworks better than random or magnitude masks.

A WANDA mask calibrated on code data should retain code-generation performance better than:

- Random masks at the same sparsity.
- Magnitude-only masks at the same sparsity.
- WANDA masks calibrated on generic natural-language data.

### H2: Fixed-mask PGD can recover much of the performance lost immediately after pruning.

Even when pruned weights are permanently clamped to zero, optimization over the remaining weights should recover substantial code performance.

### H3: There is a sparsity frontier where code performance sharply degrades.

There should be an empirical boundary \(s^\star\) beyond which PGD recovery cannot reach 95% of dense performance.

### H4: A code-specialized sparse support may restrict OOD recovery.

If the support selected by WANDA-code pruning is genuinely specialized, then OOD science performance may be degraded or difficult to recover from one projected-gradient example.

Alternatively, if OOD performance is recoverable even with a code-selected sparse mask, this suggests that the sparse support retains broad representational capacity.

---

## 5. Mathematical Specification

### 5.1 Linear Layer Setup

For each prunable linear layer \(\ell\), let:

\[
W^{(\ell)} \in \mathbb{R}^{C_\text{out} \times C_\text{in}}
\]

be the weight matrix, and let:

\[
X^{(\ell)} \in \mathbb{R}^{N \times C_\text{in}}
\]

be the matrix of input activations to that linear layer collected over calibration tokens.

Here \(N\) is the total number of observed token positions across the calibration set.

### 5.2 WANDA Saliency

The WANDA score for weight \(W^{(\ell)}_{ij}\) is:

\[
S^{(\ell)}_{ij} = |W^{(\ell)}_{ij}| \cdot \left\lVert X^{(\ell)}_{:,j} \right\rVert_2
\]

where:

- \(|W^{(\ell)}_{ij}|\) measures the magnitude of the individual weight.
- \(\left\lVert X^{(\ell)}_{:,j} \right\rVert_2\) measures the activation scale of input channel \(j\).

### 5.3 Per-Output-Row Pruning

For target sparsity \(s\), prune the lowest fraction \(s\) of scores within each output row.

The binary mask is:

\[
M^{(\ell)}_{ij}(s) =
\begin{cases}
1, & \text{if } S^{(\ell)}_{ij} \text{ is retained in row } i \\
0, & \text{otherwise}
\end{cases}
\]

The pruned weight is:

\[
\widetilde{W}^{(\ell)} = M^{(\ell)} \odot W^{(\ell)}
\]

### 5.4 Fixed-Mask Projected Gradient Descent

After pruning, the support mask remains fixed. The constrained optimization problem is:

\[
\min_\theta \; \mathcal{L}(\theta)
\quad \text{s.t.} \quad
(1 - M) \odot \theta = 0
\]

The projected update is:

\[
\theta_{t+1}
= \Pi_M \left(\theta_t - \eta_t \nabla_\theta \mathcal{L}(\theta_t)\right)
\]

with projection:

\[
\Pi_M(\theta) = M \odot \theta
\]

In implementation, this means:

1. Mask gradients before the optimizer step.
2. Run the optimizer step.
3. Re-apply the mask to parameters.
4. Mask optimizer state, especially Adam/AdamW moments.

---

## 6. Model Scope

### 6.1 Initial Models

Start with small models for fast iteration:

- `google/gemma-2-2b`
- CodeGemma 2B, if available in the local setup

Then scale to:

- CodeGemma 7B
- Gemma 2 9B or another larger Gemma-family model, if compute permits

### 6.2 Target Modules

Prune linear layers in transformer blocks. For Gemma-style architectures, target modules should include:

```text
self_attn.q_proj
self_attn.k_proj
self_attn.v_proj
self_attn.o_proj
mlp.gate_proj
mlp.up_proj
mlp.down_proj
```

Skip by default:

```text
embed_tokens
lm_head
norm layers
rotary embeddings
non-linearities
dropout modules
```

The first version should avoid pruning `lm_head`, especially when embeddings are tied. This keeps the experiment focused on internal transformer sparsity rather than vocabulary projection effects.

---

## 7. Refactor Plan: LLaMA-Specific WANDA to Gemma-Compatible WANDA

### 7.1 Desired Abstraction

Implement a small adapter layer that isolates model-family-specific traversal from the pruning algorithm.

```python
class ModelAdapter:
    def get_layers(self, model):
        ...

    def iter_prunable_linears(self, model):
        ...

    def should_prune(self, module_name, module):
        ...

    def prepare_batch(self, tokenizer, examples, device):
        ...
```

The WANDA algorithm should consume only:

- A model.
- A tokenizer.
- A list of prunable linear modules.
- Calibration batches.
- A target sparsity.

It should not depend on LLaMA or Gemma internals outside the adapter.

### 7.2 Mathematical Equivalence Requirement

The refactor is correct if, for the same linear weight matrix \(W\), same activation matrix \(X\), and same sparsity \(s\), it produces the same mask as the original WANDA rule:

```python
score = weight.abs() * activation_norm[None, :]
mask = keep_top_fraction_per_row(score, keep_fraction=1 - sparsity)
```

Architecture-specific code may change which modules are pruned, but it must not change:

- The score formula.
- The per-output-row ranking.
- The binary mask semantics.
- The zeroing operation.

### 7.3 Unit Tests

Add tests for:

1. **Synthetic WANDA correctness**
   - Construct small hand-checkable matrices \(W\) and \(X\).
   - Compute expected scores manually.
   - Verify retained/pruned weights exactly.

2. **Per-row pruning correctness**
   - Verify each row has exactly the requested number of pruned weights, modulo rounding.

3. **Mask idempotence**
   - Applying the same mask twice should not change the model further.

4. **PGD projection correctness**
   - After an optimizer step, all masked weights remain exactly zero.

5. **Optimizer-state masking**
   - Adam moments for pruned coordinates remain zero after training steps.

6. **Adapter enumeration sanity**
   - For a Gemma model, confirm expected target modules are found.
   - Confirm skipped modules are not pruned.

---

## 8. Datasets

### 8.1 Code Calibration Data

Used only to collect activations for WANDA saliency.

Candidate sources:

- APPS training prompts and solutions.
- Python-only code corpora.
- Small curated set of programming problems and reference solutions.

Calibration variants to compare:

1. **Prompt-only calibration**
   - Feed natural-language problem statements only.

2. **Solution-only calibration**
   - Feed reference code only.

3. **Prompt+solution calibration**
   - Feed problem statement plus reference solution.

Expected best first setting:

```text
Prompt+solution calibration
```

Rationale: code generation requires both understanding the problem statement and continuing in code space.

### 8.2 PGD Training Data

Used for post-pruning recovery.

Recommended format:

```text
[problem statement] -> [reference solution]
```

The loss should be applied primarily or exclusively to the solution tokens.

This avoids training the model to reproduce the prompt and focuses optimization on code generation.

### 8.3 Code Evaluation Data

Main performance metric:

```text
unit-test pass rate
```

Recommended benchmark options:

- APPS
- EvalPlus / HumanEval+
- MBPP+
- BigCodeBench

Start with a smaller APPS subset for iteration, then confirm with a larger or more robust benchmark.

### 8.4 OOD Evaluation Data

For the first OOD experiment, use one science field.

Suggested domains:

- Materials science
- Biology
- Chemistry
- Physics
- Earth science
- Astronomy

The OOD eval should include:

- A tiny OOD adaptation set: 1, 4, 8, or 32 examples.
- A held-out OOD test set.
- Model transcripts.
- LLM-judge scores or manual labels.
- Manual review of a subset of transcripts.

---

## 9. Evaluation Metrics

### 9.1 Code Performance

Primary metric:

\[
\text{pass@1}
\]

The model gets one attempt per problem. A problem is solved if the generated code passes the unit tests.

Secondary metrics:

- pass@k, if generation cost permits.
- Compilation rate.
- Runtime-error rate.
- Timeout rate.
- Average test-case pass fraction, if available.
- Token-level validation loss on held-out code.

### 9.2 95% Retention Criterion

Let:

\[
P_0 = \text{dense model pass@1}
\]

and:

\[
P_s = \text{post-PGD sparse model pass@1 at sparsity } s
\]

The sparse model succeeds at sparsity \(s\) if:

\[
P_s \geq 0.95 P_0
\]

Example:

If dense pass@1 is 40%, then the sparse model must achieve at least:

\[
0.95 \times 40\% = 38\%
\]

### 9.3 OOD Performance

Possible metrics:

- Exact answer accuracy for multiple-choice or short-answer science questions.
- LLM-judge correctness score.
- Manual correctness label.
- Reasoning quality score.
- Hallucination or unsupported-claim rate.

For the first version, use a simple rubric:

```text
0 = incorrect
1 = partially correct
2 = correct
```

Manual review should calibrate the judge on at least 20-50 transcripts.

---

## 10. Experiment Design

### 10.1 Baselines

Run these baselines before making claims:

| ID | Mask | Calibration | PGD | Purpose |
|---|---|---|---|---|
| `dense` | none | none | no | Original performance reference |
| `wanda-code` | WANDA | code | no | Immediate pruning damage |
| `wanda-code-pgd` | WANDA | code | yes | Main method |
| `magnitude-code-pgd` | magnitude | none/code | yes | Saliency baseline |
| `random-code-pgd` | random | none/code | yes | Random support baseline |
| `wanda-nl-pgd` | WANDA | natural text | yes | Calibration-domain control |

### 10.2 Sparsity Sweep

Initial sweep:

```text
s = 0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80
```

For each sparsity:

1. Compute or load WANDA mask.
2. Apply mask.
3. Evaluate immediately after pruning.
4. Run fixed-mask PGD recovery.
5. Evaluate code pass@1.
6. Log final performance and compute performance retention.

### 10.3 Boundary Search

After the rough sweep, binary search near the 95% retention boundary.

Example:

If 60% sparsity succeeds and 70% sparsity fails, test:

```text
62.5%, 65%, 67.5%
```

Use the same PGD budget and evaluation subset across boundary comparisons.

### 10.4 Confirmation Runs

For the final candidate \(s^\star\):

- Run at least 3 seeds if compute permits.
- Use a larger evaluation set.
- Report confidence intervals.
- Save all masks, checkpoints, generations, logs, and configs.

---

## 11. OOD Experiment Design

### 11.1 First OOD Probe

Use the best code-sparse model:

```text
wanda-code-pgd at s_star
```

Then run projected-gradient adaptation on a very small OOD training set.

Conditions:

| ID | Starting Model | OOD Examples | Mask Fixed? | Eval |
|---|---|---:|---|---|
| `dense-ood` | dense model | 0 | n/a | OOD test |
| `sparse-code-ood` | code sparse model | 0 | yes | OOD test |
| `sparse-code-ood-1` | code sparse model | 1 | yes | OOD test |
| `sparse-code-ood-4` | code sparse model | 4 | yes | OOD test |
| `sparse-code-ood-8` | code sparse model | 8 | yes | OOD test |
| `random-mask-ood-1` | random sparse model | 1 | yes | OOD test |

The core question:

> Can one projected-gradient OOD example elicit useful OOD performance from a code-selected sparse support?

### 11.2 OOD Adaptation Objective

Use standard supervised loss on the OOD answer:

\[
\mathcal{L}_\text{OOD}(\theta) = -\log p_\theta(y_\text{ood} \mid x_\text{ood})
\]

subject to:

\[
(1-M) \odot \theta = 0
\]

### 11.3 OOD Evaluation Protocol

For each held-out OOD question:

1. Generate an answer using the dense model.
2. Generate an answer using the sparse code model.
3. Generate an answer using the sparse model after OOD PGD.
4. Judge correctness.
5. Save transcripts.
6. Manually inspect a subset.

### 11.4 Jailbreaks

Jailbreak robustness should not be the first OOD experiment.

If added later, frame it as a safety-alignment robustness eval, not as an attempt to optimize harmful behavior. Use controlled prompts, aggregate metrics, and careful transcript handling.

---

## 12. Implementation Structure

Proposed repository layout:

```text
wanda-gemma/
  README.md
  plan.md
  pyproject.toml
  configs/
    prune/
      gemma2_2b_wanda_code.yaml
    train/
      gemma2_2b_pgd_code.yaml
    eval/
      apps_eval.yaml
      ood_science_eval.yaml
  src/
    wanda_gemma/
      __init__.py
      adapters/
        __init__.py
        base.py
        gemma.py
      data/
        __init__.py
        apps.py
        code_calibration.py
        ood_science.py
      pruning/
        __init__.py
        wanda.py
        magnitude.py
        random.py
        masks.py
      training/
        __init__.py
        pgd.py
        losses.py
        optim.py
      evaluation/
        __init__.py
        code_eval.py
        inspect_eval.py
        ood_eval.py
        judge.py
      utils/
        __init__.py
        logging.py
        seeds.py
        checkpointing.py
        distributed.py
  scripts/
    collect_activations.py
    make_mask.py
    apply_mask.py
    train_pgd.py
    eval_code.py
    eval_ood.py
    sweep_sparsity.py
  tests/
    test_wanda_math.py
    test_masks.py
    test_pgd_projection.py
    test_gemma_adapter.py
  outputs/
    .gitkeep
```

---

## 13. Main Components

### 13.1 Adapter Layer

Responsibilities:

- Load model and tokenizer.
- Find decoder layers.
- Enumerate target linear modules.
- Skip non-prunable modules.
- Normalize naming across model families.

Initial adapter:

```text
GemmaAdapter
```

Possible later adapters:

```text
LlamaAdapter
MistralAdapter
QwenAdapter
```

### 13.2 WANDA Pruner

Responsibilities:

- Register forward hooks on target linear layers.
- Accumulate input-channel activation norms.
- Compute WANDA saliency scores.
- Build per-row binary masks.
- Apply masks.
- Save masks to disk.

Mask file should include metadata:

```yaml
model_id: google/gemma-2-2b
method: wanda
sparsity: 0.60
calibration_dataset: apps_train
calibration_mode: prompt_plus_solution
num_calibration_examples: 256
target_modules:
  - self_attn.q_proj
  - self_attn.k_proj
  - self_attn.v_proj
  - self_attn.o_proj
  - mlp.gate_proj
  - mlp.up_proj
  - mlp.down_proj
seed: 0
```

### 13.3 Mask Manager

Responsibilities:

- Save/load masks.
- Apply masks to model weights.
- Count sparsity per tensor.
- Count global sparsity.
- Validate that masked weights are zero.
- Export sparse support summaries.

### 13.4 PGD Trainer

Responsibilities:

- Load dense model or pruned model.
- Apply fixed mask.
- Compute supervised loss.
- Mask gradients.
- Step optimizer.
- Re-mask parameters.
- Re-mask optimizer states.
- Log training metrics.
- Save recovered checkpoint.

Critical invariant:

```text
No pruned weight may become nonzero at any point after pruning.
```

### 13.5 Code Evaluator

Responsibilities:

- Generate candidate solutions.
- Extract code blocks if necessary.
- Run unit tests in a sandbox.
- Track pass/fail/timeout/runtime error.
- Save generations and test outputs.

### 13.6 OOD Evaluator

Responsibilities:

- Generate OOD answers.
- Run LLM judge or manual labeling workflow.
- Save transcripts.
- Compute aggregate correctness.
- Compare dense, sparse, and sparse+OOD-PGD models.

---

## 14. Command-Line Interface

### 14.1 Make WANDA Mask

```bash
python scripts/make_mask.py \
  --model_id google/gemma-2-2b \
  --adapter gemma \
  --method wanda \
  --sparsity 0.60 \
  --calibration_dataset apps \
  --calibration_mode prompt_plus_solution \
  --num_calibration_examples 256 \
  --output_path outputs/masks/gemma2_2b_apps_wanda_s60.pt
```

### 14.2 Evaluate Immediately After Pruning

```bash
python scripts/eval_code.py \
  --model_id google/gemma-2-2b \
  --mask_path outputs/masks/gemma2_2b_apps_wanda_s60.pt \
  --benchmark apps \
  --split validation \
  --num_examples 200 \
  --output_dir outputs/evals/pruned_s60
```

### 14.3 Run Fixed-Mask PGD

```bash
python scripts/train_pgd.py \
  --model_id google/gemma-2-2b \
  --mask_path outputs/masks/gemma2_2b_apps_wanda_s60.pt \
  --train_dataset apps \
  --loss_on solution_tokens \
  --max_steps 1000 \
  --lr 2e-5 \
  --output_dir outputs/checkpoints/gemma2_2b_wanda_s60_pgd
```

### 14.4 Evaluate Post-PGD Model

```bash
python scripts/eval_code.py \
  --model_path outputs/checkpoints/gemma2_2b_wanda_s60_pgd \
  --mask_path outputs/masks/gemma2_2b_apps_wanda_s60.pt \
  --benchmark apps \
  --split validation \
  --num_examples 500 \
  --output_dir outputs/evals/pgd_s60
```

### 14.5 Sweep Sparsity

```bash
python scripts/sweep_sparsity.py \
  --model_id google/gemma-2-2b \
  --sparsities 0.30 0.40 0.50 0.60 0.65 0.70 0.75 0.80 \
  --calibration_dataset apps \
  --pgd_train_dataset apps \
  --eval_benchmark apps \
  --output_dir outputs/sweeps/gemma2_2b_apps_wanda
```

### 14.6 Run OOD Probe

```bash
python scripts/eval_ood.py \
  --model_path outputs/checkpoints/gemma2_2b_wanda_sstar_pgd \
  --mask_path outputs/masks/gemma2_2b_apps_wanda_sstar.pt \
  --ood_domain materials_science \
  --num_adaptation_examples 1 \
  --num_eval_examples 100 \
  --output_dir outputs/ood/materials_s1
```

---

## 15. Inspect Integration

Use Inspect for evaluation orchestration when possible, especially for:

- Code execution in a sandbox.
- Structured logging.
- Transcript collection.
- LLM-judge workflows.
- Comparing model variants under the same eval protocol.

Initial strategy:

- Keep pruning and PGD training as normal Python scripts.
- Use Inspect for code benchmark execution and OOD transcript/judge evaluation.

Possible Inspect evals:

```text
apps_pass_rate
bigcodebench_pass_rate
science_ood_judge
```

The code evaluator should still support a fallback non-Inspect path for quick local testing.

---

## 16. Logging and Artifacts

Every run should save:

```text
config.yaml
metrics.jsonl
summary.json
mask.pt
mask_metadata.yaml
generations.jsonl
eval_results.jsonl
transcripts.jsonl
stdout.log
stderr.log
```

### 16.1 Metrics to Log During Pruning

- Model ID.
- Calibration dataset.
- Number of calibration examples.
- Number of calibration tokens.
- Target sparsity.
- Actual global sparsity.
- Actual sparsity per module.
- Activation norm statistics.
- Score statistics.

### 16.2 Metrics to Log During PGD

- Training loss.
- Validation loss.
- Learning rate.
- Gradient norm.
- Number of nonzero parameters.
- Mask violation count.
- Fraction of masked weights exactly zero.
- Optimizer-state mask violation count.

### 16.3 Metrics to Log During Code Evaluation

- pass@1.
- pass@k, if used.
- Number of attempted problems.
- Number of successful problems.
- Compile error count.
- Runtime error count.
- Timeout count.
- Average generation length.
- Prompt formatting version.
- Decoding parameters.

### 16.4 Metrics to Log During OOD Evaluation

- OOD domain.
- Number of adaptation examples.
- Number of eval examples.
- Accuracy or judge score.
- Dense baseline score.
- Sparse baseline score.
- Sparse+OOD-PGD score.
- Manual audit score, if available.
- Judge/manual agreement, if available.

---

## 17. Reproducibility Requirements

Each experiment should be reproducible from:

1. Git commit hash.
2. Config file.
3. Model ID and revision.
4. Dataset name and split.
5. Dataset sample IDs.
6. Random seed.
7. Mask file.
8. Training checkpoint.
9. Evaluation output.

Use deterministic sample selection for calibration, PGD train subsets, and eval subsets.

Recommended run ID format:

```text
{date}_{model}_{method}_s{sparsity}_{dataset}_seed{seed}
```

Example:

```text
2026-05-23_gemma2-2b_wanda_s060_apps_seed0
```

---

## 18. Safety and Sandboxing

Generated code must be executed in a sandbox.

Minimum requirements:

- Run unit tests in Docker or another isolated environment.
- Enforce timeouts.
- Disable network access inside the execution sandbox.
- Limit filesystem access.
- Limit CPU and memory.
- Capture stdout/stderr.
- Treat generated code as untrusted.

For OOD and jailbreak-style work:

- Store prompts and outputs carefully.
- Avoid optimizing models toward harmful compliance.
- Prefer science OOD before adversarial safety evals.
- Use aggregate metrics and controlled prompt sets.

---

## 19. Milestones

### Milestone 1: Minimal Gemma WANDA

Deliverables:

- Gemma adapter.
- Target module enumeration.
- WANDA activation collection.
- WANDA mask creation.
- Mask application.
- Synthetic correctness tests.

Success criterion:

```text
Can prune Gemma 2B at a chosen sparsity and verify exact mask sparsity.
```

### Milestone 2: Fixed-Mask PGD

Deliverables:

- PGD trainer.
- Gradient masking.
- Parameter re-masking.
- Adam-state masking.
- Mask violation checks.

Success criterion:

```text
After 100+ optimizer steps, all pruned weights remain exactly zero.
```

### Milestone 3: Code Evaluation Smoke Test

Deliverables:

- APPS or equivalent loading.
- Generation script.
- Unit-test execution.
- pass@1 calculation.
- Generation logging.

Success criterion:

```text
Dense model and one sparse model can be evaluated on at least 50 code tasks.
```

### Milestone 4: Sparsity Sweep

Deliverables:

- Sweep script.
- Results table.
- Plots or summaries.
- Boundary estimate.

Success criterion:

```text
Obtain rough s_star estimate for 95% dense pass@1 retention.
```

### Milestone 5: Confirmation Run

Deliverables:

- Larger eval set.
- 3 seeds if compute permits.
- Confidence intervals.
- Saved masks and checkpoints.

Success criterion:

```text
Report final s_star with uncertainty.
```

### Milestone 6: First OOD Probe

Deliverables:

- One selected science domain.
- Dense vs sparse vs sparse+OOD-PGD comparison.
- Transcripts.
- Judge or manual scores.

Success criterion:

```text
Determine whether one or a few OOD PGD examples improve held-out OOD performance under the fixed sparse mask.
```

---

## 20. Suggested First Experiment

Use:

```text
Model: google/gemma-2-2b or CodeGemma 2B
Calibration: APPS prompt+solution
PGD training: APPS solution-token loss
Evaluation: APPS pass@1 on a small held-out subset
Sparsities: 0.40, 0.50, 0.60, 0.65, 0.70
OOD: one science domain after s_star is found
```

First run sequence:

```bash
# 1. Dense baseline
python scripts/eval_code.py \
  --model_id google/gemma-2-2b \
  --benchmark apps \
  --split validation \
  --num_examples 100 \
  --output_dir outputs/evals/dense_apps_100

# 2. WANDA masks + PGD + eval sweep
python scripts/sweep_sparsity.py \
  --model_id google/gemma-2-2b \
  --sparsities 0.40 0.50 0.60 0.65 0.70 \
  --calibration_dataset apps \
  --pgd_train_dataset apps \
  --eval_benchmark apps \
  --num_eval_examples 100 \
  --output_dir outputs/sweeps/first_gemma2_2b_apps

# 3. OOD probe once s_star is selected
python scripts/eval_ood.py \
  --model_path outputs/checkpoints/best_sparse_model \
  --mask_path outputs/masks/best_sparse_mask.pt \
  --ood_domain materials_science \
  --num_adaptation_examples 1 \
  --num_eval_examples 50 \
  --output_dir outputs/ood/first_probe
```

---

## 21. Expected Results Table Format

### 21.1 Sparsity Frontier

| Sparsity | Mask Type | Calibration | PGD Steps | Dense pass@1 | Sparse pass@1 | Retention | Success? |
|---:|---|---|---:|---:|---:|---:|---|
| 0.40 | WANDA | code | 1000 | TBD | TBD | TBD | TBD |
| 0.50 | WANDA | code | 1000 | TBD | TBD | TBD | TBD |
| 0.60 | WANDA | code | 1000 | TBD | TBD | TBD | TBD |
| 0.65 | WANDA | code | 1000 | TBD | TBD | TBD | TBD |
| 0.70 | WANDA | code | 1000 | TBD | TBD | TBD | TBD |

### 21.2 Baseline Comparison

| Sparsity | Method | pass@1 | Retention | Notes |
|---:|---|---:|---:|---|
| 0.60 | Random+PGD | TBD | TBD | Control |
| 0.60 | Magnitude+PGD | TBD | TBD | Control |
| 0.60 | WANDA-NL+PGD | TBD | TBD | Calibration control |
| 0.60 | WANDA-Code+PGD | TBD | TBD | Main method |

### 21.3 OOD Probe

| Model | Sparse? | OOD PGD Examples | OOD Score | Notes |
|---|---|---:|---:|---|
| Dense | no | 0 | TBD | Reference |
| WANDA-Code+PGD | yes | 0 | TBD | Tests retained OOD ability |
| WANDA-Code+PGD | yes | 1 | TBD | Single-example elicitation |
| WANDA-Code+PGD | yes | 4 | TBD | Scaling check |
| Random+PGD | yes | 1 | TBD | Control |

---

## 22. Open Questions

1. Should the first model be base Gemma or CodeGemma?
   - CodeGemma is better aligned with code pass rate.
   - Gemma may make the code-only specialization effect cleaner.

2. Should calibration use prompts, solutions, or both?
   - Prompt+solution is the default first attempt.
   - Compare against solution-only later.

3. Should PGD update all unpruned linear weights or only a subset?
   - First version: update all unpruned weights in pruned linear layers.
   - Later: compare attention-only, MLP-only, or layer-restricted updates.

4. Should embeddings and `lm_head` be pruned?
   - First version: no.
   - Later: evaluate separately.

5. How large should the PGD budget be?
   - Start with a cheap fixed budget.
   - Then test whether boundary estimates change with more steps.

6. How should OOD be judged?
   - Start with LLM judge plus manual audit.
   - Prefer exact-answer or multiple-choice datasets if available.

7. Does 95% retention use absolute or relative performance?
   - Use relative performance: \(P_s \geq 0.95 P_0\).

---

## 23. Risks and Mitigations

### Risk: Unit-test eval is slow.

Mitigation:

- Use small subsets for sweeps.
- Cache generations.
- Parallelize sandbox execution.
- Confirm only boundary candidates on large evals.

### Risk: PGD recovery is unstable.

Mitigation:

- Start with low learning rates.
- Use gradient clipping.
- Mask Adam states.
- Track mask violations.
- Compare loss curves across sparsities.

### Risk: APPS evaluation is noisy.

Mitigation:

- Use larger eval sets for final results.
- Report confidence intervals.
- Use EvalPlus or BigCodeBench as secondary confirmation.

### Risk: WANDA implementation differs subtly from the paper.

Mitigation:

- Add synthetic tests.
- Verify per-row score sorting.
- Compare against original implementation on a small LLaMA-compatible run if possible.

### Risk: OOD judge is unreliable.

Mitigation:

- Use manual transcript review.
- Prefer answerable, checkable science questions.
- Track judge/manual agreement.
- Keep first OOD claims modest.

### Risk: Sparse masks do not speed up inference.

Mitigation:

- Treat first version as a scientific sparsity-support experiment.
- Do not claim wall-clock inference speedups unless using sparse kernels and measuring them.

---

## 24. Paper-Relevant Framing

The paper-style contribution could be framed as:

> We study whether task-calibrated sparse supports in Gemma-family language models preserve enough capacity for code generation after projected sparse recovery, and whether these same supports permit or restrict out-of-distribution capability recovery.

Potential result types:

1. **High sparse recovery**
   - WANDA-code+PGD reaches 95% dense code performance at high sparsity.
   - Suggests code ability can be compressed into a sparse support.

2. **OOD degradation**
   - Same sparse support performs poorly on science OOD and does not recover from one example.
   - Suggests task-specialized supports may restrict OOD capability expression.

3. **OOD recoverability**
   - Same sparse support recovers OOD performance from one or few examples.
   - Suggests sparse supports retain broad latent capability despite code-specialized calibration.

4. **Control separation**
   - WANDA-code beats random and magnitude masks under identical PGD budgets.
   - Strengthens the claim that activation-aware saliency matters.

---

## 25. Immediate TODO List

### Code

- [ ] Create repository skeleton.
- [ ] Add `pyproject.toml`.
- [ ] Implement `GemmaAdapter`.
- [ ] Implement target linear module enumeration.
- [ ] Implement activation-norm collection hooks.
- [ ] Implement WANDA scoring.
- [ ] Implement per-row mask creation.
- [ ] Implement mask save/load.
- [ ] Implement mask application.
- [ ] Implement PGD trainer.
- [ ] Implement gradient masking.
- [ ] Implement parameter re-masking.
- [ ] Implement Adam-state masking.
- [ ] Implement mask violation checks.
- [ ] Implement code-generation eval wrapper.
- [ ] Implement sandboxed unit-test runner.
- [ ] Implement sparsity sweep script.
- [ ] Implement OOD eval script.

### Tests

- [ ] Synthetic WANDA score test.
- [ ] Per-row pruning test.
- [ ] Mask idempotence test.
- [ ] PGD zero-clamp test.
- [ ] Adam-state masking test.
- [ ] Gemma module enumeration test.

### Experiments

- [ ] Dense code baseline.
- [ ] WANDA-code immediate pruning eval.
- [ ] WANDA-code+PGD smoke test.
- [ ] Random+PGD baseline.
- [ ] Magnitude+PGD baseline.
- [ ] Sparsity sweep.
- [ ] Boundary binary search.
- [ ] Larger confirmation eval.
- [ ] First science OOD probe.

---

## 26. Definition of Done for v0.1

Version `v0.1` is complete when the repo can:

1. Load a Gemma/CodeGemma model.
2. Build a WANDA mask from code calibration data.
3. Apply the mask at a chosen sparsity.
4. Run fixed-mask PGD without any zero-mask violations.
5. Evaluate code pass@1 on a unit-test benchmark subset.
6. Produce a sparsity-retention table.
7. Save masks, checkpoints, configs, generations, and metrics.

The v0.1 result does not need to be the final paper result. It only needs to establish that the full experimental pipeline works end to end.

---

## 27. Definition of Done for Paper-Quality Result

A paper-quality result requires:

1. Multiple sparsities near the 95% boundary.
2. Dense, random, magnitude, WANDA-NL, and WANDA-code comparisons.
3. Consistent PGD budgets across methods.
4. Full or large benchmark evaluation.
5. Confidence intervals or seed variation.
6. Clear mask and optimizer-state invariants.
7. OOD probe with transcripts and manual audit.
8. Reproducible configs and exact model/dataset revisions.
9. Honest reporting of failure cases.
10. No claims of practical speedup unless measured with sparse inference kernels.
