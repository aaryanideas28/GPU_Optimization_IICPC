# Project Overview

HOW TO USE:
Keep this as the central summary of the challenge.
Update it when objectives, constraints or priorities change.
Use official challenge material as the source of truth.

## Challenge
IICPC GPU Inference Optimisation

## Objective
Optimise GPU inference kernels and the end-to-end model inference pipeline while preserving correctness.

## Model and architecture
- Model: Qwen3.5-0.8B
- Framework: PyTorch
- Architecture component under investigation: Gated DeltaNet (GDN)
- Five replaceable kernel slots:
  - conv1d_prefill
  - conv1d_decode
  - gdn_prefill
  - gdn_decode
  - gated_rmsnorm

## Hardware
- Evaluation GPU: NVIDIA L4 24GB (as specified in the challenge scoring document).
- Local development hardware: To be recorded separately.

## Frameworks and versions
- PyTorch: To be recorded
- CUDA: To be recorded
- Triton: To be recorded
- Python: To be recorded

## Official scoring
- Kernel performance: 40 points
- End-to-end backbone performance: 40 points
- Methodology: 20 points
- Refer to GDN_Kernel_Challenge.pdf for exact evaluation details.

## Constraints
- Editable files: Check official submission instructions.
- GPU availability: To be confirmed.
- Correctness tolerances: Check evaluator/reference implementation.
- Benchmark shapes: Check official benchmark configuration.
- Submission requirements: GitHub repository and 3–5 page report (verify against latest official instructions).

## Current status
- [x] Research notebook created
- [ ] Environment understood
- [ ] Baseline evaluated
- [ ] Codebase traced
- [ ] Main bottlenecks identified
- [ ] Research completed
- [ ] Experiments completed
- [ ] Correctness validated
- [ ] Final performance verified
- [ ] Submission checked

## Current focus
Understand the supplied inference pipeline and trace the _gdn function, including tensor shapes and data flow, before implementing custom kernels.

## Next three actions
1. Record local GPU, CUDA, PyTorch and Triton versions.
2. Trace the model execution flow and _gdn function.
3. Understand the reference implementations of all five kernel slots.

## Important links
- Challenge codebase: Local project directory
- Official challenge instructions: GDN_Kernel_Challenge.pdf
