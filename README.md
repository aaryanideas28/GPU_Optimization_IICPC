# IICPC GPU Kernel Optimization Challenge

An engineering and research project focused on optimizing GPU inference
for the Qwen3.5-0.8B model using custom GPU kernels and optimized
execution paths.

## Project Areas

- **Challenge implementation:** supplied GDN benchmark and evaluation code.
- **Kernel optimization:** Triton implementations for convolution,
  gated delta network operations, and gated RMSNorm.
- **Backbone optimization:** experiments with attention execution,
  projection precision, and inference execution.
- **Research:** implementation notes, profiling, and optimization studies.

## Repository Structure

| Path | Description |
|---|---|
| `gdnbench/` | Benchmark and model infrastructure |
| `submission_template/` | Original submission template |
| `sub1/` | Earlier kernel optimization experiment |
| `submissions/exp_m2/` | Later optimization candidate |
| `kaggle_2026-12-28/` | Earlier Kaggle experiments and evidence |
| `research/` | GPU inference research notes |
| `gpu_playground/` | Learning and visualization utilities |
| `evaluate.py` | Challenge evaluation entry point |

## Hardware and Environment

The optimization experiments were developed and measured on NVIDIA
Kaggle GPU environments. Performance numbers should always be
interpreted alongside their specific experiment, GPU, and evaluator
configuration.

## Validation

Correctness and performance are evaluated using the supplied challenge
benchmark. Historical experiment results are retained separately;
results from one experiment should not be attributed to another.

The `exp_m2` directory contains a candidate implementation. Its source
is included for inspection; its performance claims require matching
evaluation evidence.

## Reproducibility

See the challenge files, experiment documentation, and requirements
files for implementation and environment details.
