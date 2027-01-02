# GPU Inference Research Notebook

## Purpose

This repository is my personal learning, research and experimentation workspace for GPU inference optimisation.

It documents my understanding of GPU architectures, inference workloads, kernel implementations, optimisation techniques and performance analysis. It is intended to capture not only successful results, but also the reasoning, experiments and failures that lead to better engineering decisions.

**The competition submission is in [`submissions/exp_m2/`](submissions/exp_m2/). The rest of this repository is research notes.**
## How I Use This Notebook

1. **Understand before implementing.** Study the underlying concept, algorithm, equations, tensor shapes and data flow before writing code.
2. **Learn in my own words.** Avoid copying entire documentation pages. Summarise the important ideas and link the original sources.
3. **Question every optimisation.** Record why a technique might help, what bottleneck it addresses and under what conditions it is expected to work.
4. **Separate evidence from assumptions.** Clearly distinguish established facts, assumptions, hypotheses, observations and measured results.
5. **Document unsuccessful experiments.** Explain what was attempted, what happened and what the outcome taught me.
6. **Validate before making claims.** An implementation is not an optimisation until correctness has been checked and performance has been measured.
7. **Prioritise reproducibility.** Record hardware, software versions, tensor shapes, configurations, commands, relevant logs and Git commits.
8. **Control experiments.** Change one major variable at a time wherever practical, so that performance differences can be interpreted meaningfully.
9. **Maintain source references.** Link papers, documentation, repositories and other original material rather than reproducing large sections.
10. **Maintain a research history.** Update the daily log after every meaningful study or experimentation session.
11. **Keep submission code separate.** Research experiments must not accidentally modify or contaminate the official submission.
12. **Revisit conclusions.** Treat conclusions as evidence-based and revisable when new measurements or observations contradict earlier assumptions.

## Evidence and Validation Terminology

I use the following distinctions when recording progress:

| Status | Meaning |
|---|---|
| Researched | Read about the concept or technique. |
| Hypothesis | Identified a plausible improvement that has not yet been tested. |
| Implemented | Written the code or integrated the technique. |
| Correctness validated | Tested the implementation against the required reference or correctness criteria. |
| Performance measured | Benchmarked the implementation and recorded the results. |
| Reproducibly validated | Repeated the experiment under documented conditions and obtained consistent results. |

A result reported in a paper, blog or another benchmark is not automatically a result for this project. Performance claims must be supported by measurements from the relevant implementation, hardware and workload.

## Repository Structure

| Directory | Purpose |
|---|---|
| `00_overview/` | Project direction, objectives and progress tracking. |
| `01_fundamentals/` | GPU architecture, numerical precision, memory hierarchy, parallelism and other foundational concepts. |
| `02_codebase/` | Understanding the supplied implementation, execution paths and important code components. |
| `03_papers/` | Literature reviews, paper summaries and technical references. |
| `04_optimisation_ideas/` | Potential improvements, bottleneck hypotheses and proposed approaches. |
| `05_experiments/` | Individual experiment records, configurations, commands and observations. |
| `06_results/` | Consolidated benchmarks, comparisons, correctness results and performance measurements. |
| `07_final_conclusions/` | Validated findings, lessons learned and remaining limitations. |
| `templates/` | Reusable formats for research notes and experiment documentation. |

---

# IICPC GPU Kernel Optimisation Challenge

This repository also contains engineering and research work from the IICPC GPU Kernel Optimisation Challenge, focused on accelerating inference for the Qwen3.5-0.8B model.

The project explores both individual GPU kernel optimisation and end-to-end backbone execution. The central objective is to understand how kernel design, numerical precision, memory movement, attention execution and launch overhead interact to influence real inference performance.

## Project Areas

- **Custom Triton kernels:** Convolution, Gated Delta Network (GDN) operations and gated RMSNorm.
- **Backbone optimisation:** Attention execution, projection precision, execution scheduling and inference-path changes.
- **Performance analysis:** Kernel-level and end-to-end benchmarking, bottleneck investigation and comparison against reference implementations.
- **Correctness validation:** Numerical comparisons, output tolerances and backbone accuracy evaluation.
- **Research and experimentation:** Testing alternative implementations, recording failed approaches and documenting the reasoning behind design decisions.

## Current Experimental Candidate

`submissions/exp_m2/` contains the `exp_m2` experimental optimisation candidate and its associated implementation files and requirements.

It should be treated as a distinct candidate with its own code, configuration and evaluation evidence.

Historical measurements from other candidates or development experiments must not be attributed to `exp_m2` unless the corresponding evidence explicitly establishes that connection.

## Reproducibility and Evidence

For implementation details and environment setup, refer to the experiment README and requirements file associated with the relevant candidate.

Correctness and performance claims should always be traceable to the corresponding evaluator output, score files and experiment configuration.

When comparing candidates, pay attention to differences in hardware, workload shapes, precision settings, weight-sharing configuration and benchmark methodology.

The purpose of this repository is not simply to collect speedup numbers, but to understand **why an optimisation works, where it helps, what it costs and whether its results can be reproduced.**
