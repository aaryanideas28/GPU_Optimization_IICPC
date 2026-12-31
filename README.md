# GPU Inference Research Notebook

PURPOSE:
This is my personal learning, research and experimentation notebook.
It is NOT part of the official submission.

HOW TO USE THIS NOTEBOOK:

1. Don't copy entire documentation pages into notes.
   Explain concepts in your own words and link the original source.

2. Understand before implementing. Record the intuition, algorithm,
   equations, tensor shapes and data flow.

3. Distinguish facts, assumptions, hypotheses and measured results.

4. Every optimisation idea should have a reason behind it.
   Don't implement techniques just because a paper uses them.

5. Record unsuccessful experiments too. Explain why they failed
   and what they taught you.

6. Never claim an optimisation works without correctness testing
   and performance measurements.

7. Record hardware, software versions, shapes, configurations,
   commands and Git commits for reproducibility.

8. Change one major variable at a time whenever possible.

9. Link sources instead of copying large passages.

10. Update the daily log after every meaningful study session.

11. Keep the actual submission directory clean.

12. Revisit old conclusions when new evidence contradicts them.

IMPORTANT DISTINCTIONS:
- Read about it       = Researched
- Think it may work   = Hypothesis
- Wrote the code      = Implemented
- Passed correctness  = Correctness validated
- Measured faster     = Performance improvement measured
- Reproduced results  = Reproducibly validated

A paper's results are not automatically results for this challenge.

FOLDER GUIDE:
00_overview          Project direction and progress
01_fundamentals      Technical concepts
02_codebase          Understanding the supplied implementation
03_papers            Literature review
04_optimisation_ideas Potential improvements
05_experiments       Experiment records
06_results           Consolidated measurements
07_final_conclusions Validated findings
templates            Reusable note formats

---

# IICPC GPU Kernel Optimization Challenge

This repository also contains engineering and research work focused on
optimizing GPU inference for the Qwen3.5-0.8B model.

## Project Areas

- Custom Triton kernels for convolution, Gated Delta Network operations,
  and gated RMSNorm.
- Backbone optimization experiments involving attention execution,
  projection precision, and inference execution.
- Profiling, correctness validation, and performance analysis.

## Current Candidate

`submissions/exp_m2/` contains an experimental optimization candidate,
including implementation files, requirements, and experiment notes.

Correctness and performance claims must be tied to the corresponding
evaluation evidence. Historical results from other experiments should
not be attributed to this candidate.

## Reproducibility

Refer to the experiment README and requirements file for implementation
and environment details.
