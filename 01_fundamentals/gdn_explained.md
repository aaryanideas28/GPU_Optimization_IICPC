# Concept: [Name]

HOW TO USE:
Use this file to build understanding, not collect copied definitions.
Explain the concept as if teaching it to another student.
Include small examples, equations, diagrams and tensor shapes where useful.
Link documentation and papers at the end.

## 1. Definition
What is it?

## 2. Why does it exist?
What problem does it solve?

## 3. Intuition
Explain it in simple language.

## 4. How does it work?
Step-by-step explanation.

## 5. Mathematics
Important equations and meanings of variables.

## 6. Small example
Work through a small example manually.

## 7. Tensor shapes and dtypes
| Tensor | Shape | Dtype | Meaning |
|---|---|---|---|
| | | | |

## 8. Relevance to GPU inference
Compute:
Memory:
Parallelism:
Kernel launches:

## 9. Where does it appear in this challenge?
File:
Function:
Relevant code:

## 10. Common misunderstandings
-

## 11. What I still don't understand
-

## 12. Sources
- Documentation:
- Papers:
- Code:

## 13. My summary
Explain the concept without looking at the source.

---

# Learning Session: 16 December 2026

## 1. What is GDN?

Gated Delta Networks (GDN) are a sequence-processing mechanism.
They maintain a fixed-size recurrent memory state instead of
storing the entire history like standard attention.

Two important mechanisms:

- Gating: controls how much previous memory is retained or forgotten.
- Delta Rule: updates memory using the difference between the
  expected value and the actual value.

## 2. Q, K and V

- Query (Q): used to retrieve information from memory.
- Key (K): helps determine what information is relevant.
- Value (V): the information being stored or retrieved.

Simple analogy:
A query is what we search for, a key helps identify the relevant
information, and a value is the information itself.

## 3. Gated Delta Rule

The GDN recurrence works in these steps:

1. Decay old state:
   S' = exp(g) * S_previous

2. Predict using memory and key:
   prediction = S'^T * K

3. Calculate prediction error:
   error = V - prediction

4. Calculate update:
   delta = beta * error

5. Update memory:
   S = S' + K * delta^T

6. Produce output:
   output = S^T * Q

Here:
- S is the memory state.
- g controls memory decay.
- beta controls update strength.

## 4. Understanding prepare()

The prepare() function in reference.py:

- Splits qkv into Q, K and V.
- Reshapes them into separate heads.
- Normalises Q and K using L2 normalisation.
- Scales Q by D^(-0.5).
- Calculates g using A_log, a and dt_bias.
- Calculates beta using sigmoid(b).

It prepares the inputs required by the Gated Delta Rule.

## 5. Sequential vs Chunked computation

delta_rule_sequential():
- Processes tokens one at a time.
- Updates the recurrent state at every token.
- Useful for understanding the recurrence.

delta_rule_chunked():
- Processes tokens in chunks.
- Uses matrix operations and triangular solves.
- Implements the same underlying recurrence in a chunkwise form.

The challenge uses the chunked implementation for prefill.

## 6. Important GDN functions

- gdn_prefill(): prepares inputs and calls delta_rule_chunked().
- gdn_decode(): processes one new token using the existing state.
- conv1d_prefill(): performs causal convolution over the prompt.
- conv1d_decode(): updates convolution state for a new token.
- gated_rmsnorm(): performs RMS normalisation and applies a SiLU gate.

