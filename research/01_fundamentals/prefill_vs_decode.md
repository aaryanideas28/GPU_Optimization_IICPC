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

## 1. Prefill

Prefill is the stage where the model processes the user's entire prompt.

For example:
"What is a GPU and how does it work?"

The model processes the prompt and builds its internal state.

In this challenge:
- gdn_prefill() handles the GDN prefill operation.
- delta_rule_chunked() processes the sequence in chunks.
- The initial GDN state is produced.

## 2. Decode

Decode is the stage where the model generates its answer.

For example:
"A GPU is a processor designed for parallel computing."

The model generates one token at a time.

For each new token:
- It uses the existing state.
- It updates the state.
- It produces the next output.

In this challenge:
- gdn_decode() handles the GDN decode operation.
- It processes one new token using the existing state.
- The state is updated in place.

## 3. Main difference

| Feature | Prefill | Decode |
|---------|---------|--------|
| Purpose | Process the prompt | Generate the answer |
| Input | Entire prompt | One new token |
| Computation | Chunked | Recurrent |
| GDN function | gdn_prefill() | gdn_decode() |
| State | Builds initial state | Updates existing state |

## 4. Latency terms

TTFT (Time To First Token):
Time between submitting the prompt and receiving the first generated token.
Prefill contributes heavily to this.

ITL (Inter-Token Latency):
Time between successive generated tokens.
Decode contributes heavily to this.

## Key takeaway

Prefill = process the prompt and prepare memory.

Decode = use that memory to generate the answer one token at a time.

