# Daily Learning Log

HOW TO USE:
Add a new dated section for every study session.
Keep it concise. Record what you actually did, not what you planned to do.

---

## Date:

### Today's objective
-

### What I studied
-

### What I understood
Explain in my own words.

### Codebase investigation
Files, functions, tensors and observations.

### Research
Papers, documentation, repositories and useful findings.

### Implementation / testing
Commands, changes and outcomes.

### Problems and confusion
What remains unclear?

### Key takeaway
What is the most important thing I learnt?

### Next session
1.
2.
3.

---

## 16 December 2026

### Objective
Understand Gated Delta Networks and the difference between prefill and decode.

### Studied
- GDN paper introduction and architecture.
- Gating and Delta Rule intuition.
- Q, K and V.
- Gated Delta Rule recurrence.
- prepare() in reference.py.
- delta_rule_sequential() and delta_rule_chunked().
- gdn_prefill() and gdn_decode().
- Prefill vs Decode.
- TTFT and Inter-Token Latency.

### Key understanding
- GDN maintains a recurrent memory state.
- Gating controls how much previous memory is retained.
- Delta Rule updates memory using prediction error.
- Prefill processes the prompt and builds the initial state.
- Decode generates tokens one at a time and updates existing state.
- Chunked computation is used for prefill, while recurrent computation
  is used for decode.

### Next session
Study model execution flow:
- Read gdnbench/config.py.
- Trace the _gdn() function in gdnbench/model.py.
- Understand how projections, convolution, GDN and gated RMSNorm
  connect inside the model.

### Current status
GDN fundamentals: Studied.
Model execution flow: Pending.
Kernel implementation: Not started.

