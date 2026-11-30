# Adaptive Cognitive Distillation Framework (ACDF)

> English translation of the original specification. The Romanian source is preserved
> in [`spec.ro.md`](spec.ro.md).

## Objective

Build an AI system that starts from a Foundation Model and dynamically generates
temporary specialized models for a domain selected by the user.

The goal is to reduce inference cost, increase coherence on narrow domains and limit
the activation of irrelevant knowledge.

Example:

- User: “I want to work exclusively with Python.”
- System: identifies the knowledge relevant to Python → builds a temporary Python
  expert → uses that expert for all subsequent answers.

---

# Principles

## 1. Foundation Model

The main model contains all available knowledge. It is not modified.

Roles:

- understanding requests
- semantic indexing
- extracting competencies
- generating experts

---

## 2. Semantic Knowledge Index

The system must automatically build an internal map of knowledge.

Example:

```text
KnowledgeMap
├── Programming
│   ├── Python
│   ├── Rust
│   ├── C++
│   └── Java
├── Operating Systems
│   ├── Linux
│   ├── Windows
│   └── BSD
├── Mathematics
├── Physics
└── Language
```

The index must be derived automatically from embeddings and latent representations.
It must not be built manually.

---

# Specialization Pipeline

## Step 1

The user selects a domain.

Examples: Python, Rust, Linux Kernel, Embedded Systems, Geometry, Machine Learning.

## Step 2

The Foundation Model identifies:

- relevant parameters
- relevant neurons
- relevant circuits
- relevant attention heads

The result must be a compact representation of the domain.

## Step 3

Build the Expert Model. Accepted alternatives:

### Variant A — LoRA generation

Automatically generate a LoRA adapter.

```text
Foundation Model + Generated LoRA = Temporary Expert
```

### Variant B — Dynamic distillation

The Foundation Model produces synthetic examples. A small student model is trained on them.

### Variant C — Subnetwork extraction

Identify relevant subnetworks and deactivate the rest.

---

# Expert Runtime

The resulting expert must:

- consume less memory
- have lower latency
- preserve performance in the chosen domain
- ignore irrelevant data as much as possible

Example — Python Expert:

- can use: Python syntax, Python AST, Python types, the Python ecosystem
- can ignore: biology, literature, history, medicine

---

# Thinking Modes

The system must allow alternative modes of thinking.

## Natural Language Mode

- Input: natural language
- Output: natural language

## Code Mode

The internal representation is made in code.

```python
class Problem:
    ...
```

Not in sentences.

## AST Mode

Reasoning unfolds on syntax trees.

```text
Function
├── Arguments
├── Body
└── Return
```

## Graph Mode

Reasoning on graphs.

- Nodes: concepts, functions, dependencies
- Edges: relations, calls, causality

---

# Self-Improvement

The expert can accumulate experience. After each session:

- errors are collected
- performance is measured
- the expert is updated

The Foundation Model is **not** modified directly.

---

# Expert Lifecycle

## Creation

On first use.

## Optimization

During the session.

## Persistence

Optional. The expert can be saved.

Examples: `ExpertPython_v1`, `ExpertLinuxKernel_v3`, `ExpertRustEmbedded_v2`.

## Expiration

Unused experts may be removed.

---

# Evaluation Metrics

## Accuracy

Performance on specific benchmarks.

## Compression Ratio

Ratio between:

- Foundation Model size
- Expert size

## Latency

Average time per answer.

## Consistency

Coherence between answers.

---

# Stretch Goals

## Expert Composition

Combine several experts.

```text
Python + Linux + ARM64 = Python Linux ARM64 Expert
```

## Autonomous Expert Discovery

The system automatically detects the emergence of a new domain.

Example: the user constantly discusses Zig, LLVM and ARM Cortex. The system proposes:
“Create Embedded Compiler Expert?”

## Internal Simulation

The expert can build simplified internal simulations. It does not execute real binaries,
but it can model control flows, state machines, APIs, compilers and interpreters for
conceptual testing.

---

# Success Criteria

The system is considered successful if it can:

1. start from a Foundation Model;
2. generate an Expert Model in a few seconds;
3. achieve over 90% of the large model's performance in the chosen domain;
4. use less than 20% of the main model's resources;
5. support dynamic combination of experts.
