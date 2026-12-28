# Compiled Cross-Wiki Cheatsheets (`99_cheatsheets/`)

> Scope: fast-recall cross-wiki reference sheets synthesizing `00_math/` through `18_physical_foundations/` into equation tables, decoding matrices, memory/parallelism calculators, failure-mode diagnostics, decision trees, and notation/acronym glossaries. · **Prereqs:** [00_math/README.md](../00_math/README.md) · [02_deep_learning/README.md](../02_deep_learning/README.md) · [03_transformers/README.md](../03_transformers/README.md) · [04_llm_training/README.md](../04_llm_training/README.md) · [05_llm_systems/README.md](../05_llm_systems/README.md) · [06_rl/README.md](../06_rl/README.md) · [07_rl_for_llms/README.md](../07_rl_for_llms/README.md) · [09_evaluation/README.md](../09_evaluation/README.md) · [10_agentic_ai/README.md](../10_agentic_ai/README.md) · [11_generative_models/README.md](../11_generative_models/README.md) · [15_robotics_embodied/README.md](../15_robotics_embodied/README.md) · [16_world_models/README.md](../16_world_models/README.md) · [17_frontier/README.md](../17_frontier/README.md) · [18_physical_foundations/README.md](../18_physical_foundations/README.md) · **Style Guide:** [STYLE.md](../STYLE.md)

## How These Cheatsheets Connect

```mermaid
flowchart LR
    CORE["00_math/ + 01_classic_ml/<br/>02_deep_learning/ + 03_transformers/"]
    LLM["04_llm_training/ + 05_llm_systems/<br/>08_reasoning/ + 09_evaluation/"]
    RL["06_rl/ + 07_rl_for_llms/<br/>10_agentic_ai/"]
    MOD["11_generative_models/ + 12_computer_vision/<br/>13_state_space_models/ + 14_multimodal_vlm/"]
    EMB["15_robotics_embodied/ + 16_world_models/<br/>17_frontier/ (as of 2026-12)"]
    PHYS["18_physical_foundations/<br/>Electronics, CAD, Physics"]

    EQ["equations.md<br/>Core Formulas"]
    DEC["decoding_table.md<br/>Sampling & Search"]
    MEM["memory_parallelism_formulas.md<br/>FLOPs, KV, Collectives"]
    FAIL["failure_modes_fixes.md<br/>Symptoms & Fixes"]
    TREE["decision_trees.md<br/>Selection Flowcharts"]
    GLOSS["notation_glossary.md<br/>Symbols, APIs, Acronyms"]

    CORE --> EQ
    RL --> EQ
    MOD --> EQ
    EMB --> EQ

    LLM --> DEC
    EMB --> DEC

    CORE --> MEM
    LLM --> MEM
    RL --> MEM

    CORE --> FAIL
    LLM --> FAIL
    RL --> FAIL
    MOD --> FAIL
    EMB --> FAIL

    CORE --> TREE
    LLM --> TREE
    RL --> TREE
    MOD --> TREE
    EMB --> TREE

    EQ --> GLOSS
    FAIL --> GLOSS
    PHYS --> EQ
    PHYS --> FAIL
    PHYS --> GLOSS
```

## Module Index & Locked Anchors

### [equations.md](equations.md)
[Math, Probability, and Information Theory Equations](equations.md#math-probability-and-information-theory-equations) · [Optimization, Normalization, and Sequence Backbone Equations](equations.md#optimization-normalization-and-sequence-backbone-equations) · [RL, Alignment, and Preference Optimization Equations](equations.md#rl-alignment-and-preference-optimization-equations) · [Generative Modeling, Vision, and World Model Equations](equations.md#generative-modeling-vision-and-world-model-equations) · [Robotics Kinematics, Control, and Evaluation Statistics Equations](equations.md#robotics-kinematics-control-and-evaluation-statistics-equations)

### [decoding_table.md](decoding_table.md)
[Decoding Methods Comparison Matrix](decoding_table.md#decoding-methods-comparison-matrix) · [Task-Specific Sampling Presets and Parameter Interactions](decoding_table.md#task-specific-sampling-presets-and-parameter-interactions) · [Structured and Grammar-Guided Decoding Tradeoffs](decoding_table.md#structured-and-grammar-guided-decoding-tradeoffs) · [Speculative, Tree, and Parallel Non-Autoregressive Decoding](decoding_table.md#speculative-tree-and-parallel-non-autoregressive-decoding) · [Test-Time Search, Voting, and Diversity Budgets](decoding_table.md#test-time-search-voting-and-diversity-budgets)

### [memory_parallelism_formulas.md](memory_parallelism_formulas.md)
[Transformer Parameter, FLOP, and MFU Accounting](memory_parallelism_formulas.md#transformer-parameter-flop-and-mfu-accounting) · [Training Memory Breakdown, ZeRO, and FSDP Sharding](memory_parallelism_formulas.md#training-memory-breakdown-zero-and-fsdp-sharding) · [KV Cache Sizing, Roofline Intensity, and Serving Throughput](memory_parallelism_formulas.md#kv-cache-sizing-roofline-intensity-and-serving-throughput) · [Collective Communication Volume and Parallelism Tradeoffs](memory_parallelism_formulas.md#collective-communication-volume-and-parallelism-tradeoffs) · [3D-to-5D Parallelism Topology and Fault-Tolerance Sizing](memory_parallelism_formulas.md#3d-to-5d-parallelism-topology-and-fault-tolerance-sizing)

### [failure_modes_fixes.md](failure_modes_fixes.md)
[Numerical, Gradient, and Pretraining Instabilities](failure_modes_fixes.md#numerical-gradient-and-pretraining-instabilities) · [Classic ML, Optimization, and Generalization Failures](failure_modes_fixes.md#classic-ml-optimization-and-generalization-failures) · [RL, Alignment, and Reasoning Failure Modes](failure_modes_fixes.md#rl-alignment-and-reasoning-failure-modes) · [RAG, Agentic Systems, and Evaluation Failures](failure_modes_fixes.md#rag-agentic-systems-and-evaluation-failures) · [Generative, Vision, Robotics, and World-Model Failures](failure_modes_fixes.md#generative-vision-robotics-and-world-model-failures)

### [decision_trees.md](decision_trees.md)
[Choosing Model Families Across Tabular, Vision, and Sequences](decision_trees.md#choosing-model-families-across-tabular-vision-and-sequences) · [Choosing Adaptation Strategy Across Prompting, RAG, SFT, and RL](decision_trees.md#choosing-adaptation-strategy-across-prompting-rag-sft-and-rl) · [Choosing Agentic Architecture Across Workflows, Loops, and Graphs](decision_trees.md#choosing-agentic-architecture-across-workflows-loops-and-graphs) · [Choosing Generative, Vision, and World-Model Paradigms](decision_trees.md#choosing-generative-vision-and-world-model-paradigms) · [Choosing Robotics Policy, Serving, and Evaluation Pipelines](decision_trees.md#choosing-robotics-policy-serving-and-evaluation-pipelines)

### [notation_glossary.md](notation_glossary.md)
[Greek Letter Collisions Across AI and ML Subfields](notation_glossary.md#greek-letter-collisions-across-ai-and-ml-subfields) · [Latin Symbols, Operators, and Tensor Shape Conventions](notation_glossary.md#latin-symbols-operators-and-tensor-shape-conventions) · [Sign, Base, Direction, and Divisor Conventions](notation_glossary.md#sign-base-direction-and-divisor-conventions) · [PyTorch, NumPy, and Systems API Traps](notation_glossary.md#pytorch-numpy-and-systems-api-traps) · [Cross-Wiki Acronym Glossary and Acronym Collisions](notation_glossary.md#cross-wiki-acronym-glossary-and-acronym-collisions)

---

## Cross-Cutting Cheatsheet Gotchas

- **Follow canonical-home pointers for edge cases:** These sheets compress formulas, lookup tables, and diagnostics; read the linked canonical card before changing an objective, sign, mask, or kernel in production code.
- **Check dates on frontier entries:** Any row referencing `17_frontier/` reflects a snapshot `as of 2026-12` (models, sparse/FP4 recipes, benchmarks, and serving bottlenecks shift within quarters).
- **Verify sizing and constants in Python, not memory:** Factor-of-2 errors (GQA `n_kv` vs `n_q`, MLA lacking the `2x` K/V multiplier, bytes vs parameters, `6ND` vs `2ND`, `N-1` vs `N` variance) silently distort memory plans and loss implementations.
- **Watch overloaded symbols across rows:** The same letter ($\beta$, $\lambda$, $\alpha$, $\gamma$, $\epsilon$, $t$, $\tau$, $Q$) flips meaning across subfields — check [notation_glossary.md](notation_glossary.md) before combining two formulas from different modules.
- **Framework defaults drift across versions:** Verify PyTorch (`zero_grad(set_to_none=True)`, `torch.load(weights_only=...)`, `torch.var(correction=1)`), NumPy (`ddof=0`), and serving flags (`--block-size`, scheduler defaults) in your pinned runtime.
- **Never substitute a decision tree for controlled benchmarks:** Flowchart thresholds are starting heuristics; validate model family, quantization, parallelism, and retrieval choices against task-specific evals under matched compute and data budgets.
- **Treat GFM tables carefully when reusing snippets:** Inside Markdown tables, use `\mid`, `\Vert`, `\lvert`, and `\rvert` in math and escape pipes as `\|` in inline code so GitHub's parser does not split columns before MathJax runs.

**Learn more:** [GitHub: writing math](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions) · [GFM spec](https://github.github.com/gfm/) · [github-slugger](https://github.com/Flet/github-slugger) · [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html) · [PyTorch autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html) · [PyTorch reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html) · [torch.var](https://docs.pytorch.org/docs/stable/generated/torch.var.html) · [numpy.var](https://numpy.org/doc/stable/reference/generated/numpy.var.html) · [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) · [F.kl_div](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.kl_div.html)
