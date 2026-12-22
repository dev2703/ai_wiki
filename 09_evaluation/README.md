# LLM & Agentic Evaluation (`09_evaluation/`)

> Scope: eval design & contamination controls, statistical power & error bars, n-gram/embedding/retrieval/RAG metrics, agentic `pass@k` vs `pass^k` reliability, and LLM-as-Judge rubrics, debiasing & Bradley-Terry Arena ratings. · **Prereqs:** [00_math/README.md](../00_math/README.md) · [01_classic_ml/README.md](../01_classic_ml/README.md) · [04_llm_training/README.md](../04_llm_training/README.md) · [07_rl_for_llms/README.md](../07_rl_for_llms/README.md) · **Style Guide:** [STYLE.md](../STYLE.md) · **Source:** HG Part IV + evaluation literature

## How These Topics Connect

```mermaid
flowchart LR
    DES["eval_design.md<br/>Design, Power, Leakage"]
    GEN["gen_retrieval_metrics.md<br/>EM, BERTScore, NDCG, RAGAS"]
    AGT["agentic_metrics.md<br/>Outcome, pass@k vs pass^k"]
    JDG["llm_as_judge.md<br/>Rubrics, Bias, BT Elo"]
    AG["10_agentic_ai/<br/>RAG, Harnesses, Benchmarks"]

    DES -->|"Sample size & splits"| GEN
    DES -->|"Contamination controls"| AGT
    DES -->|"Gold calibration set"| JDG
    GEN -->|"Retrieval & faithfulness"| AG
    AGT -->|"Reliability & cost"| AG
    JDG -->|"Pairwise & rubric scores"| AGT
```

## Module Index & Locked Anchors

### [eval_design.md](eval_design.md)
[Evaluation Scheme Design and Capability Taxonomies](eval_design.md#evaluation-scheme-design-and-capability-taxonomies) · [Benchmark Contamination and Data Leakage](eval_design.md#benchmark-contamination-and-data-leakage) · [Statistical Power, Sample Sizing, and Confidence Intervals](eval_design.md#statistical-power-sample-sizing-and-confidence-intervals) · [Synthetic Evaluation Data and Dynamic Benchmarks](eval_design.md#synthetic-evaluation-data-and-dynamic-benchmarks) · [Evaluation Pitfalls and Goodhart Failure Modes](eval_design.md#evaluation-pitfalls-and-goodhart-failure-modes)

### [gen_retrieval_metrics.md](gen_retrieval_metrics.md)
[Exact Match, Normalization, and N-Gram Metrics](gen_retrieval_metrics.md#exact-match-normalization-and-n-gram-metrics) · [Semantic Similarity and Embedding Metrics](gen_retrieval_metrics.md#semantic-similarity-and-embedding-metrics) · [Ranking and Retrieval Metrics](gen_retrieval_metrics.md#ranking-and-retrieval-metrics) · [RAG Evaluation and Faithfulness Metrics](gen_retrieval_metrics.md#rag-evaluation-and-faithfulness-metrics) · [Calibration, Perplexity, and Distribution Metrics](gen_retrieval_metrics.md#calibration-perplexity-and-distribution-metrics)

### [agentic_metrics.md](agentic_metrics.md)
[Task Completion and Outcome Verification](agentic_metrics.md#task-completion-and-outcome-verification) · [Pass@k vs Pass^k Reliability Metrics](agentic_metrics.md#passk-vs-passk-reliability-metrics) · [Trajectory Efficiency and Tool-Use Accuracy](agentic_metrics.md#trajectory-efficiency-and-tool-use-accuracy) · [Cost, Latency, and Token-Budget Metrics](agentic_metrics.md#cost-latency-and-token-budget-metrics) · [Evaluating Non-Deterministic Agents at Scale](agentic_metrics.md#evaluating-non-deterministic-agents-at-scale)

### [llm_as_judge.md](llm_as_judge.md)
[Pointwise, Pairwise, and Reference-Guided Judging](llm_as_judge.md#pointwise-pairwise-and-reference-guided-judging) · [Rubric Design and Structured Scorecards](llm_as_judge.md#rubric-design-and-structured-scorecards) · [Judge Biases and Debiasing Protocols](llm_as_judge.md#judge-biases-and-debiasing-protocols) · [Inter-Rater Agreement and Judge Calibration](llm_as_judge.md#inter-rater-agreement-and-judge-calibration) · [Arena Leaderboards and Bradley-Terry Elo Ratings](llm_as_judge.md#arena-leaderboards-and-bradley-terry-elo-ratings)

---

## Cross-Cutting Evaluation Gotchas

- **Tiny benchmarks hide massive uncertainty:** With $N = 100$ binary tasks at $p = 0.5$, the 95% CI half-width is nearly `±10` percentage points — comparing models differing by `2%` without clustered SEs or paired tests is reading noise.
- **`pass@k` rises while `pass^k` collapses:** At single-trial success $p = 0.7$, `pass@5` is `99.8%` while `pass^5` (all 5 trials succeed) is `16.8%` — coding search can use `pass@k`, whereas reliable customer/production agents must report `pass^k`.
- **Contamination inflates static benchmarks silently:** Exact-match and n-gram overlap miss paraphrased, translated, or synthetic-leaked items; pair held-out private splits with rolling dynamic suites (e.g., LiveBench) and contamination probes.
- **BLEU and ROUGE miss semantic equivalence and factual flips:** Negating one word (`"approved"` vs `"not approved"`) barely moves n-gram overlap while completely reversing truth; pair lexical scores with entailment, retrieval, or rubric checks.
- **Perplexity is not comparable across tokenizers:** Changing vocabulary size shifts tokens-per-byte and NLL scale; convert to bits-per-byte (BPB) or evaluate on downstream tasks when comparing different tokenizers.
- **LLM-as-Judge position, verbosity, and self-preference biases:** Judges systematically favor slot A/B and longer responses, and may favor outputs from their own model family — always swap pair orders, report length-controlled win rates, and validate against blinded human labels.
- **Raw agreement overstates judge reliability on imbalanced data:** With 95% positive labels, a constant judge achieves 95% accuracy yet Cohen's $\kappa = 0$; report $\kappa$, Krippendorff's $\alpha$, or balanced accuracy alongside raw percent agreement.
- **Unanchored 1–10 rubrics drift across prompts and versions:** Pin concrete anchor descriptions for every score level, collect Chain-of-Thought justification before the score, and version the judge model + prompt as part of the benchmark.
- **Evaluating only the final string misses side-effect failures:** An agent that deletes production files or edits tests before printing `"Done"` fools text-only metrics — verify actual environment state after execution and track cost per *successful* task.

**Learn more:** [Adding Error Bars to Evals (arXiv:2411.00640)](https://arxiv.org/abs/2411.00640) · [LiveBench (arXiv:2406.19314)](https://arxiv.org/abs/2406.19314) · [RAGAS (arXiv:2309.15217)](https://arxiv.org/abs/2309.15217) · [τ-bench (arXiv:2406.12045)](https://arxiv.org/abs/2406.12045) · [Judging LLM-as-a-Judge (arXiv:2306.05685)](https://arxiv.org/abs/2306.05685) · [Chatbot Arena (arXiv:2403.04132)](https://arxiv.org/abs/2403.04132) · [Length-Controlled AlpacaEval (arXiv:2404.04475)](https://arxiv.org/abs/2404.04475)
