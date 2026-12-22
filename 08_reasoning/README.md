# Reasoning Models & Test-Time Compute (`08_reasoning/`)

> Scope: thinking-token reasoning models (R1/o1/o3/QwQ), cold-start & RLVR training dynamics, reasoning-trace & on-policy self-distillation, Best-of-N (canonical), PRM-guided search, and inference-time compute scaling laws. · **Prereqs:** [00_math/README.md](../00_math/README.md) · [04_llm_training/README.md](../04_llm_training/README.md) · [06_rl/README.md](../06_rl/README.md) · [07_rl_for_llms/README.md](../07_rl_for_llms/README.md) · **Style Guide:** [STYLE.md](../STYLE.md) · **Source:** HG Part III + reasoning literature

## How These Topics Connect

```mermaid
flowchart LR
    RL["07_rl_for_llms/<br/>GRPO, DAPO, RLVR, PRM"]
    RM["reasoning_models.md<br/>R1, o1/o3, QwQ, Distill"]
    RLR["rl_for_reasoning.md<br/>Cold-Start, Dynamics, Data"]
    TTS["test_time_scaling.md<br/>BoN, Majority, PRM Search"]
    EVAL["09_evaluation/<br/>Benchmarks, pass@k"]

    RL -->|"Verifiable RL"| RLR
    RLR -->|"Trained weights"| RM
    RM -->|"Teacher traces"| RM
    RM -->|"Thinking budget"| TTS
    RL -->|"PRM / verifier"| TTS
    TTS -->|"Compute-optimal eval"| EVAL
    RM -->|"Reasoning accuracy"| EVAL
```

## Module Index & Locked Anchors

### [reasoning_models.md](reasoning_models.md)
[Reasoning Model Paradigm and Thinking Tokens](reasoning_models.md#reasoning-model-paradigm-and-thinking-tokens) · [DeepSeek R1 and R1-Zero Training Pipeline](reasoning_models.md#deepseek-r1-and-r1-zero-training-pipeline) · [OpenAI o1, o3, and QwQ Families](reasoning_models.md#openai-o1-o3-and-qwq-families) · [Reasoning-Trace Distillation and On-Policy Self-Distillation](reasoning_models.md#reasoning-trace-distillation-and-on-policy-self-distillation) · [Overthinking, Faithfulness, and Reasoning Failure Modes](reasoning_models.md#overthinking-faithfulness-and-reasoning-failure-modes)

### [rl_for_reasoning.md](rl_for_reasoning.md)
[Cold-Start SFT vs Pure RL Emergence](rl_for_reasoning.md#cold-start-sft-vs-pure-rl-emergence) · [Long-CoT RLVR Training Dynamics](rl_for_reasoning.md#long-cot-rlvr-training-dynamics) · [Data Quality and Outcome-Based Reasoning RL](rl_for_reasoning.md#data-quality-and-outcome-based-reasoning-rl) · [Training-Time Reasoning Scaling Laws](rl_for_reasoning.md#training-time-reasoning-scaling-laws) · [Test-Time Adaptation and Harness Learning](rl_for_reasoning.md#test-time-adaptation-and-harness-learning)

### [test_time_scaling.md](test_time_scaling.md)
[Parallel vs Sequential Test-Time Compute](test_time_scaling.md#parallel-vs-sequential-test-time-compute) · [Best-of-N Sampling and Majority Voting](test_time_scaling.md#best-of-n-sampling-and-majority-voting) · [PRM-Guided Beam Search and MCTS](test_time_scaling.md#prm-guided-beam-search-and-mcts) · [Iterative Self-Refinement and Verifier Loops](test_time_scaling.md#iterative-self-refinement-and-verifier-loops) · [Inference-Time Compute Scaling Laws and Allocation](test_time_scaling.md#inference-time-compute-scaling-laws-and-allocation)

---

## Cross-Cutting Reasoning & Test-Time Compute Gotchas

- **Hidden reasoning tokens still bill and consume KV cache:** Reasoning traces of `4k–32k` tokens dominate time to first *answer* token, output-token billing, and serving memory — never size budgets or latency SLAs from visible final-answer length alone.
- **Pure RLVR struggles with readability and language mixing:** DeepSeek-R1-Zero discovered verification and backtracking without SFT, yet mixed languages and emitted unreadable prose; a small cold-start SFT stage plus R1's language-consistency reward fixes readability and mixing before RLVR.
- **RL sharpens existing pass@k rather than universally creating new skills:** Large-budget `pass@k` of the base model can match or exceed the RL-tuned checkpoint, while RL dramatically raises `pass@1` — evaluate both before claiming capability creation.
- **Overthinking wastes budget and can flip right answers wrong:** On trivial tasks, forced long `<think>` blocks add latency and induce self-doubt; match thinking budget (or budget-forcing) to estimated problem difficulty.
- **Chain-of-thought faithfulness is not guaranteed:** Verbalized reasoning can omit decisive cues or rationalize a pre-selected answer; treat CoT as a helpful scratchpad and safety signal to audit, never a ground-truth causal trace.
- **Best-of-N saturates and then reverses under learned scorers:** With a reward model instead of an exact verifier, increasing $N$ exploits RM errors (Goodhart curve) — track gold accuracy against $D_{\mathrm{KL}}(\pi_{\mathrm{BoN}} \Vert \pi_{\mathrm{init}}) = \ln N - (N-1)/N$ (exact only without ties, otherwise an upper bound).
- **Off-policy reasoning distillation drops student accuracy on hard steps:** Imitating a far larger teacher's traces induces exposure bias when the student slips off-trajectory; on-policy distillation (GKD-style) queries the teacher on student-generated prefixes.
- **Untrained self-critique is unreliable without an external verifier:** Pure self-critique loops often turn correct answers into wrong ones or cycle when the model cannot reliably detect its own mistakes; ground refinement in tests, compilers, or verifiers.
- **Compute-optimal allocation depends on base pass rate:** In Snell et al. (2408.03314), easy questions benefit most from sequential revisions (and PRM beam search can hurt the easiest questions at large budgets), whereas harder questions need a mix of parallel and sequential compute or PRM beam search over Best-of-N.

**Learn more:** [DeepSeek-R1 (arXiv:2501.12948)](https://arxiv.org/abs/2501.12948) · [s1 Budget Forcing (arXiv:2501.19393)](https://arxiv.org/abs/2501.19393) · [Scaling Test-Time Compute (arXiv:2408.03314)](https://arxiv.org/abs/2408.03314) · [Large Language Monkeys (arXiv:2407.21787)](https://arxiv.org/abs/2407.21787) · [On-Policy Distillation (arXiv:2306.13649)](https://arxiv.org/abs/2306.13649) · [LIMO (arXiv:2502.03387)](https://arxiv.org/abs/2502.03387) · [Unfaithful CoT (arXiv:2505.05410)](https://arxiv.org/abs/2505.05410)
