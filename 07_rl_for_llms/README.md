# RL for LLMs, Alignment & Post-Training Systems (`07_rl_for_llms/`)

> Scope: token-level RLHF & RLVR pipelines, reward models & PRMs/ORMs, LLM PPO/GRPO/DAPO/RLOO, DPO/IPO/SimPO/KTO/ORPO, 4-model training systems & veRL, multi-turn agentic RL, and synthetic task/verifier curricula. · **Prereqs:** [00_math/README.md](../00_math/README.md) · [03_transformers/README.md](../03_transformers/README.md) · [04_llm_training/README.md](../04_llm_training/README.md) · [05_llm_systems/README.md](../05_llm_systems/README.md) · [06_rl/README.md](../06_rl/README.md) · **Style Guide:** [STYLE.md](../STYLE.md) · **Source:** HG Part II + post-training literature

## How These Topics Connect

```mermaid
flowchart LR
    PIPE["rlhf_pipeline.md<br/>Token MDP, 4-Model, KL"]
    RM["reward_models.md<br/>BT, ORM/PRM, RLVR, Goodhart"]
    PO["policy_optimization.md<br/>PPO, GRPO, DAPO, RLOO"]
    PREF["preference_optimization.md<br/>DPO, IPO, SimPO, KTO, ORPO"]
    SYS["rl_training_systems.md<br/>Colocated, Async, veRL"]
    AG["agentic_rl.md<br/>Tool MDP, Env Mask, Sandbox"]
    SYN["synthetic_data.md<br/>Tasks, Verifiers, STaR, Curricula"]

    PIPE -->|"Reward signal"| RM
    PIPE -->|"Online RL"| PO
    PIPE -->|"Offline preference"| PREF
    RM -->|"Scalar / step rewards"| PO
    RM -->|"Preference pairs"| PREF
    PO -->|"4-model & rollout load"| SYS
    PO -->|"Multi-turn rollouts"| AG
    SYN -->|"Tasks & verifiers"| RM
    SYN -->|"Curricula & self-play"| AG
    SYS -->|"High-throughput rollouts"| AG
```

## Module Index & Locked Anchors

### [rlhf_pipeline.md](rlhf_pipeline.md)
[Text Generation as a Token-Level MDP](rlhf_pipeline.md#text-generation-as-a-token-level-mdp) · [Four-Model RLHF Pipeline](rlhf_pipeline.md#four-model-rlhf-pipeline) · [KL-Regularized Objective and Optimal Policy](rlhf_pipeline.md#kl-regularized-objective-and-optimal-policy) · [RLHF vs RLVR Paradigms](rlhf_pipeline.md#rlhf-vs-rlvr-paradigms) · [Alignment Tax, Mode Collapse, and Theoretical Limits](rlhf_pipeline.md#alignment-tax-mode-collapse-and-theoretical-limits)

### [reward_models.md](reward_models.md)
[Bradley-Terry Pairwise Preference Modeling](reward_models.md#bradley-terry-pairwise-preference-modeling) · [Reward Model Architectures and Training Tricks](reward_models.md#reward-model-architectures-and-training-tricks) · [Outcome vs Process Reward Models](reward_models.md#outcome-vs-process-reward-models) · [Rule-Based Verifiers for RLVR](reward_models.md#rule-based-verifiers-for-rlvr) · [Multi-Objective and Listwise Reward Aggregation](reward_models.md#multi-objective-and-listwise-reward-aggregation) · [Reward Overoptimization and Goodhart Dynamics](reward_models.md#reward-overoptimization-and-goodhart-dynamics)

### [policy_optimization.md](policy_optimization.md)
[Token-Level LLM PPO and KL Penalty Variants](policy_optimization.md#token-level-llm-ppo-and-kl-penalty-variants) · [Group Relative Policy Optimization](policy_optimization.md#group-relative-policy-optimization) · [DAPO and Dr GRPO Fixes](policy_optimization.md#dapo-and-dr-grpo-fixes) · [RLOO and REINFORCE++ Baselines](policy_optimization.md#rloo-and-reinforce-baselines) · [Sequence-Level and Clipped Importance Ratios](policy_optimization.md#sequence-level-and-clipped-importance-ratios) · [LLM RL Optimizer Settings and Training Diagnostics](policy_optimization.md#llm-rl-optimizer-settings-and-training-diagnostics)

### [preference_optimization.md](preference_optimization.md)
[Direct Preference Optimization](preference_optimization.md#direct-preference-optimization) · [DPO Gradient Mechanics and Implicit Reward](preference_optimization.md#dpo-gradient-mechanics-and-implicit-reward) · [Online and Iterative DPO](preference_optimization.md#online-and-iterative-dpo) · [IPO and SimPO Objectives](preference_optimization.md#ipo-and-simpo-objectives) · [KTO and Unpaired Preference Learning](preference_optimization.md#kto-and-unpaired-preference-learning) · [ORPO and DPO Failure Modes](preference_optimization.md#orpo-and-dpo-failure-modes)

### [rl_training_systems.md](rl_training_systems.md)
[Four-Model Memory Footprint and Placement](rl_training_systems.md#four-model-memory-footprint-and-placement) · [Colocated vs Disaggregated RL Architectures](rl_training_systems.md#colocated-vs-disaggregated-rl-architectures) · [Rollout Generation Bottleneck and Stragglers](rl_training_systems.md#rollout-generation-bottleneck-and-stragglers) · [Weight Synchronization and Sleep-Mode Offloading](rl_training_systems.md#weight-synchronization-and-sleep-mode-offloading) · [Async RL, Off-Policy Staleness, and DualKV](rl_training_systems.md#async-rl-off-policy-staleness-and-dualkv) · [Hybrid RL Engines and Fault-Tolerant Checkpointing](rl_training_systems.md#hybrid-rl-engines-and-fault-tolerant-checkpointing)

### [agentic_rl.md](agentic_rl.md)
[Multi-Turn Tool-Use MDP and Trajectory Buffers](agentic_rl.md#multi-turn-tool-use-mdp-and-trajectory-buffers) · [Environment Output Masking in Agentic RL](agentic_rl.md#environment-output-masking-in-agentic-rl) · [Long-Horizon Credit Assignment and Step Rewards](agentic_rl.md#long-horizon-credit-assignment-and-step-rewards) · [Sandboxed Execution Environments and Determinism](agentic_rl.md#sandboxed-execution-environments-and-determinism) · [Harness Distillation and Multi-Harness RL](agentic_rl.md#harness-distillation-and-multi-harness-rl) · [Agentic RL Failure Modes and Reward Gaming](agentic_rl.md#agentic-rl-failure-modes-and-reward-gaming)

### [synthetic_data.md](synthetic_data.md)
[Synthetic Task and Environment Generation](synthetic_data.md#synthetic-task-and-environment-generation) · [Programmatic Verifier Co-Generation](synthetic_data.md#programmatic-verifier-co-generation) · [Rejection Sampling Fine-Tuning and STaR](synthetic_data.md#rejection-sampling-fine-tuning-and-star) · [Difficulty Calibration and Failure-Driven Curricula](synthetic_data.md#difficulty-calibration-and-failure-driven-curricula) · [Self-Play Proposer-Solver Loops and Collapse Prevention](synthetic_data.md#self-play-proposer-solver-loops-and-collapse-prevention)

---

## Cross-Cutting LLM RL & Alignment Gotchas

- **KL estimator and gradient can disagree:** $k_3 = r - \ln r - 1$ (with $r = \pi_{\mathrm{ref}}/\pi_\theta$) is a low-variance *monitor* of $D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\mathrm{ref}})$ near the reference, but backpropagated as a plain loss on sampled tokens it optimizes $D_{\mathrm{KL}}(\pi_{\mathrm{ref}} \Vert \pi_\theta)$; to penalize $D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\mathrm{ref}})$, use detached $k_1$ in the reward, $k_2$ as a loss, or $\rho_t k_3$.
- **Rollout-vs-train logprob mismatch silently corrupts PPO/GRPO:** Sampling at temperature $T$ with vLLM/SGLang kernels and training in FSDP/Megatron at different precision, batch layout, or $T = 1$ makes even step-0 importance ratios deviate from `1.0`. Always divide training logits by the rollout $T$ and monitor `kl` / `clip_frac`.
- **GRPO length bias & zero-std groups:** Dividing by per-sequence response length gives shorter correct answers larger per-token updates and under-penalizes longer wrong answers, driving wrong-answer length inflation (fixed in Dr. GRPO); groups where all $G$ rollouts pass or all fail produce zero advantage and wasted compute (DAPO dynamic sampling).
- **DPO simultaneous likelihood drop:** Standard DPO optimizes only the margin $\beta_{\mathrm{KL}}(\Delta_w - \Delta_l)$, so *both* chosen and rejected log-probabilities can fall together while margin widens — monitor chosen reward accuracy AND raw logprob trends, not just loss.
- **Bradley-Terry shift invariance & annotator length bias:** Adding a constant to every RM score leaves $\mathcal{L}_{\mathrm{BT}}$ unchanged, so raw RM scores drift arbitrarily unless normalized or margin-regularized. Separately, human and judge annotators tend to prefer longer responses, inducing length bias that requires length-balanced pairs or debiasing.
- **Four-model RLHF memory blows up before compute does:** Holding actor, reference, critic, and reward models plus optimizer states exceeds a single 8x80GB node fast at 70B scale; prefer critic-free GRPO/RLOO or offload frozen reference/RM and use sleep-mode weight sync in colocated stacks.
- **Generation stragglers dominate synchronous RL step time:** One 16k-token reasoning rollout stalls the entire batch waiting for all workers to finish before the gradient update; chunked/async rollout pools with bounded off-policy staleness restore GPU utilization.
- **Forgetting environment-output masking in agentic RL:** Applying policy-gradient loss to tool stdout, search snippets, or compiler errors trains the LLM to *predict* deterministic external text rather than invoke tools — mask every token the policy did not sample, by provenance rather than role.
- **Self-play and verifier co-generation collapse easily:** Weak or LLM-generated tests reward format gaming, empty stubs, or tautological assertions; validate verifiers with adversarial negative tests and anchor curricula with held-out ground-truth evals.

**Learn more:** [InstructGPT (arXiv:2203.02155)](https://arxiv.org/abs/2203.02155) · [Approximating KL Divergence (Schulman)](http://joschu.net/blog/kl-approx.html) · [DeepSeekMath / GRPO (arXiv:2402.03300)](https://arxiv.org/abs/2402.03300) · [DPO (arXiv:2305.18290)](https://arxiv.org/abs/2305.18290) · [HybridFlow / veRL (arXiv:2409.19256)](https://arxiv.org/abs/2409.19256) · [RAGEN (arXiv:2504.20073)](https://arxiv.org/abs/2504.20073) · [Ultra-Scale Playbook (HF)](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
