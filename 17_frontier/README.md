# Frontier Research Snapshots (`17_frontier/`)

> Scope: dated research frontier snapshots as of 2026-12 covering long-horizon reasoning agents, generalist VLAs and humanoid robotics, real-time and latent world models, and sparse/low-precision/non-autoregressive architectures. · **Prereqs:** [04_llm_training/README.md](../04_llm_training/README.md) · [05_llm_systems/README.md](../05_llm_systems/README.md) · [07_rl_for_llms/README.md](../07_rl_for_llms/README.md) · [08_reasoning/README.md](../08_reasoning/README.md) · [09_evaluation/README.md](../09_evaluation/README.md) · [10_agentic_ai/README.md](../10_agentic_ai/README.md) · [13_state_space_models/README.md](../13_state_space_models/README.md) · [15_robotics_embodied/README.md](../15_robotics_embodied/README.md) · [16_world_models/README.md](../16_world_models/README.md) · **Style Guide:** [STYLE.md](../STYLE.md)

## How These Topics Connect

```mermaid
flowchart LR
    AG["07_rl_for_llms/ + 08_reasoning/<br/>09_evaluation/ + 10_agentic_ai/"]
    ROB["15_robotics_embodied/<br/>VLAs, Policies, Sim2Real"]
    WM["16_world_models/<br/>RSSM, Video, JEPA"]
    SYS["03_transformers/ + 04_llm_training/<br/>05_llm_systems/ + 13_state_space_models/"]

    FRA["reasoning_agents.md<br/>Long-Horizon, Self-Play, TTT"]
    FRV["robotics_vla.md<br/>Open-World VLAs, RL, Tactile"]
    FWM["world_models.md<br/>Real-Time Video, WAM, RoboJEPA"]
    FAE["architectures_efficiency.md<br/>NSA, Ultra-Sparse MoE, FP4, dLM"]

    AG -->|"Reasoning & harness base"| FRA
    ROB -->|"VLA & control base"| FRV
    WM -->|"Latent & video base"| FWM
    SYS -->|"Backbone & serving base"| FAE

    FAE -->|"Long context & fast serving"| FRA
    FAE -->|"Low-latency backbones"| FRV
    FAE -->|"Sparse & parallel decoding"| FWM
    FWM -->|"Synthetic eval & action models"| FRV
    FWM -->|"Interactive environments"| FRA
```

## Module Index & Locked Anchors

### [reasoning_agents.md](reasoning_agents.md)
[Long-Horizon Autonomous Software and Computer-Use Agents](reasoning_agents.md#long-horizon-autonomous-software-and-computer-use-agents) · [Agentic RL Scaling, Online Self-Play, and Verifiable Environments](reasoning_agents.md#agentic-rl-scaling-online-self-play-and-verifiable-environments) · [Recursive Test-Time Scaling, Latent Reasoning, and Meta-Search](reasoning_agents.md#recursive-test-time-scaling-latent-reasoning-and-meta-search) · [Continual Learning, Persistent Memory, and Test-Time Adaptation](reasoning_agents.md#continual-learning-persistent-memory-and-test-time-adaptation) · [Frontier Agent Evaluation, Contamination, and Security Arms Race](reasoning_agents.md#frontier-agent-evaluation-contamination-and-security-arms-race)

### [robotics_vla.md](robotics_vla.md)
[Generalist VLA Scaling and Open-World Zero-Shot Control](robotics_vla.md#generalist-vla-scaling-and-open-world-zero-shot-control) · [Post-Training VLAs with Online RL and Preference Feedback](robotics_vla.md#post-training-vlas-with-online-rl-and-preference-feedback) · [Humanoid Whole-Body Locomotion and Dexterous Manipulation](robotics_vla.md#humanoid-whole-body-locomotion-and-dexterous-manipulation) · [Tactile, Force, and Audio Multimodal Embodied Foundation Models](robotics_vla.md#tactile-force-and-audio-multimodal-embodied-foundation-models) · [Robot Data Scaling Laws, Human Video Transfer, and Real-World Bottlenecks](robotics_vla.md#robot-data-scaling-laws-human-video-transfer-and-real-world-bottlenecks)

### [world_models.md](world_models.md)
[Real-Time Interactive Video World Models and Autoregressive Diffusion](world_models.md#real-time-interactive-video-world-models-and-autoregressive-diffusion) · [World Action Models and Unified Video-Policy Foundation Models](world_models.md#world-action-models-and-unified-video-policy-foundation-models) · [3D-Consistent and Physics-Grounded Generative Simulators](world_models.md#3d-consistent-and-physics-grounded-generative-simulators) · [Scaling Predictive Latent World Models and Action-Conditioned JEPAs](world_models.md#scaling-predictive-latent-world-models-and-action-conditioned-jepas) · [Closing the Sim-to-Real Verification Gap with Learned Evaluators](world_models.md#closing-the-sim-to-real-verification-gap-with-learned-evaluators)

### [architectures_efficiency.md](architectures_efficiency.md)
[Native Sparse Attention and Sub-Quadratic Long-Context Backbones](architectures_efficiency.md#native-sparse-attention-and-sub-quadratic-long-context-backbones) · [Ultra-Sparse Fine-Grained MoE and Auxiliary-Loss-Free Routing](architectures_efficiency.md#ultra-sparse-fine-grained-moe-and-auxiliary-loss-free-routing) · [FP8, FP4, and Sub-4-Bit Native Training and Inference](architectures_efficiency.md#fp8-fp4-and-sub-4-bit-native-training-and-inference) · [Diffusion Language Models and Non-Autoregressive Parallel Decoding](architectures_efficiency.md#diffusion-language-models-and-non-autoregressive-parallel-decoding) · [Next-Generation Optimizers, Scaling Laws, and Disaggregated Inference Systems](architectures_efficiency.md#next-generation-optimizers-scaling-laws-and-disaggregated-inference-systems)

---

## Cross-Cutting Frontier Gotchas (as of 2026-12)

- **Every frontier claim expires without a date:** Quote month and year (`as of 2026-12`), distinguish peer-reviewed results from fresh preprints and vendor self-reports, and expect leaderboard rankings to shift within quarters.
- **Coding and agent benchmarks go stale within months:** OpenAI dropped SWE-bench Verified in February 2026 after finding flawed tests and memorization, then retracted its SWE-Bench Pro recommendation in July 2026 (~30% broken tasks). The repaired SWE-Bench Pro V2 (September 2026) is already 99% solved by the best model, against 82% on Scale AI's private set — verify benchmark integrity and contamination before trusting headline scores.
- **Adaptive attacks break static LLM defenses:** Defenses claiming near-zero bypass rates under static prompts routinely exceed 90% bypass under adaptive gradient, RL, or human search (`The Attacker Moves Second`, October 2025); treat architectural isolation (e.g., capability separation) as primary and prompt filters as defense-in-depth.
- **Correlation in world-model evaluators hides per-trial errors:** Exact policy rank order can coexist with high per-trial verdict disagreement (e.g., 46% wrong per-trial verdicts in `Correlation Is Not Agreement`, December 2026 preprint) — calibrate synthetic evaluators with paired real hardware rollouts.
- **Real-time video generation does not equal persistent memory:** `LingBot-World 2.0` (arXiv, July 2026) streams 720p at 60 fps, yet its authors say that revisited regions tend to be regenerated rather than recalled. Recall needs its own mechanism: retrieved past frames (`Matrix-Game 3.0`, technical report, April 2026) or an explicit 3D map (`Ithaca`, arXiv, December 2026), which runs at about one frame per second.
- **Diversity beats repetition, but the power law is a single-task result:** In `Data Scaling Laws in Imitation Learning` (ICLR, April 2025) the error on a task fell as a power law in the number of environment-object pairs, while the number of demonstrations showed no clear power law. For generalists the evidence is ablations: in `pi0.7` (CoRL, November 2026) removing the 20% of data with the most varied tasks hurt unseen tasks more than removing a random 20%. Adding touch is no automatic fix for contact: on familiar sensors in `FTP-1` (CoRL, November 2026), pi0.5 without touch averaged 45.3%, ahead of two touch models without tactile pretraining (35.8% and 41.6%) but behind FTP-1 (62.5%).
- **FP4 training recipes are not portable:** On an 8B model, quantizing weight gradients in MXFP4 still converges but needs 26–27% more tokens than FP8. Adding stochastic rounding or a randomized Hadamard rotation stops it from converging, while a deterministic rotation cuts the overhead to 8–9% (`arXiv:2605.09825`, v4, August 2026). NVIDIA's randomized recipe did converge in MXFP4 on another 8B model with its last blocks in BF16 (`arXiv:2509.25149`, v2, March 2026), so test a recipe on your own model.
- **Agentic workloads invert inference bottlenecks:** Long multi-turn trajectories with high KV-cache reuse shift pressure from compute to storage-to-GPU bandwidth (`DualPath`, February 2026), and hybrid attention/MoE stacks require measuring real end-to-end throughput rather than active parameter counts alone.

**Learn more:** [OSWorld 2.0 (arXiv:2606.29537)](https://arxiv.org/abs/2606.29537) · [Self-Play SWE-RL (arXiv:2512.18552)](https://arxiv.org/abs/2512.18552) · [pi0.7 (arXiv:2604.15483)](https://arxiv.org/abs/2604.15483) · [EgoScale (arXiv:2602.16710)](https://arxiv.org/abs/2602.16710) · [Genie 3](https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/) · [DreamZero (arXiv:2602.15922)](https://arxiv.org/abs/2602.15922) · [RoboJEPA (arXiv:2610.10515)](https://arxiv.org/abs/2610.10515) · [Correlation Is Not Agreement (arXiv:2612.26425)](https://arxiv.org/abs/2612.26425) · [LingBot-World 2.0 (arXiv:2607.07534)](https://arxiv.org/abs/2607.07534) · [Matrix-Game 3.0 (arXiv:2604.08995)](https://arxiv.org/abs/2604.08995) · [Ithaca (arXiv:2612.06631)](https://arxiv.org/abs/2612.06631) · [Data Scaling Laws (arXiv:2410.18647)](https://arxiv.org/abs/2410.18647) · [FTP-1 (arXiv:2606.13102)](https://arxiv.org/abs/2606.13102) · [DeepSeek-V3 (arXiv:2412.19437)](https://arxiv.org/abs/2412.19437) · [Kimi K3 (arXiv:2607.24653)](https://arxiv.org/abs/2607.24653) · [NVFP4 (arXiv:2509.25149)](https://arxiv.org/abs/2509.25149) · [DiffusionGemma (arXiv:2608.00146)](https://arxiv.org/abs/2608.00146) · [DualPath (arXiv:2602.21548)](https://arxiv.org/abs/2602.21548) · [OpenAI SWE-bench Verified](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) · [OpenAI SWE-Bench Pro](https://openai.com/index/separating-signal-from-noise-coding-evaluations/) · [SWE-Bench Pro V2 (arXiv:2610.24206)](https://arxiv.org/abs/2610.24206) · [The Attacker Moves Second (arXiv:2510.09023)](https://arxiv.org/abs/2510.09023) · [MXFP4 (arXiv:2605.09825)](https://arxiv.org/abs/2605.09825)
