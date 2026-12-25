# World Models (`16_world_models/`)

> Scope: latent state-space world models (RSSM/Dreamer/TD-MPC2/discrete token models), action-conditioned video world models (causal video VAEs, DiT, drift vs physical fidelity), predictive JEPA architectures (I-JEPA/V-JEPA/action-conditioned JEPA), and robotics deployment (MPC/MPPI, synthetic eval, counterfactual data, IDM/video-to-action). · **Prereqs:** [06_rl/README.md](../06_rl/README.md) · [11_generative_models/README.md](../11_generative_models/README.md) · [12_computer_vision/README.md](../12_computer_vision/README.md) · [15_robotics_embodied/README.md](../15_robotics_embodied/README.md) · **Style Guide:** [STYLE.md](../STYLE.md)

## How These Topics Connect

```mermaid
flowchart LR
    MB["06_rl/<br/>MBRL, MPC, CEM, Dyna"]
    LWM["latent_world_models.md<br/>RSSM, Dreamer, TD-MPC2"]
    VWM["video_world_models.md<br/>Causal VAE, Video DiT, Drift"]
    JEP["jepa_predictive.md<br/>V-JEPA, AC-JEPA, Collapse"]
    WMR["world_models_for_robotics.md<br/>MPPI, Synth Eval, IDM"]

    MB -->|"Dyna & short rollouts"| LWM
    LWM -->|"Latent dynamics"| WMR
    VWM -->|"Pixel rollouts & sim"| WMR
    JEP -->|"Abstract latent planning"| WMR
    LWM -->|"Reconstruction vs latent"| JEP
    VWM -->|"Spatiotemporal encoders"| JEP
```

## Module Index & Locked Anchors

### [latent_world_models.md](latent_world_models.md)
[Recurrent State-Space Models and Stochastic Latents](latent_world_models.md#recurrent-state-space-models-and-stochastic-latents) · [Dreamer Imagination Rollouts and Actor-Critic Learning](latent_world_models.md#dreamer-imagination-rollouts-and-actor-critic-learning) · [TD-MPC and Implicit Latent Dynamics Planning](latent_world_models.md#td-mpc-and-implicit-latent-dynamics-planning) · [Discrete Token World Models and Transformer Dynamics](latent_world_models.md#discrete-token-world-models-and-transformer-dynamics) · [Latent Representation Collapse and Reconstruction Tradeoffs](latent_world_models.md#latent-representation-collapse-and-reconstruction-tradeoffs)

### [video_world_models.md](video_world_models.md)
[Spatiotemporal Compression and Causal Video VAEs](video_world_models.md#spatiotemporal-compression-and-causal-video-vaes) · [DiT Video Architectures and Spatiotemporal Attention](video_world_models.md#dit-video-architectures-and-spatiotemporal-attention) · [Action-Conditioned and Interactive Video World Models](video_world_models.md#action-conditioned-and-interactive-video-world-models) · [Long-Horizon Drift, Exposure Bias, and Error Accumulation](video_world_models.md#long-horizon-drift-exposure-bias-and-error-accumulation) · [Physical Plausibility vs Visual Fidelity in Video Models](video_world_models.md#physical-plausibility-vs-visual-fidelity-in-video-models)

### [jepa_predictive.md](jepa_predictive.md)
[Joint-Embedding Predictive Architecture Foundations](jepa_predictive.md#joint-embedding-predictive-architecture-foundations) · [V-JEPA and Spatiotemporal Masking in Video](jepa_predictive.md#v-jepa-and-spatiotemporal-masking-in-video) · [Action-Conditioned JEPA and Latent Planning](jepa_predictive.md#action-conditioned-jepa-and-latent-planning) · [Handling Stochasticity and Multimodal Futures in JEPA](jepa_predictive.md#handling-stochasticity-and-multimodal-futures-in-jepa) · [JEPA vs Generative Reconstruction World Models](jepa_predictive.md#jepa-vs-generative-reconstruction-world-models)

### [world_models_for_robotics.md](world_models_for_robotics.md)
[Model-Predictive Planning in Learned World Models](world_models_for_robotics.md#model-predictive-planning-in-learned-world-models) · [Synthetic Policy Evaluation with World Models](world_models_for_robotics.md#synthetic-policy-evaluation-with-world-models) · [World Models for Data Augmentation and Counterfactual Rollouts](world_models_for_robotics.md#world-models-for-data-augmentation-and-counterfactual-rollouts) · [Inverse Dynamics Models and Video-to-Action Pretraining](world_models_for_robotics.md#inverse-dynamics-models-and-video-to-action-pretraining) · [Deployment Limits, Latency, and Safety of Embodied World Models](world_models_for_robotics.md#deployment-limits-latency-and-safety-of-embodied-world-models)

---

## Cross-Cutting World-Model Gotchas

- **Pretty video frames do not prove accurate dynamics:** Low FVD and crisp textures often hide object teleportation, missing contacts, or ignored actions — evaluate world models by action-following sensitivity, closed-loop return, or correlation with real policy rankings rather than pixel aesthetics alone.
- **Compounding error kills long imagination rollouts:** Autoregressive steps drift off the training manifold quickly; keep imagination horizons short (e.g., 15 steps in Dreamer, receding-horizon replanning in MPC), or train with noisy or self-generated histories (Diffusion Forcing, Self Forcing).
- **Non-causal video VAEs leak future frames into the present:** Standard 3D convolutions with symmetric temporal padding encode future observations into earlier latent tokens, cheating during training and breaking interactive frame-by-frame rollouts — use causal temporal padding throughout the encoder and decoder and normalize each frame separately, because GroupNorm over the clip leaks the future too.
- **Posterior vs prior KL balancing controls RSSM collapse:** Updating posterior and prior equally can either blur the dynamics prior or collapse the posterior to a trivial noise source; use DreamerV2's 0.8/0.2 split without free bits, or DreamerV3's 1/0.1 with each KL clipped at 1 nat, rather than mixing the two recipes.
- **Deterministic regression fails on multimodal futures:** Under stochastic contact, L2 averages distinct modes into an invalid blend while L1 takes coordinate-wise medians that can still assemble an impossible vector in higher dimensions; model stochasticity via discrete/categorical latents (RSSM), diffusion/flow sampling, or latent conditioning variables (JEPA $z$).
- **Policy optimization exploits blind spots in learned simulators:** Just like reward hacking, actors and planners gravitate toward model hallucinations with inflated predicted reward or goal similarity; penalize ensemble disagreement, constrain actions to data support, and always re-validate on the real environment.
- **Inverse dynamics models miss forces and latch onto camera motion:** the same two frames can come from different forces, and latent codes describe whatever moves most. Prefer static or stabilized cameras, record force or touch, and fine-tune on real action labels.
- **High inference latency breaks real-time MPC planning:** Evaluating hundreds of candidate action trajectories through a large video diffusion model takes seconds to minutes per step; reserve heavy video models for offline evaluation, augmentation, or high-level subgoals, and keep fast latent models in the control loop. Even latent models are not automatically fast: V-JEPA 2-AC still needs 16 s per action.

**Learn more:** [World Models (arXiv:1803.10122)](https://arxiv.org/abs/1803.10122) · [PlaNet / RSSM (arXiv:1811.04551)](https://arxiv.org/abs/1811.04551) · [DreamerV3 (arXiv:2301.04104)](https://arxiv.org/abs/2301.04104) · [TD-MPC2 (arXiv:2310.16828)](https://arxiv.org/abs/2310.16828) · [UniSim (arXiv:2310.06114)](https://arxiv.org/abs/2310.06114) · [Genie (arXiv:2402.15391)](https://arxiv.org/abs/2402.15391) · [Diffusion Forcing (arXiv:2407.01392)](https://arxiv.org/abs/2407.01392) · [I-JEPA (arXiv:2301.08243)](https://arxiv.org/abs/2301.08243) · [DINO-WM (arXiv:2411.04983)](https://arxiv.org/abs/2411.04983) · [DayDreamer (arXiv:2206.14176)](https://arxiv.org/abs/2206.14176)
