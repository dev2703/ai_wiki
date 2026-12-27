# Robotics & Embodied AI (`15_robotics_embodied/`)

> Scope: SE(3) geometry/kinematics/control, imitation & action chunking, diffusion/flow/FAST/3D visuomotor policies, Vision-Language-Action (VLA) models, sim2real & robot datasets (OXE), and embodied reasoning & evaluation protocols. · **Prereqs:** [06_rl/README.md](../06_rl/README.md) · [11_generative_models/README.md](../11_generative_models/README.md) · [12_computer_vision/README.md](../12_computer_vision/README.md) · [14_multimodal_vlm/README.md](../14_multimodal_vlm/README.md) · [18_physical_foundations/README.md](../18_physical_foundations/README.md) · **Style Guide:** [STYLE.md](../STYLE.md)

## How These Topics Connect

```mermaid
flowchart LR
    BAS["robotics_basics.md<br/>SE3, IK, PID, Contact"]
    LRN["robot_learning.md<br/>Teleop, ACT, HG-DAgger"]
    POL["policy_architectures.md<br/>Diffusion, Flow, FAST, 3D"]
    VLA["vla_models.md<br/>RT-2, OpenVLA, pi0, GR00T N1"]
    SIM["sim2real_data.md<br/>Sim, DR, Twins, OXE"]
    EVL["embodied_reasoning_eval.md<br/>SayCan, ECoT, SIMPLER"]
    WM["16_world_models/<br/>RSSM, Video, JEPA"]

    BAS -->|"Frames & action spaces"| LRN
    LRN -->|"Chunking & BC"| POL
    POL -->|"Action heads"| VLA
    SIM -->|"Multi-robot data"| VLA
    VLA -->|"Grounded subtasks"| EVL
    SIM -->|"Sim rollouts"| WM
    WM -->|"Planning & synthetic eval"| EVL
```

## Module Index & Locked Anchors

### [robotics_basics.md](robotics_basics.md)
[Coordinate Frames, SE3 Transforms, and Rotations](robotics_basics.md#coordinate-frames-se3-transforms-and-rotations) · [Forward and Inverse Kinematics and Jacobians](robotics_basics.md#forward-and-inverse-kinematics-and-jacobians) · [Control Loops, PID, Impedance, and Whole-Body Control](robotics_basics.md#control-loops-pid-impedance-and-whole-body-control) · [Action Spaces, Proprioception, and State Representations](robotics_basics.md#action-spaces-proprioception-and-state-representations) · [State Estimation, Contact Dynamics, and Safety Limits](robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits)

### [robot_learning.md](robot_learning.md)
[Teleoperation, Demonstrations, and Imitation in Robotics](robot_learning.md#teleoperation-demonstrations-and-imitation-in-robotics) · [Action Chunking and Temporal Ensembling](robot_learning.md#action-chunking-and-temporal-ensembling) · [Multimodal Action Distributions and Mode Averaging](robot_learning.md#multimodal-action-distributions-and-mode-averaging) · [Interactive Corrections, HG-DAgger, and Online RL Fine-Tuning](robot_learning.md#interactive-corrections-hg-dagger-and-online-rl-fine-tuning) · [Offline-to-Online Robot RL and Visual Reward Learning](robot_learning.md#offline-to-online-robot-rl-and-visual-reward-learning)

### [policy_architectures.md](policy_architectures.md)
[Diffusion Policy for Visuomotor Control](policy_architectures.md#diffusion-policy-for-visuomotor-control) · [Flow-Matching and Consistency Action Policies](policy_architectures.md#flow-matching-and-consistency-action-policies) · [Autoregressive Action Tokenization and FAST](policy_architectures.md#autoregressive-action-tokenization-and-fast) · [3D Point-Cloud and Equivariant Visuomotor Policies](policy_architectures.md#3d-point-cloud-and-equivariant-visuomotor-policies) · [Observation Conditioning, History Windows, and Real-Time Latency](policy_architectures.md#observation-conditioning-history-windows-and-real-time-latency)

### [vla_models.md](vla_models.md)
[Vision-Language-Action Model Paradigm](vla_models.md#vision-language-action-model-paradigm) · [Discrete Action Tokens vs Continuous Action Experts](vla_models.md#discrete-action-tokens-vs-continuous-action-experts) · [Cross-Embodiment Action Spaces and Morphology Alignment](vla_models.md#cross-embodiment-action-spaces-and-morphology-alignment) · [VLA Pretraining, Co-Training, and Post-Training Recipes](vla_models.md#vla-pretraining-co-training-and-post-training-recipes) · [Hierarchical Dual-System Control for Fast and Slow VLAs](vla_models.md#hierarchical-dual-system-control-for-fast-and-slow-vlas) · [VLA Generalization, OOD Failure Modes, and Inference Deployment](vla_models.md#vla-generalization-ood-failure-modes-and-inference-deployment)

### [sim2real_data.md](sim2real_data.md)
[Physics Simulation Engines and Contact Fidelity](sim2real_data.md#physics-simulation-engines-and-contact-fidelity) · [Domain Randomization and System Identification](sim2real_data.md#domain-randomization-and-system-identification) · [Real-to-Sim Reconstruction and Digital Twins](sim2real_data.md#real-to-sim-reconstruction-and-digital-twins) · [Robot Datasets, OXE, and Scaling Data Collection](sim2real_data.md#robot-datasets-oxe-and-scaling-data-collection) · [Data Quality, Action Normalization, and Leakage in Robot Learning](sim2real_data.md#data-quality-action-normalization-and-leakage-in-robot-learning)

### [embodied_reasoning_eval.md](embodied_reasoning_eval.md)
[Task Planning, Affordances, and SayCan Grounding](embodied_reasoning_eval.md#task-planning-affordances-and-saycan-grounding) · [Embodied Chain-of-Thought and Subtask Decomposition](embodied_reasoning_eval.md#embodied-chain-of-thought-and-subtask-decomposition) · [Closed-Loop Failure Detection and Recovery](embodied_reasoning_eval.md#closed-loop-failure-detection-and-recovery) · [Simulation Benchmarks and SIMPLER Evaluation](embodied_reasoning_eval.md#simulation-benchmarks-and-simpler-evaluation) · [Real-World Robot Evaluation Protocols and Statistical Rigor](embodied_reasoning_eval.md#real-world-robot-evaluation-protocols-and-statistical-rigor)

---

## Cross-Cutting Robotics & Embodied AI Gotchas

- **Quaternion sign and order bugs flip rotations silently:** Libraries disagree on `[w, x, y, z]` vs `[x, y, z, w]`, and Euler/quaternion regressions hit gimbal lock or antipodal double-cover ($q$ and $-q$ represent the same rotation) — prefer 6D rotation representations or rotation matrices inside neural networks.
- **Transform composition order and frame names cause catastrophic motion:** Mixing body-frame deltas with world-frame deltas, or left-multiplying when right-multiplying is needed, sends arms in rotated or sign-flipped directions — verify every SE(3) chain on synthetic known points and label frames explicitly (`T_world_ee`).
- **MSE behavioral cloning averages multimodal paths into collisions:** Going left or right around an obstacle averages straight into it — use action chunking with conditional VAEs (ACT), diffusion/flow action heads, or autoregressive action tokens rather than unimodal L2 regression.
- **Reusing mismatched action normalization breaks deployment:** De-normalizing policy outputs with quantiles/mean-std from a different embodiment, gripper convention (`0=open` vs `0=closed`), or dataset silently yields smooth nonsense; version normalization statistics inside the checkpoint.
- **Action-chunk boundaries jerk or react late to disturbances:** Open-loop execution of long chunks lowers compounding drift yet ignores collisions until the chunk ends; tune replanning stride, temporal ensembling, or real-time asynchronous inference carefully.
- **Cross-embodiment datasets hide incompatible control frequencies and cameras:** Merging 5 Hz and 50 Hz trajectories without resampling or labeling `dt`, wrist-vs-third-person FOVs, and delta-vs-absolute targets degrades transfer rather than helping.
- **Inference latency is part of the closed-loop dynamics:** A synchronous 200 ms VLM forward pass skips 10 commands of a 50 Hz policy loop and 200 ticks of a 1 kHz torque loop; decouple slow semantic planning from fast reactive motor control (dual-system hierarchy) and always report wall-clock latency alongside success rate.
- **Small real-world trial counts hide massive uncertainty:** At 5 successes in 10 trials the 95% Wilson interval runs from 23.7% to 76.3%, about 53 points wide — randomize starting states, run interleaved A/B trials, blind resets when possible, and log intervention counts.

**Learn more:** [6D Rotation Continuity (arXiv:1812.07035)](https://arxiv.org/abs/1812.07035) · [ACT / ALOHA (arXiv:2304.13705)](https://arxiv.org/abs/2304.13705) · [Diffusion Policy (arXiv:2303.04137)](https://arxiv.org/abs/2303.04137) · [RT-2 (arXiv:2307.15818)](https://arxiv.org/abs/2307.15818) · [OpenVLA (arXiv:2406.09246)](https://arxiv.org/abs/2406.09246) · [pi0 (arXiv:2410.24164)](https://arxiv.org/abs/2410.24164) · [Open X-Embodiment (arXiv:2310.08864)](https://arxiv.org/abs/2310.08864) · [SIMPLER (arXiv:2405.05941)](https://arxiv.org/abs/2405.05941) · [SayCan (arXiv:2204.01691)](https://arxiv.org/abs/2204.01691)
