# AI/ML Quick-Reference Wiki

A structured, quick brush-up wiki covering AI/ML concepts from foundational math all the way through LLMs, RL, agentic AI, VLAs, robotics, and world models — built for fast recall rather than long essays.

## Philosophy

- **Crisp explanations, not essays:** Every concept opens with a tight 1–3 sentence **What** summary, a **Why/When** anchor, and key equations where helpful.
- **Concrete, verified examples:** Every card includes a worked numeric, shape, code, or trace example verified before commit.
- **Deep gotchas & edge cases:** Every concept dedicates an uncapped bulleted **Gotchas & Edge Cases** section to numerical traps, degenerate cases, sign/base/shape quirks, and common ML footguns.
- **Interconnected & linked outward:** Zero academic citation clutter — concepts cross-link densely across the wiki and link out to verified external explainers for deeper reading.

See [STYLE.md](STYLE.md) for the card template, GitHub LaTeX hygiene rules, project-wide notation collisions, numerical footguns, and canonical-home anti-duplication table.

## Live Modules

### `00_math/` — Mathematical Foundations
Index & cross-cutting numerical gotchas: [00_math/README.md](00_math/README.md)

| File | Scope |
| --- | --- |
| [linear_algebra.md](00_math/linear_algebra.md) | Vectors, norms, dot product, matmul, special matrices, rank/null space, trace/det, eigen/SVD, least squares, projections, tensors/einsum |
| [calculus_autodiff.md](00_math/calculus_autodiff.md) | Gradients, directional derivatives, Jacobian/matrix calculus, chain rule, forward/reverse autodiff, Hessian, convexity, Taylor/Lipschitz, Lagrange/KKT, log-sum-exp, log-derivative trick |
| [probability_stats.md](00_math/probability_stats.md) | PMF/PDF/CDF, conditional probability, Bayes, expectation/variance/covariance, core distributions, softmax/temperature, MLE/MAP, Monte Carlo & importance sampling, LLN/CLT, Jensen/concentration bounds, bias-variance |
| [information_theory.md](00_math/information_theory.md) | Surprisal, bits vs nats, Shannon & differential entropy, cross-entropy, KL, JS/TV/Wasserstein, joint/conditional entropy, mutual information/PMI, DPI & Pinsker's inequality, perplexity, Fisher information |

### `01_classic_ml/` — Classic Machine Learning
Index & cross-cutting tabular gotchas: [01_classic_ml/README.md](01_classic_ml/README.md)

| File | Scope |
| --- | --- |
| [ml_fundamentals.md](01_classic_ml/ml_fundamentals.md) | Bias-variance, over/underfitting, splits, cross-validation, L1/L2, data leakage, scaling/encoding, class imbalance |
| [metrics.md](01_classic_ml/metrics.md) | Confusion matrix, precision/recall/F1, ROC-AUC, PR-AUC/AP, calibration/Brier/ECE, log loss, regression metrics, thresholds |
| [linear_models.md](01_classic_ml/linear_models.md) | OLS, ridge, lasso/elastic net, logistic & softmax regression, GLMs, robust regression, basis expansions |
| [trees_ensembles.md](01_classic_ml/trees_ensembles.md) | CART, split criteria, bagging/OOB, random forest/extra-trees, AdaBoost, gradient boosting, XGBoost/LightGBM/CatBoost, SHAP |
| [svm_kernels.md](01_classic_ml/svm_kernels.md) | Hard/soft-margin SVM, hinge loss, dual/support vectors, kernel trick/Mercer, RBF & common kernels, SVR/kernel ridge |
| [instance_bayes.md](01_classic_ml/instance_bayes.md) | kNN, distance metrics, curse of dimensionality, Naive Bayes, generative vs discriminative, KDE |
| [clustering_mixtures.md](01_classic_ml/clustering_mixtures.md) | k-means/k-means++, GMM/EM, hierarchical clustering, DBSCAN/HDBSCAN, spectral clustering, cluster metrics |
| [dim_reduction.md](01_classic_ml/dim_reduction.md) | PCA, kernel PCA/incremental SVD, LDA, t-SNE, UMAP, random projections & Johnson–Lindenstrauss |

### `02_deep_learning/` — Deep Learning Foundations
Index & cross-cutting PyTorch training gotchas: [02_deep_learning/README.md](02_deep_learning/README.md)

| File | Scope |
| --- | --- |
| [nn_basics.md](02_deep_learning/nn_basics.md) | Perceptron/MLP, activations (ReLU/GELU/SiLU), backprop, DL losses, universal approximation, weight tying |
| [optimizers.md](02_deep_learning/optimizers.md) | SGD+momentum, AdaGrad/RMSProp, Adam, AdamW, Muon, LR warmup & schedules, gradient clipping & AMP |
| [regularization_norm.md](02_deep_learning/regularization_norm.md) | Dropout/DropPath, BatchNorm, LayerNorm, RMSNorm, Group/Instance/WeightNorm, label smoothing/Mixup, early stopping |
| [training_dynamics.md](02_deep_learning/training_dynamics.md) | Xavier/He init, vanishing/exploding gradients, residuals, batch size/LR scaling & grad accum, double descent, grokking |
| [rnn_lstm.md](02_deep_learning/rnn_lstm.md) | Vanilla RNN/BPTT, LSTM, GRU, BiRNN/stacked, Seq2Seq/teacher forcing, Bahdanau & Luong attention |

### `03_transformers/` — Transformers & LLM Architecture
Index & cross-cutting architecture gotchas: [03_transformers/README.md](03_transformers/README.md)

| File | Scope |
| --- | --- |
| [tokenization.md](03_transformers/tokenization.md) | Subword tradeoffs, BPE/byte-level BPE, WordPiece, Unigram/SentencePiece, special tokens & chat templates, failure modes |
| [embeddings_positional.md](03_transformers/embeddings_positional.md) | Token embeddings & weight tying, sinusoidal, learned, RoPE, ALiBi, PI/NTK/YaRN context extension, NoPE |
| [attention.md](03_transformers/attention.md) | Scaled dot-product attention, causal/padding masks, MHA, MQA/GQA, MLA, cross-attention, attention sinks, pathologies |
| [transformer_block.md](03_transformers/transformer_block.md) | Enc-only/dec-only/enc-dec, pre- vs post-norm, FFN/SwiGLU, residual stream/LayerScale, param/FLOP accounting, long-context tweaks |
| [prediction_heads.md](03_transformers/prediction_heads.md) | LM head, conditional/classification heads, value & reward heads, multi-token prediction, logit soft-capping & z-loss |
| [moe.md](03_transformers/moe.md) | Sparse MoE, top-k & noisy routing, load balancing & collapse, capacity factor/token dropping, shared experts, router z-loss |

### `04_llm_training/` — LLM Training, Adaptation & Inference Methods
Index & cross-cutting training/adaptation gotchas: [04_llm_training/README.md](04_llm_training/README.md)

| File | Scope |
| --- | --- |
| [pretraining_scaling.md](04_llm_training/pretraining_scaling.md) | Next-token pretraining & data pipelines, Chinchilla scaling laws, data mixing/annealing, mid-training, loss spikes, muP |
| [sft.md](04_llm_training/sft.md) | Completion-only masking, LIMA quality principle, sequence packing, multi-task mixing, catastrophic forgetting & alignment tax, RL ceiling |
| [peft.md](04_llm_training/peft.md) | LoRA scaling/rank/targets, QLoRA, rsLoRA/LoRA+/DoRA/AdaLoRA, prefix/prompt tuning & IA3, adapter serving & merging |
| [prompting.md](04_llm_training/prompting.md) | In-context learning & few-shot, instruction hierarchy, structured output, CoT & self-consistency, sensitivity & injection |
| [decoding.md](04_llm_training/decoding.md) | Greedy & beam search, temperature, top-k/top-p/min-p, repetition penalties & contrastive decoding, constrained decoding, diversity |
| [compression.md](04_llm_training/compression.md) | Quantization fundamentals, LLM W/A quantization, pruning, knowledge distillation, low-rank/SVD compression, eval & failure modes |
| [hallucination_safety.md](04_llm_training/hallucination_safety.md) | Hallucination taxonomy & model-level detection, threat taxonomy, safety training & guardrails, helpfulness-safety tradeoff |

### `05_llm_systems/` — GPU, Kernels, Serving & Distributed Training
Index & cross-cutting systems gotchas: [05_llm_systems/README.md](05_llm_systems/README.md)

| File | Scope |
| --- | --- |
| [gpu_fundamentals.md](05_llm_systems/gpu_fundamentals.md) | SM execution model, memory hierarchy & bandwidth, roofline model, Tensor Cores & low-precision MMA, interconnects & topology |
| [flashattention.md](05_llm_systems/flashattention.md) | Standard attention HBM bottleneck, tiling & online softmax, recomputation backward, FA-2/3/4 evolution, FlexAttention & sparse kernels |
| [inference_serving.md](05_llm_systems/inference_serving.md) | KV cache sizing, prefill vs decode, PagedAttention, continuous batching & chunked prefill, prefix caching/RadixAttention, disaggregated serving |
| [speculative_decoding.md](05_llm_systems/speculative_decoding.md) | Lossless rejection sampling, acceptance rate & speedup, draft/Medusa/EAGLE/MTP, n-gram & tree verification, production serving |
| [distributed_training.md](05_llm_systems/distributed_training.md) | Collectives, DP/DDP, ZeRO & FSDP, TP/SP, PP bubble schedules, CP/Ring/EP, 3D-to-5D composition, MFU/checkpointing/fault tolerance |

### `06_rl/` — Reinforcement Learning Foundations
Index & cross-cutting RL gotchas: [06_rl/README.md](06_rl/README.md)

| File | Scope |
| --- | --- |
| [mdp_foundations.md](06_rl/mdp_foundations.md) | MDPs & returns, policies/values/advantage, Bellman equations, dynamic programming, Monte Carlo, on-policy vs off-policy |
| [value_based.md](06_rl/value_based.md) | TD learning & bootstrapping, SARSA & Q-learning, DQN & replay buffers, Double/Dueling/PER/C51 DQN, deadly triad |
| [policy_gradients.md](06_rl/policy_gradients.md) | Policy gradient theorem & REINFORCE, baselines, Actor-Critic/A2C, GAE, TRPO & PPO (canonical), DDPG/TD3/SAC |
| [exploration_rewards.md](06_rl/exploration_rewards.md) | Multi-armed bandits, $\epsilon$-greedy/UCB/Thompson, curiosity bonuses, sparse rewards & HER, PBRS, reward hacking |
| [imitation_offline.md](06_rl/imitation_offline.md) | Behavior cloning (canonical), DAgger, IRL & GAIL, offline RL distribution shift, CQL & IQL, Decision Transformer |
| [model_based_rl.md](06_rl/model_based_rl.md) | Model-based vs model-free, Dyna & learned dynamics, compounding error/MBPO, MPC/CEM, MCTS & MuZero, world-model link |

### `07_rl_for_llms/` — RL for LLMs, Alignment & Post-Training Systems
Index & cross-cutting LLM RL gotchas: [07_rl_for_llms/README.md](07_rl_for_llms/README.md)

| File | Scope |
| --- | --- |
| [rlhf_pipeline.md](07_rl_for_llms/rlhf_pipeline.md) | Token-level MDP, 4-model RLHF setup (canonical), KL-regularized optimal policy, RLHF vs RLVR, alignment tax & limits |
| [reward_models.md](07_rl_for_llms/reward_models.md) | Bradley-Terry modeling, RM architectures & tricks, ORM vs PRM (canonical), RLVR verifiers, multi-objective/listwise, Goodhart |
| [policy_optimization.md](07_rl_for_llms/policy_optimization.md) | Token-level LLM PPO & KL estimators, GRPO, DAPO & Dr. GRPO, RLOO/REINFORCE++, sequence/clipped ratios, RL optimizer diagnostics |
| [preference_optimization.md](07_rl_for_llms/preference_optimization.md) | DPO derivation & implicit reward, online/iterative DPO, IPO & SimPO, KTO unpaired learning, ORPO & DPO failure modes |
| [rl_training_systems.md](07_rl_for_llms/rl_training_systems.md) | 4-model memory & placement, colocated vs disaggregated, rollout bottleneck/stragglers, weight sync & sleep mode, async/DualKV, veRL/fault tolerance |
| [agentic_rl.md](07_rl_for_llms/agentic_rl.md) | Multi-turn tool-use MDP & trajectory buffers, environment masking, long-horizon credit, sandboxes, harness distillation, gaming |
| [synthetic_data.md](07_rl_for_llms/synthetic_data.md) | Synthetic task/env generation, verifier co-generation, RFT & STaR, difficulty curricula, self-play proposer-solver & collapse prevention |

### `08_reasoning/` — Reasoning Models & Test-Time Compute
Index & cross-cutting reasoning gotchas: [08_reasoning/README.md](08_reasoning/README.md)

| File | Scope |
| --- | --- |
| [reasoning_models.md](08_reasoning/reasoning_models.md) | Thinking-token paradigm, DeepSeek-R1 & R1-Zero, o1/o3/QwQ families, reasoning-trace & on-policy self-distillation, overthinking & faithfulness |
| [rl_for_reasoning.md](08_reasoning/rl_for_reasoning.md) | Cold-start SFT vs pure RL, long-CoT RLVR dynamics, outcome-based data quality, training-time scaling laws, test-time adaptation & harness learning |
| [test_time_scaling.md](08_reasoning/test_time_scaling.md) | Parallel vs sequential compute, Best-of-N (canonical) & majority vote, PRM-guided beam/MCTS, self-refinement loops, inference-time scaling laws |

### `09_evaluation/` — LLM & Agentic Evaluation
Index & cross-cutting evaluation gotchas: [09_evaluation/README.md](09_evaluation/README.md)

| File | Scope |
| --- | --- |
| [eval_design.md](09_evaluation/eval_design.md) | Eval scheme design & taxonomies, contamination/leakage, statistical power/sample sizing/CIs, synthetic & dynamic benchmarks, Goodhart pitfalls |
| [gen_retrieval_metrics.md](09_evaluation/gen_retrieval_metrics.md) | Exact match & n-gram metrics, semantic/embedding metrics, ranking/retrieval (MRR/NDCG), RAG faithfulness, calibration/perplexity/distribution |
| [agentic_metrics.md](09_evaluation/agentic_metrics.md) | Outcome verification, `pass@k` vs `pass^k`, trajectory efficiency & tool-use accuracy, cost/latency/token budgets, non-deterministic evals at scale |
| [llm_as_judge.md](09_evaluation/llm_as_judge.md) | Pointwise/pairwise/reference-guided judging, rubrics & scorecards, judge biases & debiasing, agreement & calibration, Arena Bradley-Terry/Elo |

### `10_agentic_ai/` — Agentic AI, RAG, Protocols & Production Systems
Index & cross-cutting agentic gotchas: [10_agentic_ai/README.md](10_agentic_ai/README.md)

| File | Scope |
| --- | --- |
| [rag.md](10_agentic_ai/rag.md) | Core RAG pipeline, chunking & parsing, dense/sparse/hybrid retrieval, cross-encoder reranking & query rewriting, REFRAG & RAG vs FT |
| [agentic_rag.md](10_agentic_ai/agentic_rag.md) | Agentic vs static RAG, iterative multi-hop decomposition, Self-RAG/CRAG corrective verification, GraphRAG & structured retrieval |
| [memory.md](10_agentic_ai/memory.md) | Memory taxonomy, storage & indexing, consolidation/forgetting, multi-turn & multi-agent shared memory, proactive/RL memory & eval |
| [context_engineering.md](10_agentic_ai/context_engineering.md) | Context assembly pipeline, context rot/lost-in-the-middle/budgets, semantic layers, ontologies/KGs/shared world models, governance |
| [harness_loops.md](10_agentic_ai/harness_loops.md) | Harness architecture & minimalism, compaction, tool schemas & error recovery, production loops & verification, termination & loop economics |
| [graph_orchestration.md](10_agentic_ai/graph_orchestration.md) | Graph primitives & execution semantics, fan-out/fan-in topologies, state reducers & checkpointing, graph vs loop, anti-patterns |
| [protocols.md](10_agentic_ai/protocols.md) | MCP architecture & primitives, tool discovery/transports/security, agent skills lifecycle, A2A protocol & discovery, MCP vs A2A |
| [multi_agent.md](10_agentic_ai/multi_agent.md) | Multi-agent topologies, role specialization & context isolation, coordination & handoffs, coordination tax & failure modes, MARL teams |
| [patterns_security.md](10_agentic_ai/patterns_security.md) | Workflows vs autonomous agents, indirect prompt injection, least-privilege sandboxing & approvals, gateways/supply-chain, red teaming |
| [environments_benchmarks.md](10_agentic_ai/environments_benchmarks.md) | Env design & OpenEnv, coding/web/OS/tool benchmarks, eval harnesses & contamination, framework landscape, legal/compliance/audit |
| [production_agentops.md](10_agentic_ai/production_agentops.md) | Long-running failure models, durable execution & replay-safe checkpoints, chaos testing, coupled release eng, FinOps/caching/SLOs/observability |
| [agentic_ui.md](10_agentic_ai/agentic_ui.md) | UI paradigms beyond chat, streaming protocols & live state, generative UI rendering, HITL approvals/trust/accessibility |

### `11_generative_models/` — Generative Models
Index & cross-cutting generative gotchas: [11_generative_models/README.md](11_generative_models/README.md)

| File | Scope |
| --- | --- |
| [autoencoders_vae.md](11_generative_models/autoencoders_vae.md) | Autoencoders, VAEs & ELBO, reparameterization & posterior collapse, beta-VAE, VQ-VAE & codebook collapse, latent spaces |
| [gans.md](11_generative_models/gans.md) | Minimax & JS divergence, non-saturating loss & mode collapse, WGAN/WGAN-GP, spectral normalization, conditional/StyleGAN/PatchGAN |
| [flows_ebms.md](11_generative_models/flows_ebms.md) | Change of variables & normalizing flows, RealNVP/Glow, CNFs & Hutchinson trace, EBMs & partition functions, CD & score matching |
| [diffusion.md](11_generative_models/diffusion.md) | DDPM, eps/x0/v-prediction, score SDEs & PF-ODE, DDIM/DPM-Solver, CFG & schedules, latent diffusion/DiT/noise schedules |
| [flow_matching.md](11_generative_models/flow_matching.md) | Conditional flow matching, OT/rectified flow, equivalence to diffusion, logit-normal time shifting, consistency/reflow, discrete FM |

### `12_computer_vision/` — Computer Vision
Index & cross-cutting vision gotchas: [12_computer_vision/README.md](12_computer_vision/README.md)

| File | Scope |
| --- | --- |
| [cnns.md](12_computer_vision/cnns.md) | 2D convs & receptive field, depthwise/dilated/grouped, pooling/transposed/checkerboard, ResNet, ConvNeXt, FPN |
| [vision_transformers.md](12_computer_vision/vision_transformers.md) | Patch embeddings & ViT, 2D pos embeds & 2D RoPE, hierarchical/Swin window attention, NaViT & registers, hybrids & attention pooling |
| [detection.md](12_computer_vision/detection.md) | Boxes & IoU/GIoU/CIoU, NMS & decoding, two-stage vs one-stage, DETR/Hungarian/Deformable, open-vocab & detection metrics |
| [segmentation.md](12_computer_vision/segmentation.md) | Semantic/instance/panoptic, U-Net decoders, segmentation losses & imbalance, Mask R-CNN/Mask2Former, SAM & promptable masks |
| [self_supervised.md](12_computer_vision/self_supervised.md) | Contrastive/InfoNCE (canonical), SimCLR/MoCo, BYOL/DINO self-distillation, MAE, I-JEPA, collapse & probing/kNN eval |
| [geometry_3d.md](12_computer_vision/geometry_3d.md) | Pinhole camera/intrinsics/extrinsics, epipolar geometry/triangulation/PnP, monocular depth & point clouds, NeRF, 3DGS |

### `13_state_space_models/` — State Space Models & Linear RNNs
Index & cross-cutting SSM gotchas: [13_state_space_models/README.md](13_state_space_models/README.md)

| File | Scope |
| --- | --- |
| [ssm_foundations.md](13_state_space_models/ssm_foundations.md) | Continuous linear SSMs, ZOH & bilinear discretization, recurrent vs conv duality, HiPPO initialization, S4 & S4D |
| [mamba.md](13_state_space_models/mamba.md) | Selective SSMs, parallel associative scan, Mamba block & O(1) memory, Mamba-2/SSD, recall limits & capacity, stability/init |
| [linear_rnns_hybrids.md](13_state_space_models/linear_rnns_hybrids.md) | Linear attention & feature maps, GLA/DeltaNet/Gated DeltaNet, RWKV/RetNet/parallel RNNs, Transformer-SSM hybrids, selection guide |

### `14_multimodal_vlm/` — Multimodal & Vision-Language Models
Index & cross-cutting multimodal gotchas: [14_multimodal_vlm/README.md](14_multimodal_vlm/README.md)

| File | Scope |
| --- | --- |
| [contrastive_vl.md](14_multimodal_vlm/contrastive_vl.md) | CLIP dual-encoder, SigLIP sigmoid loss, zero-shot/modality gap, retrieval/hard negatives/compositionality, web data curation |
| [vlm_architectures.md](14_multimodal_vlm/vlm_architectures.md) | VL projectors/Q-Former, AnyRes/native-res tiling, cross-attn vs early fusion, video tokenization, unified gen/understanding, stages |
| [vlm_tasks_eval.md](14_multimodal_vlm/vlm_tasks_eval.md) | Grounding/referring/GUI, DocVQA/OCR/charts, multimodal hallucination, spatial/compositional blind spots, eval hygiene |

### `15_robotics_embodied/` — Robotics & Embodied AI
Index & cross-cutting robotics gotchas: [15_robotics_embodied/README.md](15_robotics_embodied/README.md)

| File | Scope |
| --- | --- |
| [robotics_basics.md](15_robotics_embodied/robotics_basics.md) | Coordinate frames/SE(3)/rotations, FK/IK/Jacobians, PID/impedance/WBC, action spaces/proprioception, contact & safety |
| [robot_learning.md](15_robotics_embodied/robot_learning.md) | Teleop/imitation, action chunking & temporal ensembling, multimodal mode averaging, HG-DAgger/online RL, visual rewards |
| [policy_architectures.md](15_robotics_embodied/policy_architectures.md) | Diffusion Policy, flow-matching/consistency policies, FAST action tokens, 3D/equivariant policies, real-time latency |
| [vla_models.md](15_robotics_embodied/vla_models.md) | VLA paradigm, discrete vs continuous action experts, cross-embodiment alignment, co-training, dual-system control, OOD/deploy |
| [sim2real_data.md](15_robotics_embodied/sim2real_data.md) | Simulators & contact fidelity, domain randomization/SysID, real-to-sim twins, OXE/datasets, normalization & leakage |
| [embodied_reasoning_eval.md](15_robotics_embodied/embodied_reasoning_eval.md) | SayCan/affordances, ECoT/subtasks, closed-loop recovery, SIMPLER/sim benchmarks, real-world eval protocols |

### `16_world_models/` — World Models
Index & cross-cutting world-model gotchas: [16_world_models/README.md](16_world_models/README.md)

| File | Scope |
| --- | --- |
| [latent_world_models.md](16_world_models/latent_world_models.md) | RSSM & stochastic latents, Dreamer imagination, TD-MPC2, discrete token dynamics, collapse & reconstruction tradeoffs |
| [video_world_models.md](16_world_models/video_world_models.md) | Causal video VAEs, DiT spatiotemporal attn, action-conditioned video models, long-horizon drift, physics vs visual fidelity |
| [jepa_predictive.md](16_world_models/jepa_predictive.md) | JEPA foundations, V-JEPA spatiotemporal masking, action-conditioned JEPA, multimodal futures, JEPA vs generative models |
| [world_models_for_robotics.md](16_world_models/world_models_for_robotics.md) | MPC/MPPI in learned models, synthetic policy eval, counterfactual augmentation, IDM/video-to-action, deployment limits |

### `17_frontier/` — Frontier Research Snapshots (as of 2026-12)
Index & cross-cutting frontier gotchas: [17_frontier/README.md](17_frontier/README.md)

| File | Scope |
| --- | --- |
| [reasoning_agents.md](17_frontier/reasoning_agents.md) | Long-horizon coding/GUI agents, agentic RL & self-play, recursive/latent test-time scaling, TTT/persistent memory, eval & security arms race |
| [robotics_vla.md](17_frontier/robotics_vla.md) | Open-world VLA scaling, online RL & preference post-training, humanoid loco-manipulation, tactile/force/audio models, robot data scaling laws |
| [world_models.md](17_frontier/world_models.md) | Real-time interactive video diffusion, world action models, 3D/physics-grounded simulators, scaling predictive JEPAs, learned policy evaluators |
| [architectures_efficiency.md](17_frontier/architectures_efficiency.md) | Native sparse & hybrid backbones, ultra-sparse MoE routing, FP8/FP4/sub-4-bit training, diffusion LMs, Muon/SOAP/inference-optimal scaling & DualPath |

### `18_physical_foundations/` — Electronics, Robotics CAD & Physics Foundations
Index & cross-cutting physical-layer gotchas: [18_physical_foundations/README.md](18_physical_foundations/README.md)

| File | Scope |
| --- | --- |
| [basic_electronics.md](18_physical_foundations/basic_electronics.md) | Ohm/Kirchhoff/dividers, RC/RLC filters, diodes/MOSFETs/H-bridges, op-amps/ADCs/signal conditioning, power rails/regulators/batteries/grounding |
| [actuators_embedded.md](18_physical_foundations/actuators_embedded.md) | Brushed/BLDC/stepper physics, gearboxes & reflected inertia, PWM/current loops, encoders/IMUs/load cells/tactile, UART/I2C/SPI/CAN/EtherCAT |
| [cad_mechanical_design.md](18_physical_foundations/cad_mechanical_design.md) | Parametric B-Rep modeling, assemblies & mates, ISO fits/tolerances/GD&T, beams/buckling/fatigue, DFM for 3D printing/CNC/fasteners |
| [robot_models_urdf_mjcf.md](18_physical_foundations/robot_models_urdf_mjcf.md) | URDF/Xacro/SDF/MJCF tradeoffs, mass/CoM/inertia tensors, joints/mimic/closed loops, meshes/convex decomposition, actuator & calibration tags |
| [rigid_body_physics.md](18_physical_foundations/rigid_body_physics.md) | Newton-Euler/spatial dynamics, Lagrangian & manipulator eq, friction/restitution/LCP contact, symplectic/stiff ODE integrators, continuum/MPM/fluids |
| [physics_based_ml.md](18_physical_foundations/physics_based_ml.md) | Differentiable physics & analytical grads, PINNs & PDE residuals, FNO/DeepONet/MeshGraphNets, HNN/LNN/DeLaN, equivariance & conservation biases |

### `99_cheatsheets/` — Compiled Cross-Wiki Cheatsheets
Index & cross-cutting cheatsheet gotchas: [99_cheatsheets/README.md](99_cheatsheets/README.md)

| File | Scope |
| --- | --- |
| [equations.md](99_cheatsheets/equations.md) | Cross-wiki equation tables: math/prob/info, optimization & backbones, RL/alignment, generative/vision/world models, robotics & eval stats |
| [decoding_table.md](99_cheatsheets/decoding_table.md) | Decoding comparison matrix, task presets & interactions, grammar-guided tradeoffs, speculative/tree/parallel dLMs, test-time search & budgets |
| [memory_parallelism_formulas.md](99_cheatsheets/memory_parallelism_formulas.md) | Param/FLOP/MFU accounting, ZeRO/FSDP/RLHF memory, KV cache/roofline/throughput, collective comm volumes, 3D-to-5D topology & MTBF sizing |
| [failure_modes_fixes.md](99_cheatsheets/failure_modes_fixes.md) | Symptom-cause-diagnostic-fix tables across numerics/pretraining, classic ML/optimization, RL/alignment/reasoning, RAG/agents/evals, gen/vision/robotics/WM |
| [decision_trees.md](99_cheatsheets/decision_trees.md) | Mermaid selection flowcharts & break-even heuristics for model families, adaptation, agentic architectures, gen/vision/WM, robotics/serving/evals |
| [notation_glossary.md](99_cheatsheets/notation_glossary.md) | Greek/Latin symbol collisions, shape/sign/base/divisor conventions, PyTorch/NumPy/systems API traps, cross-wiki acronym glossary & collisions |

## Continual Development

All core modules, physical-layer foundations, and compiled cheatsheets (`00_math/` through `18_physical_foundations/` and `99_cheatsheets/`) are live. This wiki evolves continually with new AI/ML and robotics research directions — add future modules using [STYLE.md](STYLE.md) and run the repository linter before committing:

```bash
python3 scripts/lint_wiki.py
python3 scripts/lint_wiki.py --check-urls
```
