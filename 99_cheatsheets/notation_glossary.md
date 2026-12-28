# Notation, API, and Acronym Glossary
> Scope: overloaded symbols, sign and divisor conventions, library defaults and acronyms across the wiki, with the reading this wiki uses for each · **Related:** [README.md](README.md) · [equations.md](equations.md) · [memory_parallelism_formulas.md](memory_parallelism_formulas.md) · [decoding_table.md](decoding_table.md) · [failure_modes_fixes.md](failure_modes_fixes.md) · [decision_trees.md](decision_trees.md) · **Source:** [STYLE.md](../STYLE.md) and the canonical cards in `00_math/` through `18_physical_foundations/` (as of 2026-12)

### Greek Letter Collisions Across AI and ML Subfields

**What:** Greek letters are reused in every field: $\beta$ alone is an Adam decay rate, a KL weight, a noise variance or an error rate, depending on the module. This card lists the meanings that collide and the form this wiki writes to keep them apart, usually a subscript.

**Why/When:** Check it before combining formulas from two modules, or before copying a config value named `beta`, `tau` or `gamma`. A wrong reading raises no error; it only changes what gets trained.

**Quick Reference:**

| Symbol | Meanings that collide | Rule for this wiki |
| --- | --- | --- |
| $\alpha$ | learning rate in many papers · [LoRA scale](../04_llm_training/peft.md#lora-formulation-and-scaling), applied as $\alpha / r$ · [SAC entropy temperature](../06_rl/policy_gradients.md#continuous-control-with-ddpg-td3-and-sac) $\alpha_{\mathrm{ent}}$ · [signal kept by one diffusion step](../11_generative_models/diffusion.md#forward-noising-and-ddpm-reverse-process) $\alpha_t$ · [NeRF opacity](../12_computer_vision/geometry_3d.md#neural-radiance-fields-and-volume-rendering) $\alpha_i$ · [Beta and Dirichlet concentration](../00_math/probability_stats.md#core-ml-distributions) · [significance level](../09_evaluation/eval_design.md#statistical-power-sample-sizing-and-confidence-intervals) · [Krippendorff's agreement](../09_evaluation/llm_as_judge.md#inter-rater-agreement-and-judge-calibration) | The learning rate is $\eta$. Quote a LoRA $\alpha$ together with its rank $r$. |
| $\beta$ | [Adam decay rates](../02_deep_learning/optimizers.md#adam) $\beta_1, \beta_2$ · [KL strength in RLHF and DPO](../07_rl_for_llms/rlhf_pipeline.md#kl-regularized-objective-and-optimal-policy) $\beta_{\mathrm{KL}}$ · [VAE KL weight](../11_generative_models/autoencoders_vae.md#beta-vae-and-disentangled-representations) $\beta_{\mathrm{VAE}}$ · [diffusion noise variance](../11_generative_models/diffusion.md#forward-noising-and-ddpm-reverse-process) $\beta_t$ · [regression coefficients](../01_classic_ml/linear_models.md#ordinary-least-squares) · momentum in some papers · [norm-layer bias](../02_deep_learning/regularization_norm.md#layer-normalization) · [recall weight](../01_classic_ml/metrics.md#precision-recall-and-f1) in $F_\beta$ · [type II error rate](../09_evaluation/eval_design.md#statistical-power-sample-sizing-and-confidence-intervals) in power $1 - \beta$ | Subscript or qualify it: $\beta_{\mathrm{KL}}$, $\beta_t$, "Adam $\beta_2$". |
| $\gamma$ | [RL discount](../06_rl/mdp_foundations.md#markov-decision-processes-and-returns) · norm-layer gain in papers · [RBF kernel width](../01_classic_ml/svm_kernels.md#common-kernels-and-rbf) $\gamma_{\mathrm{rbf}}$ · [focal-loss focusing](../12_computer_vision/detection.md#two-stage-vs-one-stage-detectors) $\gamma_{\mathrm{focal}}$ · [SimPO margin](../07_rl_for_llms/preference_optimization.md#ipo-and-simpo-objectives) $\gamma_{\mathrm{margin}}$ · [NeRF position encoding](../12_computer_vision/geometry_3d.md#neural-radiance-fields-and-volume-rendering) $\gamma(p)$ · [draft length](../05_llm_systems/speculative_decoding.md#acceptance-rate-and-speedup-analysis) in the speculative decoding paper | Bare $\gamma$ is the discount. The norm gain is $g$ (`weight` in PyTorch) and the draft length is $K$. |
| $\delta$ | [TD error](../06_rl/policy_gradients.md#generalized-advantage-estimation) $\delta_t$ · [backpropagated error](../02_deep_learning/nn_basics.md#backpropagation-in-neural-nets) $\delta^{(\ell)}$ · [Kronecker delta](../00_math/probability_stats.md#softmax-and-temperature) $\delta_{ij}$ · [trust-region size](../06_rl/policy_gradients.md#trpo-and-proximal-policy-optimization) $\delta_{\mathrm{KL}}$ · [NeRF sample spacing](../12_computer_vision/geometry_3d.md#neural-radiance-fields-and-volume-rendering) $\delta_i$ · [detectable effect](../09_evaluation/eval_design.md#statistical-power-sample-sizing-and-confidence-intervals) · [Huber threshold](../01_classic_ml/linear_models.md#robust-regression) | $\delta_t$ is the TD error and $\delta_{ij}$ is Kronecker's. Define any other use in place. |
| $\epsilon$ | [PPO clip range](../06_rl/policy_gradients.md#trpo-and-proximal-policy-optimization) $\epsilon_{\mathrm{clip}}$, 0.2 · [Adam stability constant](../02_deep_learning/optimizers.md#adam), 1e-8 · [norm-layer constant](../02_deep_learning/regularization_norm.md#layer-normalization), 1e-5 · [exploration rate](../06_rl/exploration_rewards.md#epsilon-greedy-ucb-and-thompson-sampling) · [diffusion noise](../11_generative_models/diffusion.md#forward-noising-and-ddpm-reverse-process) and its predictor $\epsilon_\theta$ · [label smoothing](../02_deep_learning/regularization_norm.md#label-smoothing-and-mixup) · [imitation error per step](../06_rl/imitation_offline.md#behavior-cloning-and-covariate-shift) · privacy budget $(\epsilon, \delta)$ | Qualify it: $\epsilon_{\mathrm{clip}}$, `eps`, $\epsilon_\theta$. |
| $\eta$ | [learning rate](../02_deep_learning/optimizers.md#learning-rate-warmup-and-schedules) $\eta_t$ · [DDIM randomness](../11_generative_models/diffusion.md#ddim-and-high-order-diffusion-samplers) $\eta_{\mathrm{ddim}}$ · [Dreamer entropy scale](../16_world_models/latent_world_models.md#dreamer-imagination-rollouts-and-actor-critic-learning) $\eta_{\mathrm{ent}}$ · [Langevin step size](../11_generative_models/flows_ebms.md#energy-based-models-and-partition-functions) $\eta_L$ · [LoRA+ rates](../04_llm_training/peft.md#rslora-lora-dora-and-adalora) $\eta_A, \eta_B$ | Bare $\eta$ is the learning rate. |
| $\theta$ | [trained parameters](../00_math/probability_stats.md#mle-and-map) · [target network](../06_rl/value_based.md#double-dqn-and-overestimation-bias) $\bar\theta$ · [policy that collected the data](../06_rl/policy_gradients.md#trpo-and-proximal-policy-optimization) $\theta_{\mathrm{old}}$ · [RoPE frequencies](../03_transformers/embeddings_positional.md#rotary-position-embedding) $\theta_i$ · [Bradley–Terry strengths](../09_evaluation/llm_as_judge.md#arena-leaderboards-and-bradley-terry-elo-ratings) $\theta_i$ · [sampled value of an arm](../06_rl/exploration_rewards.md#epsilon-greedy-ucb-and-thompson-sampling) $\theta_a$ · an angle | Bare $\theta$ is the parameter vector being trained. RoPE's base is $b$. |
| $\kappa$ | [condition number](../00_math/calculus_autodiff.md#hessian-curvature-and-saddle-points) $\kappa(A)$ · [Cohen's agreement](../09_evaluation/llm_as_judge.md#inter-rater-agreement-and-judge-calibration) · [timestep shift factor](../11_generative_models/flow_matching.md#time-sampling-logit-normal-weighting-and-shifting) · [discrete-flow schedule](../11_generative_models/flow_matching.md#discrete-flow-matching-and-masked-diffusion) $\kappa_t$ · [ensemble-spread penalty](../16_world_models/world_models_for_robotics.md#model-predictive-planning-in-learned-world-models) | With a matrix argument it is the condition number. Otherwise the card defines it. |
| $\lambda$ | [eigenvalue](../00_math/linear_algebra.md#eigenvalues-and-eigendecomposition) $\lambda_i$ · [weight decay](../02_deep_learning/optimizers.md#adamw-and-decoupled-weight-decay) $\lambda_{\mathrm{wd}}$ · [ridge strength](../01_classic_ml/linear_models.md#ridge-regression) $\lambda_{\mathrm{ridge}}$ · [GAE mixing](../06_rl/policy_gradients.md#generalized-advantage-estimation) $\lambda_{\mathrm{GAE}}$ · [KKT multiplier](../00_math/calculus_autodiff.md#lagrange-multipliers-and-kkt) · [gradient penalty](../11_generative_models/gans.md#wasserstein-gan-and-gradient-penalty) $\lambda_{\mathrm{GP}}$ · [MPPI temperature](../16_world_models/world_models_for_robotics.md#model-predictive-planning-in-learned-world-models) $\lambda_{\mathrm{MPPI}}$ · [half log-SNR](../11_generative_models/diffusion.md#ddim-and-high-order-diffusion-samplers) $\lambda_t$ · [mixup weight](../02_deep_learning/regularization_norm.md#label-smoothing-and-mixup) $\lambda_{\mathrm{mix}}$ · Poisson rate · [IK damping](../15_robotics_embodied/robotics_basics.md#forward-and-inverse-kinematics-and-jacobians), used as $\lambda^2$ | Subscript it by role. $\lambda_i$ is an eigenvalue, except for the multipliers in the KKT card. |
| $\mu$ | [mean](../00_math/probability_stats.md#expectation-variance-and-covariance) · [momentum](../02_deep_learning/optimizers.md#sgd-and-momentum) · [friction coefficient](../15_robotics_embodied/robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) · [deterministic policy](../06_rl/policy_gradients.md#continuous-control-with-ddpg-td3-and-sac) $\mu_\theta$ · [sampling distribution of the rollout engine](../07_rl_for_llms/policy_optimization.md#sequence-level-and-clipped-importance-ratios) · [strong-convexity constant](../00_math/calculus_autodiff.md#convexity-and-global-optima) | A mean by default, momentum in optimizer cards. A scheduler argument `mu` is often $\log \kappa$. |
| $\nu$ | [degrees of freedom](../00_math/probability_stats.md#core-ml-distributions) of Student's t · [equality multiplier](../00_math/calculus_autodiff.md#lagrange-multipliers-and-kkt) · [outlier fraction](../01_classic_ml/svm_kernels.md#support-vector-regression-and-kernel-ridge) in `NuSVR` · [reward distribution of an arm](../06_rl/exploration_rewards.md#exploration-vs-exploitation-and-multi-armed-bandits) $\nu_a$ · [answer normalizer](../07_rl_for_llms/reward_models.md#rule-based-verifiers-for-rlvr) | Rare, so define it on first use. It prints almost like the velocity $v$. |
| $\pi$ | [policy](../06_rl/mdp_foundations.md#policies-value-functions-and-advantage) $\pi(a \mid s)$ · [frozen reference policy](../07_rl_for_llms/rlhf_pipeline.md#kl-regularized-objective-and-optimal-policy) $\pi_{\mathrm{ref}}$ · the number 3.14159 in [Gaussian densities](../00_math/information_theory.md#differential-entropy) · [mixture weights](../01_classic_ml/clustering_mixtures.md#gaussian-mixture-models-and-em) $\pi_k$ · [judge pass rate](../09_evaluation/llm_as_judge.md#inter-rater-agreement-and-judge-calibration) $\hat\pi$ · the robot model [pi0](../15_robotics_embodied/vla_models.md#discrete-action-tokens-vs-continuous-action-experts) | With an argument or a role subscript it is a policy. Model names are plain text: pi0. |
| $\rho$ | [PPO probability ratio](../06_rl/policy_gradients.md#trpo-and-proximal-policy-optimization) $\rho_t$ · [spectral radius](../00_math/linear_algebra.md#eigenvalues-and-eigendecomposition) $\rho(A)$ · [start-state distribution](../06_rl/mdp_foundations.md#markov-decision-processes-and-returns) $\rho_0$ · [correlation between trees](../01_classic_ml/trees_ensembles.md#bagging-and-out-of-bag-error) · [box-center distance](../12_computer_vision/detection.md#bounding-boxes-iou-giou-and-ciou-losses) · [EDM grid exponent](../11_generative_models/diffusion.md#ddim-and-high-order-diffusion-samplers), 7 · [LoRA+ rate ratio](../04_llm_training/peft.md#rslora-lora-dora-and-adalora), about 16 | $\rho_t$ is the PPO ratio, because $r_t$ is the reward. |
| $\sigma$ | [standard deviation](../00_math/probability_stats.md#expectation-variance-and-covariance) · [sigmoid](../02_deep_learning/nn_basics.md#activation-functions) $\sigma(\cdot)$ · [singular values](../00_math/linear_algebra.md#svd-and-low-rank-approximation) $\sigma_i$ · [diffusion noise level](../11_generative_models/diffusion.md#epsilon-x0-and-v-prediction-parameterizations) $\sigma_t$ · [NeRF density](../12_computer_vision/geometry_3d.md#neural-radiance-fields-and-volume-rendering) $\sigma_i$ | The sigmoid always has an argument. Say whether a number is $\sigma$, $\sigma^2$ or $\log \sigma^2$. |
| $\tau$ | [trajectory](../06_rl/mdp_foundations.md#markov-decision-processes-and-returns) · softmax temperature in many papers · [Polyak rate](../06_rl/policy_gradients.md#continuous-control-with-ddpg-td3-and-sac) $\tau_{\mathrm{tgt}}$ · [joint torque](../15_robotics_embodied/robotics_basics.md#forward-and-inverse-kinematics-and-jacobians) · [flow time in pi0](../15_robotics_embodied/vla_models.md#discrete-action-tokens-vs-continuous-action-experts) · [IQL expectile](../06_rl/imitation_offline.md#conservative-q-learning-and-implicit-q-learning) $\tau_{\mathrm{exp}}$ · [prior standard deviation](../00_math/probability_stats.md#mle-and-map) · [decision threshold](../01_classic_ml/metrics.md#threshold-selection-and-cost-matrices) · Kendall's rank correlation | A trajectory by default. Temperature is $T$ and the Polyak rate is $\tau_{\mathrm{tgt}}$. |
| $\phi$, $\Phi$ | parameters of a second network, such as a [critic](../06_rl/policy_gradients.md#actor-critic-methods-and-a2c) $V_\phi$ or [encoder](../11_generative_models/autoencoders_vae.md#variational-autoencoders-and-the-elbo) $q_\phi$ · [feature map](../01_classic_ml/svm_kernels.md#the-kernel-trick-and-mercer-condition) $\phi(x)$ · [activation function](../02_deep_learning/nn_basics.md#perceptron-and-mlp) · [shaping potential](../06_rl/exploration_rewards.md#potential-based-reward-shaping) $\Phi(s)$ · [normal CDF](../02_deep_learning/nn_basics.md#activation-functions) in GELU · [contact gap](../15_robotics_embodied/robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) · [SHAP value](../01_classic_ml/trees_ensembles.md#feature-importance-and-shap) $\phi_j$ | As a subscript it marks parameters. With an argument it is a function. |
| $\psi$, $\Psi$ | [reward-model parameters](../07_rl_for_llms/reward_models.md#bradley-terry-pairwise-preference-modeling) $r_\psi$ · [inverse-dynamics parameters](../16_world_models/world_models_for_robotics.md#inverse-dynamics-models-and-video-to-action-pretraining) $q_\psi$ · [parameter count](../05_llm_systems/distributed_training.md#zero-and-fsdp-sharding) in $16 \Psi$ bytes | Lowercase marks a third parameter set. Capital $\Psi$ counts parameters, not bytes. |
| $\omega$, $\Omega$ | [angular frequency](../03_transformers/embeddings_positional.md#sinusoidal-positional-encoding) $\omega_i$ · [angular velocity](../15_robotics_embodied/robotics_basics.md#forward-and-inverse-kinematics-and-jacobians) in a twist $(\omega, v)$ · [weight penalty](../01_classic_ml/ml_fundamentals.md#regularization-and-l1-vs-l2) $\Omega(w)$ · [asymptotic lower bound](../02_deep_learning/nn_basics.md#universal-approximation-and-depth) $\Omega(\cdot)$ | Lowercase is a rate of rotation. Weights are the Latin $w$. |

**Example:**

```python
import numpy as np
softmax = lambda u: (np.exp(u - u.max()) / np.exp(u - u.max()).sum()).round(3).tolist()
z, value = np.array([2.0, 1.0, 0.0]), 0.1               # read as a temperature, then as an inverse temperature
print(softmax(z / value), softmax(z * value))           # [1.0, 0.0, 0.0] [0.367, 0.332, 0.301]
moved = lambda keep: round(1 - keep ** 100, 3)          # share of a target network replaced after 100 steps
print(moved(1 - 0.005), moved(0.005))                   # 0.394 1.0
logvar = -2.0                                           # an encoder output, turned into sigma, then sigma squared
print(round(np.exp(0.5 * logvar), 3), round(np.exp(logvar), 3))           # 0.368 0.135
alpha = 1 - np.linspace(1e-4, 0.02, 1000)               # one DDPM step, then products over 500 and 1000 steps
print(round(alpha[499], 4), round(alpha[:500].prod(), 4), f"{alpha.prod():.1e}")   # 0.99 0.0786 4.0e-05
theta = lambda base: (base ** (-np.arange(0, 8, 2) / 8)).round(5).tolist()         # RoPE frequencies, width 8
print(theta(1e4), theta(1e6))                           # [1.0, 0.1, 0.01, 0.001] [1.0, 0.03162, 0.001, 3e-05]
```

**Gotchas & Edge Cases:**

- **A config key named `beta` says nothing:** 0.9 is an Adam decay rate, 0.1 a DPO KL strength, 2.5 a SimPO scale and 0.02 the last DDPM noise variance. Read the code that consumes the key before copying its value.
- **Polyak rate and EMA keep rate are complements:** SAC's $\tau_{\mathrm{tgt}} = 0.005$ weighs the new parameters, while [BYOL and DINO](../12_computer_vision/self_supervised.md#non-contrastive-self-distillation-with-byol-and-dino) quote the weight on the old ones, starting at 0.996. Swapping them replaces the target network almost completely at every step.
- **Temperature or its inverse:** softmax and MPPI divide by their parameter. TD-MPC, IQL's $\beta_{\mathrm{IQL}}$ and [CLIP](../14_multimodal_vlm/contrastive_vl.md#clip-dual-encoder-contrastive-pretraining)'s $e^t$ multiply. The same 0.1 gives an argmax in one reading and a near-uniform distribution in the other.
- **$\alpha_t$ is not $\bar\alpha_t$:** one mid-schedule DDPM step keeps 99% of the signal variance, but the running product is 0.079 after 500 steps. The DDIM paper writes $\alpha_t$ for the product, so check the definition before porting a sampler.
- **Sometimes $\epsilon$ is a tensor:** `eps` is a constant from 1e-8 to 1e-5, $\epsilon_{\mathrm{clip}}$ is a ratio limit near 0.2, and diffusion's $\epsilon$ is noise with the shape of the data. One shared `eps` for Adam and LayerNorm is off by a factor of 1,000 for one of them.
- **$\sigma$, $\sigma^2$ or $\log \sigma^2$:** VAE encoders usually output the log-variance, NumPy's `scale` wants the standard deviation, and Bayesian code may pass the precision $1 / \sigma^2$. Forgetting the 0.5 in the exponent turns 0.368 into 0.135.
- **`rope_theta` is the base, not a frequency:** configs use that name for $b$ in $\theta_i = b^{-2i/d}$. Raising it lowers every frequency except the first, as the last printed line shows.
- **Some values are transformed before use:** inverse kinematics adds $\lambda^2$, many flow schedulers take $\mu = \log \kappa$, and CLIP stores a log-scale. A `mu` of 1.15 means a shift of 3.16.
- **Look-alikes across alphabets:** $\nu$ and $v$, $\omega$ and $w$, $\rho$ and $p$, or $\kappa$ and $k$ are easy to misread in print. In this wiki $a_t = \sqrt{\bar\alpha_t}$ is a Latin letter defined from a Greek one.

**See:** [Latin Symbols, Operators, and Tensor Shape Conventions](#latin-symbols-operators-and-tensor-shape-conventions) · [Sign, Base, Direction, and Divisor Conventions](#sign-base-direction-and-divisor-conventions) · [RL, Alignment, and Preference Optimization Equations](equations.md#rl-alignment-and-preference-optimization-equations) · [Generative Modeling, Vision, and World Model Equations](equations.md#generative-modeling-vision-and-world-model-equations) · [Style guide](../STYLE.md) · **Learn more:** [Deep Learning book: notation](https://www.deeplearningbook.org/contents/notation.html) · [Greek letters in mathematics and science](https://en.wikipedia.org/wiki/Greek_letters_used_in_mathematics,_science,_and_engineering)

---

### Latin Symbols, Operators, and Tensor Shape Conventions

**What:** Latin letters collide as often as Greek ones: $K$ alone is an attention key matrix, a class count, a camera matrix, a stiffness and a Kalman gain. The first table lists each letter's meanings and default reading. The second maps formulas on paper to tensor shapes in code.

**Why/When:** Use it when turning a formula into tensor code, or when two formulas share a letter. The costliest shape bugs raise no error, because the swapped dimensions happen to match.

**Key eq:** For $y = f(x)$ and a scalar loss $L$, the two layouts are transposes of one chain rule. This wiki keeps Jacobians in numerator layout `[m, n]` and gives a gradient the shape of its variable:

$$
J = \frac{\partial y}{\partial x} \in \mathbb{R}^{m \times n}, \qquad \frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} J \ \ (\mathrm{row}), \qquad \nabla_x L = J^\top \nabla_y L \ \ (\mathrm{column})
$$

**Quick Reference:**

| Symbol | Meanings that collide | Default in this wiki |
| --- | --- | --- |
| $A$ | [advantage](../06_rl/mdp_foundations.md#policies-value-functions-and-advantage) $A^\pi(s, a)$ · [action chunk](../15_robotics_embodied/robot_learning.md#action-chunking-and-temporal-ensembling) · [SSM state matrix](../13_state_space_models/ssm_foundations.md#continuous-time-linear-state-space-models) · [LoRA down-projection](../04_llm_training/peft.md#lora-formulation-and-scaling) · any matrix | An advantage in RL cards, a matrix elsewhere. |
| $B$ | batch size · [LoRA up-projection](../04_llm_training/peft.md#lora-formulation-and-scaling) · [SSM input matrix](../13_state_space_models/ssm_foundations.md#continuous-time-linear-state-space-models) · [bandwidth](../05_llm_systems/gpu_fundamentals.md#gpu-memory-hierarchy-and-bandwidth) $B_{\mathrm{peak}}$ | First axis of a shape, as in `[B, T, d]`. |
| $C$ | classes or channels · [camera center](../12_computer_vision/geometry_3d.md#pinhole-camera-model-intrinsics-and-extrinsics) $-R^\top t$ · [SSM readout](../13_state_space_models/ssm_foundations.md#continuous-time-linear-state-space-models) · [training compute](../04_llm_training/pretraining_scaling.md#neural-scaling-laws-and-chinchilla) $6 N D$ · [enclosing box](../12_computer_vision/detection.md#bounding-boxes-iou-giou-and-ciou-losses) | Second axis: `[B, C]` logits, `[B, C, H, W]` images. |
| $D$ | dataset $\mathcal{D}$ · divergence $D_{\mathrm{KL}}$ · [discriminator](../11_generative_models/gans.md#gan-minimax-objective-and-js-divergence) $D(x)$ · [training tokens](../04_llm_training/pretraining_scaling.md#neural-scaling-laws-and-chinchilla) · [damping matrix](../15_robotics_embodied/robotics_basics.md#control-loops-pid-impedance-and-whole-body-control) · [small pose step](../15_robotics_embodied/robotics_basics.md#coordinate-frames-se3-transforms-and-rotations) | Script $\mathcal{D}$ is data. A divergence always has a subscript. |
| $E$ | expectation $\mathbb{E}$ · [energy](../11_generative_models/flows_ebms.md#energy-based-models-and-partition-functions) $E_\theta(x)$ · [number of experts](../03_transformers/moe.md#sparse-mixture-of-experts) · [essential matrix](../12_computer_vision/geometry_3d.md#epipolar-geometry-triangulation-and-pnp) · [expected Elo score](../09_evaluation/llm_as_judge.md#arena-leaderboards-and-bradley-terry-elo-ratings) $E_A$ | Blackboard $\mathbb{E}$ is the expectation. |
| $F$ | [Fisher matrix](../00_math/information_theory.md#fisher-information) · [fundamental matrix](../12_computer_vision/geometry_3d.md#epipolar-geometry-triangulation-and-pnp) · [Kalman dynamics](../15_robotics_embodied/robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) · [hand force](../15_robotics_embodied/robotics_basics.md#forward-and-inverse-kinematics-and-jacobians) · [shaping reward](../06_rl/exploration_rewards.md#potential-based-reward-shaping) · $F_1$ score | As a subscript on a norm it means Frobenius. |
| $G$ | [return](../06_rl/mdp_foundations.md#markov-decision-processes-and-returns) $G_t$ · [rollouts per prompt](../07_rl_for_llms/policy_optimization.md#group-relative-policy-optimization) · [generator](../11_generative_models/gans.md#gan-minimax-objective-and-js-divergence) $G(z)$ · [gradient matrix](../02_deep_learning/optimizers.md#muon) | $G_t$ is the return; a bare $G$ in LLM RL is the group size. |
| $H$ | [entropy](../00_math/information_theory.md#shannon-entropy) $H(P)$ · [Hessian](../00_math/calculus_autodiff.md#hessian-curvature-and-saddle-points) · attention heads · image height · [chunk length](../15_robotics_embodied/robot_learning.md#action-chunking-and-temporal-ensembling) or horizon · [sensor matrix](../15_robotics_embodied/robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) | Entropy with a distribution argument, a size inside a shape. |
| $I$ | identity matrix · [mutual information](../00_math/information_theory.md#mutual-information-and-pmi) $I(X; Y)$ · [surprisal](../00_math/information_theory.md#surprisal-and-bits-vs-nats) $I(x)$ | The identity when it stands alone. |
| $J$ | [objective to maximize](../06_rl/policy_gradients.md#policy-gradient-theorem-and-reinforce) $J(\theta)$ · [Jacobian](../00_math/calculus_autodiff.md#jacobian-and-matrix-calculus) $J_{ij}$ · [robot Jacobian](../15_robotics_embodied/robotics_basics.md#forward-and-inverse-kinematics-and-jacobians) $J(q)$ | $J(\theta)$ is a scalar; otherwise a matrix. |
| $K$ | attention keys · [camera intrinsics](../12_computer_vision/geometry_3d.md#pinhole-camera-model-intrinsics-and-extrinsics) · [stiffness](../15_robotics_embodied/robotics_basics.md#control-loops-pid-impedance-and-whole-body-control) · [Kalman gain](../15_robotics_embodied/robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) · [Elo step](../09_evaluation/llm_as_judge.md#arena-leaderboards-and-bradley-terry-elo-ratings) · [number of candidates](../12_computer_vision/self_supervised.md#contrastive-learning-and-infonce-loss) · [draft length](../05_llm_systems/speculative_decoding.md#acceptance-rate-and-speedup-analysis) | Keys only in attention cards; a count in losses. |
| $L$ | loss $\mathcal{L}$ · number of layers · [smoothness constant](../00_math/calculus_autodiff.md#taylor-expansion-and-lipschitz-smoothness) · [NeRF frequency bands](../12_computer_vision/geometry_3d.md#neural-radiance-fields-and-volume-rendering) · sequence length in SSM papers | Script or named, as in $L_{\mathrm{CFM}}$, it is a loss. Bare $L$ counts layers. |
| $M$ | [attention mask](../03_transformers/attention.md#causal-and-padding-masks) · [mixture](../00_math/information_theory.md#js-divergence-tv-and-wasserstein) $\frac{P + Q}{2}$ · [momentum matrix](../02_deep_learning/optimizers.md#muon) · [cache size](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing) $M_{\mathrm{KV}}$ · [mass matrix](../15_robotics_embodied/robotics_basics.md#control-loops-pid-impedance-and-whole-body-control) | Defined in each card. |
| $N$ | number of samples · Gaussian $\mathcal{N}$ · [parameter count](../04_llm_training/pretraining_scaling.md#neural-scaling-laws-and-chinchilla) · [SSM state size](../13_state_space_models/ssm_foundations.md#continuous-time-linear-state-space-models) · [candidates](../08_reasoning/test_time_scaling.md#best-of-n-sampling-and-majority-voting) in best-of-N | A sample count; script $\mathcal{N}$ is the Gaussian. |
| $P$ | probability $P(x)$ · [transition kernel](../06_rl/mdp_foundations.md#bellman-expectation-and-optimality-equations) · [Kalman covariance](../15_robotics_embodied/robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) · [projection matrix](../00_math/linear_algebra.md#orthogonal-projections) · [number of ranks](../05_llm_systems/distributed_training.md#data-parallelism-and-ddp) | With an argument it is a probability. |
| $Q$ | attention queries · [action value](../06_rl/mdp_foundations.md#bellman-expectation-and-optimality-equations) $Q(s, a)$ · [second distribution](../00_math/information_theory.md#kl-divergence) in $D_{\mathrm{KL}}(P \Vert Q)$ · [process noise](../15_robotics_embodied/robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) | Queries live only in attention cards. |
| $R$ | [reward](../06_rl/mdp_foundations.md#markov-decision-processes-and-returns) or total score · [rotation](../15_robotics_embodied/robotics_basics.md#coordinate-frames-se3-transforms-and-rotations) $R_{WE}$ · [sensor noise](../15_robotics_embodied/robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) · [Elo rating](../09_evaluation/llm_as_judge.md#arena-leaderboards-and-bradley-terry-elo-ratings) $R_A$ · [RoPE rotation](../03_transformers/embeddings_positional.md#rotary-position-embedding) $R_m$ | Frame subscripts such as $R_{WE}$ mark a rotation. |
| $S$ | [predicted cost](../16_world_models/world_models_for_robotics.md#model-predictive-planning-in-learned-world-models) $S_i$ · [linear-attention state](../13_state_space_models/linear_rnns_hybrids.md#linear-attention-and-kernel-feature-maps) $S_t$ · [simulated success](../15_robotics_embodied/embodied_reasoning_eval.md#simulation-benchmarks-and-simpler-evaluation) $S_i$ · [loss scale](../02_deep_learning/optimizers.md#gradient-clipping-and-mixed-precision) | Defined in each card. |
| $T$ | sequence length · [temperature](../00_math/probability_stats.md#softmax-and-temperature) · episode length · [last diffusion step](../11_generative_models/diffusion.md#forward-noising-and-ddpm-reverse-process) · [pose](../15_robotics_embodied/robotics_basics.md#coordinate-frames-se3-transforms-and-rotations) $T_{WE}$ · [transmittance](../12_computer_vision/geometry_3d.md#neural-radiance-fields-and-volume-rendering) $T_i$ | A transpose is $A^\top$, never $A$ to the power $T$. |
| $U$ | [left singular vectors](../00_math/linear_algebra.md#svd-and-low-rank-approximation) · uniform distribution $\mathcal{U}(a, b)$ · [undesirable set](../07_rl_for_llms/preference_optimization.md#kto-and-unpaired-preference-learning) $\mathcal{U}$ | Singular vectors; script with two arguments is uniform. |
| $V$ | attention values · [state value](../06_rl/mdp_foundations.md#policies-value-functions-and-advantage) $V(s)$ · [right singular vectors](../00_math/linear_algebra.md#svd-and-low-rank-approximation) · [GAN game value](../11_generative_models/gans.md#gan-minimax-objective-and-js-divergence) $V(D, G)$ · vocabulary size | With a state argument it is the value function. |
| $W$ | weight matrix · [Wasserstein distance](../00_math/information_theory.md#js-divergence-tv-and-wasserstein) $W_1$ · [world frame](../15_robotics_embodied/robotics_basics.md#coordinate-frames-se3-transforms-and-rotations) in $T_{WE}$ · image width | A weight matrix of shape `[out, in]`. |
| $X$, $Y$ | random variables · [data matrix](../01_classic_ml/linear_models.md#ordinary-least-squares) with one row per example · [3D points](../12_computer_vision/geometry_3d.md#epipolar-geometry-triangulation-and-pnp) $X_1, X_2$ | Capitals are random variables or matrices, lowercase their values. |
| $Z$ | [partition function](../11_generative_models/flows_ebms.md#energy-based-models-and-partition-functions) $Z_\theta$ · [per-prompt normalizer](../07_rl_for_llms/rlhf_pipeline.md#kl-regularized-objective-and-optimal-policy) $Z(x)$ · a random latent | A normalizing constant. |
| $d$ | model width · [key width](../03_transformers/attention.md#scaled-dot-product-attention) $d_k$ · [dilation](../12_computer_vision/cnns.md#2d-convolutions-stride-padding-and-receptive-field) · done flag in RL code · [paired difference](../09_evaluation/eval_design.md#statistical-power-sample-sizing-and-confidence-intervals) $d_i$ | Model width; one head has $d_h$. |
| $k$ | [top-k cutoff](../04_llm_training/decoding.md#top-k-top-p-and-min-p-sampling) · [kernel size](../12_computer_vision/cnns.md#2d-convolutions-stride-padding-and-receptive-field) · [KL estimators](../07_rl_for_llms/policy_optimization.md#token-level-llm-ppo-and-kl-penalty-variants) $k_1, k_2, k_3$ · [attempts](../09_evaluation/agentic_metrics.md#passk-vs-passk-reliability-metrics) in pass@k · chunk length in the ACT paper | A small count. Chunk length is $H$ here. |
| $n$ | sample size · [KV heads](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing) $n_{\mathrm{kv}}$ · [number of joints](../15_robotics_embodied/robotics_basics.md#forward-and-inverse-kinematics-and-jacobians) | A count; the subscript says of what. |
| $p$ | probability or density · [dropout rate](../02_deep_learning/regularization_norm.md#dropout-and-droppath) · [padding](../12_computer_vision/cnns.md#2d-convolutions-stride-padding-and-receptive-field) · [top-p threshold](../04_llm_training/decoding.md#top-k-top-p-and-min-p-sampling) · [position](../15_robotics_embodied/robotics_basics.md#coordinate-frames-se3-transforms-and-rotations) $p_{WE}$ | A density, usually the target or the prior. |
| $q$ | [proposal](../00_math/probability_stats.md#monte-carlo-and-importance-sampling) · [approximate posterior](../11_generative_models/autoencoders_vae.md#variational-autoencoders-and-the-elbo) $q_\phi$ · query vector · [joint angles](../15_robotics_embodied/robotics_basics.md#forward-and-inverse-kinematics-and-jacobians) · [quantiles](../15_robotics_embodied/sim2real_data.md#data-quality-action-normalization-and-leakage-in-robot-learning) $q_{01}$ | The distribution you choose or sample from. |
| $r$ | [reward](../06_rl/mdp_foundations.md#markov-decision-processes-and-returns) $r_t$ · [LoRA rank](../04_llm_training/peft.md#lora-formulation-and-scaling) · [reference ratio](../07_rl_for_llms/policy_optimization.md#token-level-llm-ppo-and-kl-penalty-variants) $\pi_{\mathrm{ref}} / \pi_\theta$ · [SD3 noise fraction](../11_generative_models/flow_matching.md#time-sampling-logit-normal-weighting-and-shifting) | A reward in RL cards, a rank in fine-tuning cards. |
| $s$ | [state](../06_rl/mdp_foundations.md#markov-decision-processes-and-returns) $s_t$ · [stride](../12_computer_vision/cnns.md#2d-convolutions-stride-padding-and-receptive-field) · [guidance scale](../11_generative_models/diffusion.md#classifier-free-guidance-and-guidance-schedules) · [group standard deviation](../07_rl_for_llms/policy_optimization.md#group-relative-policy-optimization) | A state when indexed by time. |
| $t$ | step or token index · [flow time](../11_generative_models/flow_matching.md#conditional-flow-matching-objective) · [camera translation](../12_computer_vision/geometry_3d.md#pinhole-camera-model-intrinsics-and-extrinsics) · [CLIP log-scale](../14_multimodal_vlm/contrastive_vl.md#clip-dual-encoder-contrastive-pretraining) | An index. Generative cards state the direction. |
| $v$ | [second moment](../02_deep_learning/optimizers.md#adam) $v_t$ · [v-prediction](../11_generative_models/diffusion.md#epsilon-x0-and-v-prediction-parameterizations) · [velocity field](../11_generative_models/flows_ebms.md#continuous-normalizing-flows-and-hutchinson-trace) $v_\theta$ · [pixel row](../12_computer_vision/geometry_3d.md#pinhole-camera-model-intrinsics-and-extrinsics) · value vector | Defined in each card. |
| $x$ | input · [clean data](../11_generative_models/diffusion.md#forward-noising-and-ddpm-reverse-process) $x_0$ in diffusion · [noise](../11_generative_models/flow_matching.md#conditional-flow-matching-objective) $x_0$ in flow matching · [hand pose](../15_robotics_embodied/robotics_basics.md#control-loops-pid-impedance-and-whole-body-control) · pixel column | An input. Call endpoints "data" and "noise" in code. |
| $z$ | [logits](../00_math/probability_stats.md#softmax-and-temperature) · [latent](../11_generative_models/autoencoders_vae.md#variational-autoencoders-and-the-elbo) · [normal quantile](../09_evaluation/eval_design.md#statistical-power-sample-sizing-and-confidence-intervals) $z_{\alpha/2}$ · [depth](../12_computer_vision/geometry_3d.md#pinhole-camera-model-intrinsics-and-extrinsics) $z_c$ | Logits in classifiers, a latent in generative models. |

**Shape Conventions:**

| Topic | On paper | In code | Watch for |
| --- | --- | --- | --- |
| Jacobian | Numerator layout `[m, n]`, $J_{ij} = \partial y_i / \partial x_j$ | `jacobian(f, x)` returns `[m, n]` | Denominator-layout texts use `[n, m]`, which reverses the order of every chain-rule product. |
| Gradient of a scalar | $\nabla_x L$, same shape as $x$ | `x.grad.shape == x.shape` | Strict numerator layout makes $\partial L / \partial x$ a row `[1, n]`. |
| Linear layer | $y = W x + b$, columns | `x @ W.T + b`, rows; `nn.Linear.weight` is `[out, in]` | Keras and Flax store the kernel as `[in, out]`, and 2-D convolution kernels as `[H, W, in, out]` instead of `[out, in, H, W]`. |
| Weight gradient | $\frac{\partial L}{\partial W} = \delta x^\top$, one example | `delta.T @ x`, a batch of rows | The batch version already sums over examples. |
| LoRA update | $\Delta W = \frac{\alpha}{r} B A$ | `x @ A.T @ B.T * alpha / r` with `A` `[r, in]`, `B` `[out, r]` | $B$ starts at zero, $A$ does not. |
| Attention | $Q K^\top$ with rows of width $d_k$ | `[B, H, T, d_h]` | `nn.MultiheadAttention` expects `[T, B, d]` by default. |
| Images | Point $(u, v)$ is (column, row) | `img[v, u]`; tensors are `[B, C, H, W]` | OpenCV loads `[H, W, C]` in BGR order. |
| Transpose | $A^\top$ | `x.mT` or `x.transpose(-2, -1)` | `.T` on a 3-D tensor reverses all axes, and PyTorch 2.10.0 warns that this will become an error. |
| Einstein summation | $S_{bhqk} = \sum_d Q_{bhqd} K_{bhkd}$ | `einsum("bhqd,bhkd->bhqk", Q, K)` | An index missing from the output is summed. |
| Products | $A B$ matrix, $a \odot b$ elementwise, $a b^\top$ outer | `A @ B`, `a * b`, `torch.outer(a, b)` | `*` broadcasts mismatched shapes. |
| Bars and brackets | $\Vert x \Vert_2$ norm, $\lvert S \rvert$ size or absolute value, $\mathbf{1}[\cdot]$ indicator | `torch.linalg.norm(x)`, `len(S)`, `cond.float()` | In $D(P \Vert Q)$ the bars only separate the arguments. |
| Stop-gradient, preference | $\mathrm{sg}[x]$, $y_w \succ y_l$ | `x.detach()`, `chosen` and `rejected` | $A \succ 0$ means positive definite, not preferred. |

**Example:**

```python
import torch
torch.manual_seed(0); lin, x = torch.nn.Linear(3, 2), torch.randn(5, 3)     # five rows, width 3 to width 2
print(list(lin.weight.shape), torch.allclose(lin(x), x @ lin.weight.T + lin.bias))             # [2, 3] True
J = torch.autograd.functional.jacobian(lin, x[0]); print(list(J.shape), torch.equal(J, lin.weight))   # [2, 3] True
y = lin(x); y.retain_grad(); (y ** 2).sum().backward()                      # y.grad holds one delta per row
print(torch.allclose(lin.weight.grad, y.grad.T @ x))                                           # True
Q, K = torch.randn(2, 4, 5, 8), torch.randn(2, 4, 7, 8)                     # [B, H, T_q, d_h], [B, H, T_k, d_h]
S = torch.einsum("bhqd,bhkd->bhqk", Q, K); print(list(S.shape), torch.allclose(S, Q @ K.mT))   # [2, 4, 5, 7] True
print(list(torch.einsum("bhqd,bhkd->bqk", Q, K).shape))                     # [2, 5, 7]
a = torch.arange(6).view(2, 3)
print(a.view(3, 2).tolist(), a.T.tolist())                  # [[0, 1], [2, 3], [4, 5]] [[0, 3], [1, 4], [2, 5]]
```

**Gotchas & Edge Cases:**

- **Square layers hide a missing transpose:** with `[out, in]` storage a row batch needs `x @ W.T`. When both widths are equal, `x @ W` also runs and applies a different map. Test with unequal widths.
- **Reshaping is not transposing:** `view(3, 2)` and `.T` give the same shape and different contents, as the last printed line shows. Split heads with `view` first, then `transpose(1, 2)`.
- **Einsum sums what you forget:** leaving `h` out of the output adds the attention heads together without a warning. Write every index you want to keep, and check the output rank.
- **`d_k` belongs to one head:** with 4,096 channels and 32 heads the scale is $\sqrt{128}$, not $\sqrt{4096}$. The same letter $d$ is the head width in RoPE formulas and the model width almost everywhere else.
- **Points and arrays are flipped:** a keypoint at $(u, v)$ is `img[v, u]`. On square images the swap stays in bounds and returns a wrong pixel. Box formats add the same risk with `[x1, y1, x2, y2]` and `[y1, x1, y2, x2]`.
- **Broadcasting turns a bug into a matrix:** predictions `[N]` minus targets `[N, 1]` gives `[N, N]`, and the mean of its square is a finite, wrong loss.
- **Heads, height and horizon all use `H`:** an attention tensor `[B, H, T, d_h]`, an image `[B, C, H, W]` and an action chunk `[B, H, d_a]` can meet in one policy. Use `n_heads`, `height` and `horizon` in code.
- **A stop-gradient changes no value:** $\mathrm{sg}[x]$ equals $x$ in the forward pass, so the printed loss looks right even when it is missing or on the wrong term, as in [the two KL terms of an RSSM](../16_world_models/latent_world_models.md#recurrent-state-space-models-and-stochastic-latents).
- **Subscript, superscript or argument:** $x_T$ is the last diffusion state, $x^\top$ a transpose, and $T(x)$ an operator. The same position rule separates $W_1$, a distance, from $W^1$, the weights of layer one.

**See:** [Greek Letter Collisions Across AI and ML Subfields](#greek-letter-collisions-across-ai-and-ml-subfields) · [PyTorch, NumPy, and Systems API Traps](#pytorch-numpy-and-systems-api-traps) · [Math, Probability, and Information Theory Equations](equations.md#math-probability-and-information-theory-equations) · [Matrix Multiplication and Transpose](../00_math/linear_algebra.md#matrix-multiplication-and-transpose) · [Tensors, Broadcasting, and Einsum](../00_math/linear_algebra.md#tensors-broadcasting-and-einsum) · [Style guide](../STYLE.md) · **Learn more:** [Matrix calculus](https://en.wikipedia.org/wiki/Matrix_calculus) · [Einstein notation](https://en.wikipedia.org/wiki/Einstein_notation) · [numpy.einsum](https://numpy.org/doc/stable/reference/generated/numpy.einsum.html) · [torch.nn.Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)

---

### Sign, Base, Direction, and Divisor Conventions

**What:** Two correct formulas can still disagree by a sign, a time direction, a logarithm base or a divisor. Each row names both conventions, where each is used, and what this wiki does.

**Why/When:** Check it when porting a loss, sampler, metric or pose between a paper and a library. Look here first when training runs without errors but results come out mirrored, rescaled or slightly off.

**Key eq:** The conversions needed most often. $r$ is Stable Diffusion 3 (SD3) time, $w$ the guidance weight of the original paper, and $\hat\sigma_N$ the standard deviation that divides by $N$:

$$
t = 1 - r, \qquad u = x_{\mathrm{data}} - \epsilon = -v_{\mathrm{SD3}}, \qquad s = 1 + w, \qquad \hat\sigma_{N-1} = \hat\sigma_N \sqrt{\frac{N}{N - 1}}, \qquad H_{\mathrm{bits}} = \frac{H_{\mathrm{nats}}}{\ln 2}
$$

**Quick Reference:**

| Convention | Variant A | Variant B | Rule for this wiki |
| --- | --- | --- | --- |
| Generative time | Diffusion: data at $t = 0$, noise at $t = T$ ([DDPM](../11_generative_models/diffusion.md#forward-noising-and-ddpm-reverse-process)) | Flow matching: noise at $t = 0$, data at $t = 1$ ([CFM](../11_generative_models/flow_matching.md#conditional-flow-matching-objective)) | Both are used, so each card states its direction next to the formula. |
| Flow direction in other code | This wiki and the [pi0 paper](../15_robotics_embodied/vla_models.md#discrete-action-tokens-vs-continuous-action-experts): 0 is noise, target is data minus noise | SD3 and the released [openpi code](../15_robotics_embodied/policy_architectures.md#flow-matching-and-consistency-action-policies): 1 is noise, target is noise minus data | Flip time, target sign and [timestep shift](../11_generative_models/flow_matching.md#time-sampling-logit-normal-weighting-and-shifting) together. |
| Masked diffusion time | Discrete flow matching: all masks at $t = 0$ | MDLM: data at $\tau_m = 0$, all masks at $\tau_m = 1$ | [One card](../11_generative_models/flow_matching.md#discrete-flow-matching-and-masked-diffusion) keeps the two letters apart. |
| Guidance scale | $s$, where $s = 1$ means no guidance | $w = s - 1$, where $w = 0$ means no guidance | Use $s$ ([CFG](../11_generative_models/diffusion.md#classifier-free-guidance-and-guidance-schedules)). |
| Argument order of KL | On paper, $D_{\mathrm{KL}}(P \Vert Q)$ averages over the first argument $P$ | `F.kl_div(log_q, p)` takes the second distribution first, as log-probabilities | Write both arguments ([KL](../00_math/information_theory.md#kl-divergence)). |
| KL direction | Forward, with data or teacher first, covers every mode: maximum likelihood, [distillation](../04_llm_training/compression.md#knowledge-distillation) | Reverse, with the model first, prefers one mode: [RLHF penalty](../07_rl_for_llms/rlhf_pipeline.md#kl-regularized-objective-and-optimal-policy), [VAE posterior](../11_generative_models/autoencoders_vae.md#variational-autoencoders-and-the-elbo) | Name the order instead of writing "the KL". |
| Variance divisor | $N - 1$ (Bessel): `torch.var`, `torch.std`, pandas | $N$: `np.var`, `np.std`, [normalization layers](../02_deep_learning/regularization_norm.md#layer-normalization) | State the divisor. [GRPO](../07_rl_for_llms/policy_optimization.md#group-relative-policy-optimization) libraries differ. |
| Logarithm base | $e$ (nats): losses, entropies, perplexity | 2 for bits and [DCG](../09_evaluation/gen_retrieval_metrics.md#ranking-and-retrieval-metrics); 10 for [Elo](../09_evaluation/llm_as_judge.md#arena-leaderboards-and-bradley-terry-elo-ratings) and decibels | $\log$ means $\ln$ unless marked ([nats and bits](../00_math/information_theory.md#surprisal-and-bits-vs-nats)). |
| Place of `eps` | Inside the root: [LayerNorm](../02_deep_learning/regularization_norm.md#layer-normalization), [RMSNorm](../02_deep_learning/regularization_norm.md#rmsnorm), BatchNorm | Outside the root: [Adam](../02_deep_learning/optimizers.md#adam), PyTorch RMSProp, GRPO advantages | Write it in the formula. |
| Reward or cost | RL maximizes reward and $J(\theta)$ ([REINFORCE](../06_rl/policy_gradients.md#policy-gradient-theorem-and-reinforce)) | Code minimizes $\mathcal{L} = -J$, and [planners](../16_world_models/world_models_for_robotics.md#model-predictive-planning-in-learned-world-models) minimize cost $S = -r$ | $J$ goes up, $\mathcal{L}$ and $S$ go down. |
| Which sign is good | Higher: reward, advantage $Q - V$, log-likelihood, WGAN critic score | Lower: energy, cost, negative log-likelihood, perplexity | $A(s, a) \gt 0$ means better than the policy's average ([advantage](../06_rl/mdp_foundations.md#policies-value-functions-and-advantage)). |
| Classifier input | Raw logits: `CrossEntropyLoss`, `BCEWithLogitsLoss` | Log-probabilities: `NLLLoss`. Probabilities: `BCELoss` | Keep logits until the loss ([cross-entropy](../00_math/information_theory.md#cross-entropy)). |
| First index | From 1: diffusion steps, with $\bar\alpha_0 = 1$; Adam's step; ranks in DCG | From 0: arrays, episode steps, the oldest chunk in [ensembling](../15_robotics_embodied/robot_learning.md#action-chunking-and-temporal-ensembling) | Array entry 0 is diffusion step 1. |
| Reward index | $r_t$ follows $a_t$: this wiki's RL cards | $R_{t+1}$ follows $a_t$: Sutton and Barto, and the [agent environment card](../10_agentic_ai/environments_benchmarks.md#agentic-environment-design-and-openenv-interfaces) | Check before shifting arrays ([returns](../06_rl/mdp_foundations.md#markov-decision-processes-and-returns)). |
| Pose update | $T D$ moves along the hand's own axes | $D T$ moves along world axes | A third rule adds $\Delta p$ in the base frame but rotates about the gripper: $p' = p + \Delta p$, $R' = \Delta R R$ ([SE(3)](../15_robotics_embodied/robotics_basics.md#coordinate-frames-se3-transforms-and-rotations)). |
| Quaternion order | $(x, y, z, w)$: ROS, PyBullet, SciPy | $(w, x, y, z)$: MuJoCo, PyTorch3D | Put the order in the variable name ([rotations](../15_robotics_embodied/robotics_basics.md#coordinate-frames-se3-transforms-and-rotations)). |
| Camera matrix | World to camera, $R X_w + t$: OpenCV and the [pinhole card](../12_computer_vision/geometry_3d.md#pinhole-camera-model-intrinsics-and-extrinsics) | Camera to world, $T_{WC}$: NeRF data and robotics poses | OpenCV looks along $+z$ with $y$ down; OpenGL looks along $-z$ with $y$ up. |
| Boolean attention mask | `True` keeps: `F.scaled_dot_product_attention` | `True` hides: `nn.MultiheadAttention` | Additive masks agree: 0 keeps, $-\infty$ hides ([masks](../03_transformers/attention.md#causal-and-padding-masks)). |
| Averaging weight | On the new value: [BatchNorm](../02_deep_learning/regularization_norm.md#batch-normalization) `momentum=0.1`, Polyak $\tau_{\mathrm{tgt}} = 0.005$ | On the old value: Adam $\beta_1 = 0.9$, [EMA teacher](../12_computer_vision/self_supervised.md#non-contrastive-self-distillation-with-byol-and-dino) $m = 0.996$ | Convert with one minus the value. |
| Twist order | $(\omega, v)$: Modern Robotics | $(v, \omega)$: Pinocchio | Check before using a 6-row [Jacobian](../15_robotics_embodied/robotics_basics.md#forward-and-inverse-kinematics-and-jacobians). |

**Example:**

```python
import numpy as np, torch, torch.nn.functional as F
P, Q = torch.tensor([0.7, 0.2, 0.1]), torch.tensor([0.4, 0.4, 0.2])
kl = lambda a, b: F.kl_div(b.log(), a, reduction="sum").item()          # KL of a from b: b goes first, as logs
print(round(kl(P, Q), 4), round(kl(Q, P), 4), round(kl(P, Q) / np.log(2), 4))         # 0.1838 0.192 0.2651
x = np.array([1.0, 2.0, 3.0, 4.0]); print(round(x.var(ddof=1), 4), x.var())           # 1.6667 1.25
d, eps = 1e-4, 1e-5                                                     # a tiny signal: eps inside, then outside
print(round(d / np.sqrt(d**2 + eps), 3), round(d / (np.sqrt(d**2) + eps), 3))         # 0.032 0.909
T = np.eye(4); T[:2, :2] = [[0, -1], [1, 0]]; T[0, 3] = 1.0             # hand at x = 1, turned 90 degrees about z
D = np.eye(4); D[0, 3] = 0.1; print((T @ D)[:2, 3].tolist(), (D @ T)[:2, 3].tolist())  # [1.0, 0.1] [1.1, 0.0]
data, noise, t = 3.0, -1.0, 0.25; x_t = (1 - t) * noise + t * data      # wiki time; SD3 time would be 1 - t
u, v = data - noise, noise - data; print(x_t + (1 - t) * u, x_t - (1 - t) * v, x_t - (1 - t) * u)   # 3.0 3.0 -3.0
```

**Gotchas & Edge Cases:**

- **Reversing flow time takes three edits:** the time, the sign of the target and the timestep shift all change. With only one of them flipped the model still trains, then integrates away from the data. The last printed value is -3.0 where the data is 3.0.
- **A negative KL means wrong inputs:** a KL divergence between distributions cannot be negative. Passing probabilities where `F.kl_div` expects log-probabilities gives -1.18 for the example's P and Q.
- **Small groups magnify the divisor:** with two rollouts per prompt the two standard deviations differ by a factor of 1.414, so GRPO advantages are 0.707 or 1.0. For a single sample `torch.std` returns NaN and `np.std` returns 0.
- **Bases cancel in ratios only:** nDCG is the same in any log base, because the ideal DCG uses it too. Raw DCG and Elo gaps are not, and perplexity is right only if its exponent uses the base of the loss.
- **Array entry 0 is already noisy:** `alphas_cumprod[0]` belongs to diffusion step 1, while $\bar\alpha_0 = 1$ is clean data. Ending a sampler at the first array entry leaves a little noise in the output.
- **Left and right agree at the home pose:** when the hand's axes match the world's, a pure translation gives the same target on either side, so a test in that pose always passes. Rotate the hand first, as the example does.
- **A reordered quaternion is still valid:** the identity $(1, 0, 0, 0)$ written with $w$ first becomes a half turn about $x$ when read with $w$ last. The norm is 1 in both cases, so test with a known rotation.
- **An inverted mask can still train:** shapes match, the loss falls, and attention sees only what it should not. A row that hides every key returns zeros from `F.scaled_dot_product_attention` and NaN from `nn.MultiheadAttention` with its default `need_weights=True` (PyTorch 2.10.0 on CPU). Change a hidden token and check that the output stays the same.
- **Rates near 0 and near 1 can be the same setting:** Keras writes a BatchNorm momentum of 0.99 for what PyTorch calls 0.01. Copied unchanged, the running statistics follow little but the last batch.

**See:** [Greek Letter Collisions Across AI and ML Subfields](#greek-letter-collisions-across-ai-and-ml-subfields) · [PyTorch, NumPy, and Systems API Traps](#pytorch-numpy-and-systems-api-traps) · [Robotics Kinematics, Control, and Evaluation Statistics Equations](equations.md#robotics-kinematics-control-and-evaluation-statistics-equations) · [Generative, Vision, Robotics, and World-Model Failures](failure_modes_fixes.md#generative-vision-robotics-and-world-model-failures) · [Flow Matching vs Diffusion Equivalence](../11_generative_models/flow_matching.md#flow-matching-vs-diffusion-equivalence) · [Action Spaces, Proprioception, and State Representations](../15_robotics_embodied/robotics_basics.md#action-spaces-proprioception-and-state-representations) · **Learn more:** [F.kl_div](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.kl_div.html) · [torch.var](https://docs.pytorch.org/docs/stable/generated/torch.var.html) · [numpy.var](https://numpy.org/doc/stable/reference/generated/numpy.var.html) · [Quaternions and spatial rotation](https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation)

---

### PyTorch, NumPy, and Systems API Traps

**What:** Library defaults and calls that change numbers, shapes or gradients, often without an error. Behavior was checked on PyTorch 2.10.0 and NumPy 2.2.6, and rows name the release where a default changed.

**Why/When:** Scan it when code runs but a loss looks shifted, a gradient is NaN or memory doubles, and again before upgrading either library.

**Quick Reference:**

| API and default | What happens | Safe pattern | Card |
| --- | --- | --- | --- |
| `F.kl_div(log_q, p)`, `reduction='mean'` | Divides by every element, so `[B, C]` input is `C` times too small. `'batchmean'` divides by `size(0)` | `reduction='batchmean'` on `[B, C]`, `'sum'` for one distribution | [KL Divergence](../00_math/information_theory.md#kl-divergence) |
| `nn.MultiheadAttention(d, H)`, `batch_first=False` | Reads `[B, T, d]` as `[T, B, d]`: examples attend to each other and the output shape is unchanged | `batch_first=True`; check that weights are `[B, T, T]` | [Multi-Head Attention](../03_transformers/attention.md#multi-head-attention) |
| `F.scaled_dot_product_attention(dropout_p=p)` | A function has no mode, so dropout stays on after `eval()`. `F.dropout` likewise defaults to `training=True` | Pass `p if self.training else 0.0` | [Scaled Dot-Product Attention](../03_transformers/attention.md#scaled-dot-product-attention) |
| `F.cross_entropy(logits, y)`, classes on dim 1 | `[B, T, C]` logits raise, except when `T == C`, where the wrong axis is scored | `logits.flatten(0, 1)` with `y.flatten()` | [Cross-Entropy](../00_math/information_theory.md#cross-entropy) |
| `F.cross_entropy` after `softmax` | Applies softmax twice; with three classes the loss cannot fall below 0.551 | Pass raw logits | [Cross-Entropy](../00_math/information_theory.md#cross-entropy) |
| `ignore_index=-100`, `reduction='mean'` | Averages over kept tokens only. With none kept the loss is NaN, although the gradient is 0 (PyTorch 2.10.0 on CPU) | `reduction='sum'` divided by `max(kept, 1)`, with `kept` counted over the whole optimizer step | [SFT Objective and Completion-Only Masking](../04_llm_training/sft.md#sft-objective-and-completion-only-masking) |
| `torch.var`, `torch.std`, `correction=1` | 1.6667 on `[1, 2, 3, 4]` where `np.var` (`ddof=0`) gives 1.25 | Pass `correction=` or `ddof=` | [Expectation, Variance, and Covariance](../00_math/probability_stats.md#expectation-variance-and-covariance) |
| `torch.tensor(np_array)`, `torch.from_numpy` | Keep float64: a float32 layer raises, while elementwise math promotes and doubles memory | `torch.tensor(a, dtype=torch.float32)` | [Shapes, Broadcasting and Dtypes](../STYLE.md#shapes-broadcasting-and-dtypes) |
| `torch.where(x > 0, x.log(), 0.0)` | The value is right, but the gradient at 0 is NaN because the unselected branch is differentiated too | Keep the `where` and make its input safe: `torch.where(x > 0, x.clamp_min(1e-12).log(), 0.0)` | [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) |
| `optimizer.zero_grad()`, `set_to_none=True` since 2.0 | `.grad` becomes `None`, and the optimizer skips parameters without a gradient | Test `p.grad is not None` before reading it | [Adam](../02_deep_learning/optimizers.md#adam) |
| `torch.load(path)`, `weights_only=True` since 2.6 | Files holding custom Python objects raise `UnpicklingError` | Save `state_dict()`; pass `False` only for files you trust | [Agent Gateways, Guardrails, and Supply-Chain Risks](../10_agentic_ai/patterns_security.md#agent-gateways-guardrails-and-supply-chain-risks) |
| `x.view(shape)` | Keeps memory order, so it cannot swap axes; raises on non-contiguous tensors, where `reshape` copies | `transpose` or `permute` first, then `reshape` | [Multi-Head Attention](../03_transformers/attention.md#multi-head-attention) |
| `x.detach()` | Leaves the graph but shares memory: an in-place edit changes the original | `x.detach().clone()` before editing | [Backpropagation in Neural Nets](../02_deep_learning/nn_basics.md#backpropagation-in-neural-nets) |
| `no_grad()` and `inference_mode()` | Both skip the graph. Tensors made in inference mode raise if autograd later saves them | `no_grad()` for anything reused in training, such as targets | [Chain Rule and Computation Graphs](../00_math/calculus_autodiff.md#chain-rule-and-computation-graphs) · [Autograd and Training Mode](../STYLE.md#autograd-and-training-mode) |
| `model.eval()` | Switches Dropout and BatchNorm layers, and still builds the graph | Add `torch.no_grad()` or `inference_mode()` | [Dropout and DropPath](../02_deep_learning/regularization_norm.md#dropout-and-droppath) |
| `nn.RMSNorm(d)`, `eps=None` | Uses machine epsilon, 1.19e-7 in float32, not LayerNorm's 1e-5: inputs of 1e-4 become 0.278 instead of 0.032 | Copy `eps` from the checkpoint's config | [RMSNorm](../02_deep_learning/regularization_norm.md#rmsnorm) |
| `clip_grad_norm_` with `GradScaler` | Clips gradients that are still multiplied by the loss scale, initially 65,536 | `scaler.unscale_(optimizer)` first | [Gradient Clipping and Mixed Precision](../02_deep_learning/optimizers.md#gradient-clipping-and-mixed-precision) |
| NumPy 2 scalars | A float32 array plus `np.float64(3)` is now float64, plus `3.0` stays float32; `np.uint8(1) + 300` raises | Cast scalars, or use Python floats | [Shapes, Broadcasting and Dtypes](../STYLE.md#shapes-broadcasting-and-dtypes) |
| `DistributedDataParallel` | Averages gradients over ranks, so unequal token counts are weighted wrongly | Backpropagate `loss_sum * world_size / global_tokens`; without `world_size` the gradient is divided twice | [Data Parallelism and DDP](../05_llm_systems/distributed_training.md#data-parallelism-and-ddp) |
| GB, GiB and `nvidia-smi` | 1 GiB is 1.074 GB, and `nvidia-smi` reports MiB | Compute in bytes, convert once at the end | [Four-Model Memory Footprint and Placement](../07_rl_for_llms/rl_training_systems.md#four-model-memory-footprint-and-placement) |
| vLLM `--block-size` | Prefix-cache hits come in whole blocks, and the default differs by version and device | Read the value from the running engine | [PagedAttention and Virtual KV Blocks](../05_llm_systems/inference_serving.md#pagedattention-and-virtual-kv-blocks) |

**Example:**

```python
import numpy as np, torch, torch.nn.functional as F
P, Q = torch.tensor([[0.7, 0.2, 0.1], [0.4, 0.4, 0.2]]), torch.tensor([[0.4, 0.4, 0.2], [0.7, 0.2, 0.1]])
print([round(F.kl_div(Q.log(), P, reduction=how).item(), 4) for how in ("batchmean", "mean")])   # [0.1879, 0.0626]
v = np.array([1.0, 2.0, 3.0, 4.0]); t = torch.tensor(v)
print(t.dtype, round(t.var().item(), 4), v.var())                                                # torch.float64 1.6667 1.25
x = torch.tensor([0.0, 1.0], requires_grad=True)
torch.where(x > 0, x.log(), 0.0).sum().backward(); print(x.grad.tolist())                        # [nan, 1.0]
att = lambda bf: torch.nn.MultiheadAttention(8, 2, batch_first=bf)(*[torch.randn(2, 5, 8)] * 3)[1]
print(list(att(False).shape), list(att(True).shape))                                             # [5, 2, 2] [2, 5, 5]
with torch.inference_mode(): c = torch.ones(2)
try: (x * c).sum().backward()
except RuntimeError as e: print(str(e).split(".")[0])                    # Inference tensors cannot be saved for backward
```

**Gotchas & Edge Cases:**

- **An error is the lucky outcome:** most rows here fail only when two sizes differ. Give batch, sequence, class and head counts different values in unit tests, so that a swapped axis raises instead of training badly.
- **No gradient is not a zero gradient:** after one AdamW step, a zero gradient still moves the weight through momentum and weight decay, while `None` leaves it alone. This matters for frozen layers, adapters and heads that only some batches use.
- **`batchmean` needs a batch axis:** on a single 1-D distribution it divides by the number of classes and returns 0.0613 instead of 0.1838. Add a leading axis or use `'sum'`.
- **Guard the input, not the output:** `nan_to_num`, `where` or a mask applied after `log`, `sqrt` or a division repairs the value and leaves the gradient NaN. Clamp or replace the input before the operation.
- **`eval()` reaches modules, not functions:** functional dropout, SDPA's `dropout_p` and graph building ignore it. Evaluation usually needs `eval()` and a no-gradient context together.
- **`weights_only=False` runs code:** unpickling can execute anything stored in the file. Convert old checkpoints once in a sandbox, or ask for `safetensors`.
- **Mean of means is not the mean:** averaging per micro-batch or per rank gives short sequences too much weight, and gradient accumulation repeats the mistake. Sum the token losses and divide once by the token count of the whole step. Under DDP also multiply by the world size, because it averages over ranks: without that factor, two ranks train on half the gradient.
- **Defaults move between releases:** `set_to_none` changed in 2.0, `weights_only` in 2.6, and scalar promotion in NumPy 2. PyTorch 2.10.0 warns that `F.kl_div`'s `'mean'` will become `'batchmean'`. Pin versions, and pass the argument explicitly wherever the number matters.
- **Same option name, opposite meaning:** `momentum` weighs history in SGD and the new batch in BatchNorm, and a boolean mask hides positions in one attention API and keeps them in the other. See [Sign, Base, Direction, and Divisor Conventions](#sign-base-direction-and-divisor-conventions).

**See:** [Numerical, Gradient, and Pretraining Instabilities](failure_modes_fixes.md#numerical-gradient-and-pretraining-instabilities) · [Latin Symbols, Operators, and Tensor Shape Conventions](#latin-symbols-operators-and-tensor-shape-conventions) · [Causal and Padding Masks](../03_transformers/attention.md#causal-and-padding-masks) · [Batch Normalization](../02_deep_learning/regularization_norm.md#batch-normalization) · [Forward vs Reverse-Mode Autodiff](../00_math/calculus_autodiff.md#forward-vs-reverse-mode-autodiff) · [Style guide](../STYLE.md) · **Learn more:** [PyTorch autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html) · [torch.load](https://docs.pytorch.org/docs/stable/generated/torch.load.html) · [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) · [NumPy 2 migration guide](https://numpy.org/doc/stable/numpy_2_0_migration_guide.html)

---

### Cross-Wiki Acronym Glossary and Acronym Collisions

**What:** Two lookup tables. The first covers acronyms that have more than one meaning or that are easily confused with a neighbor. The second lists over 110 acronyms alphabetically, each linked to its main card.

**Why/When:** Use it to decode an unfamiliar card, and before writing ACT, EP, SP or TD in a document that people from another field will read.

**Collision Table:**

| Acronyms | In this wiki | Other reading or neighbor | How to tell |
| --- | --- | --- | --- |
| ACT | [Action Chunking with Transformers](../15_robotics_embodied/robot_learning.md#action-chunking-and-temporal-ensembling), a robot policy | Adaptive Computation Time, a learned number of steps per input (no card here) | Chunk length, or halting probability |
| ASR | [Attack success rate](../10_agentic_ai/patterns_security.md#adversarial-red-teaming-for-tool-using-agents) | Automatic speech recognition | A percentage of attacks, or a task with audio input |
| CAD, CAN | [Computer-aided design](../18_physical_foundations/cad_mechanical_design.md#parametric-b-rep-modeling-constraints-and-design-intent) and [Controller Area Network](../18_physical_foundations/actuators_embedded.md#uart-i2c-spi-can-and-real-time-embedded-buses) | Computer-aided dispatch; contrastive activation | Parametric geometry vs differential robot bus |
| CFG | [Classifier-free guidance](../11_generative_models/diffusion.md#classifier-free-guidance-and-guidance-schedules) | [Context-free grammar](../04_llm_training/decoding.md#constrained-and-grammar-guided-decoding) | Has a scale $s$, or has a parser |
| CP | [Context parallelism](../05_llm_systems/distributed_training.md#context-ring-and-expert-parallelism) | Conformal prediction, sets with guaranteed coverage (no card here) | GPUs and sequence shards, or a calibration set |
| DDP, DDPM, DDIM, DDPG | [DDP](../05_llm_systems/distributed_training.md#data-parallelism-and-ddp) copies a model across GPUs. [DDPM](../11_generative_models/diffusion.md#forward-noising-and-ddpm-reverse-process) and [DDIM](../11_generative_models/diffusion.md#ddim-and-high-order-diffusion-samplers) are diffusion methods | [DDPG](../06_rl/policy_gradients.md#continuous-control-with-ddpg-td3-and-sac) is an RL algorithm | DDPM samples with fresh noise; DDIM can be deterministic |
| DP | [Data parallelism](../05_llm_systems/distributed_training.md#data-parallelism-and-ddp) | [Dynamic programming](../06_rl/mdp_foundations.md#dynamic-programming-and-policy-iteration), [Diffusion Policy](../15_robotics_embodied/policy_architectures.md#diffusion-policy-for-visuomotor-control), differential privacy (no card here) | Ranks, Bellman backups, robot actions, or a privacy budget |
| EP | [Expert parallelism](../05_llm_systems/distributed_training.md#context-ring-and-expert-parallelism) | Expectation Propagation, approximate Bayesian inference (no card here) | Mixture-of-experts training, or a posterior |
| FNO, FOC | [Fourier Neural Operator](../18_physical_foundations/physics_based_ml.md#neural-operators-fno-and-meshgraphnets) | [Field-oriented control](../18_physical_foundations/actuators_embedded.md#pwm-motor-drivers-and-current-sensing-loops) for BLDC torque loops | Spectral PDE surrogate vs dq-axis motor currents |
| FP | Floating point, as in [FP16 and FP8](../04_llm_training/compression.md#quantization-fundamentals) | [False positives](../01_classic_ml/metrics.md#precision-recall-and-f1) | Followed by a bit width, or next to FN |
| HG | The source book of this wiki, cited as in "HG p.144" | Human-gated, in [HG-DAgger](../15_robotics_embodied/robot_learning.md#interactive-corrections-hg-dagger-and-online-rl-fine-tuning) | A page or part number, or a robot-learning method |
| IS | [Importance sampling](../00_math/probability_stats.md#monte-carlo-and-importance-sampling) | Inception Score, an image-quality metric (no card here) | Weights $p / q$, or generated images |
| JEPA, RSSM, MPC, MPPI | [JEPA](../16_world_models/jepa_predictive.md#joint-embedding-predictive-architecture-foundations) learns representations, and an [RSSM](../16_world_models/latent_world_models.md#recurrent-state-space-models-and-stochastic-latents) is a latent dynamics model | [MPC](../06_rl/model_based_rl.md#mpc-and-cross-entropy-method-planning) is a replanning loop, and [MPPI](../16_world_models/world_models_for_robotics.md#model-predictive-planning-in-learned-world-models) is one optimizer inside it | Model or planner: a system needs both |
| KL, JS, TV | [KL](../00_math/information_theory.md#kl-divergence) is asymmetric and unbounded | [JS and TV](../00_math/information_theory.md#js-divergence-tv-and-wasserstein) are symmetric, with maxima $\ln 2$ and 1 | Does swapping P and Q change it? |
| MAE | [Masked autoencoder](../12_computer_vision/self_supervised.md#masked-image-modeling-and-mae) | [Mean absolute error](../01_classic_ml/metrics.md#regression-metrics) | A model, or a number |
| MAP | [Maximum a posteriori](../00_math/probability_stats.md#mle-and-map) | [Mean average precision](../12_computer_vision/detection.md#open-vocabulary-detection-and-detection-metrics), usually written mAP | Has a prior, or has IoU thresholds |
| MCP, A2A, RAG | [MCP](../10_agentic_ai/protocols.md#model-context-protocol-architecture-and-primitives) exposes tools and data to a model. [A2A](../10_agentic_ai/protocols.md#agent-to-agent-protocol-and-discovery) connects agents to other agents | [RAG](../10_agentic_ai/rag.md#core-rag-architecture-and-failure-points) is a retrieval pattern, not a protocol | One system can use all three |
| PI | [Position interpolation](../03_transformers/embeddings_positional.md#context-extension-with-pi-ntk-and-yarn) | Physical Intelligence, the company behind pi0; policy iteration | Context length, robots, or an MDP |
| PQ | [Panoptic quality](../12_computer_vision/segmentation.md#semantic-instance-and-panoptic-segmentation) | Product quantization, compressed vector search (no card here) | Segmentation, or a vector index |
| PRM | [Process reward model](../07_rl_for_llms/reward_models.md#outcome-vs-process-reward-models) | Probabilistic roadmap, a robot motion planner (no card here) | Scores steps, or connects poses |
| SDF | [SDFormat](../18_physical_foundations/robot_models_urdf_mjcf.md#urdf-xacro-sdf-and-mjcf-format-tradeoffs), robot world/model XML | Signed distance field for 3D geometry and PhysX concave collision | XML asset schema vs scalar distance field |
| SFT, RFT, RLHF, RLVR | [SFT](../04_llm_training/sft.md#sft-objective-and-completion-only-masking) imitates demonstrations. RFT here is [rejection-sampling fine-tuning](../07_rl_for_llms/synthetic_data.md#rejection-sampling-fine-tuning-and-star) | [RLHF](../07_rl_for_llms/rlhf_pipeline.md#four-model-rlhf-pipeline) learns from a reward model and [RLVR](../07_rl_for_llms/rlhf_pipeline.md#rlhf-vs-rlvr-paradigms) from a checker. Some products use RFT for reinforcement fine-tuning | Imitation loss, or a policy gradient on a reward |
| SP | [Sequence parallelism](../05_llm_systems/distributed_training.md#tensor-parallelism-and-sequence-parallelism) | Shortest path in graphs and planning (no card here); standard parameterization, the baseline of [muP](../04_llm_training/pretraining_scaling.md#hyperparameter-transfer-and-mup) | GPUs, graphs, or width scaling |
| SSD | [State space duality](../13_state_space_models/mamba.md#mamba-2-and-state-space-duality) | Solid-state drive; Single Shot Detector, an object detector (no card here) | Mamba, storage, or boxes |
| TD | [Temporal difference](../06_rl/value_based.md#temporal-difference-learning-and-bootstrapping) | TD3 is [Twin Delayed DDPG](../06_rl/policy_gradients.md#continuous-control-with-ddpg-td3-and-sac), and [TD-MPC](../16_world_models/latent_world_models.md#td-mpc-and-implicit-latent-dynamics-planning) is a planner with a TD-learned value | TD alone is the learning rule |
| TP | [Tensor parallelism](../05_llm_systems/distributed_training.md#tensor-parallelism-and-sequence-parallelism) | [True positives](../01_classic_ml/metrics.md#precision-recall-and-f1) | GPUs, or a confusion matrix |
| VLM, VLA, IDM, WAM | A [VLM](../14_multimodal_vlm/vlm_architectures.md#vision-language-connectors-and-projector-designs) outputs text, and a [VLA](../15_robotics_embodied/vla_models.md#vision-language-action-model-paradigm) outputs actions | An [IDM](../16_world_models/world_models_for_robotics.md#inverse-dynamics-models-and-video-to-action-pretraining) infers the action between two observations. A [WAM](../17_frontier/world_models.md#world-action-models-and-unified-video-policy-foundation-models) predicts future video and actions (as of 2026-12) | Ask what comes out: text, actions, or both video and actions |
| WD, MMD | WD is a [Wasserstein distance](../00_math/information_theory.md#js-divergence-tv-and-wasserstein), written $W_1$ here. MMD is maximum mean discrepancy, a kernel distance (no card here) | WD also means [weight decay](../02_deep_learning/optimizers.md#adamw-and-decoupled-weight-decay), written $\lambda_{\mathrm{wd}}$ here | Compares distributions, or shrinks weights |

**Quick Reference:** DDPG, DP, FP, HG, MMD, PI, PQ, RFT and WD appear only in the collision table above.

| Acronym | Stands for | Main card |
| --- | --- | --- |
| A2A | Agent2Agent protocol | [Agent-to-Agent Protocol and Discovery](../10_agentic_ai/protocols.md#agent-to-agent-protocol-and-discovery) |
| ACT | Action Chunking with Transformers | [Action Chunking and Temporal Ensembling](../15_robotics_embodied/robot_learning.md#action-chunking-and-temporal-ensembling) |
| ALiBi | Attention with Linear Biases | [ALiBi and Relative Position Biases](../03_transformers/embeddings_positional.md#alibi-and-relative-position-biases) |
| AP | Average precision | [PR-AUC and Average Precision](../01_classic_ml/metrics.md#pr-auc-and-average-precision) |
| ASR | Attack success rate | [Adversarial Red Teaming for Tool-Using Agents](../10_agentic_ai/patterns_security.md#adversarial-red-teaming-for-tool-using-agents) |
| BC | Behavior cloning | [Behavior Cloning and Covariate Shift](../06_rl/imitation_offline.md#behavior-cloning-and-covariate-shift) |
| BoN | Best-of-N sampling | [Best-of-N Sampling and Majority Voting](../08_reasoning/test_time_scaling.md#best-of-n-sampling-and-majority-voting) |
| BPE | Byte-pair encoding | [BPE and Byte-Level BPE](../03_transformers/tokenization.md#bpe-and-byte-level-bpe) |
| BPTT | Backpropagation through time | [Vanilla RNN and BPTT](../02_deep_learning/rnn_lstm.md#vanilla-rnn-and-bptt) |
| B-Rep | Boundary representation | [Parametric B-Rep Modeling, Constraints, and Design Intent](../18_physical_foundations/cad_mechanical_design.md#parametric-b-rep-modeling-constraints-and-design-intent) |
| CAN | Controller Area Network | [UART, I2C, SPI, CAN, and Real-Time Embedded Buses](../18_physical_foundations/actuators_embedded.md#uart-i2c-spi-can-and-real-time-embedded-buses) |
| CEM | Cross-entropy method | [MPC and Cross-Entropy Method Planning](../06_rl/model_based_rl.md#mpc-and-cross-entropy-method-planning) |
| CFG | Classifier-free guidance | [Classifier-Free Guidance and Guidance Schedules](../11_generative_models/diffusion.md#classifier-free-guidance-and-guidance-schedules) |
| CFM | Conditional flow matching | [Conditional Flow Matching Objective](../11_generative_models/flow_matching.md#conditional-flow-matching-objective) |
| CoT | Chain-of-thought | [Chain-of-Thought and Self-Consistency](../04_llm_training/prompting.md#chain-of-thought-and-self-consistency) |
| CP | Context parallelism | [Context, Ring, and Expert Parallelism](../05_llm_systems/distributed_training.md#context-ring-and-expert-parallelism) |
| CQL | Conservative Q-learning | [Conservative Q-Learning and Implicit Q-Learning](../06_rl/imitation_offline.md#conservative-q-learning-and-implicit-q-learning) |
| DAPO | Decoupled Clip and Dynamic Sampling Policy Optimization | [DAPO and Dr GRPO Fixes](../07_rl_for_llms/policy_optimization.md#dapo-and-dr-grpo-fixes) |
| DDIM | Denoising diffusion implicit models | [DDIM and High-Order Diffusion Samplers](../11_generative_models/diffusion.md#ddim-and-high-order-diffusion-samplers) |
| DDP | Distributed Data Parallel | [Data Parallelism and DDP](../05_llm_systems/distributed_training.md#data-parallelism-and-ddp) |
| DDPM | Denoising diffusion probabilistic models | [Forward Noising and DDPM Reverse Process](../11_generative_models/diffusion.md#forward-noising-and-ddpm-reverse-process) |
| DFM | Design for manufacturing | [DFM for 3D Printing, CNC Machining, and Fasteners](../18_physical_foundations/cad_mechanical_design.md#dfm-for-3d-printing-cnc-machining-and-fasteners) |
| DiT | Diffusion Transformer | [Latent Diffusion, DiT, and Noise Schedules](../11_generative_models/diffusion.md#latent-diffusion-dit-and-noise-schedules) |
| DPO | Direct Preference Optimization | [Direct Preference Optimization](../07_rl_for_llms/preference_optimization.md#direct-preference-optimization) |
| DQN | Deep Q-network | [Deep Q-Networks and Replay Buffers](../06_rl/value_based.md#deep-q-networks-and-replay-buffers) |
| ECE | Expected calibration error | [Calibration, Brier Score, and ECE](../01_classic_ml/metrics.md#calibration-brier-score-and-ece) |
| ELBO | Evidence lower bound | [Variational Autoencoders and the ELBO](../11_generative_models/autoencoders_vae.md#variational-autoencoders-and-the-elbo) |
| EMA | Exponential moving average | [Non-Contrastive Self-Distillation with BYOL and DINO](../12_computer_vision/self_supervised.md#non-contrastive-self-distillation-with-byol-and-dino) |
| EP | Expert parallelism | [Context, Ring, and Expert Parallelism](../05_llm_systems/distributed_training.md#context-ring-and-expert-parallelism) |
| ESS | Effective sample size | [Monte Carlo and Importance Sampling](../00_math/probability_stats.md#monte-carlo-and-importance-sampling) |
| FAST | Frequency-space Action Sequence Tokenization | [Autoregressive Action Tokenization and FAST](../15_robotics_embodied/policy_architectures.md#autoregressive-action-tokenization-and-fast) |
| FNO | Fourier Neural Operator | [Neural Operators, FNO, and MeshGraphNets](../18_physical_foundations/physics_based_ml.md#neural-operators-fno-and-meshgraphnets) |
| FOC | Field-oriented control | [PWM, Motor Drivers, and Current Sensing Loops](../18_physical_foundations/actuators_embedded.md#pwm-motor-drivers-and-current-sensing-loops) |
| FSDP | Fully Sharded Data Parallel | [ZeRO and FSDP Sharding](../05_llm_systems/distributed_training.md#zero-and-fsdp-sharding) |
| GAE | Generalized Advantage Estimation | [Generalized Advantage Estimation](../06_rl/policy_gradients.md#generalized-advantage-estimation) |
| GD&T | Geometric dimensioning and tolerancing | [Engineering Tolerances, Fits, and Geometric Dimensioning](../18_physical_foundations/cad_mechanical_design.md#engineering-tolerances-fits-and-geometric-dimensioning) |
| GQA | Grouped-query attention | [MQA and GQA](../03_transformers/attention.md#mqa-and-gqa) |
| GRPO | Group Relative Policy Optimization | [Group Relative Policy Optimization](../07_rl_for_llms/policy_optimization.md#group-relative-policy-optimization) |
| HiPPO | High-order polynomial projection operators | [HiPPO Matrix and Long-Range Memory Initialization](../13_state_space_models/ssm_foundations.md#hippo-matrix-and-long-range-memory-initialization) |
| HNN | Hamiltonian neural network | [Hamiltonian, Lagrangian, and Structure-Preserving Networks](../18_physical_foundations/physics_based_ml.md#hamiltonian-lagrangian-and-structure-preserving-networks) |
| IDM | Inverse dynamics model | [Inverse Dynamics Models and Video-to-Action Pretraining](../16_world_models/world_models_for_robotics.md#inverse-dynamics-models-and-video-to-action-pretraining) |
| IK | Inverse kinematics | [Forward and Inverse Kinematics and Jacobians](../15_robotics_embodied/robotics_basics.md#forward-and-inverse-kinematics-and-jacobians) |
| IPO | Identity Preference Optimization | [IPO and SimPO Objectives](../07_rl_for_llms/preference_optimization.md#ipo-and-simpo-objectives) |
| IQL | Implicit Q-learning | [Conservative Q-Learning and Implicit Q-Learning](../06_rl/imitation_offline.md#conservative-q-learning-and-implicit-q-learning) |
| IS | Importance sampling | [Monte Carlo and Importance Sampling](../00_math/probability_stats.md#monte-carlo-and-importance-sampling) |
| JEPA | Joint-embedding predictive architecture | [Joint-Embedding Predictive Architecture Foundations](../16_world_models/jepa_predictive.md#joint-embedding-predictive-architecture-foundations) |
| JS | Jensen–Shannon divergence | [JS Divergence, TV, and Wasserstein](../00_math/information_theory.md#js-divergence-tv-and-wasserstein) |
| KL | Kullback–Leibler divergence | [KL Divergence](../00_math/information_theory.md#kl-divergence) |
| KTO | Kahneman–Tversky Optimization | [KTO and Unpaired Preference Learning](../07_rl_for_llms/preference_optimization.md#kto-and-unpaired-preference-learning) |
| LCP | Linear complementarity problem | [Friction, Restitution, and Complementarity Contact Models](../18_physical_foundations/rigid_body_physics.md#friction-restitution-and-complementarity-contact-models) |
| LNN | Lagrangian neural network | [Hamiltonian, Lagrangian, and Structure-Preserving Networks](../18_physical_foundations/physics_based_ml.md#hamiltonian-lagrangian-and-structure-preserving-networks) |
| LoRA | Low-rank adaptation | [LoRA Formulation and Scaling](../04_llm_training/peft.md#lora-formulation-and-scaling) |
| MAE | Masked autoencoder | [Masked Image Modeling and MAE](../12_computer_vision/self_supervised.md#masked-image-modeling-and-mae) |
| MAP | Maximum a posteriori | [MLE and MAP](../00_math/probability_stats.md#mle-and-map) |
| MCP | Model Context Protocol | [Model Context Protocol Architecture and Primitives](../10_agentic_ai/protocols.md#model-context-protocol-architecture-and-primitives) |
| MCTS | Monte Carlo tree search | [Monte Carlo Tree Search and MuZero](../06_rl/model_based_rl.md#monte-carlo-tree-search-and-muzero) |
| MDLM | Masked diffusion language model | [Discrete Flow Matching and Masked Diffusion](../11_generative_models/flow_matching.md#discrete-flow-matching-and-masked-diffusion) |
| MDP | Markov decision process | [Markov Decision Processes and Returns](../06_rl/mdp_foundations.md#markov-decision-processes-and-returns) |
| MFU | Model FLOPs utilization | [MFU, Activation Checkpointing, and Fault Tolerance](../05_llm_systems/distributed_training.md#mfu-activation-checkpointing-and-fault-tolerance) |
| MHA | Multi-head attention | [Multi-Head Attention](../03_transformers/attention.md#multi-head-attention) |
| MJCF | MuJoCo XML format | [URDF, Xacro, SDF, and MJCF Format Tradeoffs](../18_physical_foundations/robot_models_urdf_mjcf.md#urdf-xacro-sdf-and-mjcf-format-tradeoffs) |
| MLA | Multi-head latent attention | [Multi-Head Latent Attention](../03_transformers/attention.md#multi-head-latent-attention) |
| MLE | Maximum likelihood estimation | [MLE and MAP](../00_math/probability_stats.md#mle-and-map) |
| MMRV | Mean maximum rank violation | [Simulation Benchmarks and SIMPLER Evaluation](../15_robotics_embodied/embodied_reasoning_eval.md#simulation-benchmarks-and-simpler-evaluation) |
| MoE | Mixture of experts | [Sparse Mixture of Experts](../03_transformers/moe.md#sparse-mixture-of-experts) |
| MPC | Model predictive control | [MPC and Cross-Entropy Method Planning](../06_rl/model_based_rl.md#mpc-and-cross-entropy-method-planning) |
| MPPI | Model predictive path integral control | [Model-Predictive Planning in Learned World Models](../16_world_models/world_models_for_robotics.md#model-predictive-planning-in-learned-world-models) |
| MQA | Multi-query attention | [MQA and GQA](../03_transformers/attention.md#mqa-and-gqa) |
| MTP | Multi-token prediction | [Multi-Token Prediction Heads](../03_transformers/prediction_heads.md#multi-token-prediction-heads) |
| muP | Maximal Update Parametrization | [Hyperparameter Transfer and muP](../04_llm_training/pretraining_scaling.md#hyperparameter-transfer-and-mup) |
| nDCG | Normalized discounted cumulative gain | [Ranking and Retrieval Metrics](../09_evaluation/gen_retrieval_metrics.md#ranking-and-retrieval-metrics) |
| NeRF | Neural radiance field | [Neural Radiance Fields and Volume Rendering](../12_computer_vision/geometry_3d.md#neural-radiance-fields-and-volume-rendering) |
| NMS | Non-maximum suppression | [Non-Maximum Suppression and Box Decoding](../12_computer_vision/detection.md#non-maximum-suppression-and-box-decoding) |
| ORPO | Odds Ratio Preference Optimization | [ORPO and DPO Failure Modes](../07_rl_for_llms/preference_optimization.md#orpo-and-dpo-failure-modes) |
| OXE | Open X-Embodiment | [Robot Datasets, OXE, and Scaling Data Collection](../15_robotics_embodied/sim2real_data.md#robot-datasets-oxe-and-scaling-data-collection) |
| PINN | Physics-informed neural network | [Physics-Informed Neural Networks and PDE Residuals](../18_physical_foundations/physics_based_ml.md#physics-informed-neural-networks-and-pde-residuals) |
| PP | Pipeline parallelism | [Pipeline Parallelism and Bubble Schedules](../05_llm_systems/distributed_training.md#pipeline-parallelism-and-bubble-schedules) |
| PPO | Proximal Policy Optimization | [TRPO and Proximal Policy Optimization](../06_rl/policy_gradients.md#trpo-and-proximal-policy-optimization) |
| PRM | Process reward model | [Outcome vs Process Reward Models](../07_rl_for_llms/reward_models.md#outcome-vs-process-reward-models) |
| PWM | Pulse-width modulation | [PWM, Motor Drivers, and Current Sensing Loops](../18_physical_foundations/actuators_embedded.md#pwm-motor-drivers-and-current-sensing-loops) |
| RAG | Retrieval-augmented generation | [Core RAG Architecture and Failure Points](../10_agentic_ai/rag.md#core-rag-architecture-and-failure-points) |
| RLHF | Reinforcement learning from human feedback | [Four-Model RLHF Pipeline](../07_rl_for_llms/rlhf_pipeline.md#four-model-rlhf-pipeline) |
| RLOO | REINFORCE leave-one-out | [RLOO and REINFORCE++ Baselines](../07_rl_for_llms/policy_optimization.md#rloo-and-reinforce-baselines) |
| RLVR | Reinforcement learning with verifiable rewards | [RLHF vs RLVR Paradigms](../07_rl_for_llms/rlhf_pipeline.md#rlhf-vs-rlvr-paradigms) |
| RoPE | Rotary position embedding | [Rotary Position Embedding](../03_transformers/embeddings_positional.md#rotary-position-embedding) |
| RRF | Reciprocal rank fusion | [Dense, Sparse, and Hybrid Retrieval](../10_agentic_ai/rag.md#dense-sparse-and-hybrid-retrieval) |
| RSSM | Recurrent state-space model | [Recurrent State-Space Models and Stochastic Latents](../16_world_models/latent_world_models.md#recurrent-state-space-models-and-stochastic-latents) |
| RTC | Real-time chunking | [Observation Conditioning, History Windows, and Real-Time Latency](../15_robotics_embodied/policy_architectures.md#observation-conditioning-history-windows-and-real-time-latency) |
| SAC | Soft Actor-Critic | [Continuous Control with DDPG, TD3, and SAC](../06_rl/policy_gradients.md#continuous-control-with-ddpg-td3-and-sac) |
| SDF | Simulation Description Format | [URDF, Xacro, SDF, and MJCF Format Tradeoffs](../18_physical_foundations/robot_models_urdf_mjcf.md#urdf-xacro-sdf-and-mjcf-format-tradeoffs) |
| SDPA | Scaled dot-product attention | [Scaled Dot-Product Attention](../03_transformers/attention.md#scaled-dot-product-attention) |
| SFT | Supervised fine-tuning | [SFT Objective and Completion-Only Masking](../04_llm_training/sft.md#sft-objective-and-completion-only-masking) |
| SNR | Signal-to-noise ratio | [Epsilon, x0, and v-Prediction Parameterizations](../11_generative_models/diffusion.md#epsilon-x0-and-v-prediction-parameterizations) |
| SP | Sequence parallelism | [Tensor Parallelism and Sequence Parallelism](../05_llm_systems/distributed_training.md#tensor-parallelism-and-sequence-parallelism) |
| SSD | State space duality | [Mamba-2 and State Space Duality](../13_state_space_models/mamba.md#mamba-2-and-state-space-duality) |
| SSM | State space model | [Continuous-Time Linear State Space Models](../13_state_space_models/ssm_foundations.md#continuous-time-linear-state-space-models) |
| STaR | Self-Taught Reasoner | [Rejection Sampling Fine-Tuning and STaR](../07_rl_for_llms/synthetic_data.md#rejection-sampling-fine-tuning-and-star) |
| TD | Temporal difference | [Temporal Difference Learning and Bootstrapping](../06_rl/value_based.md#temporal-difference-learning-and-bootstrapping) |
| TP | Tensor parallelism | [Tensor Parallelism and Sequence Parallelism](../05_llm_systems/distributed_training.md#tensor-parallelism-and-sequence-parallelism) |
| TPOT | Time per output token | [Disaggregated Serving and Latency SLAs](../05_llm_systems/inference_serving.md#disaggregated-serving-and-latency-slas) |
| TRPO | Trust Region Policy Optimization | [TRPO and Proximal Policy Optimization](../06_rl/policy_gradients.md#trpo-and-proximal-policy-optimization) |
| TTFT | Time to first token | [Disaggregated Serving and Latency SLAs](../05_llm_systems/inference_serving.md#disaggregated-serving-and-latency-slas) |
| TTT | Test-time training | [Continual Learning, Persistent Memory, and Test-Time Adaptation](../17_frontier/reasoning_agents.md#continual-learning-persistent-memory-and-test-time-adaptation) (as of 2026-12) |
| TV | Total variation distance | [JS Divergence, TV, and Wasserstein](../00_math/information_theory.md#js-divergence-tv-and-wasserstein) |
| UCB | Upper confidence bound | [Epsilon-Greedy, UCB, and Thompson Sampling](../06_rl/exploration_rewards.md#epsilon-greedy-ucb-and-thompson-sampling) |
| URDF | Unified Robot Description Format | [URDF, Xacro, SDF, and MJCF Format Tradeoffs](../18_physical_foundations/robot_models_urdf_mjcf.md#urdf-xacro-sdf-and-mjcf-format-tradeoffs) |
| VAE | Variational autoencoder | [Variational Autoencoders and the ELBO](../11_generative_models/autoencoders_vae.md#variational-autoencoders-and-the-elbo) |
| ViT | Vision Transformer | [Patch Embeddings and Standard ViT Architecture](../12_computer_vision/vision_transformers.md#patch-embeddings-and-standard-vit-architecture) |
| VJP | Vector-Jacobian product | [Forward vs Reverse-Mode Autodiff](../00_math/calculus_autodiff.md#forward-vs-reverse-mode-autodiff) |
| VLA | Vision-language-action model | [Vision-Language-Action Model Paradigm](../15_robotics_embodied/vla_models.md#vision-language-action-model-paradigm) |
| VLM | Vision-language model | [Vision-Language Connectors and Projector Designs](../14_multimodal_vlm/vlm_architectures.md#vision-language-connectors-and-projector-designs) |
| WAM | World action model | [World Action Models and Unified Video-Policy Foundation Models](../17_frontier/world_models.md#world-action-models-and-unified-video-policy-foundation-models) (as of 2026-12) |
| WSD | Warmup-stable-decay schedule | [Learning Rate Warmup and Schedules](../02_deep_learning/optimizers.md#learning-rate-warmup-and-schedules) |
| YaRN | Yet another RoPE extension method | [Context Extension with PI, NTK, and YaRN](../03_transformers/embeddings_positional.md#context-extension-with-pi-ntk-and-yarn) |
| ZeRO | Zero Redundancy Optimizer | [ZeRO and FSDP Sharding](../05_llm_systems/distributed_training.md#zero-and-fsdp-sharding) |
| ZOH | Zero-order hold | [Discretization with Zero-Order Hold and Bilinear Transform](../13_state_space_models/ssm_foundations.md#discretization-with-zero-order-hold-and-bilinear-transform) |

**Example:**

```python
import numpy as np
x = np.arange(10.0); gram = np.exp(-(x[:, None] - x[None]) ** 2 / 8)    # RBF kernel for MMD, bandwidth 2
def distances(p, q):
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = lambda a, b: np.nansum(a * np.log(a / b))                  # 0 log 0 counts as 0
        m, gap = (p + q) / 2, p - q
        return [round(float(d), 3) for d in (kl(p, q), (kl(p, m) + kl(q, m)) / 2, abs(gap).sum() / 2,
                                             abs(np.cumsum(gap)).sum(), gap @ gram @ gap)]
spike = np.eye(10)                                                      # row i puts all mass on point i
print("KL, JS, TV, W1, MMD^2")                                          # KL, JS, TV, W1, MMD^2
print(distances(spike[2], spike[3]))                                    # [inf, 0.693, 1.0, 1.0, 0.235]
print(distances(spike[2], spike[8]))                                    # [inf, 0.693, 1.0, 6.0, 1.978]
```

**Gotchas & Edge Cases:**

- **Capital letters do not settle MAP:** detection papers write mAP, but information-retrieval papers also use MAP for mean average precision over queries. Spell it out when both communities read the text.
- **RFT names two training loops:** rejection-sampling fine-tuning is supervised learning on filtered samples. Reinforcement fine-tuning updates the policy from a grader's score. Data needs, cost and failure modes differ.
- **TD3 is not version 3 of TD:** it is an actor-critic method for continuous actions, whose critics happen to use TD targets.
- **Layers are not alternatives:** RAG, MCP and A2A retrieve text, expose tools and delegate work. JEPA, RSSM, MPC and MPPI split the same way into models and planners. "A or B" is often the wrong question.
- **Divergences differ in what they see:** on disjoint supports KL is infinite, and JS and TV sit at their maximum at any distance. $W_1$ keeps growing. Squared MMD with an RBF kernel also sees distance, but saturates after a few bandwidths, at 2 here.
- **Parallelism initials collide with statistics:** TP, FP and DP each mean one thing in a cluster and another in an evaluation report. In mixed documents write "tensor parallelism" and "true positives" in full.
- **Same letters, different numbers:** AP for one class, mAP over classes, and COCO AP over IoU thresholds are three metrics. Give the protocol with the number; see [detection metrics](../12_computer_vision/detection.md#open-vocabulary-detection-and-detection-metrics).
- **New labels move quickly:** the line between a VLA and a WAM differs between papers as of 2026-12. Compare inputs, outputs and training targets instead of names.

**See:** [Sign, Base, Direction, and Divisor Conventions](#sign-base-direction-and-divisor-conventions) · [3D-to-5D Parallelism Topology and Fault-Tolerance Sizing](memory_parallelism_formulas.md#3d-to-5d-parallelism-topology-and-fault-tolerance-sizing) · [Choosing Agentic Architecture Across Workflows, Loops, and Graphs](decision_trees.md#choosing-agentic-architecture-across-workflows-loops-and-graphs) · [RAG, Agentic Systems, and Evaluation Failures](failure_modes_fixes.md#rag-agentic-systems-and-evaluation-failures) · [LLM Threat Taxonomy](../04_llm_training/hallucination_safety.md#llm-threat-taxonomy) · **Learn more:** [Ultrascale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) · [Spinning Up in Deep RL](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) · [Model Context Protocol](https://modelcontextprotocol.io/docs/getting-started/intro) · [A2A Protocol](https://a2a-protocol.org/latest/)
