# Reinforcement Learning Foundations (`06_rl/`)

> Scope: MDPs & Bellman equations, TD/DQN value-based RL, policy gradients/PPO/SAC, exploration & reward design, imitation & offline RL, and model-based planning — with PyTorch/numerical gotchas. · **Prereqs:** [00_math/README.md](../00_math/README.md) · [01_classic_ml/README.md](../01_classic_ml/README.md) · [02_deep_learning/README.md](../02_deep_learning/README.md) · **Style Guide:** [STYLE.md](../STYLE.md) · **Source:** HG Part I + Sutton & Barto / Spinning Up

## How These Topics Connect

```mermaid
flowchart LR
    MDP["mdp_foundations.md<br/>MDP, Bellman, DP, MC"]
    VAL["value_based.md<br/>TD, Q-Learning, DQN"]
    PG["policy_gradients.md<br/>REINFORCE, GAE, PPO, SAC"]
    EXP["exploration_rewards.md<br/>Bandits, HER, PBRS, Hacking"]
    OFF["imitation_offline.md<br/>BC, DAgger, CQL, IQL, DT"]
    MB["model_based_rl.md<br/>Dyna, MBPO, CEM, MuZero"]
    LLM["07_rl_for_llms/<br/>RLHF, GRPO, DPO, Agentic RL"]

    MDP -->|"Bellman backups"| VAL
    MDP -->|"Policy gradient"| PG
    VAL -->|"Critic / Q-target"| PG
    MDP -->|"Reward signal"| EXP
    EXP -->|"Exploration & shaping"| VAL
    EXP -->|"Reward hacking"| PG
    MDP -->|"Fixed dataset / expert"| OFF
    MDP -->|"Learned dynamics"| MB
    MB -->|"Short rollouts / planning"| PG
    PG -->|"PPO & GAE"| LLM
```

## Module Index & Locked Anchors

### [mdp_foundations.md](mdp_foundations.md)
[Markov Decision Processes and Returns](mdp_foundations.md#markov-decision-processes-and-returns) · [Policies, Value Functions, and Advantage](mdp_foundations.md#policies-value-functions-and-advantage) · [Bellman Expectation and Optimality Equations](mdp_foundations.md#bellman-expectation-and-optimality-equations) · [Dynamic Programming and Policy Iteration](mdp_foundations.md#dynamic-programming-and-policy-iteration) · [Monte Carlo Prediction and Control](mdp_foundations.md#monte-carlo-prediction-and-control) · [On-Policy vs Off-Policy Learning](mdp_foundations.md#on-policy-vs-off-policy-learning)

### [value_based.md](value_based.md)
[Temporal Difference Learning and Bootstrapping](value_based.md#temporal-difference-learning-and-bootstrapping) · [SARSA and Q-Learning](value_based.md#sarsa-and-q-learning) · [Deep Q-Networks and Replay Buffers](value_based.md#deep-q-networks-and-replay-buffers) · [Double DQN and Overestimation Bias](value_based.md#double-dqn-and-overestimation-bias) · [Dueling, Prioritized, and Distributional DQN](value_based.md#dueling-prioritized-and-distributional-dqn) · [Deadly Triad and Function Approximation Instability](value_based.md#deadly-triad-and-function-approximation-instability)

### [policy_gradients.md](policy_gradients.md)
[Policy Gradient Theorem and REINFORCE](policy_gradients.md#policy-gradient-theorem-and-reinforce) · [Baselines and Variance Reduction](policy_gradients.md#baselines-and-variance-reduction) · [Actor-Critic Methods and A2C](policy_gradients.md#actor-critic-methods-and-a2c) · [Generalized Advantage Estimation](policy_gradients.md#generalized-advantage-estimation) · [TRPO and Proximal Policy Optimization](policy_gradients.md#trpo-and-proximal-policy-optimization) · [Continuous Control with DDPG, TD3, and SAC](policy_gradients.md#continuous-control-with-ddpg-td3-and-sac)

### [exploration_rewards.md](exploration_rewards.md)
[Exploration vs Exploitation and Multi-Armed Bandits](exploration_rewards.md#exploration-vs-exploitation-and-multi-armed-bandits) · [Epsilon-Greedy, UCB, and Thompson Sampling](exploration_rewards.md#epsilon-greedy-ucb-and-thompson-sampling) · [Intrinsic Motivation and Curiosity Bonuses](exploration_rewards.md#intrinsic-motivation-and-curiosity-bonuses) · [Sparse Rewards and Hindsight Experience Replay](exploration_rewards.md#sparse-rewards-and-hindsight-experience-replay) · [Potential-Based Reward Shaping](exploration_rewards.md#potential-based-reward-shaping) · [Reward Hacking and Specification Gaming](exploration_rewards.md#reward-hacking-and-specification-gaming)

### [imitation_offline.md](imitation_offline.md)
[Behavior Cloning and Covariate Shift](imitation_offline.md#behavior-cloning-and-covariate-shift) · [DAgger and Interactive Imitation Learning](imitation_offline.md#dagger-and-interactive-imitation-learning) · [Inverse Reinforcement Learning and GAIL](imitation_offline.md#inverse-reinforcement-learning-and-gail) · [Offline RL and Distribution Shift](imitation_offline.md#offline-rl-and-distribution-shift) · [Conservative Q-Learning and Implicit Q-Learning](imitation_offline.md#conservative-q-learning-and-implicit-q-learning) · [Decision Transformer and Return-Conditioned Policies](imitation_offline.md#decision-transformer-and-return-conditioned-policies)

### [model_based_rl.md](model_based_rl.md)
[Model-Based vs Model-Free Tradeoffs](model_based_rl.md#model-based-vs-model-free-tradeoffs) · [Dyna Architecture and Learned Dynamics Models](model_based_rl.md#dyna-architecture-and-learned-dynamics-models) · [Compounding Model Error and Short-Horizon Rollouts](model_based_rl.md#compounding-model-error-and-short-horizon-rollouts) · [MPC and Cross-Entropy Method Planning](model_based_rl.md#mpc-and-cross-entropy-method-planning) · [Monte Carlo Tree Search and MuZero](model_based_rl.md#monte-carlo-tree-search-and-muzero) · [Latent Dynamics Planning and World-Model Link](model_based_rl.md#latent-dynamics-planning-and-world-model-link)

---

## Cross-Cutting RL Gotchas

- **Terminated vs truncated bootstrap bug:** Zeroing the bootstrap target on time-limit **truncation** (`truncated=True`) biases values toward zero near the horizon (down for positive rewards, up for negative); only zero it on true terminal states (`terminated=True`).
- **Missing `.detach()` on TD targets:** Backpropagating through $r + \gamma Q_\theta(s', a')$ turns semi-gradient TD into a residual gradient that destabilizes learning; always compute targets inside `torch.no_grad()` or detach them.
- **Maximization bias in Q-learning:** Taking $\max_a Q(s', a)$ over noisy estimates systematically overestimates values; decouple selection and evaluation (Double DQN) or take the minimum of twin critics (TD3/SAC).
- **PPO negative-advantage clipping & log-space ratios:** Always compute ratios as `exp(logp_new - logp_old)` (never `p_new / p_old`), and double-check `min(rho * A, clip(rho) * A)` — clipping works asymmetrically for positive vs negative advantages ($\rho_t$ is the ratio; $r$ is reward).
- **GAE $\lambda_{\mathrm{GAE}}$ and discount $\gamma$ are distinct:** Setting $\lambda_{\mathrm{GAE}} = 0$ recovers biased 1-step TD; $\lambda_{\mathrm{GAE}} = 1$ recovers high-variance Monte Carlo. Reset the recursion at episode boundaries (`terminated or truncated`), while zeroing the bootstrap value only on true `terminated` states.
- **Deadly triad divergence:** Combining function approximation, bootstrapping, and off-policy updates has no general convergence guarantee; target networks, replay buffers, and conservative penalties stabilize — not eliminate — divergence.
- **Potential-based shaping sign and terminal potential:** PBRS $F = \gamma \Phi(s') - \Phi(s)$ preserves optimal policies only when using the exact same $\gamma$ and setting $\Phi(s_{\mathrm{term}}) = 0$; a non-zero terminal potential biases which terminal state is reached and when, while infinite-loop farming comes from dropping $\gamma$ or non-potential shaping bonuses.
- **Behavior cloning compounds error quadratically:** Under distribution mismatch, small per-step error $\epsilon$ grows as $O(\epsilon H^2)$ across horizon $H$; offline RL suffers similarly from extrapolating Q-values on out-of-distribution actions.
- **Model-based rollouts compound error rapidly:** When the dynamics Lipschitz constant exceeds $1$, a 1% single-step dynamics error compounds exponentially over long imagined horizons (linearly at $1$, bounded below $1$), letting policy optimizers exploit model hallucinations; prefer short branched rollouts (MBPO) or receding-horizon replanning (MPC).

**Learn more:** [Sutton & Barto (2nd ed.)](http://incompleteideas.net/book/the-book-2nd.html) · [Spinning Up RL Intro](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) · [Policy Gradient Algorithms (Lil'Log)](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/) · [Reward Hacking (Lil'Log)](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/) · [PPO (arXiv:1707.06347)](https://arxiv.org/abs/1707.06347) · [Offline RL Tutorial (arXiv:2005.01643)](https://arxiv.org/abs/2005.01643) · [MBPO (arXiv:1906.08253)](https://arxiv.org/abs/1906.08253)
