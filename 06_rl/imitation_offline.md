# Imitation Learning and Offline RL
> Scope: behavior cloning, DAgger, IRL/GAIL, offline RL, CQL/IQL, and return-conditioned sequence models · **Related:** [README.md](README.md) · [mdp_foundations.md](mdp_foundations.md) · [value_based.md](value_based.md) · [policy_gradients.md](policy_gradients.md) · [model_based_rl.md](model_based_rl.md) · **Source:** HG Part I + original papers

### Behavior Cloning and Covariate Shift

**What:** Behavior cloning (BC) treats imitation as supervised learning: fit $\pi_\theta(a\mid s)$ to expert state-action pairs. Training states come from the expert, but at test time the policy visits states caused by its own mistakes. That covariate shift lets one slip lead to unfamiliar states and more slips, so worst-case cost grows quadratically with the horizon.

**Why/When:** First baseline for robot learning, driving and game agents, and the form of LLM supervised fine-tuning. It needs no reward and no environment access, and is hard to beat when demonstrations are clean and broad.

**Key eq:**

$$
\hat\pi=\arg\min_\theta\ \mathbb{E}_{(s,a)\sim\mathcal{D}_E}\left[-\log\pi_\theta(a\mid s)\right],\qquad \epsilon=\mathbb{E}_{s\sim d_{\pi_E}}\left[\Pr\left(\hat\pi(s)\ne\pi_E(s)\right)\right]
$$

$$
J_{\mathrm{cost}}(\hat\pi)\le J_{\mathrm{cost}}(\pi_E)+\epsilon H^2\quad(\mathrm{cost\ in}\ [0,1]),\qquad \mathrm{recoverable\ case:}\ O(\epsilon H)
$$

**Example:**

```python
import numpy as np
eps, H = 0.001, np.array([10, 20, 40, 80, 1000])  # per-step mistake rate on the expert's own states
stuck = np.array([sum(1 - (1 - eps) ** t for t in range(1, h + 1)) for h in H])  # one slip, off-course forever
recover = eps * H  # every slip costs 1 and is corrected at once
print(stuck.round(3).tolist())  # [0.055, 0.209, 0.809, 3.156, 368.328]
print(recover.round(3).tolist(), (eps * H * (H + 1) / 2).round(3).tolist())  # [0.01, 0.02, 0.04, 0.08, 1.0] [0.055, 0.21, 0.82, 3.24, 500.5]
rng = np.random.default_rng(0); demos = rng.integers(0, 2, 10_000) * 2.0 - 1  # expert swerves to -1 or +1
print(round(abs(demos.mean()), 2), round(np.mean((demos - demos.mean()) ** 2), 2))  # 0.01 1.0
```

**Gotchas & Edge Cases:**

- **Quadratic in the horizon:** when one slip is never corrected, doubling $H$ from 40 to 80 raises expected cost from 0.809 to 3.156, a factor of 3.9. If every slip is fixed immediately the cost is only $\epsilon H$ (0.04 to 0.08).
- **$O(\epsilon H^2)$ is a worst case and it saturates:** the total cost cannot exceed $H$. At $H=1000$ the simulated cost is 368.328 while $\epsilon H(H+1)/2$ says 500.5. Self-stabilizing systems with wide demonstrations sit near the linear end.
- **$\epsilon$ is measured on expert states:** a 99.9% validation accuracy says nothing about states the expert never visited. Model selection needs closed-loop rollouts; validation loss and success rate often disagree.
- **MSE averages the modes:** experts who swerve left or right (-1 or +1) give an optimal MSE prediction of 0.01, straight into the obstacle, with loss 1.0. Use a mixture, discretized actions, or a generative head such as diffusion or flow matching.
- **Copycat policies:** with action history or velocity as input, the network learns "repeat the last action", which scores well offline and never starts or stops in closed loop. Drop or mask history, or predict action changes.
- **Split by trajectory, not by frame:** neighboring frames are near duplicates, so a random frame split leaks and hides overfitting.
- **The expert saw more than the policy:** if demonstrators used information missing from the observation, such as another camera or privileged simulator state, the mapping is not a function of the input and BC learns an average.
- **Idle and easy frames dominate:** pauses and straight driving swamp the rare decisive actions. Trim idle segments or reweight, otherwise the policy freezes.
- **Too-clean demonstrations hurt:** a perfect expert never shows recovery. Inject noise while the expert corrects, or collect recovery starts; [DAgger](#dagger-and-interactive-imitation-learning) does this systematically.
- **BC inherits the data mixture:** it imitates the average demonstrator, including bad ones. Filter by return or use [offline RL](#offline-rl-and-distribution-shift) when rewards exist.
- **Reuse the training normalization:** action de-normalization with statistics from another dataset or robot yields smooth, plausible, wrong motion. Save the statistics with the checkpoint. Action chunking and robot-specific designs belong in [Action Chunking and Temporal Ensembling](../15_robotics_embodied/robot_learning.md#action-chunking-and-temporal-ensembling).

**See:** [SFT Objective and Completion-Only Masking](../04_llm_training/sft.md#sft-objective-and-completion-only-masking) · [Seq2Seq and Teacher Forcing](../02_deep_learning/rnn_lstm.md#seq2seq-and-teacher-forcing) · [MLE and MAP](../00_math/probability_stats.md#mle-and-map) · **Learn more:** [DAgger paper](https://arxiv.org/abs/1011.0686) · [Imitation learning](https://en.wikipedia.org/wiki/Imitation_learning)

---

### DAgger and Interactive Imitation Learning

**What:** DAgger fixes covariate shift by changing the data distribution: run the current learner, ask the expert what it would have done in each visited state, add those labels to the dataset, retrain, and repeat. The learner is then trained on the states it causes, so error grows about linearly with the horizon when mistakes are recoverable.

**Why/When:** Use it when an expert can be queried cheaply: a planner, MPC, a privileged simulator policy (teacher-student distillation), or a human who takes over during deployment.

**Key eq:**

$$
\pi_i=\beta_i^{\mathrm{mix}}\pi_E+(1-\beta_i^{\mathrm{mix}})\hat\pi_i,\qquad \mathcal{D}\leftarrow\mathcal{D}\cup\left\lbrace (s,\pi_E(s)) : s\sim d_{\pi_i}\right\rbrace,\qquad \hat\pi_{i+1}=\mathrm{fit}(\mathcal{D})
$$

$$
\exists \hat\pi\in\hat\pi_{1:N}:\quad J_{\mathrm{cost}}(\hat\pi)\le J_{\mathrm{cost}}(\pi_E)+u H \epsilon_N+O(1)
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); expert = lambda s: -int(np.sign(s))  # steer back to lane centre 0
def rollout(policy, slip, n=2000):  # slip: probability of an unintended +2 shift; offsets saturate at 9
    s, seen = 1, []
    for _ in range(n): seen.append(s); s = int(np.clip(s + policy(s) + 2 * (rng.random() < slip), -9, 9))
    return seen
D, cost, known = {s: expert(s) for s in rollout(expert, 0.0)}, [], []  # clean demonstrations only
for i in range(4):  # the learner copies D and holds its offset on unseen states
    known.append(len(D)); seen = rollout(lambda s: D.get(s, 0), 0.05); cost.append(round(float(np.mean(np.abs(seen))), 2))
    D.update({s: expert(s) for s in seen})  # DAgger: expert labels on states the learner reached
print(cost, known, round(float(np.mean(np.abs(rollout(expert, 0.05)))), 2))  # [8.74, 6.91, 0.14, 0.16] [2, 7, 10, 10] 0.18
```

**Gotchas & Edge Cases:**

- **Coverage, not dataset size, is what improves:** the demonstrations cover 2 distinct states, so the cloned policy drifts to the edge of the lane (mean offset 8.74). Labels on the learner's own states grow coverage to 10 states and cut the offset to 0.14, level with the expert under the same slips (0.18; the difference is noise).
- **Label with the expert's action, not the executed one:** store $(s,\pi_E(s))$ for states the learner reached. Logging the learner's own action teaches it to repeat its mistakes.
- **Aggregate, do not replace:** training only on the newest batch forgets earlier states and can oscillate. The guarantee relies on training over the union of all rounds.
- **The bound hides recoverability:** $u$ is the largest extra cost the expert incurs after one wrong action. If a single mistake is fatal then $u\approx H$ and the bound is quadratic again.
- **The guarantee covers some policy in the sequence:** the last iterate can be worse than an earlier one. Keep every checkpoint and select by closed-loop evaluation.
- **$\epsilon_N$ is the best achievable training loss:** if the policy class or its observations cannot represent the expert, more rounds do not help. A privileged teacher may act on information the student never sees.
- **Humans label badly without control feedback:** people asked to annotate actions on replayed states cannot feel the dynamics. Intervention-style variants, where the human takes over and only those segments are labeled, give cleaner data.
- **Early learners are unsafe:** round one executes a weak policy on the real system. Start with $\beta_1^{\mathrm{mix}}=1$ (pure expert) and decay it, or gate execution with a safety monitor.
- **The expert must answer everywhere:** planners fail in states far off the nominal path. Drop or flag unlabelable states instead of storing a default action.
- **Query cost scales with frames:** label only states where an ensemble disagrees or the learner deviates from the expert, since most frames add nothing new.

**See:** [Behavior Cloning and Covariate Shift](#behavior-cloning-and-covariate-shift) · [On-Policy vs Off-Policy Learning](mdp_foundations.md#on-policy-vs-off-policy-learning) · [MPC and Cross-Entropy Method Planning](model_based_rl.md#mpc-and-cross-entropy-method-planning) · **Learn more:** [DAgger paper](https://arxiv.org/abs/1011.0686) · [Imitation learning](https://en.wikipedia.org/wiki/Imitation_learning)

---

### Inverse Reinforcement Learning and GAIL

**What:** Inverse RL recovers a reward under which the demonstrations look optimal, then trains a policy on it. GAIL skips the explicit reward: a discriminator separates expert from policy state-action pairs and its output is the reward, so the policy is pushed to match the expert's occupancy measure, as in a GAN.

**Why/When:** Useful when demonstrations are few but the environment can be simulated, or when the inferred reward itself matters (driving preferences, transfer to new dynamics). RLHF reward modeling is a relative that learns from comparisons.

**Key eq:**

$$
D^{\ast}(s,a)=\frac{\rho_E(s,a)}{\rho_E(s,a)+\rho_\pi(s,a)}\quad(\mathrm{label}\ 1=\mathrm{expert}),\qquad \max_D\ \mathbb{E}_{\rho_E}[\log D]+\mathbb{E}_{\rho_\pi}[\log(1-D)]=2D_{\mathrm{JS}}(\rho_E\Vert\rho_\pi)-2\log 2
$$

$$
r_{\mathrm{GAIL}}=-\log(1-D)\ \ \mathrm{or}\ \ \log D,\qquad r_{\mathrm{AIRL}}=\log D-\log(1-D)=\log\frac{\rho_E}{\rho_\pi}\ \ \mathrm{at}\ D^{\ast}
$$

**Example:**

```python
import numpy as np
rho_E, rho = np.array([0.7, 0.2, 0.1, 0.0]), np.array([0.25, 0.2, 0.25, 0.3])  # expert, policy occupancies
D = rho_E / (rho_E + rho)  # optimal discriminator, label 1 = expert
with np.errstate(divide="ignore"): pos, neg, airl = -np.log(1 - D), np.log(D), np.log(D) - np.log(1 - D)
print(D.round(3).tolist())  # [0.737, 0.5, 0.286, 0.0]
print((pos.round(2) + 0.0).tolist(), neg.round(2).tolist())  # [1.34, 0.69, 0.34, 0.0] [-0.31, -0.69, -1.25, -inf]
print(airl.round(2).tolist())  # [1.03, 0.0, -0.92, -inf]
m = (rho_E + rho) / 2; kl = lambda p, q: sum(a * np.log(a / b) for a, b in zip(p, q) if a > 0)
print(round(float((kl(rho_E, m) + kl(rho, m)) / 2), 3), round(float(np.log(2)), 3))  # 0.176 0.693
```

**Gotchas & Edge Cases:**

- **Label convention flips the reward:** the GAIL paper trains $D\to 1$ on *policy* samples and uses $\log D$ as a cost, while many codebases use $D\to 1$ for the expert. Mixing the two trains the policy away from the expert.
- **Survival bias:** $-\log(1-D)$ is never negative (`[1.34, 0.69, 0.34, 0.0]`), so longer episodes always earn more and the agent stalls to stay alive even when it imitates badly.
- **Termination bias:** $\log D$ is never positive (`[-0.31, -0.69, -1.25, -inf]`), so in tasks with early termination the agent learns to end the episode. The AIRL form takes both signs; explicit absorbing states also fix it.
- **Clip the logits:** state-actions the expert never visits give $D^{\ast}=0$ and a reward of `-inf`. Compute rewards from logits with `logsigmoid` or `softplus` and bound them.
- **Rewards are not identifiable:** $R=0$ makes every policy optimal, and potential-based shaping leaves the optimum unchanged. IRL needs a tie-breaker such as maximum margin or maximum entropy, and any recovered reward is only one of many.
- **GAIL does not give you a reusable reward:** at convergence $\rho_\pi=\rho_E$ and $D=0.5$ everywhere, so the final discriminator is constant and cannot train a new policy.
- **An overconfident discriminator kills learning:** when supports barely overlap, the JS divergence saturates at $\log 2=0.693$ and the reward is flat. Use fewer discriminator steps, a gradient penalty, or input noise.
- **It latches onto irrelevant cues:** timestamps, action quantization, camera tint or normalization differences separate expert from policy perfectly. Hide such features and process both sources identically.
- **Few demonstrations, many environment steps:** GAIL saves expert data, not interaction; the on-policy inner loop needs large numbers of rollouts. Without a simulator, prefer BC or offline RL.
- **Do not freeze rewards in replay:** off-policy variants must relabel stored transitions with the current discriminator, since rewards computed at collection time are stale.

**See:** [JS Divergence, TV, and Wasserstein](../00_math/information_theory.md#js-divergence-tv-and-wasserstein) · [Potential-Based Reward Shaping](exploration_rewards.md#potential-based-reward-shaping) · [TRPO and Proximal Policy Optimization](policy_gradients.md#trpo-and-proximal-policy-optimization) · **Learn more:** [Algorithms for IRL (Ng and Russell)](https://ai.stanford.edu/~ang/papers/icml00-irl.pdf) · [GAIL paper](https://arxiv.org/abs/1606.03476)

---

### Offline RL and Distribution Shift

**What:** Offline RL learns a policy from a fixed dataset logged by some behavior policy $\pi_\beta$, with no further interaction. Bellman targets query $Q$ at the learned policy's actions, which may be absent from the data. There the network extrapolates, maximization selects the overestimates, and no new experience corrects them.

**Why/When:** Healthcare, recommendation, driving logs and robot datasets, where exploration is costly but logs with rewards exist. Unlike BC, it can improve on the behavior policy.

**Key eq:**

$$
y=r+\gamma(1-\mathrm{term})\mathbb{E}_{a'\sim\pi}\left[Q_{\bar\phi}(s',a')\right],\qquad \mathrm{error\ source:}\ \pi(a'\mid s')\gt 0\ \ \mathrm{where}\ \ \pi_\beta(a'\mid s')\approx 0
$$

$$
\max_\pi\ \mathbb{E}_{s\sim\mathcal{D}, a\sim\pi}\left[Q(s,a)\right]\quad\mathrm{s.t.}\quad D(\pi\Vert\pi_\beta)\le\epsilon_\beta
$$

**Example:**

```python
gamma, r = 0.9, 1.0  # one state that loops to itself; the dataset only contains action 0
naive, in_sample = [], []; q = q_in = 0.0
for k in range(200):
    q_ood = 1.2 * q  # the network extrapolates the unseen action 20% above the logged one
    q = r + gamma * max(q, q_ood)  # off-policy max backup, evaluated on an action never observed
    q_in = r + gamma * q_in  # backup restricted to the logged action
    naive.append(q); in_sample.append(q_in)
print([round(naive[k]) for k in (9, 49, 199)], [round(in_sample[k], 2) for k in (9, 49, 199)])  # [14, 574, 60486857] [6.51, 9.95, 10.0]
print(round(gamma * 1.2, 2), round(r / (1 - gamma), 2))  # 1.08 10.0
rho = [1.5**h for h in (1, 10, 50)]  # per-step ratio pi/beta = 1.5 multiplied over the horizon
print([f"{x:.1e}" for x in rho])  # ['1.5e+00', '5.8e+01', '6.4e+08']
```

**Gotchas & Edge Cases:**

- **Small extrapolation errors compound into divergence:** a 20% overestimate on one unseen action turns the contraction factor 0.9 into 1.08, so $Q$ grows to 60,486,857 while the true value is 10. The in-sample backup converges to 10.0.
- **More gradient steps can hurt:** online RL would try the bad action and correct it. Offline, continued training only propagates the error, so performance often peaks and then collapses. Fix the training budget in advance.
- **More data of the same kind does not help:** the problem is missing actions, not sampling noise. A million transitions from a narrow policy still say nothing about other actions.
- **Off-policy algorithms are not offline algorithms:** DQN, DDPG and SAC assume that fresh data keeps arriving. Run unchanged on a static buffer they usually fail, even on near-expert data.
- **Importance weights explode with the horizon:** a per-step ratio of 1.5 multiplies to 5.8e+01 over 10 steps and 6.4e+08 over 50. Trajectory-level importance sampling is unusable beyond short horizons.
- **You cannot tune on the real metric:** offline policy evaluation is itself unreliable, so picking hyperparameters by online return is quietly online RL. Report the selection protocol.
- **Always run BC first:** on narrow or expert data BC, or BC on the top 10% of trajectories, often matches or beats offline RL. The advantage appears with suboptimal, diverse data that needs stitching.
- **Constraint type matters:** matching the density of $\pi_\beta$ forces imitation of bad actions too. Support constraints only require that the action was tried, but are harder to estimate.
- **Estimating $\pi_\beta$ adds its own error:** logs often mix many policies and humans. A unimodal behavior model puts mass between the modes, exactly where there is no data.
- **Broken episode metadata:** time-limit cuts logged as terminals, missing final transitions, or states built from future information corrupt every target. Audit the logs before blaming the algorithm.

**See:** [Deadly Triad and Function Approximation Instability](value_based.md#deadly-triad-and-function-approximation-instability) · [Double DQN and Overestimation Bias](value_based.md#double-dqn-and-overestimation-bias) · [Monte Carlo and Importance Sampling](../00_math/probability_stats.md#monte-carlo-and-importance-sampling) · **Learn more:** [Offline RL tutorial](https://arxiv.org/abs/2005.01643)

---

### Conservative Q-Learning and Implicit Q-Learning

**What:** Two ways to stop trusting $Q$ on unseen actions. CQL adds a penalty that lowers $Q$ on actions the policy favors and raises it on dataset actions, yielding a pessimistic value of the policy. IQL never queries unseen actions: expectile regression approximates the best in-sample action value, then a weighted BC step extracts the policy.

**Why/When:** Standard offline RL baselines. IQL is simpler, stable and fine-tunes well online; CQL gives explicit pessimism but needs penalty tuning. Both reduce to near-BC at their conservative extreme.

**Key eq:**

$$
\min_Q\ \alpha_{\mathrm{CQL}} \mathbb{E}_{s\sim\mathcal{D}}\left[\log\sum_a e^{Q(s,a)}-\mathbb{E}_{a\sim\pi_\beta}[Q(s,a)]\right]+\tfrac12 \mathbb{E}_{\mathcal{D}}\left[(Q-y)^2\right]
$$

$$
\mathcal{L}_V=\mathbb{E}_{\mathcal{D}}\left[\lvert\tau_{\mathrm{exp}}-\mathbf{1}(u\lt 0)\rvert u^2\right],\quad u=Q_{\bar\phi}(s,a)-V(s),\qquad y=r+\gamma(1-\mathrm{term})V(s')
$$

$$
\max_\pi\ \mathbb{E}_{\mathcal{D}}\left[\exp\left(\beta_{\mathrm{IQL}}(Q(s,a)-V(s))\right)\log\pi(a\mid s)\right]
$$

**Example:**

```python
import torch
x = torch.tensor([0.0, 1.0, 2.0, 10.0])  # Q(s, a) for four logged actions in one state
def expectile(tau, m=0.0):
    for _ in range(500): w = torch.where(x > m, tau, 1 - tau); m = float((w * x).sum() / w.sum())
    return round(m, 2)
print([expectile(t) for t in (0.5, 0.7, 0.9, 0.99)])  # [3.25, 4.94, 7.75, 9.74]
beta, y, alpha = torch.tensor([0.6, 0.3, 0.1]), torch.tensor([1.0, 1.0, 1.0]), 0.2  # behavior policy, targets
Q = torch.zeros(3, requires_grad=True); opt = torch.optim.SGD([Q], lr=0.5)
for _ in range(5000):
    opt.zero_grad(); (alpha * (Q.logsumexp(0) - beta @ Q) + 0.5 * beta @ (Q - y) ** 2).backward(); opt.step()
print([round(v, 3) for v in Q.tolist()], round((beta @ Q).item(), 3))  # [1.071, 0.967, 0.676] 1.0
```

**Gotchas & Edge Cases:**

- **CQL is not a pointwise lower bound:** all true targets are 1.0, yet the frequent action ends at 1.071 while the rare one falls to 0.676. The guarantee is on the policy's expected value $\mathbb{E}_ {a\sim\pi}[Q]$, given a large enough $\alpha_{\mathrm{CQL}}$, not on each $Q(s,a)$.
- **Unseen actions are pushed down without limit:** the squared loss has no anchor where $\pi_\beta=0$, so in the tabular case the penalty gradient shrinks but never reaches zero. Networks generalize and hide this, but watch for $Q$ drifting to large negative values.
- **$\alpha_{\mathrm{CQL}}$ depends on reward scale:** too large collapses to BC with meaningless values, too small brings overestimation back. The paper also offers a Lagrange version that tunes it to a target gap.
- **Continuous actions need importance weights:** the log-sum-exp is estimated from sampled uniform and policy actions, each with its log-density subtracted. Leaving out that correction silently changes the penalty.
- **Expectile, not quantile:** $\tau_{\mathrm{exp}}=0.5$ is the mean (3.25), not the median, and $\tau_{\mathrm{exp}}\to 1$ approaches the in-sample maximum (9.74 of 10 at 0.99). One outlier moves an expectile strongly.
- **High expectiles chase luck:** an expectile over the full target $r+\gamma V(s')$ would reward lucky transitions. IQL avoids this by taking it over actions only, through $V(s)$, and averaging over dynamics with an MSE $Q$ fit. Folding both into one loss reintroduces the bias.
- **Sign of $u$:** it is $Q-V$, and the weight $\tau_{\mathrm{exp}}$ applies when $Q\gt V$. Writing $V-Q$ without swapping the weights learns a lower expectile, so the policy imitates the worst actions.
- **Clip the exponentiated advantage:** `exp(3 * adv)` overflows quickly; the IQL paper caps the weight at 100. If most samples hit the cap, extraction has degenerated to filtered BC.
- **Settings are domain specific:** the paper uses $\tau_{\mathrm{exp}}=0.7$, $\beta_{\mathrm{IQL}}=3$ for locomotion and 0.9 and 10 for AntMaze, where stitching matters more. $\beta_{\mathrm{IQL}}$ is an inverse temperature: 0 is plain BC.
- **Policy extraction can be the bottleneck:** weighted BC cannot output an action better than those in the data, and a unimodal Gaussian averages two good modes. A correct $Q$ with a poor policy usually means this step.

**See:** [Offline RL and Distribution Shift](#offline-rl-and-distribution-shift) · [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · [SARSA and Q-Learning](value_based.md#sarsa-and-q-learning) · **Learn more:** [CQL paper](https://arxiv.org/abs/2006.04779) · [IQL paper](https://arxiv.org/abs/2110.06169)

---

### Decision Transformer and Return-Conditioned Policies

**What:** Treat RL as conditional sequence modeling. Each timestep becomes a return-to-go, state and action token; a causal transformer is trained with supervised loss to predict the action given the history and the remaining return. At test time you ask for a high return and decrement it by the rewards received. There is no Bellman backup.

**Why/When:** Offline settings with long or sparse-reward trajectories, where bootstrapping is unstable and transformer tooling is available. Also the pattern behind quality- or reward-conditioned text and robot policies.

**Key eq:**

$$
\hat R_t=\sum_{k=t}^{H}r_k,\qquad \tau=(\hat R_1,s_1,a_1,\hat R_2,s_2,a_2,\dots),\qquad \hat R_{t+1}=\hat R_t-r_t
$$

$$
\mathcal{L}=-\sum_t\log\pi_\theta\left(a_t\mid \hat R_{t-K+1:t}, s_{t-K+1:t}, a_{t-K+1:t-1}\right)
$$

**Example:**

```python
import torch
r = torch.tensor([0., 0., 1., 0., 2.]); rtg = r.flip(0).cumsum(0).flip(0); print(rtg.tolist())  # [3.0, 3.0, 3.0, 2.0, 2.0]
K, d = 5, 8; R, S, A = (torch.full((1, K, d), float(i)) for i in range(3))
tok = torch.stack([R, S, A], 2).reshape(1, 3 * K, d)  # (R1, s1, a1, R2, s2, a2, ...)
print(tuple(tok.shape), tok[0, :6, 0].tolist(), tuple(tok[:, 1::3].shape))  # (1, 15, 8) [0.0, 1.0, 2.0, 0.0, 1.0, 2.0] (1, 5, 8)
torch.manual_seed(0); a = torch.randint(0, 2, (100_000,))  # 0 = safe pays 2, 1 = gamble pays 10 w.p. 0.1
ret = torch.where(a == 0, 2.0, 10.0 * (torch.rand(100_000) < 0.1))
print(a[ret == 10].float().mean().item(), round(ret[a == 1].mean().item(), 2), ret[a == 0].mean().item())  # 1.0 1.0 2.0
```

**Gotchas & Edge Cases:**

- **Conditioning on luck:** among trajectories with return 10, 100% took the gamble, so the policy asked for 10 always gambles and averages 1.0, although the safe action pays 2.0. In stochastic environments a high return is not evidence of a good action.
- **Weak stitching:** if the data holds a good first half and a good second half in different trajectories, no single trajectory shows the combined return. Value-based methods join them through the Bellman backup; return-conditioned supervised learning mostly cannot.
- **Targets beyond the data are extrapolation:** asking for twice the best logged return does not double performance; it may saturate or degrade. Sweep the target and report the achieved return.
- **Decrement the return-to-go online:** subtract each received reward, using the training scale. A constant target tells the model it has collected nothing yet.
- **Read actions from the state token:** with order $(\hat R,s,a)$ the prediction comes from positions `1::3`. Reading at the action token leaks the label, giving near-zero training loss and a useless policy.
- **Three tokens per timestep:** a context of $K$ steps costs $3K$ tokens (15 for $K=5$), and all three share one timestep embedding. The paper uses $K=30$ for most Atari games and 50 for Pong.
- **Scale the returns:** raw returns in the thousands saturate the linear embedding. Divide by a fixed constant and use the same constant at evaluation.
- **Undiscounted by design:** $\hat R_t$ has no $\gamma$. Feeding discounted returns breaks the simple decrement, which becomes $(\hat R_t-r_t)/\gamma$.
- **Left-pad and mask short contexts:** early steps have fewer than $K$ timesteps. Unmasked padding makes the model depend on fake zero states; test and training padding must match.
- **Deterministic heads average modes:** the MSE action loss used for continuous control has the same averaging failure as [behavior cloning](#behavior-cloning-and-covariate-shift).
- **Compare with filtered BC:** BC on the top 10% of trajectories is a strong, cheap baseline. If it matches the Decision Transformer, return conditioning is only acting as a data filter.

**See:** [Causal and Padding Masks](../03_transformers/attention.md#causal-and-padding-masks) · [Next-Token Pretraining and Data Pipelines](../04_llm_training/pretraining_scaling.md#next-token-pretraining-and-data-pipelines) · [Bellman Expectation and Optimality Equations](mdp_foundations.md#bellman-expectation-and-optimality-equations) · **Learn more:** [Decision Transformer paper](https://arxiv.org/abs/2106.01345) · [Offline RL tutorial](https://arxiv.org/abs/2005.01643)
