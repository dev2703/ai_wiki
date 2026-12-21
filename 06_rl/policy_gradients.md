# Policy Gradients, PPO, and Continuous Control
> Scope: score-function gradients, baselines, actor-critic, GAE, TRPO/PPO clipping, and DDPG/TD3/SAC · **Related:** [README.md](README.md) · [mdp_foundations.md](mdp_foundations.md) · [value_based.md](value_based.md) · [exploration_rewards.md](exploration_rewards.md) · [model_based_rl.md](model_based_rl.md) · **Source:** HG ch. 3 and 5 + original papers

### Policy Gradient Theorem and REINFORCE

**What:** Raise the log-probability of sampled actions in proportion to the return that followed them. The score-function identity turns the gradient of expected return into an expectation over the policy's own trajectories, so the environment dynamics never need differentiating. REINFORCE is the Monte Carlo version: roll out full episodes, weight each action by its reward-to-go, take one ascent step.

**Why/When:** Root of A2C, PPO, GRPO and RLOO. Use it when actions are discrete or the simulator is a black box; it is also the simplest unbiased check for a fancier estimator.

**Key eq:**

$$
\nabla_\theta J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\left[\sum_{t=0}^{H-1}\gamma^t \nabla_\theta\log\pi_\theta(a_t\mid s_t) G_t\right],\qquad G_t=\sum_{k=t}^{H-1}\gamma^{k-t}r_k
$$

$$
\mathcal{L}_{\mathrm{code}}=-\frac{1}{N}\sum_{i,t}\log\pi_\theta(a_{i,t}\mid s_{i,t})\ \mathrm{sg}\left[G_{i,t}\right] \qquad (\mathrm{sg}=\text{stop-gradient})
$$

**Example:**

```python
import torch
torch.manual_seed(0); r = torch.tensor([1.0, 2.0, 4.0])  # 3-armed bandit, deterministic arm rewards
theta = torch.tensor([0.5, 0.0, -0.5], requires_grad=True); p = theta.softmax(0)
exact = torch.autograd.grad((p * r).sum(), theta)[0]  # differentiates E[R] directly
a = torch.multinomial(p.detach(), 200_000, replacement=True)
loss = -(theta.log_softmax(0)[a] * r[a]).mean(); loss.backward()  # score-function surrogate
print([round(v, 2) for v in exact.tolist()], [round(-v, 2) for v in theta.grad.tolist()])  # [-0.44, 0.04, 0.4] [-0.44, 0.04, 0.4]
rew, g, G = [1.0, 0.0, 2.0], 0.9, [0.0] * 4
for t in reversed(range(3)): G[t] = rew[t] + g * G[t + 1]
print([round(v, 2) for v in G[:3]], [round(g**t * G[t], 2) for t in range(3)])  # [2.62, 1.8, 2.0] [2.62, 1.62, 1.62]
```

**Gotchas & Edge Cases:**

- **Sign flip:** optimizers minimize, so the loss is $-\log\pi\cdot G$. A missing minus trains the policy to avoid good actions while the code runs cleanly; the example negates the `.grad` of the loss to match the exact gradient `[-0.44, 0.04, 0.4]`.
- **The loss is not a progress metric:** $-\log\pi\cdot G$ is a surrogate whose gradient is right at the current $\theta$ only. Its value can rise while return improves; plot episode return.
- **The $\gamma^t$ factor is usually dropped:** the exact gradient of the discounted start-state objective weights step $t$ by $\gamma^t G_t$ (`[2.62, 1.62, 1.62]`), but nearly every implementation uses $G_t$ (`[2.62, 1.8, 2.0]`). That keeps late steps learning, yet it is not the gradient of the discounted objective.
- **Detach the weight:** when $G_t$, a baseline or a learned reward model carries a graph, backprop leaks through it. Compute returns under `torch.no_grad()`.
- **Use reward-to-go, not the total return:** rewards earned before step $t$ cannot depend on $a_t$. Multiplying by the full-episode return is still unbiased but adds pure noise.
- **Reward offsets blow up variance:** in bandits or fixed-length episodes, adding 100 to every reward leaves the expected gradient unchanged yet multiplies its variance by orders of magnitude (in variable-length episodes it shifts the gradient toward longer or shorter episodes; see [Markov Decision Processes and Returns](mdp_foundations.md#markov-decision-processes-and-returns) and [Baselines and Variance Reduction](#baselines-and-variance-reduction)).
- **Data expires after one step:** the expectation is under the current $\pi_\theta$. A second step on the same batch is off-policy and needs an importance ratio, which is what [PPO](#trpo-and-proximal-policy-optimization) adds.
- **Sampling and scoring must use the same distribution:** sampling with a temperature, action mask or top-k and then scoring with raw logits biases the gradient. Store the log-prob of the distribution actually sampled.
- **Zero-probability actions never recover:** an action that is never sampled contributes no gradient, so early saturation of the softmax is permanent in practice. Add an entropy bonus or start with small final-layer weights.
- **Sum over action dimensions:** `Normal.log_prob(a)` returns `[N, d]` for a $d$-dimensional action. Forgetting `.sum(-1)` broadcasts against `[N]` returns or silently rescales the loss.

**See:** [Log-Derivative Trick](../00_math/calculus_autodiff.md#log-derivative-trick) · [Markov Decision Processes and Returns](mdp_foundations.md#markov-decision-processes-and-returns) · [Monte Carlo Prediction and Control](mdp_foundations.md#monte-carlo-prediction-and-control) · **Learn more:** [Spinning Up: VPG](https://spinningup.openai.com/en/latest/algorithms/vpg.html) · [Policy Gradient Algorithms (Lil'Log)](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/)

---

### Baselines and Variance Reduction

**What:** Subtracting a baseline $b(s)$ that does not depend on the action leaves the policy gradient unbiased, because the score has zero mean, but can shrink its variance enormously. The usual choice $b(s)=V^\pi(s)$ turns returns into advantages: how much better this action was than the policy's average.

**Why/When:** Every practical policy-gradient method has one: a learned critic (A2C, PPO), a moving average, or the mean reward of sibling samples (RLOO, GRPO).

**Key eq:**

$$
\mathbb{E}_{a\sim\pi}\left[\nabla_\theta\log\pi_\theta(a\mid s) b(s)\right]=b(s)\nabla_\theta\sum_a\pi_\theta(a\mid s)=0
$$

$$
b^{\ast}(s)=\frac{\mathbb{E}_a\left[\Vert\nabla_\theta\log\pi_\theta(a\mid s)\Vert^2 Q^\pi(s,a)\right]}{\mathbb{E}_a\left[\Vert\nabla_\theta\log\pi_\theta(a\mid s)\Vert^2\right]}\approx V^\pi(s)
$$

**Example:**

```python
import numpy as np
p, r = np.array([0.5, 0.3, 0.2]), np.array([101.0, 102.0, 104.0])  # softmax policy, large reward offset
score = np.eye(3) - p  # row a: d log pi(a) / d logits = onehot(a) - p
def stats(b):  # exact mean and total variance of the one-sample estimator score * (r - b)
    g = score * (r - b)[:, None]; m = p @ g; return (m.round(2) + 0.0).tolist(), round(float(p @ (g**2).sum(1) - m @ m), 3)
w = p * (score**2).sum(1); b_opt = (w @ r) / w.sum()
print(stats(0.0))  # ([-0.45, 0.03, 0.42], 6492.282)
print(round(float(p @ r), 2), stats(p @ r))  # 101.9 ([-0.45, 0.03, 0.42], 0.641)
print(round(float(b_opt), 2), stats(b_opt))  # 102.33 ([-0.45, 0.03, 0.42], 0.528)
print(stats(r - 1.0)[0])  # [0.0, 0.0, 0.0]
```

**Gotchas & Edge Cases:**

- **Same mean, 10,000 times less variance:** with rewards near 100 the variance drops from 6492.282 to 0.641 when $b=V=101.9$, while the mean gradient stays `[-0.45, 0.03, 0.42]`. The raw estimator is unbiased and still useless.
- **$V^\pi$ is near-optimal, not optimal:** the variance minimizer weights returns by the squared score norm. Here it is 102.33 with variance 0.528 versus 0.641 for $V$; the gap is rarely worth the extra estimation.
- **An action-dependent baseline is biased:** using $b(s,a)=r(a)-1$ sends the gradient to exactly `[0.0, 0.0, 0.0]`. Control variates that depend on the action need an analytic correction term added back.
- **The batch mean contains the sample itself:** subtracting the mean of $N$ i.i.d. returns, own sample included, scales the expected gradient by $(N-1)/N$. For $N=1$ the update is always zero. The leave-one-out mean is exactly unbiased, which is the idea behind [RLOO](../07_rl_for_llms/policy_optimization.md#rloo-and-reinforce-baselines).
- **Advantage normalization is not a baseline:** dividing by the batch standard deviation rescales the step size per batch, and subtracting the batch mean can flip the sign of a slightly positive advantage. It stabilizes tuning across reward scales, at the price of amplifying noise when all advantages are nearly equal.
- **Std of a tiny minibatch:** `torch.std` of one element is `nan` (divisor $N-1=0$), and identical advantages give $0/0$. Add `eps` outside the root and skip normalization for singleton minibatches.
- **A bad baseline costs variance, never bias:** any $b(s)$, even a random one, keeps the gradient correct. Bias enters only when $V$ is also used to bootstrap the return; see [Actor-Critic Methods and A2C](#actor-critic-methods-and-a2c).
- **Finite horizons need time in the state:** $V(s)$ with a fixed step limit depends on the remaining time. Without a time feature the baseline averages over early and late visits and removes less variance.
- **It removes only part of the variance:** randomness from future transitions and actions remains. Averaging more trajectories cuts it as $1/N$; bootstrapping cuts it by adding bias.

**See:** [Policies, Value Functions, and Advantage](mdp_foundations.md#policies-value-functions-and-advantage) · [Expectation, Variance, and Covariance](../00_math/probability_stats.md#expectation-variance-and-covariance) · [Generalized Advantage Estimation](#generalized-advantage-estimation) · **Learn more:** [Policy Gradient Algorithms (Lil'Log)](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/) · [GAE paper](https://arxiv.org/abs/1506.02438)

---

### Actor-Critic Methods and A2C

**What:** An actor $\pi_\theta$ picks actions while a critic $V_\phi$ predicts returns and supplies the advantage. Bootstrapping from the critic removes the wait for episode end and cuts variance, at the cost of bias whenever $V_\phi$ is wrong. A2C runs parallel environments synchronously and applies one joint gradient step to each short rollout.

**Why/When:** The template behind PPO, IMPALA-style systems and SAC. A3C is the asynchronous original; A2C waits for all workers, which batches well on GPUs.

**Key eq:**

$$
\hat A_t=\sum_{k=0}^{n-1}\gamma^k r_{t+k}+\gamma^n V_\phi(s_{t+n})-V_\phi(s_t),\qquad \hat R_t=\hat A_t+V_\phi(s_t)
$$

$$
\mathcal{L}=-\mathbb{E}\left[\log\pi_\theta(a_t\mid s_t)\ \mathrm{sg}[\hat A_t]\right]+c_v \mathbb{E}\left[(V_\phi(s_t)-\mathrm{sg}[\hat R_t])^2\right]-c_e \mathbb{E}\left[\mathcal{H}(\pi_\theta(\cdot\mid s_t))\right]
$$

**Example:**

```python
import torch
import torch.nn.functional as F
torch.manual_seed(0); s, a = torch.randn(5, 4), torch.tensor([0, 1, 1, 0, 1]); r = torch.ones(5)
pi, vf = torch.nn.Linear(4, 2), torch.nn.Linear(4, 1); term = torch.tensor([0., 0., 0., 0., 1.])
V = vf(s).squeeze(-1); V_next = torch.cat([V[1:], V[-1:]]).detach()  # the last row is masked by term
target = r + 0.99 * (1 - term) * V_next; adv = target - V; logp = F.log_softmax(pi(s), -1)[range(5), a]
def critic_grad(loss): return torch.autograd.grad(loss, vf.weight, retain_graph=True, allow_unused=True)[0]
print(round(critic_grad(-(logp * adv).mean()).norm().item(), 3), critic_grad(-(logp * adv.detach()).mean()))  # 0.74 None
print(round(critic_grad(0.5 * F.mse_loss(V, target)).norm().item(), 3), tuple((target - vf(s)).shape))  # 0.883 (5, 5)
```

**Gotchas & Edge Cases:**

- **Forgetting to detach the advantage:** the policy loss then trains the critic too (gradient norm 0.74 above) and pushes $V$ toward whatever makes the actor loss small. With `adv.detach()` the critic receives `None` from the policy term, as intended.
- **`[N]` versus `[N, 1]`:** the critic head outputs `[N, 1]`. Subtracting it from an `[N]` target broadcasts to `[N, N]` (`(5, 5)` above) and the MSE is finite and wrong. Always `squeeze(-1)`.
- **Detach the bootstrap target as well:** backprop through $V_\phi(s_{t+n})$ turns the semi-gradient TD update into a residual-gradient method that learns differently.
- **Critic error is policy bias:** early in training $V_\phi$ is noise, so one-step advantages point in arbitrary directions. Longer $n$, a higher $\lambda_{\mathrm{GAE}}$ or a short critic warm-up reduces the damage.
- **Shared trunk needs balanced losses:** the value loss scales with the squared return, so unnormalized returns in the hundreds drown the policy gradient. Tune $c_v$ (0.5 is common), normalize returns, or use separate networks.
- **Terminal and truncated steps differ:** zero the bootstrap only for true termination; on a time limit bootstrap from the final observation. Details in [Generalized Advantage Estimation](#generalized-advantage-estimation).
- **Parallel environments replace the replay buffer:** decorrelation comes from many environments, not from storing old data. A few environments with long rollouts give highly correlated batches.
- **The advantage is relative to the current policy:** $\hat A_t\gt 0$ means better than $\pi_\theta$ on average, not a good action in absolute terms. Advantages shrink toward zero near convergence even when return is high.
- **Watch explained variance:** $1-\mathrm{Var}(\hat R-V)/\mathrm{Var}(\hat R)$ near 1 means a useful critic, 0 is no better than a constant, and negative is worse than none.
- **Unconstrained step size:** nothing limits how far one update moves $\pi_\theta$. A single bad batch can collapse the policy, and later data then comes from the collapsed policy; TRPO and PPO address exactly this.

**See:** [Temporal Difference Learning and Bootstrapping](value_based.md#temporal-difference-learning-and-bootstrapping) · [Value and Reward Heads](../03_transformers/prediction_heads.md#value-and-reward-heads) · [Baselines and Variance Reduction](#baselines-and-variance-reduction) · **Learn more:** [Policy Gradient Algorithms (Lil'Log)](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/) · [Spinning Up: VPG](https://spinningup.openai.com/en/latest/algorithms/vpg.html)

---

### Generalized Advantage Estimation

**What:** GAE averages all $n$-step advantage estimates with geometrically decaying weights, which collapses to a discounted sum of TD errors computed in one backward pass. The knob $\lambda_{\mathrm{GAE}}$ interpolates from one-step TD (low variance, biased by critic error) at 0 to Monte Carlo minus baseline (high variance) at 1.

**Why/When:** The default advantage estimator for PPO, TRPO and A2C, including RLHF PPO. Schulman et al. report the best results for $\lambda_{\mathrm{GAE}}$ around 0.92–0.99; 0.95 is the usual default.

**Key eq:**

$$
\delta_t=r_t+\gamma (1-\mathrm{term}_t) V(s_{t+1})-V(s_t),\qquad \hat A_t=\delta_t+\gamma\lambda_{\mathrm{GAE}} (1-\mathrm{done}_t) \hat A_{t+1}
$$

$$
\mathrm{done}_t=\mathrm{term}_t\lor\mathrm{trunc}_t,\qquad \hat A_t^{(\gamma,\lambda_{\mathrm{GAE}})}=\sum_{l\ge 0}(\gamma\lambda_{\mathrm{GAE}})^l \delta_{t+l},\qquad \hat R_t=\hat A_t+V(s_t)
$$

**Example:**

```python
import torch
def gae(r, v, v_next, terminated, truncated, gamma=0.99, lam=0.95):  # all [T]; v_next = V(true next obs)
    adv, last = torch.zeros_like(r), 0.0
    for t in reversed(range(len(r))):
        delta = r[t] + gamma * v_next[t] * (1 - terminated[t]) - v[t]
        last = adv[t] = delta + gamma * lam * (1 - max(terminated[t], truncated[t])) * last
    return adv
r, v, vn = torch.ones(4), torch.full((4,), 5.0), torch.full((4,), 5.0)
cut, no = torch.tensor([0., 1., 0., 0.]), torch.zeros(4); f = lambda x: [round(i, 3) for i in x.tolist()]
print(f(gae(r, v, vn, cut, no)))  # [-2.812, -4.0, 1.843, 0.95]
print(f(gae(r, v, vn, no, cut)))  # [1.843, 0.95, 1.843, 0.95]
print(f(gae(r, v, vn, no, no, lam=0.0)), f(gae(r, v, vn, no, no, lam=1.0)))  # [0.95, 0.95, 0.95, 0.95] [3.743, 2.822, 1.89, 0.95]
```

**Gotchas & Edge Cases:**

- **Two masks, not one:** `terminated` zeroes the bootstrap value; `terminated or truncated` stops the recursion. With a cut at step 1, treating it as termination gives $\hat A_1=-4.0$, while the correct truncation handling gives 0.95. One shared `done` flag punishes the agent for surviving until the time limit.
- **Failing to reset the recursion:** without the $(1-\mathrm{done}_t)$ factor, advantages from the next episode leak backward into the previous one, since rollouts are stored as one long array per environment.
- **Auto-reset hides the real next observation:** vectorized environments return the first observation of the new episode after a cut. Bootstrap from the stored final observation, never from the post-reset one.
- **$\gamma$ and $\lambda_{\mathrm{GAE}}$ are different knobs:** $\gamma$ defines the objective and the scale of $V$; $\gamma\lt 1$ biases the gradient of the undiscounted return even with a perfect critic. $\lambda_{\mathrm{GAE}}\lt 1$ adds bias only when $V$ is wrong.
- **Credit horizon is $1/(1-\gamma\lambda_{\mathrm{GAE}})$:** for 0.99 and 0.95 that is about 17 steps, not the 100 suggested by $\gamma$ alone. Delayed rewards beyond it reach the actor only through the critic.
- **$\lambda_{\mathrm{GAE}}=1$ still bootstraps at the rollout edge:** in the last line above the values `[3.743, 2.822, 1.89, 0.95]` include $\gamma^{4-t}V$ at the cut. It is free of critic bias only if the rollout reaches true termination.
- **Bootstrap value off by one:** a rollout of $H$ steps needs $H+1$ values. Reusing $V(s_{H-1})$ or 0 for the last step biases the end of every rollout.
- **Value targets use raw advantages:** compute $\hat R_t=\hat A_t+V_{\mathrm{old}}(s_t)$ before normalizing. Adding normalized advantages to $V$ gives the critic meaningless targets.
- **No gradients through GAE:** run it under `torch.no_grad()` with the rollout-time critic. A live graph leaks the policy loss into $V$.
- **Rollout edges shorten the average:** the $(1-\lambda_{\mathrm{GAE}})\lambda_{\mathrm{GAE}}^{n-1}$ average assumes an infinite horizon. Near a rollout edge the remaining weight falls on the longest available return, so late steps behave closer to one-step TD.
- **LLM setting differs:** single-turn RLHF typically uses $\gamma=1$ with one reward at the last token; see [Token-Level LLM PPO](../07_rl_for_llms/policy_optimization.md#token-level-llm-ppo-and-kl-penalty-variants).

**See:** [Temporal Difference Learning and Bootstrapping](value_based.md#temporal-difference-learning-and-bootstrapping) · [Bias-Variance Tradeoff](../00_math/probability_stats.md#bias-variance-tradeoff) · [TRPO and Proximal Policy Optimization](#trpo-and-proximal-policy-optimization) · **Learn more:** [GAE paper](https://arxiv.org/abs/1506.02438) · [Spinning Up: VPG](https://spinningup.openai.com/en/latest/algorithms/vpg.html)

---

### TRPO and Proximal Policy Optimization

**What:** Both reuse on-policy data by maximizing the importance-weighted advantage while keeping the new policy near the one that collected it. TRPO enforces a KL trust region with conjugate gradients and a line search. PPO uses only first-order steps and clips the probability ratio, removing any incentive to push it past $1\pm\epsilon_{\mathrm{clip}}$ in the improving direction.

**Why/When:** PPO is the default on-policy algorithm for games, locomotion and RLHF: several minibatch epochs per rollout, no second-order machinery. TRPO is mostly the theory behind it.

**Key eq:**

$$
\rho_t=\exp\left(\log\pi_\theta(a_t\mid s_t)-\log\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)\right),\qquad \mathcal{L}^{\mathrm{CLIP}}=\mathbb{E}_t\left[\min\left(\rho_t\hat A_t,\ \mathrm{clip}(\rho_t,1-\epsilon_{\mathrm{clip}},1+\epsilon_{\mathrm{clip}})\ \hat A_t\right)\right]
$$

$$
\mathcal{L}^{\mathrm{VF}}=\mathbb{E}_t\left[\max\left((V_\phi-\hat R_t)^2,\ (V_{\mathrm{old}}+\mathrm{clip}(V_\phi-V_{\mathrm{old}},-\epsilon_v,\epsilon_v)-\hat R_t)^2\right)\right],\qquad \max_{\theta,\phi}\ \mathcal{L}^{\mathrm{CLIP}}-c_v\mathcal{L}^{\mathrm{VF}}+c_e\mathcal{H}(\pi_\theta)
$$

$$
\mathrm{TRPO:}\quad \max_\theta\ \mathbb{E}_t\left[\rho_t\hat A_t\right]\quad\mathrm{s.t.}\quad \mathbb{E}_s\left[D_{\mathrm{KL}}(\pi_{\theta_{\mathrm{old}}}\Vert\pi_\theta)\right]\le\delta_{\mathrm{KL}}
$$

**Example:**

```python
import torch
eps, f = 0.2, lambda x: [round(i, 3) for i in x.tolist()]
A, r0 = torch.tensor([1., 1., -1., -1.]), torch.tensor([0.7, 1.3, 0.7, 1.3])
logp_old = torch.zeros(4); logp = r0.log().requires_grad_(); ratio = (logp - logp_old).exp()
L = torch.min(ratio * A, ratio.clamp(1 - eps, 1 + eps) * A); L.sum().backward()
print(f(L.detach()), f(logp.grad))  # [0.7, 1.2, -0.8, -1.3] [0.7, 0.0, 0.0, -1.3]
v_old, v, ret = torch.tensor([1.0, 1.0]), torch.tensor([1.5, 1.5]), torch.tensor([2.0, 0.0])
e, e_clip = (v - ret) ** 2, (v_old + (v - v_old).clamp(-eps, eps) - ret) ** 2
print(f(e), f(e_clip), f(torch.max(e, e_clip)))  # [0.25, 2.25] [0.64, 1.44] [0.64, 2.25]
d = torch.tensor([0.10, -0.05, 0.20, 0.03])  # logp_new - logp_old on four samples
print(round((-d).mean().item(), 4), round((d.exp() - 1 - d).mean().item(), 4))  # -0.07 0.0071
```

**Gotchas & Edge Cases:**

- **Clipping is asymmetric in the sign of $\hat A$:** for $\hat A\gt 0$ only the upper bound binds ($\rho=1.3$ has gradient 0, $\rho=0.7$ still has 0.7). For $\hat A\lt 0$ only the lower bound binds ($\rho=0.7$ has gradient 0, $\rho=1.3$ still has -1.3). Moves in the wrong direction are never clipped, so the policy can always recover.
- **`min` becomes `max` when you negate:** as a loss it is `torch.max(-ratio * A, -ratio.clamp(1 - eps, 1 + eps) * A).mean()`. Keeping `min` on the negated terms gives an optimistic bound with gradients exactly where they should be zero.
- **Form the ratio in log space:** use `exp(logp_new - logp_old)`. Dividing probabilities underflows for joint actions and token sequences, and `0/0` is `nan`.
- **Clipping is a soft limit:** it removes the incentive, not the possibility. Shared parameters, momentum and other samples still carry $\rho$ outside $[0.8, 1.2]$. Monitor KL and stop the epoch loop when it exceeds a target such as 0.01–0.02.
- **Approximate KL needs the right estimator:** with $d=\log\pi_\theta-\log\pi_{\theta_{\mathrm{old}}}$ on old-policy samples, `(-d).mean()` came out as -0.07, impossible for a KL. The estimator `(exp(d) - 1 - d).mean()` is never negative (0.0071) and has lower variance.
- **First minibatch must have $\rho=1$:** before any update, `clip_frac` is 0 and KL is 0. If not, `logp_old` was computed with different dropout mode, normalization statistics, precision, temperature or action masks.
- **Value clipping can freeze the critic:** with $V_{\mathrm{old}}=1$, $V=1.5$ and target 2, the max picks 0.64, the clipped branch, whose gradient is zero although $V$ is still wrong. The threshold is in reward units, so 0.2 is tiny for returns in the hundreds. Ablations often find it neutral or harmful; treat it as optional.
- **Entropy bonus sign and scale:** entropy is added to the objective, so it is subtracted from the loss. Too small and the policy collapses early; too large and it never commits. The right $c_e$ depends on reward scale, and Gaussian differential entropy can be negative or grow without limit through `log_std`.
- **Too many epochs overfit the batch:** 3–10 epochs are typical. After that, most samples are clipped, the rest have stale advantages, and KL climbs while return falls.
- **One epoch, one full-batch step is just A2C:** at $\rho=1$ the clipped, unclipped and vanilla policy gradients coincide. PPO differs only from the second gradient step on.
- **Normalizing advantages changes who gets clipped:** subtracting the minibatch mean can flip the sign of $\hat A$, which moves the active bound to the other side. Normalize per minibatch or per batch, consistently, and never before computing value targets.
- **No monotonic-improvement guarantee:** TRPO's theory bounds the maximum KL over states with a very conservative penalty; practical TRPO uses the mean KL ($\delta_{\mathrm{KL}}=0.01$ in the paper) plus a line search, and PPO drops the guarantee entirely.
- **KL direction in TRPO is $D_{\mathrm{KL}}(\pi_{\theta_{\mathrm{old}}}\Vert\pi_\theta)$:** the RLHF penalty $D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})$ has another direction and another anchor. $\pi_{\theta_{\mathrm{old}}}$ changes every rollout; $\pi_{\mathrm{ref}}$ stays frozen.

**See:** [Generalized Advantage Estimation](#generalized-advantage-estimation) · [Token-Level LLM PPO and KL Penalty Variants](../07_rl_for_llms/policy_optimization.md#token-level-llm-ppo-and-kl-penalty-variants) · [Monte Carlo and Importance Sampling](../00_math/probability_stats.md#monte-carlo-and-importance-sampling) · [KL Divergence](../00_math/information_theory.md#kl-divergence) · **Learn more:** [PPO paper](https://arxiv.org/abs/1707.06347) · [TRPO paper](https://arxiv.org/abs/1502.05477) · [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html)

---

### Continuous Control with DDPG, TD3, and SAC

**What:** Off-policy actor-critics for continuous actions, where $\max_a Q$ has no closed form, so an actor network learns to output the maximizer by backpropagating through the critic. DDPG uses a deterministic actor; TD3 adds twin critics, target-action smoothing and delayed actor updates; SAC uses a stochastic tanh-Gaussian actor and an entropy bonus.

**Why/When:** Standard for robotics and simulated control when interaction is expensive: replay reuses every transition many times. Prefer SAC or TD3 over DDPG, and PPO when simulation is cheap and massively parallel.

**Key eq:**

$$
y_{\mathrm{TD3}}=r+\gamma(1-\mathrm{term})\min_{i=1,2}Q_{\bar\phi_i}\left(s',\ \mathrm{clip}(\mu_{\bar\theta}(s')+\mathrm{clip}(\xi,-c,c),a_{\min},a_{\max})\right),\qquad \xi\sim\mathcal{N}(0,\sigma^2 I)
$$

$$
y_{\mathrm{SAC}}=r+\gamma(1-\mathrm{term})\left(\min_{i=1,2}Q_{\bar\phi_i}(s',a')-\alpha_{\mathrm{ent}}\log\pi_\theta(a'\mid s')\right),\qquad a'\sim\pi_\theta(\cdot\mid s')
$$

$$
\log\pi(a\mid s)=\log\mathcal{N}(u;\mu,\sigma^2)-\sum_j 2\left(\log 2-u_j-\mathrm{softplus}(-2u_j)\right),\quad a=\tanh u,\qquad \bar\phi\leftarrow\tau_{\mathrm{tgt}}\phi+(1-\tau_{\mathrm{tgt}})\bar\phi
$$

**Example:**

```python
import math, torch
import torch.nn.functional as F
u = torch.tensor([0.5, 12.0]); base = torch.distributions.Normal(0.0, 1.0).log_prob(u); a = torch.tanh(u)
naive = base - torch.log(1 - a**2); stable = base - 2 * (math.log(2) - u - F.softplus(-2 * u))
print([round(x, 3) for x in naive.tolist()], [round(x, 3) for x in stable.tolist()])  # [-0.804, inf] [-0.804, -50.305]
q1, q2, logp, r, gamma, alpha = 10.0, 9.0, -1.5, 1.0, 0.99, 0.2  # one transition, a' from the current policy
y = lambda term: r + gamma * (1 - term) * (min(q1, q2) - alpha * logp)
print(round(y(0), 3), round(y(1), 3), round(r + gamma * min(q1, q2), 3))  # 10.207 1.0 9.91
torch.manual_seed(0); q = torch.randn(100_000, 2)  # true value 0, two independent unit-noise critics
print([round(x.mean().item(), 2) + 0.0 for x in (q[:, 0], q.min(1).values, q.max(1).values)])  # [0.0, -0.57, 0.56]
```

**Gotchas & Edge Cases:**

- **Tanh log-prob overflows:** `log(1 - tanh(u)**2)` is `-inf` once `tanh(u)` rounds to 1, giving a log-prob of `inf` at $u=12$ in float32. The softplus form returns the correct -50.305. Adding `1e-6` inside the log avoids `inf` but gives a wrong value for saturated actions.
- **Dropping the tanh correction:** using the plain Gaussian log-prob for a squashed action misstates the entropy, and the temperature then regulates the wrong quantity. Rescaling actions to $[-m,m]$ adds another $-\log m$ per dimension.
- **The entropy term belongs inside the bootstrap:** it is $\min Q-\alpha_{\mathrm{ent}}\log\pi$ (where $\alpha_{\mathrm{ent}}$ is the SAC entropy temperature), masked by termination: 10.207 for a live transition versus 9.91 without entropy, and exactly $r=1.0$ at a terminal state.
- **Twin minimum trades over- for underestimation:** for two unit-noise critics with true value 0, the min averages -0.57 and the max 0.56. Underestimation is safer because the actor does not chase it, but it slows exploration of good, uncertain actions.
- **Actor loss critic differs:** TD3 updates the actor through $Q_1$ only; SAC uses the minimum of both. Updating critic weights in the actor step is a silent bug: step only the actor optimizer and clear the critic gradients.
- **`rsample`, not `sample`:** SAC's actor gradient flows through the reparameterized action. `sample()` detaches it, and the critic then contributes no gradient to the actor.
- **$\alpha_{\mathrm{ent}}$ is reward-scale dependent:** doubling rewards halves the effective temperature. The original paper kept $\alpha_{\mathrm{ent}}$ fixed and tuned the reward scale; later versions (SAC v2, arXiv:1812.05905) learn $\alpha_{\mathrm{ent}}$ against a target entropy, commonly $-\dim(\mathcal{A})$. That target is a differential entropy, so being negative is fine.
- **Polyak direction:** $\tau_{\mathrm{tgt}}=0.005$ is the weight of the online network. Libraries that define it as the weight of the old target need 0.995; swapping them makes the target nearly equal to the online net, and training often diverges.
- **TD3 has two noises:** exploration noise is added to the acting policy only, while smoothing noise ($\sigma=0.2$, clipped to 0.5 for actions in $[-1,1]$) is added to the target action only. Clip the result to the action bounds, and rescale both for other ranges.
- **Store `terminated`, not `done`, in replay:** a time-limit cut stored as terminal teaches the critic that the state is worthless and biases values for as long as the transition stays in the buffer.
- **Evaluate deterministically:** use $\tanh(\mu)$ for SAC and no exploration noise for DDPG/TD3. Comparing a noisy policy with a deterministic one understates return.
- **Update-to-data ratio is not free:** many critic updates per environment step overfit early data and inflate $Q$. High ratios need ensembles, normalization layers or periodic resets.

**See:** [Double DQN and Overestimation Bias](value_based.md#double-dqn-and-overestimation-bias) · [Deadly Triad and Function Approximation Instability](value_based.md#deadly-triad-and-function-approximation-instability) · [On-Policy vs Off-Policy Learning](mdp_foundations.md#on-policy-vs-off-policy-learning) · [Differential Entropy](../00_math/information_theory.md#differential-entropy) · **Learn more:** [DDPG paper](https://arxiv.org/abs/1509.02971) · [TD3 paper](https://arxiv.org/abs/1802.09477) · [SAC paper](https://arxiv.org/abs/1801.01290) · [SAC v2 (arXiv:1812.05905)](https://arxiv.org/abs/1812.05905)
