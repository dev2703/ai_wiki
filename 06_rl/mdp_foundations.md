# MDP Foundations
> Scope: MDPs and returns, value functions, Bellman equations, dynamic programming, Monte Carlo and on- vs off-policy learning · **Related:** [README.md](README.md) · [value_based.md](value_based.md) · [exploration_rewards.md](exploration_rewards.md) · [policy_gradients.md](policy_gradients.md) · **Source:** HG Part I + Sutton & Barto

### Markov Decision Processes and Returns

**What:** An MDP $(\mathcal{S},\mathcal{A},P,R,\gamma)$ models sequential decisions: in state $s_t$ the agent picks $a_t$, receives reward $r_t$, and moves to $s_{t+1}\sim P(\cdot\mid s_t,a_t)$. Markov means the current state and action fix the next-step distribution. The goal is maximising the expected discounted return $G_t$.

**Why/When:** The formal frame for games, robot control, recommender loops, tool-using agents and token-level RLHF. Choosing what goes into the state and reward is the real design work.

**Key eq:**

$$
G_t = \sum_{k=0}^{T-t-1} \gamma^k r_{t+k} = r_t + \gamma G_{t+1}, \qquad G_T = 0
$$

$$
J(\pi) = \mathbb{E}_{s_0\sim\rho_0,\ \tau\sim\pi}\left[G_0\right], \qquad P(s_{t+1}\mid s_0,a_0,\ldots,s_t,a_t) = P(s_{t+1}\mid s_t,a_t)
$$

**Example:**

```python
r, gamma = [1.0, 0.0, 0.0, 10.0], 0.9      # rewards r_0..r_3 of one finished episode
G, out = 0.0, []
for x in reversed(r):                      # one backward pass, O(T)
    G = x + gamma * G
    out.append(round(G, 3))
print(out[::-1])                           # [8.29, 8.1, 9.0, 10.0]
print(round(1 / (1 - 0.9)), round(1 / (1 - 0.99)))   # 10 100
```

**Gotchas & Edge Cases:**

- **Terminated vs truncated:** A true terminal state has value 0. A time-limit cut-off does not: bootstrap with $V(s_T)$ from the final observation. Treating truncation as termination teaches the critic that states near the step limit are worthless (or great, if rewards are negative).
- **Time limits break the Markov property:** If the episode really ends at step $H$ as part of the task, the optimal action depends on the remaining time. Put $t/H$ into the state, otherwise identical observations have different values.
- **Partial observability:** A single camera frame hides velocity, so it is not a state. This is a POMDP; fix it with frame stacking, a recurrent or transformer history encoder, or a belief state.
- **Undiscounted continuing tasks diverge:** $\gamma=1$ is safe only if episodes are guaranteed to end. With bounded rewards and $\gamma\lt1$, $\lvert G_t\rvert \le r_{\max}/(1-\gamma)$.
- **Gamma sets the horizon:** $1/(1-\gamma)$ is the effective look-ahead. With $\gamma=0.99$ a reward 500 steps away is weighted $0.99^{500}\approx0.0066$, which is nearly invisible against critic noise.
- **Adding a constant to rewards changes behaviour:** In episodic tasks a positive offset rewards surviving longer and a negative offset rewards ending early. Positive rescaling preserves the optimal policy; shifting does not.
- **Reward index off-by-one:** Here $r_t$ follows $(s_t,a_t)$. Sutton & Barto call the same quantity $R_{t+1}$. Mixing the two conventions shifts every return and TD target by one step.
- **Objective discount vs training discount:** Benchmarks usually report undiscounted return while the agent optimises $\gamma\lt1$. A policy can be optimal for the discounted objective and still lose on the reported metric.

**See:** [Text Generation as a Token-Level MDP](../07_rl_for_llms/rlhf_pipeline.md#text-generation-as-a-token-level-mdp) · [Policies, Value Functions, and Advantage](#policies-value-functions-and-advantage) · **Learn more:** [Wikipedia: Markov decision process](https://en.wikipedia.org/wiki/Markov_decision_process) · [Spinning Up RL Intro](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html)

### Policies, Value Functions, and Advantage

**What:** A policy $\pi(a\mid s)$ maps states to action probabilities. $V^\pi(s)$ is the expected return from $s$ following $\pi$; $Q^\pi(s,a)$ first forces action $a$, then follows $\pi$. The advantage $A^\pi = Q^\pi - V^\pi$ says how much better $a$ is than the policy's average in that state.

**Why/When:** Critics estimate $V$ or $Q$; actor-critic, PPO and GRPO weight log-probability gradients by advantage estimates; value-based agents act by $\arg\max_a Q$.

**Key eq:**

$$
V^\pi(s) = \mathbb{E}_\pi\left[G_t \mid s_t=s\right] = \sum_a \pi(a\mid s) Q^\pi(s,a), \qquad Q^\pi(s,a) = \mathbb{E}_\pi\left[G_t \mid s_t=s, a_t=a\right]
$$

$$
A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s), \qquad \sum_a \pi(a\mid s) A^\pi(s,a) = 0
$$

**Example:**

```python
import numpy as np
pi, Q = np.array([0.75, 0.25]), np.array([1.0, 3.0])   # one state, two actions
V = pi @ Q                                             # expectation under pi, not max
A = Q - V
print(float(V), A.tolist())                  # 1.5 [-0.5, 1.5]
print(float(pi @ A))                         # 0.0
print(float(Q.max()), float(Q.mean()))       # 3.0 2.0
```

**Gotchas & Edge Cases:**

- **V is not the max or the plain mean of Q:** $V^\pi$ weights $Q^\pi$ by $\pi$. In the example the three candidates are 1.5, 3.0 and 2.0. Only for a greedy policy does $V=\max_a Q$.
- **Zero-mean advantage needs the same policy:** $\sum_a\pi A=0$ holds only when $Q$, $V$ and the weights all belong to one $\pi$. After a policy update, or with an off-policy action distribution, the identity fails.
- **Values are policy-specific:** A critic trained on the previous policy is stale for the current one. A large critic lag biases advantages even when its loss looks small.
- **One return is a sample, not the value:** $G_t$ is an unbiased but noisy draw of $V^\pi(s_t)$. Comparing two policies by one episode each mostly measures noise.
- **Terminal value is zero:** $V(s_{\mathrm{term}})=0$ and $Q(s_{\mathrm{term}},\cdot)=0$ by definition. A network will output something non-zero there unless the target masks it.
- **Deterministic optima are an MDP property:** A finite discounted MDP always has a deterministic optimal policy. POMDPs, adversarial games and entropy-regularised objectives can require a stochastic one.
- **Soft values differ:** Maximum-entropy RL (SAC) defines $V(s)=\mathbb{E}_ {a\sim\pi}\left[Q(s,a)-\alpha_{\mathrm{ent}}\log\pi(a\mid s)\right]$. Mixing hard and soft critics in one codebase silently shifts targets.
- **Advantage normalisation changes the estimator:** Standardising a batch to zero mean and unit std shifts the sign of some advantages. With a tiny or constant batch the std is near 0, so add `eps` outside the square root and check the `torch.std` divisor.

**See:** [Actor-Critic Methods and A2C](policy_gradients.md#actor-critic-methods-and-a2c) · [Generalized Advantage Estimation](policy_gradients.md#generalized-advantage-estimation) · [Value and Reward Heads](../03_transformers/prediction_heads.md#value-and-reward-heads) · **Learn more:** [Spinning Up RL Intro](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) · [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html)

### Bellman Expectation and Optimality Equations

**What:** Bellman equations express a value as immediate reward plus the discounted value of the successor. The expectation form, for a fixed $\pi$, is linear in $V^\pi$. The optimality form takes a max over actions, so it is nonlinear; its unique fixed point is $V^\ast$ (or $Q^\ast$).

**Why/When:** Every TD, Q-learning, DQN and critic target is a sampled Bellman backup. The contraction property explains why iterating backups converges in the tabular case.

**Key eq:**

$$
V^\pi(s) = \sum_a \pi(a\mid s)\left[R(s,a) + \gamma \sum_{s'} P(s'\mid s,a) V^\pi(s')\right]
$$

$$
Q^\ast(s,a) = R(s,a) + \gamma \sum_{s'} P(s'\mid s,a)\max_{a'} Q^\ast(s',a'), \qquad \Vert \mathcal{T}V - \mathcal{T}U\Vert_\infty \le \gamma \Vert V-U\Vert_\infty
$$

**Example:**

```python
import numpy as np
R = np.array([[1.0, 0.0], [2.0, 0.0]])              # R[s, a]; a0 = stay, a1 = switch
P = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]]])  # P[s, a, s'], shape [2, 2, 2]
P_pi, R_pi = P.mean(1), R.mean(1)                   # uniform random policy
V = np.linalg.solve(np.eye(2) - 0.9 * P_pi, R_pi)   # expectation eq. is linear
print(V.round(2).tolist())                          # [7.25, 7.75]
for _ in range(500):
    V = (R + 0.9 * P @ V).max(1)                    # optimality backup
print(V.round(2).tolist())                          # [18.0, 20.0]
```

**Gotchas & Edge Cases:**

- **Max placement:** The max over next actions sits inside the expectation over $s'$: $\mathbb{E}_ {s'}[\max_{a'}Q]$, not $\max_{a'}\mathbb{E}_ {s'}[Q]$. Moving it outside gives a value that is never larger.
- **Solve, do not invert:** $V^\pi=(I-\gamma P^\pi)^{-1}R^\pi$ is a linear system; use `np.linalg.solve`. It is nonsingular for $\gamma\lt1$, becomes ill-conditioned as $\gamma\to1$, and at $\gamma=1$ with absorbing states left in $P^\pi$ it is singular.
- **Residual is not error:** $\Vert V-V^\ast\Vert_\infty \le \Vert \mathcal{T}V-V\Vert_\infty/(1-\gamma)$. At $\gamma=0.99$ a residual of 0.01 still allows a value error of 1.
- **Which norm contracts:** The optimality backup is guaranteed to contract in the sup norm; the fixed-policy backup $\mathcal{T}^\pi$ also contracts in the L2 norm weighted by the on-policy state distribution. Projecting under a different (off-policy) distribution can break this, causing [divergence](value_based.md#deadly-triad-and-function-approximation-instability).
- **Double-sampling problem:** Squaring a one-sample TD error estimates $\mathbb{E}[\delta^2]$, not $(\mathbb{E}[\delta])^2$. With stochastic transitions, minimising it by full gradient penalises next-state variance and yields wrong values.
- **Unique values, non-unique policies:** $Q^\ast$ is unique, but ties give several optimal policies. Tests that compare policies action by action fail spuriously; compare values.
- **Reward signature matters:** $R(s,a,s')$ must stay inside the sum over $s'$. Averaging it beforehand is fine for expectations, but not for sampled targets, which must use the observed $r$.
- **Terminal masking:** The backup for a terminal transition is just $r$. Forgetting the $(1-d)$ factor lets value leak from the post-reset state into the episode that ended.

**See:** [Dynamic Programming and Policy Iteration](#dynamic-programming-and-policy-iteration) · [Linear Systems, Least Squares, and Pseudoinverse](../00_math/linear_algebra.md#linear-systems-least-squares-and-pseudoinverse) · **Learn more:** [Wikipedia: Bellman equation](https://en.wikipedia.org/wiki/Bellman_equation) · [David Silver's RL course](https://davidstarsilver.wordpress.com/teaching/)

### Dynamic Programming and Policy Iteration

**What:** Dynamic programming computes optimal policies when $P$ and $R$ are known. Policy iteration alternates exact or iterative evaluation of $\pi$ with greedy improvement. Value iteration merges both into one optimality backup per sweep. Sampled RL methods approximate this evaluate-improve loop, called generalized policy iteration.

**Why/When:** Solves small tabular MDPs, gives ground truth for testing RL code, and is the template behind actor-critic, DQN and MCTS-style improvement.

**Key eq:**

$$
V_{k+1}(s) = \sum_a \pi(a\mid s)\left[R(s,a) + \gamma\sum_{s'}P(s'\mid s,a)V_k(s')\right]
$$

$$
\pi'(s) = \arg\max_a \left[R(s,a) + \gamma \sum_{s'}P(s'\mid s,a) V^{\pi}(s')\right] \ \Rightarrow\ V^{\pi'} \ge V^{\pi}
$$

**Example:**

```python
import numpy as np
S, R = np.arange(2), np.array([[1.0, 0.0], [2.0, 0.0]])      # a0 = stay, a1 = switch
P = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]]], float)    # P[s, a, s']
pi, hist = np.array([0, 0]), []                              # start: always stay
while True:
    V = np.linalg.solve(np.eye(2) - 0.9 * P[S, pi], R[S, pi])    # evaluate
    hist.append((pi.tolist(), V.round(2).tolist()))
    new = (R + 0.9 * P @ V).argmax(1)                            # improve
    if (new == pi).all(): break
    pi = new
print(hist)   # [([0, 0], [10.0, 20.0]), ([1, 0], [18.0, 20.0])]
```

**Gotchas & Edge Cases:**

- **Small update is not small error:** Stopping value iteration when $\Vert V_{k+1}-V_k\Vert_\infty\lt\theta$ only guarantees error below $\gamma\theta/(1-\gamma)$. Scale the tolerance by $(1-\gamma)/\gamma$.
- **Tie oscillation:** With equal-valued actions and floating-point noise, `argmax` can flip forever and the "policy unchanged" test never fires. Switch actions only when the gain exceeds a tolerance.
- **Policy converges first:** The greedy policy is often optimal long before the values are. Do not pay for high-precision evaluation inside policy iteration (modified policy iteration uses a few sweeps).
- **Improper policies at gamma 1:** A policy that never reaches a terminal state has unbounded or undefined value, and the linear solve is singular. Require $\gamma\lt1$ or proper policies.
- **In-place vs synchronous sweeps:** Overwriting $V$ state by state (Gauss-Seidel) usually converges faster but the result depends on state order. Do not compare iteration counts across the two.
- **Model errors pass straight through:** DP is exact for the $P$ and $R$ you give it. With a learned model, the optimiser actively exploits its mistakes.
- **Curse of dimensionality:** A dense sweep costs $O(\lvert\mathcal{S}\rvert^2\lvert\mathcal{A}\rvert)$, and $\lvert\mathcal{S}\rvert$ grows exponentially with the number of state variables. Continuous states need approximation or sampling.
- **Greedy on V needs the model:** Extracting actions from $V$ requires $P$ and $R$. Model-free control learns $Q$ for exactly this reason.

**See:** [Bellman Expectation and Optimality Equations](#bellman-expectation-and-optimality-equations) · [Model-Based vs Model-Free Tradeoffs](model_based_rl.md#model-based-vs-model-free-tradeoffs) · **Learn more:** [Wikipedia: Dynamic programming](https://en.wikipedia.org/wiki/Dynamic_programming) · [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html)

### Monte Carlo Prediction and Control

**What:** Monte Carlo methods estimate values by averaging complete sampled returns, with no model and no bootstrapping. First-visit MC counts the first occurrence of a state per episode; every-visit counts all. Control alternates MC estimation with $\epsilon$-greedy improvement. Unbiased targets come at the price of high variance.

**Why/When:** The return estimator inside REINFORCE and sequence-level LLM RL (one reward per completed response), and the $\lambda=1$ end of TD($\lambda$) and GAE.

**Key eq:**

$$
V(s_t) \leftarrow V(s_t) + \eta\left(G_t - V(s_t)\right)
$$

$$
\rho_i = \prod_{t} \frac{\pi(a_t\mid s_t)}{b(a_t\mid s_t)}, \qquad \hat V_{\mathrm{OIS}} = \frac{1}{n}\sum_{i=1}^n \rho_i G_i, \qquad \hat V_{\mathrm{WIS}} = \frac{\sum_i \rho_i G_i}{\sum_i \rho_i}
$$

**Example:**

```python
import numpy as np
visits = [("A", 1.0), ("A", 0.0), ("B", 2.0)]      # (state, reward) in time order
G, A = 0.0, []
for s, r in reversed(visits):
    G = r + G                                      # gamma = 1
    if s == "A": A.insert(0, G)
print(A[0], float(np.mean(A)))                     # 3.0 2.5
rho, G_i = np.array([4.0, 2.0]), np.array([1.0, 0.0])   # off-policy: two episodes
print(float((rho * G_i).mean()), round(float((rho * G_i).sum() / rho.sum()), 3))  # 2.0 0.667
```

**Gotchas & Edge Cases:**

- **First-visit vs every-visit bias:** First-visit averages i.i.d. unbiased returns. Every-visit averages correlated returns from the same episode: biased for finite data, still consistent.
- **Ordinary IS can leave the return range:** The example estimates 2.0 although every return is at most 1. It is unbiased but its variance can be infinite.
- **Weighted IS is biased:** With one episode it returns $G_1$ whatever $\rho_1$ is, so it estimates the behaviour policy's value. The bias vanishes with more data and variance stays bounded; prefer it in practice.
- **All ratios zero:** If no sampled episode is possible under $\pi$, weighted IS is $0/0$. Guard the denominator and report effective sample size $(\sum\rho_i)^2/\sum\rho_i^2$.
- **Episodes must end:** No update happens until the return is complete. Continuing tasks need truncation plus a bootstrap, which is then no longer pure MC.
- **Truncated rollouts:** Summing rewards to the cut-off and stopping there underestimates (or overestimates) long-horizon value. Add $\gamma^{n}V(s_T)$ at the cut.
- **Control needs exploration:** A greedy policy never samples other actions, so their $Q$ stays at its initial value. Use exploring starts or $\epsilon$-soft policies, and decay $\epsilon$ for convergence to the greedy optimum.
- **Sample mean vs constant step:** $\eta=1/N(s)$ gives the exact average. Constant $\eta$ forgets old returns, which is wanted when the policy keeps changing but never fully converges.

**See:** [Monte Carlo and Importance Sampling](../00_math/probability_stats.md#monte-carlo-and-importance-sampling) · [Policy Gradient Theorem and REINFORCE](policy_gradients.md#policy-gradient-theorem-and-reinforce) · [Temporal Difference Learning and Bootstrapping](value_based.md#temporal-difference-learning-and-bootstrapping) · **Learn more:** [Wikipedia: Monte Carlo method](https://en.wikipedia.org/wiki/Monte_Carlo_method) · [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html)

### On-Policy vs Off-Policy Learning

**What:** On-policy methods evaluate and improve the same policy that generates the data. Off-policy methods learn a target policy $\pi$ from data produced by a different behaviour policy $b$, such as older checkpoints, explorers or demonstrations. Off-policy reuses data but needs coverage and distribution correction.

**Why/When:** REINFORCE, A2C, PPO and GRPO are on-policy; Q-learning, DQN, DDPG, SAC and offline RL are off-policy. The choice drives sample efficiency and stability.

**Key eq:**

$$
\mathbb{E}_{a\sim\pi}\left[f(a)\right] = \mathbb{E}_{a\sim b}\left[\frac{\pi(a\mid s)}{b(a\mid s)} f(a)\right], \qquad \text{coverage: } \pi(a\mid s)\gt0 \Rightarrow b(a\mid s)\gt0
$$

**Example:**

```python
import numpy as np
b, pi, r = np.array([0.5, 0.5]), np.array([0.9, 0.1]), np.array([1.0, 0.0])
rho = pi / b
print(rho.tolist())                                   # [1.8, 0.2]
print(float(b @ r), round(float(b @ (rho * r)), 4))   # 0.5 0.9
m2 = float(b @ rho**2)                                # E_b[rho^2] for one step
print(round(m2, 2), round(m2**20))                    # 1.64 19810
```

**Gotchas & Edge Cases:**

- **Variance explodes with horizon:** Trajectory ratios are products, and their second moment grows geometrically: 1.64 per step is about 19,810 after 20 steps. Use per-decision ratios, clipping (V-trace, Retrace) or one-step methods.
- **One-step Q-learning needs no ratio, n-step does:** The one-step target conditions on the taken $(s,a)$ and maxes over $a'$. Uncorrected n-step returns include rewards from $b$'s later actions and are biased.
- **Missing coverage is unfixable:** If $b$ never takes an action that $\pi$ takes, no reweighting recovers its value. Offline RL handles this with [conservatism](imitation_offline.md#conservative-q-learning-and-implicit-q-learning).
- **State distribution stays mismatched:** Action ratios fix the choice at each state, not which states appear in the data. That residual mismatch is one leg of the deadly triad.
- **Replay makes it off-policy:** Data from your own network 100k steps ago is off-policy data. Do not feed a replay buffer to a vanilla policy gradient or A2C update.
- **Log the behaviour probabilities:** Store $\log b(a\mid s)$ at collection time. Recomputing it later with updated weights, another dropout mask or another temperature gives wrong ratios.
- **PPO is only nearly on-policy:** Several epochs over one batch move $\pi$ away from the data. Ratios and clipping correct mildly; large KL means the batch is stale.
- **SARSA learns the exploring policy:** On-policy control values include the cost of $\epsilon$-random actions, so it can prefer a safer path than the greedy optimum.

**See:** [SARSA and Q-Learning](value_based.md#sarsa-and-q-learning) · [Offline RL and Distribution Shift](imitation_offline.md#offline-rl-and-distribution-shift) · [Async RL, Off-Policy Staleness, and DualKV](../07_rl_for_llms/rl_training_systems.md#async-rl-off-policy-staleness-and-dualkv) · **Learn more:** [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html) · [David Silver's RL course](https://davidstarsilver.wordpress.com/teaching/)
