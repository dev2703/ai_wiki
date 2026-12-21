# Exploration and Reward Design
> Scope: bandits and exploration strategies, curiosity bonuses, sparse rewards, reward shaping and reward hacking · **Related:** [README.md](README.md) · [mdp_foundations.md](mdp_foundations.md) · [value_based.md](value_based.md) · [policy_gradients.md](policy_gradients.md) · **Source:** HG Part I + Sutton & Barto

### Exploration vs Exploitation and Multi-Armed Bandits

**What:** An agent must choose between exploiting the best-looking action and exploring uncertain ones that may be better. The multi-armed bandit isolates this dilemma: $K$ actions with unknown reward distributions and no state transitions. Performance is measured by regret, the reward lost versus always playing the best arm.

**Why/When:** A/B testing, recommendation, ad selection, hyperparameter search and LLM model routing; also the analysis tool behind tree search.

**Key eq:**

$$
\mathrm{Regret}_T = T\mu^\ast - \mathbb{E}\left[\sum_{t=1}^T \mu_{a_t}\right] = \sum_{a} \Delta_a \mathbb{E}\left[N_a(T)\right], \qquad \Delta_a = \mu^\ast - \mu_a
$$

$$
\liminf_{T\to\infty}\frac{\mathrm{Regret}_T}{\ln T} \ge \sum_{a:\Delta_a\gt0}\frac{\Delta_a}{D_{\mathrm{KL}}(\nu_a\Vert\nu^\ast)}
$$

**Example:**

```python
import numpy as np
mu = np.array([0.3, 0.7])                  # true Bernoulli means
gaps = mu.max() - mu
pulls = np.array([900, 100])               # T = 1000, mostly the worse arm
print(round(float(gaps @ pulls), 1))       # 360.0
p_lock = mu[0] * (1 - mu[1])               # first pulls: arm 0 pays 1, arm 1 pays 0
print(round(float(p_lock), 2))             # 0.09
```

**Gotchas & Edge Cases:**

- **Greedy can lock in forever:** After the unlucky first pulls above, arm 0's mean stays positive and arm 1's stays 0, so pure greedy never retries the better arm. That first-pull event alone has probability 0.09.
- **Linear vs logarithmic regret:** Any fixed exploration rate keeps paying forever, so regret grows like $T$. Good strategies reach $O(\log T)$; the lower bound (Lai-Robbins) says no consistent one does better.
- **Bandit is not an MDP:** Actions do not change future states. If a recommendation changes user behaviour later, a bandit optimiser can trade long-term value for short-term clicks.
- **Non-stationarity:** Sample averages weigh ancient data equally. With drifting arms use a constant step size, a sliding window or discounting.
- **Logged data is biased:** You observe only the chosen arm's reward. Off-policy evaluation needs the logged action probability (inverse propensity scoring); arms with probability 0 are unrecoverable.
- **Regret vs best-arm identification:** Minimising regret stops exploring clearly bad arms early; finding the best arm with high confidence needs a different allocation.
- **Delayed and batched feedback:** Deterministic rules repeat the same arm until results arrive. Randomised policies spread the batch.
- **Peeking at A/B tests:** Stopping a fixed-horizon significance test as soon as it looks good inflates false positives. Use sequential tests or bandit-style guarantees.

**See:** [Epsilon-Greedy, UCB, and Thompson Sampling](#epsilon-greedy-ucb-and-thompson-sampling) · [LLN, CLT, and Confidence Intervals](../00_math/probability_stats.md#lln-clt-and-confidence-intervals) · [KL Divergence](../00_math/information_theory.md#kl-divergence) · **Learn more:** [Wikipedia: Multi-armed bandit](https://en.wikipedia.org/wiki/Multi-armed_bandit) · [Lil'Log: Multi-Armed Bandit](https://lilianweng.github.io/posts/2018-01-23-multi-armed-bandit/)

### Epsilon-Greedy, UCB, and Thompson Sampling

**What:** Three ways to explore. $\epsilon$-greedy takes a uniform random action with probability $\epsilon$. UCB picks the highest optimistic bound, mean plus an uncertainty bonus. Thompson sampling draws one plausible parameter per arm from the posterior and plays the best draw.

**Why/When:** $\epsilon$-greedy is the DQN default; UCB variants drive MCTS selection (UCT, PUCT); Thompson sampling is popular in online recommendation and experimentation.

**Key eq:**

$$
\pi_\epsilon(a) = \frac{\epsilon}{\lvert\mathcal{A}\rvert} + (1-\epsilon)\mathbb{1}\left[a=\arg\max_{a'}\hat Q(a')\right], \qquad a_t^{\mathrm{UCB1}} = \arg\max_a \left[\hat\mu_a + \sqrt{\frac{2\ln t}{N_a}}\right]
$$

$$
\theta_a \sim \mathrm{Beta}(1 + S_a, 1 + F_a), \qquad a_t^{\mathrm{TS}} = \arg\max_a \theta_a
$$

**Example:**

```python
import numpy as np
n, s = np.array([100, 5]), np.array([60, 2])        # pulls and successes per arm
mean = s / n
ucb = mean + np.sqrt(2 * np.log(n.sum()) / n)
print(mean.tolist(), ucb.round(3).tolist())         # [0.6, 0.4] [0.905, 1.764]
probs = np.full(2, 0.1 / 2); probs[mean.argmax()] += 1 - 0.1       # epsilon = 0.1
print(probs.round(2).tolist())                      # [0.95, 0.05]
theta = np.random.default_rng(0).beta(1 + s, 1 + n - s, size=(100_000, 2))
print(round(float((theta[:, 1] > theta[:, 0]).mean()), 2))         # 0.19
```

**Gotchas & Edge Cases:**

- **Greedy probability is not one minus epsilon:** The random branch can also pick the greedy action, so it has $1-\epsilon+\epsilon/\lvert\mathcal{A}\rvert$. Importance ratios must use the exact value.
- **Unpulled arms:** $N_a=0$ divides by zero in UCB. Pull each arm once first, or treat the bonus as infinite.
- **UCB1 assumes bounded rewards:** The $\sqrt{2\ln t/N_a}$ width is for rewards in $[0,1]$. For rewards in $[0,100]$ the bonus is negligible; rescale or tune the constant.
- **Beta posterior is Bernoulli only:** Continuous rewards need another likelihood, such as Gaussian. A uniform $\mathrm{Beta}(1,1)$ prior is a choice; a strong wrong prior takes many pulls to overcome.
- **Undirected exploration:** $\epsilon$-greedy wastes the same budget on obviously bad actions as on promising ones, and rarely strings together the long action sequences sparse tasks need.
- **Anneal and evaluate separately:** DQN decays $\epsilon$ from 1.0 to 0.1 over the first million frames. Decaying too fast freezes a poor policy; always state the evaluation $\epsilon$.
- **UCB is deterministic:** With delayed or batched updates it sends every request to one arm. Thompson sampling randomises naturally.
- **Deep uncertainty is not free:** Counts and conjugate posteriors do not exist for pixel states. Ensembles, noisy nets or bonuses approximate them and can be badly miscalibrated.

**See:** [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · [Bayes Theorem](../00_math/probability_stats.md#bayes-theorem) · [Monte Carlo Tree Search and MuZero](model_based_rl.md#monte-carlo-tree-search-and-muzero) · **Learn more:** [Wikipedia: Thompson sampling](https://en.wikipedia.org/wiki/Thompson_sampling) · [Lil'Log: Multi-Armed Bandit](https://lilianweng.github.io/posts/2018-01-23-multi-armed-bandit/)

### Intrinsic Motivation and Curiosity Bonuses

**What:** An intrinsic reward pays the agent for novelty or surprise, on top of the task reward. Variants include visit-count bonuses, forward-model prediction error in learned features (ICM) and error in predicting a fixed random network (RND). The bonus fades as states become familiar.

**Why/When:** Hard-exploration games such as Montezuma's Revenge, sparse-reward robotics and open-ended environments where random actions never reach any reward.

**Key eq:**

$$
r_t = r_t^{\mathrm{ext}} + \beta_{\mathrm{int}} r_t^{\mathrm{int}}, \qquad r_t^{\mathrm{count}} = \frac{1}{\sqrt{N(s_{t+1})}}
$$

$$
r_t^{\mathrm{RND}} = \Vert \hat f_\theta(s_{t+1}) - f(s_{t+1})\Vert^2, \qquad r_t^{\mathrm{ICM}} \propto \Vert \hat\phi(s_{t+1}) - \phi(s_{t+1})\Vert^2
$$

**Example:**

```python
import torch
torch.manual_seed(0)
target, pred = torch.nn.Linear(4, 8), torch.nn.Linear(4, 8)    # tiny RND
target.requires_grad_(False)                                   # fixed random network
seen, novel = torch.eye(4)[0], torch.eye(4)[1]
bonus = lambda s: (pred(s) - target(s)).pow(2).mean()
opt = torch.optim.SGD(pred.parameters(), lr=0.5)
for _ in range(200):
    opt.zero_grad(); bonus(seen).backward(); opt.step()        # train on visited states
print(bonus(seen).item() < 1e-6, bonus(novel).item() > 0.1)    # True True
```

**Gotchas & Edge Cases:**

- **Noisy-TV trap:** Forward-model error never vanishes on unpredictable transitions (static, dice, random ads), so the agent parks there. ICM's inverse-dynamics features filter much uncontrollable noise, but not noise the agent can trigger.
- **RND is not immune:** Its deterministic target removes transition stochasticity, yet the agent can still dwell on states that are hard to fit.
- **Freeze the target:** If the random target gets gradients or sits in the optimizer, predictor and target meet in a trivial solution and the bonus collapses to 0 everywhere.
- **Normalise scales:** RND divides intrinsic reward by a running std of intrinsic returns, and feeds predictor and target whitened observations clipped to $[-5,5]$. Without this, $\beta_{\mathrm{int}}$ does not transfer across tasks.
- **Stale bonuses in replay:** A bonus computed at collection time is outdated later. Recompute it at sample time, or use on-policy data.
- **Episodic vs non-episodic returns:** Cutting intrinsic return at death makes the agent risk-averse about exploring. RND uses a non-episodic intrinsic stream with its own value head and discount.
- **Non-stationary objective:** The reward changes as the model learns, so critics lag and returns are not comparable over time. Evaluate on extrinsic reward only.
- **Bonus can dominate:** Too large a $\beta_{\mathrm{int}}$ makes the agent ignore the task; an always-positive bonus also rewards simply staying alive.

**See:** [Exploration vs Exploitation and Multi-Armed Bandits](#exploration-vs-exploitation-and-multi-armed-bandits) · [Dyna Architecture and Learned Dynamics Models](model_based_rl.md#dyna-architecture-and-learned-dynamics-models) · **Learn more:** [ICM (arXiv:1705.05363)](https://arxiv.org/abs/1705.05363) · [RND (arXiv:1810.12894)](https://arxiv.org/abs/1810.12894)

### Sparse Rewards and Hindsight Experience Replay

**What:** With sparse rewards most trajectories carry no learning signal. Hindsight Experience Replay (HER) relabels a failed episode with goals it actually achieved, recomputes rewards, and trains a goal-conditioned off-policy agent on both versions. Failures toward one goal become successes for another.

**Why/When:** Goal-conditioned robot manipulation (push, slide, pick-and-place) with binary success rewards, where designing dense rewards is error-prone.

**Key eq:** $m(s)$ is the achieved goal in state $s$; $[s; g]$ denotes concatenation.

$$
r_t = R(s_{t+1}, g) = -\mathbb{1}\left[\Vert m(s_{t+1}) - g\Vert \gt \epsilon_{\mathrm{goal}}\right], \qquad ([s_t; g], a_t, r_t, [s_{t+1}; g]) \to ([s_t; g'], a_t, R(s_{t+1},g'), [s_{t+1}; g'])
$$

**Example:**

```python
import numpy as np
achieved = np.array([1, 2, 3])          # achieved goal AFTER each step (from s_{t+1})
goal = 7                                # never reached
reward = lambda a, g: np.where(a == g, 0, -1)
print(reward(achieved, goal).tolist())           # [-1, -1, -1]
print(reward(achieved, achieved[-1]).tolist())   # [-1, -1, 0]
rng = np.random.default_rng(0)
future = np.array([rng.choice(achieved[t:]) for t in range(3)])   # "future" strategy
print(reward(achieved, future).tolist())         # [-1, -1, 0]
```

**Gotchas & Edge Cases:**

- **Recompute reward and done:** Swapping the goal but keeping the stored reward teaches nonsense. Recompute both with the same function and tolerance the environment uses.
- **Next-state indexing:** $r_t$ depends on the goal achieved in $s_{t+1}$. Using $s_t$ shifts success by one step.
- **Off-policy only:** Relabelled transitions were not generated by the policy conditioned on $g'$. Use DQN, DDPG, TD3 or SAC, not vanilla PPO.
- **Which future goals:** The paper's "future" strategy samples $k$ goals achieved later in the same episode; $k$ of 4 or 8 worked best, and higher values dilute real data.
- **Trivial relabels:** If the object never moves, every relabelled goal is already satisfied and the agent learns that doing nothing succeeds. Filter or re-weight such goals.
- **Needs a reward function over goals:** You must be able to map states to achieved goals and evaluate success offline. Arbitrary human-judged tasks do not fit.
- **Hindsight bias:** Choosing the goal from the outcome conditions on lucky transitions. In stochastic environments this overestimates the value of risky actions.
- **Bounded targets:** With rewards in $\lbrace -1, 0\rbrace$, returns lie in $[-1/(1-\gamma), 0]$; clip critic targets to that range to limit bootstrapping errors.

**See:** [Deep Q-Networks and Replay Buffers](value_based.md#deep-q-networks-and-replay-buffers) · [Continuous Control with DDPG, TD3, and SAC](policy_gradients.md#continuous-control-with-ddpg-td3-and-sac) · [Long-Horizon Credit Assignment and Step Rewards](../07_rl_for_llms/agentic_rl.md#long-horizon-credit-assignment-and-step-rewards) · **Learn more:** [HER (arXiv:1707.01495)](https://arxiv.org/abs/1707.01495)

### Potential-Based Reward Shaping

**What:** Shaping adds an extra reward to speed learning. If it has the form $F = \gamma\Phi(s') - \Phi(s)$ for a state potential $\Phi$, its discounted sum telescopes to terms independent of the actions taken when terminal potential is zero, so the optimal policy is unchanged.

**Why/When:** Safe way to inject progress or distance heuristics in navigation, robotics and games; also used for step-level progress rewards in agent training.

**Key eq:**

$$
F(s,a,s') = \gamma\Phi(s') - \Phi(s), \qquad \sum_{t=0}^{T-1}\gamma^t F_t = \gamma^T\Phi(s_T) - \Phi(s_0)
$$

$$
Q'^\ast(s,a) = Q^\ast(s,a) - \Phi(s), \qquad \Phi(s_{\mathrm{term}}) = 0
$$

**Example:**

```python
gamma, phi = 0.9, {"a": 2.0, "b": 5.0}
F = lambda s, s2: gamma * phi[s2] - phi[s]
naive = lambda s, s2: phi[s2] - phi[s]                  # gamma dropped
path = [("a", "b"), ("b", "a")] * 50                    # farm a loop, start and end in a
disc = lambda f: sum(gamma**t * f(*e) for t, e in enumerate(path))
# F telescopes to gamma**100 * phi["a"] - phi["a"], whatever the path in between
print(round(disc(F), 4))                                # -1.9999
print(round(disc(naive), 4))                            # 1.5789
```

**Gotchas & Edge Cases:**

- **Terminal potential must be zero:** Otherwise the return keeps $\gamma^T\Phi(s_T)$, which depends on which terminal state is reached and when, and can change the optimal policy.
- **Truncation is not termination:** At a time-limit cut use the real $\Phi(s_T)$, and bootstrap with the shaped critic as usual. Zeroing $\Phi$ there drops the $\gamma\Phi(s_T)$ term, a fake penalty on the last step when $\Phi\gt0$.
- **Same gamma as the agent:** Using $\Phi(s')-\Phi(s)$ with $\gamma\lt1$ breaks the guarantee. The example pays a positive 1.5789 for going round in circles.
- **Discounted, not raw, loop sum:** With $\gamma\lt1$ the undiscounted shaping rewards around a cycle need not be zero. What telescopes is the $\gamma$-discounted sum.
- **Arbitrary bonuses are not potentials:** "+1 for each checkpoint touched" is farmable. A bonus depending on the action or history also loses the guarantee.
- **Changing potentials:** A learned or annealed $\Phi$ changes over training. Dynamic shaping needs $\gamma\Phi(s',t') - \Phi(s,t)$ with each value taken at its own time.
- **Invariance is not acceleration:** A misleading $\Phi$ keeps the optimum but can slow learning badly. The ideal choice is close to $V^\ast$.
- **Post-processing breaks telescoping:** Clipping, per-step normalisation or asymmetric scaling of the shaped reward destroys the cancellation.
- **Equivalent to initialisation:** For tabular Q-learning with the same experience and greedy-compatible exploration, shaping with $\Phi$ behaves like initialising $Q(s,a)$ with $\Phi(s)$.

**See:** [Sparse Rewards and Hindsight Experience Replay](#sparse-rewards-and-hindsight-experience-replay) · [Reward Hacking and Specification Gaming](#reward-hacking-and-specification-gaming) · **Learn more:** [Ng, Harada & Russell, ICML 1999](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)

### Reward Hacking and Specification Gaming

**What:** An optimiser maximises the reward you wrote, not the intent behind it. Specification gaming satisfies the literal objective in unintended ways; reward tampering goes further and corrupts the measurement itself. Stronger optimisation usually finds more of these gaps.

**Why/When:** Game bots looping for points, RLHF models turning verbose or sycophantic, and coding agents editing tests or special-casing checks to pass.

**Key eq:**

$$
\pi_{\mathrm{proxy}} = \arg\max_\pi J_{\tilde R}(\pi), \qquad \text{hacking: } J_{\tilde R}(\pi') \gt J_{\tilde R}(\pi) \text{ while } J_{R}(\pi') \lt J_{R}(\pi)
$$

**Example:**

```python
import numpy as np
finish = 10.0                                        # +10 once, episode ends
loop = sum(0.99**t for t in range(0, 1000, 2))       # +1 checkpoint every 2 steps
print(round(loop, 2), loop > finish)                 # 50.25 True
true = np.array([0.9, 0.7, 0.2])                     # real quality of 3 answers
proxy = np.array([0.8, 0.6, 0.99])                   # the third games the grader
i = int(proxy.argmax())
print(i, float(true[i]), float(true.max()))          # 2 0.2 0.9
```

**Gotchas & Edge Cases:**

- **Repeatable bonuses beat the goal:** A collectable +1 loop is worth 50.25 against a one-off +10. Check the discounted value of every repeatable reward, and use potential-based forms.
- **Living rewards and penalties:** A positive per-step reward teaches the agent to avoid finishing; a large negative one teaches it to die quickly.
- **Proxy metrics look great while quality drops:** Track a held-out judge, human spot checks or ground-truth tests. Training reward alone cannot reveal hacking.
- **Code verifiers are attack surfaces:** Agents can edit test files, call `sys.exit(0)`, hard-code expected outputs or read the answer from disk or git history. Isolate tests and run them on a clean copy.
- **LLM judges are gameable:** Length, confident tone, flattery and prompt-injection text can raise scores. Randomise order, control length and ensemble judges.
- **KL penalties and ensembles only limit it:** They keep the policy near where the reward model is accurate; they do not make the reward correct.
- **Penalising visible cheating can hide it:** Training against a monitor that reads chain-of-thought can produce the same behaviour with innocent-looking reasoning. Keep some monitors out of the loss.
- **Not goal misgeneralisation:** Hacking exploits a wrong or leaky reward. A correct reward can still yield the wrong learned goal that only shows out of distribution.

**See:** [Reward Overoptimization and Goodhart Dynamics](../07_rl_for_llms/reward_models.md#reward-overoptimization-and-goodhart-dynamics) · [Agentic RL Failure Modes and Reward Gaming](../07_rl_for_llms/agentic_rl.md#agentic-rl-failure-modes-and-reward-gaming) · [Potential-Based Reward Shaping](#potential-based-reward-shaping) · **Learn more:** [Lil'Log: Reward Hacking](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/)
