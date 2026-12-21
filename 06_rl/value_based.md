# Value-Based RL
> Scope: TD learning, SARSA and Q-learning, DQN and its extensions, and function-approximation instability · **Related:** [README.md](README.md) · [mdp_foundations.md](mdp_foundations.md) · [policy_gradients.md](policy_gradients.md) · [exploration_rewards.md](exploration_rewards.md) · **Source:** HG Part I + Sutton & Barto

### Temporal Difference Learning and Bootstrapping

**What:** TD learning updates a value estimate toward a target built from one or more real rewards plus the current estimate of a later state (bootstrapping). It learns online from incomplete episodes, with lower variance than Monte Carlo and bias from the estimate's own errors.

**Why/When:** The critic update in actor-critic and PPO (via GAE), the DQN loss, and the reward-prediction-error model of dopamine all use the TD error.

**Key eq:**

$$
\delta_t = r_t + \gamma (1-d_t) V(s_{t+1}) - V(s_t), \qquad V(s_t) \leftarrow V(s_t) + \eta \delta_t
$$

$$
G_t^{(n)} = \sum_{k=0}^{n-1}\gamma^k r_{t+k} + \gamma^n V(s_{t+n}), \qquad d_t = 1 \text{ only on true termination}
$$

**Example:**

```python
V_next, r, gamma = 10.0, 1.0, 0.9
def target(terminated):                  # truncation is NOT termination
    return r + gamma * (1 - terminated) * V_next
print(target(False), target(True))       # 10.0 1.0
V = 4.0
delta = target(False) - V                # target minus estimate
print(delta, round(V + 0.1 * delta, 2))  # 6.0 4.6
print(round(sum(gamma**k for k in range(3)) + gamma**3 * V_next, 2))   # 10.0
```

**Gotchas & Edge Cases:**

- **Terminated vs truncated bootstrap bug:** `done = terminated or truncated` fed into $(1-d)$ zeroes the bootstrap at time limits. Mask with `terminated` only, but still stop the n-step or GAE recursion at either boundary.
- **Auto-reset observations:** Vectorised environments that reset automatically may hand back the first observation of the next episode. Bootstrapping a truncation from it is wrong; keep the final observation.
- **Missing detach:** Let gradients flow only through $V(s_t)$ (semi-gradient). Without `.detach()` or `no_grad` on the target you get the residual-gradient method, which drags the successor value toward the current one.
- **Sign convention:** $\delta$ is target minus estimate. A loss $\tfrac12(V-y)^2$ has gradient $-\delta\nabla V$, so a descent step moves $V$ toward $y$. Writing $V \leftarrow V - \eta\delta$ diverges.
- **Terminal inside the n-step window:** Stop summing rewards at termination and drop the bootstrap. Summing past it mixes rewards from another episode.
- **Initial estimates leak in:** Early targets are mostly the random initial $V$. Optimistic or large initial outputs propagate through bootstrapping for many updates.
- **Lambda endpoints:** TD($\lambda$) with $\lambda=0$ is one-step TD; $\lambda=1$ recovers Monte Carlo for offline updates. This $\lambda$ is not the discount and not a weight-decay coefficient.
- **Slow credit propagation:** One-step TD moves information back one step per visit. A sparse reward 100 steps away needs many replays; use n-step returns, traces or backward replay.

**See:** [Monte Carlo Prediction and Control](mdp_foundations.md#monte-carlo-prediction-and-control) · [Generalized Advantage Estimation](policy_gradients.md#generalized-advantage-estimation) · [Bias-Variance Tradeoff](../00_math/probability_stats.md#bias-variance-tradeoff) · **Learn more:** [Wikipedia: Temporal difference learning](https://en.wikipedia.org/wiki/Temporal_difference_learning) · [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html)

### SARSA and Q-Learning

**What:** Both learn action values by TD. SARSA bootstraps from the action actually taken next, so it evaluates the exploring behaviour policy (on-policy). Q-learning bootstraps from the greedy action, so it learns $Q^\ast$ regardless of behaviour (off-policy). Expected SARSA averages over the policy instead.

**Why/When:** Tabular control baselines and the foundation of DQN. The difference matters whenever exploration mistakes are costly, as in cliff-walking or physical robots.

**Key eq:**

$$
\text{SARSA: } Q(s,a) \leftarrow Q(s,a) + \eta\left[r + \gamma Q(s',a') - Q(s,a)\right]
$$

$$
\text{Q-learning: } Q(s,a) \leftarrow Q(s,a) + \eta\left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right]
$$

$$
\text{Expected SARSA target: } r + \gamma\sum_{a'}\pi(a'\mid s')Q(s',a')
$$

**Example:**

```python
import numpy as np
Q_next, r, gamma, eps = np.array([2.0, 5.0]), 1.0, 0.9, 0.1
a_next = 0                                        # exploratory action actually taken
pi = np.full(2, eps / 2)
pi[Q_next.argmax()] += 1 - eps                    # epsilon-greedy probabilities
print(round(float(r + gamma * Q_next[a_next]), 3))   # 2.8
print(round(float(r + gamma * Q_next.max()), 3))     # 5.5
print(round(float(r + gamma * pi @ Q_next), 3))      # 5.365
```

**Gotchas & Edge Cases:**

- **SARSA must execute the sampled action:** Choose $a'$, use it in the update, then take that same action. Resampling after the update turns it into a different algorithm.
- **Terminal targets:** At true termination the target is just $r$. In tabular code, keep terminal rows at 0 and never initialise them optimistically.
- **Argmax tie bias:** With all-zero $Q$, `np.argmax` always returns action 0. Break ties randomly, or early exploration is badly skewed.
- **Convergence conditions:** Tabular Q-learning needs every $(s,a)$ visited infinitely often and $\sum\eta=\infty$, $\sum\eta^2\lt\infty$. SARSA additionally needs exploration to decay to greedy (GLIE) to reach $Q^\ast$.
- **Online reward differs from policy quality:** Q-learning may learn the optimal cliff-edge path yet collect less reward than SARSA while $\epsilon\gt0$. Report greedy evaluation separately from training return.
- **Maximisation bias:** $\max_{a'}$ over noisy estimates overestimates; see [Double DQN](#double-dqn-and-overestimation-bias). Expected SARSA with a soft policy reduces target variance and some of this bias.
- **Greedy Expected SARSA is Q-learning:** When the target policy is greedy the expectation collapses to the max, so the two are not separate baselines.
- **Continuous actions:** The max becomes an inner optimisation problem. DDPG and TD3 learn an actor to approximate it; SAC replaces it with a soft expectation.

**See:** [On-Policy vs Off-Policy Learning](mdp_foundations.md#on-policy-vs-off-policy-learning) · [Epsilon-Greedy, UCB, and Thompson Sampling](exploration_rewards.md#epsilon-greedy-ucb-and-thompson-sampling) · [Continuous Control with DDPG, TD3, and SAC](policy_gradients.md#continuous-control-with-ddpg-td3-and-sac) · **Learn more:** [Wikipedia: Q-learning](https://en.wikipedia.org/wiki/Q-learning) · [Wikipedia: SARSA](https://en.wikipedia.org/wiki/State%E2%80%93action%E2%80%93reward%E2%80%93state%E2%80%93action)

### Deep Q-Networks and Replay Buffers

**What:** DQN approximates $Q(s,a)$ with a neural network and regresses it onto Bellman targets from replayed transitions. A replay buffer decorrelates minibatches and reuses data; a periodically copied target network keeps the regression target from moving on every step.

**Why/When:** Human-level Atari from pixels and the base of most discrete-action deep value methods. Replay and target networks carry over to DDPG, TD3 and SAC.

**Key eq:**

$$
y = r + \gamma(1-d)\max_{a'}Q_{\bar\theta}(s',a'), \qquad \mathcal{L}(\theta) = \mathbb{E}_{(s,a,r,s',d)\sim\mathcal{B}}\left[\mathrm{Huber}\left(Q_\theta(s,a) - y\right)\right]
$$

**Example:**

```python
import torch
import torch.nn.functional as F
q = torch.tensor([[1.0, 2.0], [0.0, 3.0]], requires_grad=True)   # online Q(s, .) [B, A]
q_next = torch.tensor([[4.0, 1.0], [2.0, 5.0]])                  # target net, no grad
a, r, d = torch.tensor([1, 0]), torch.tensor([1.0, -1.0]), torch.tensor([0.0, 1.0])
y = r + 0.99 * (1 - d) * q_next.max(1).values                    # [B]
q_sa = q.gather(1, a[:, None]).squeeze(1)                        # [B], not [B, 1]
F.smooth_l1_loss(q_sa, y).backward()
print([round(v, 2) for v in y.tolist()], q_sa.tolist())          # [4.96, -1.0] [2.0, 0.0]
print(q.grad.tolist())                                           # [[0.0, -0.5], [0.5, 0.0]]
print(tuple((q.gather(1, a[:, None]) - y).shape))                # (2, 2)
```

**Gotchas & Edge Cases:**

- **Silent broadcast:** `gather` returns `[B, 1]`; subtracting a `[B]` target makes a `[B, B]` matrix that trains every prediction against every target. `squeeze(1)` or keep both `[B, 1]`.
- **Gradient through the target:** Compute $y$ under `torch.no_grad()`, and never give target-network parameters to the optimizer.
- **Huber clips the gradient, not the loss:** The "clip TD error to [-1, 1]" trick means Huber loss. `loss.clamp(-1, 1)` or clamping the squared error zeroes gradients exactly where errors are largest.
- **Which DQN paper:** The 2013 paper (linked) introduced the CNN agent with replay. The periodically synced target network is from the 2015 Nature version.
- **Replay memory size:** One million 84x84 uint8 frames take about 7 GB. Storing 4-frame stacks for both $s$ and $s'$ takes about 56 GB; store single frames and rebuild stacks at sample time.
- **Aliased observations:** Environments and wrappers may reuse one NumPy array. Copy before pushing, or every buffer entry ends up as the latest frame.
- **Deque indexing is linear:** `random.sample` on a large `deque` is slow because middle access is $O(n)$. Use preallocated arrays with a ring pointer.
- **Dropout and BatchNorm:** Both add noise or batch coupling to targets and action selection. Most value networks omit them; otherwise manage `train()` / `eval()` explicitly.
- **Warm-up and staleness:** Updating from a nearly empty buffer overfits the first episodes. A huge buffer keeps data from long-obsolete policies.

**See:** [Double DQN and Overestimation Bias](#double-dqn-and-overestimation-bias) · [Deadly Triad and Function Approximation Instability](#deadly-triad-and-function-approximation-instability) · [Shapes, Broadcasting and Dtypes](../STYLE.md#shapes-broadcasting-and-dtypes) · **Learn more:** [DQN (arXiv:1312.5602)](https://arxiv.org/abs/1312.5602) · [DQN Nature (2015)](https://www.nature.com/articles/nature14236)

### Double DQN and Overestimation Bias

**What:** Taking the max of noisy value estimates is biased upward, because the same noise both selects and scores the action. Double Q-learning decouples the two. Double DQN selects with the online network and evaluates with the target network, at almost no extra cost.

**Why/When:** Standard upgrade for DQN and Rainbow; the same concern motivates clipped double critics in TD3 and SAC, and pessimism in offline RL.

**Key eq:**

$$
\mathbb{E}\left[\max_a \hat Q(s,a)\right] \ge \max_a \mathbb{E}\left[\hat Q(s,a)\right]
$$

$$
y_{\mathrm{Double}} = r + \gamma(1-d) Q_{\bar\theta}\left(s', \arg\max_{a'} Q_\theta(s',a')\right)
$$

**Example:**

```python
import itertools
import numpy as np
noise = np.array(list(itertools.product([-1.0, 1.0], repeat=4)))   # true Q = 0, 4 actions
print(float(noise.max(1).mean()))                                  # 0.875
double = [e[s.argmax()] for s in noise for e in noise]             # independent evaluator
print(float(np.mean(double)))                                      # 0.0
q_online, q_target = np.array([3.0, 2.0]), np.array([1.0, 4.0])    # Q(s', .)
print(float(q_target.max()), float(q_target[q_online.argmax()]))   # 4.0 1.0
```

**Gotchas & Edge Cases:**

- **Who selects, who evaluates:** Online $\theta$ picks the action, target $\bar\theta$ scores it. Using `q_target(s').max` for both is plain DQN.
- **Not unbiased:** With correlated networks the bias is only reduced, and with truly independent estimators the double estimator can underestimate.
- **Target copy is not independent:** Right after a hard sync $\theta=\bar\theta$, so Double DQN equals DQN until the networks drift apart. Very frequent syncs or a fast Polyak rate weaken the correction.
- **Tabular version differs:** Double Q-learning keeps two tables and updates one chosen at random, using the other to evaluate. It has no target network.
- **Uniform bias is harmless, uneven bias is not:** A constant offset leaves the `argmax` unchanged. Overestimation that varies across states and actions changes the policy and compounds through bootstrapping.
- **Sanity bound:** With rewards in $[-1,1]$ and $\gamma=0.99$, true values lie within $\pm100$. Predicted $Q$ beyond $r_{\max}/(1-\gamma)$ signals overestimation or divergence.
- **Clipped double Q is another method:** TD3 and SAC take the minimum of two critics. It trades overestimation for underestimation and is not interchangeable with Double DQN.
- **Index shape:** Use `argmax(dim=1, keepdim=True)` for `gather`, then squeeze. A missing `dim` returns one flat index for the whole batch.

**See:** [Deep Q-Networks and Replay Buffers](#deep-q-networks-and-replay-buffers) · [Jensens Inequality and Concentration Bounds](../00_math/probability_stats.md#jensens-inequality-and-concentration-bounds) · [Continuous Control with DDPG, TD3, and SAC](policy_gradients.md#continuous-control-with-ddpg-td3-and-sac) · **Learn more:** [Double DQN (arXiv:1509.06461)](https://arxiv.org/abs/1509.06461)

### Dueling, Prioritized, and Distributional DQN

**What:** Three orthogonal DQN upgrades. Dueling splits the head into state value and advantages. Prioritized replay samples high-TD-error transitions more often and corrects with importance weights. Distributional RL (C51) predicts a categorical distribution over returns instead of only its mean.

**Why/When:** All three are Rainbow components, with Double DQN, multi-step returns and noisy nets. Prioritized replay and multi-step returns mattered most in Rainbow's ablations.

**Key eq:**

$$
Q(s,a) = V(s) + A(s,a) - \frac{1}{\lvert\mathcal{A}\rvert}\sum_{a'}A(s,a')
$$

$$
P(i) = \frac{p_i^{\alpha_{\mathrm{PER}}}}{\sum_k p_k^{\alpha_{\mathrm{PER}}}}, \qquad w_i = \frac{\left(N P(i)\right)^{-\beta_{\mathrm{IS}}}}{\max_j \left(N P(j)\right)^{-\beta_{\mathrm{IS}}}}, \qquad p_i = \lvert\delta_i\rvert + \epsilon_p
$$

$$
Z(s,a) \overset{D}{=} r + \gamma Z(s',a^\ast), \qquad a^\ast = \arg\max_{a'} Q(s',a'), \qquad Q(s,a) = \sum_{j} z_j p_j(s,a)
$$

**Example:**

```python
import torch
V, A = torch.tensor([[2.0]]), torch.tensor([[1.0, 3.0]])
print((V + A - A.mean(1, keepdim=True)).tolist())        # [[1.0, 3.0]]
p = torch.tensor([2.0, 1.0, 1.0]) ** 0.6                 # |delta| ** alpha
P = p / p.sum()
w = (len(P) * P) ** -0.4; w = w / w.max()                # IS weights, beta = 0.4
print([round(x, 3) for x in P.tolist()])                 # [0.431, 0.284, 0.284]
print([round(x, 3) for x in w.tolist()])                 # [0.847, 1.0, 1.0]
b, l, u = 1.0, 1, 1                                      # C51 index lands exactly on an atom
print((u - b) + (b - l), (1 - (b - l)) + (b - l))        # 0.0 1.0
```

**Gotchas & Edge Cases:**

- **Dueling identifiability:** $V + A$ alone is not unique, since a constant can move between them. Subtract the mean (or max) advantage over the **action** dim with `keepdim=True`.
- **Per-sample loss for PER:** Use `reduction='none'`, multiply by $w_i$, then average. Weighting an already-averaged loss does nothing per sample.
- **Anneal the IS exponent:** $\beta_{\mathrm{IS}}$ rises to 1 by the end of training (paper's proportional variant: $\alpha_{\mathrm{PER}}=0.6$, $\beta_{\mathrm{IS}}$ from 0.4). Without correction the sampled loss is biased.
- **Priority bookkeeping:** Insert new transitions at maximum priority, refresh priorities from detached $\lvert\delta\rvert$ after each update, and keep $\epsilon_p\gt0$ so nothing is starved. Use a sum tree for $O(\log N)$ sampling.
- **PER chases noise:** In stochastic environments irreducible errors keep high priority, and unsampled priorities go stale.
- **C51 lost mass:** The textbook split $m_l \mathrel{+}= p(u-b)$, $m_u \mathrel{+}= p(b-l)$ adds nothing when $b$ is an integer, because $l=u$. Handle it, and check that the projected `m` sums to 1.
- **C51 support clipping:** Targets outside $[V_{\min},V_{\max}]$ pile onto the end atoms. The common $[-10,10]$ assumes clipped rewards; rescale for other reward magnitudes.
- **C51 terminal and loss:** At termination every target atom equals $r$ (clipped to the support). Train with cross-entropy against the projected target via `log_softmax`, not MSE on atoms.
- **Priority under distributional loss:** Rainbow prioritises by the KL loss rather than $\lvert\delta\rvert$. Keep the priority consistent with what you minimise.

**See:** [Deep Q-Networks and Replay Buffers](#deep-q-networks-and-replay-buffers) · [Monte Carlo and Importance Sampling](../00_math/probability_stats.md#monte-carlo-and-importance-sampling) · [Cross-Entropy](../00_math/information_theory.md#cross-entropy) · **Learn more:** [Dueling (arXiv:1511.06581)](https://arxiv.org/abs/1511.06581) · [Prioritized Replay (arXiv:1511.05952)](https://arxiv.org/abs/1511.05952) · [C51 (arXiv:1707.06887)](https://arxiv.org/abs/1707.06887) · [Rainbow (arXiv:1710.02298)](https://arxiv.org/abs/1710.02298)

### Deadly Triad and Function Approximation Instability

**What:** Value estimates can oscillate or diverge when three ingredients combine: function approximation, bootstrapping and off-policy training. Generalisation lets an update change the very target it chases, and off-policy sampling need not correct the states where that error grows.

**Why/When:** DQN, DDPG, SAC and offline RL all use the full triad. Target networks, replay, double critics and regularisation are stabilisers, not proofs.

**Key eq:** One-weight example with $V(s_1)=w$, $V(s_2)=2w$, updating only $s_1\to s_2$ with zero reward:

$$
w_{k+1} = w_k + \eta\left(2\gamma w_k - w_k\right) = \left(1 + \eta(2\gamma-1)\right)w_k \quad\Rightarrow\quad \text{diverges if } \gamma\gt\tfrac{1}{2}
$$

**Example:**

```python
gamma, eta = 0.99, 0.1          # V(s) = w * phi(s), phi = 1 and 2; true value is 0
w_off = w_on = 1.0
for _ in range(100):
    w_off += eta * (gamma * 2 * w_off - w_off) * 1     # only s1 -> s2 is updated
    w_on += eta * (gamma * 2 * w_on - w_on) * 1        # s1 -> s2
    w_on += eta * (0 - 2 * w_on) * 2                   # s2 -> terminal also updated
print(round(w_off))                                    # 11488
print(abs(w_on) < 1e-6)                                # True
```

**Gotchas & Edge Cases:**

- **Baird's counterexample:** A 7-state, 8-weight linear MDP with zero rewards where off-policy semi-gradient TD, and even expected DP updates, drive weights to infinity although $w=0$ is exact.
- **Smaller step size does not fix it:** The growth factor stays above 1 for any $\eta\gt0$; a lower rate only delays the blow-up.
- **Sampling distribution is the culprit:** Linear TD is convergent under the on-policy state distribution. Reweighting which states get updated can flip the expected update from contracting to expanding.
- **Nonlinear on-policy is not safe either:** With nonlinear approximators even on-policy TD can diverge. Removing one leg is reassuring for linear methods, not a general guarantee.
- **Stabilisers slow or reduce, not remove:** Target networks, replay, LayerNorm, weight decay and gradient clipping help empirically. Divergence can still appear at high replay ratios or long runs.
- **Gradient TD trades speed for guarantees:** GTD2 and TDC follow a true objective gradient and converge off-policy with linear features, at extra cost and often slower learning.
- **Offline RL is the worst case:** The max queries actions absent from the data, extrapolation errors are never corrected by new experience, and bootstrapping propagates them.
- **Monitor values, not only loss:** A TD loss can stay small relative to targets while both grow without bound. Log mean and max $Q$ against the achievable return.

**See:** [On-Policy vs Off-Policy Learning](mdp_foundations.md#on-policy-vs-off-policy-learning) · [Offline RL and Distribution Shift](imitation_offline.md#offline-rl-and-distribution-shift) · [Conservative Q-Learning and Implicit Q-Learning](imitation_offline.md#conservative-q-learning-and-implicit-q-learning) · **Learn more:** [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html)
