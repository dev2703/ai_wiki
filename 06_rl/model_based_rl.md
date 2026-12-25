# Model-Based RL and Planning
> Scope: learned dynamics, Dyna, compounding model error, MPC/CEM, MCTS/MuZero, and latent-space planning · **Related:** [README.md](README.md) · [mdp_foundations.md](mdp_foundations.md) · [value_based.md](value_based.md) · [policy_gradients.md](policy_gradients.md) · [imitation_offline.md](imitation_offline.md) · **Source:** HG Part I (3.10) + original papers

### Model-Based vs Model-Free Tradeoffs

**What:** Model-free RL learns a policy or value function directly from experience. Model-based RL learns or is given the dynamics $P(s'\mid s,a)$ and reward, then plans or generates synthetic experience with them. The model squeezes more from each real transition and can be reused for new goals, but its errors bias every decision made with it.

**Why/When:** Choose model-based when real interaction is the bottleneck (robots, chemistry) or an exact simulator exists (board games). Choose model-free when samples are cheap, dynamics are hard to model, or low-latency inference matters.

**Key eq:**

$$
\hat P,\hat R=\mathrm{fit}(\mathcal{D}),\qquad \hat Q^{\ast}(s,a)=\hat R(s,a)+\gamma\sum_{s'}\hat P(s'\mid s,a)\max_{a'}\hat Q^{\ast}(s',a')
$$

$$
\Vert V^\pi_{M}-V^\pi_{\hat M}\Vert_\infty\le\frac{\epsilon_R}{1-\gamma}+\frac{\gamma R_{\max} \epsilon_{\mathrm{TV}}}{(1-\gamma)^2},\qquad R\in[0,R_{\max}],\quad \epsilon_{\mathrm{TV}}=\max_{s,a}D_{\mathrm{TV}}(P\Vert\hat P)
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); S, A, g = 10, 3, 0.9
P, R = rng.dirichlet(np.ones(S) * 0.3, (S, A)), rng.random((S, A))
def solve(P, R, Q=np.zeros((S, A))):  # value iteration on a given model
    for _ in range(400): Q = R + g * P @ Q.max(1)
    return Q
N = 3000; s, a = rng.integers(S, size=N), rng.integers(A, size=N); s2 = [rng.choice(S, p=P[i, j]) for i, j in zip(s, a)]
C = np.full((S, A, S), 1e-9); np.add.at(C, (s, a, s2), 1); P_hat = C / C.sum(-1, keepdims=True)
Q, n = np.zeros((S, A)), np.zeros((S, A))
for i, j, k in zip(s, a, s2): n[i, j] += 1; Q[i, j] += n[i, j] ** -0.6 * (R[i, j] + g * Q[k].max() - Q[i, j])
err = lambda X, R: round(float(np.abs(X - solve(P, R)).max()), 2)
print(err(solve(P_hat, R), R), err(Q, R), err(solve(P_hat, 1 - R), 1 - R))  # 0.09 1.82 0.1
```

**Gotchas & Edge Cases:**

- **Same 3,000 transitions, very different error:** solving the fitted model gives a maximum $Q$ error of 0.09, while one pass of Q-learning leaves 1.82. The model propagates each observation to convergence; Q-learning uses it once. Replaying the buffer many times closes much of this gap, so compare at equal compute as well.
- **Reward changes are cheap for a model:** switching to the reward $1-R$ needs no new data (error 0.1). The model-free table must be relearned, because $Q$ entangles reward and dynamics.
- **Model error is amplified by $1/(1-\gamma)^2$:** at $\gamma=0.99$ a total-variation error of 0.01 allows a value gap up to $99R_{\max}$, almost the full value range. The bound is loose, but accuracy needs do grow quickly with the horizon.
- **Better likelihood is not better control:** the model spends capacity on every predictable detail, including ones irrelevant to reward. This objective mismatch means one-step validation loss can improve while planning gets worse.
- **Optimizers seek out model errors:** planning maximizes over the model, so it finds states where the model is wrong in a favorable way. Use uncertainty penalties, ensembles, or short horizons.
- **Asymptotic performance:** model bias can cap the final return below a model-free method. Hybrids that use the model for data and a model-free learner for the policy reduce that gap.
- **Sample efficiency is not wall-clock efficiency:** planning costs many model calls per action. With a fast simulator, PPO on thousands of parallel environments often finishes first.
- **Known versus learned models:** AlphaZero plans with the exact game rules and has no model bias; MuZero learns its model. Results from one do not transfer to claims about the other.
- **LLM RL is model-free for a reason:** the transition is deterministic (append a token), so nothing about dynamics needs learning. The uncertain part is the reward.

**See:** [Dynamic Programming and Policy Iteration](mdp_foundations.md#dynamic-programming-and-policy-iteration) · [SARSA and Q-Learning](value_based.md#sarsa-and-q-learning) · [JS Divergence, TV, and Wasserstein](../00_math/information_theory.md#js-divergence-tv-and-wasserstein) · **Learn more:** [Dyna paper](http://incompleteideas.net/papers/sutton-91b.pdf) · [MBPO paper](https://arxiv.org/abs/1906.08253)

---

### Dyna Architecture and Learned Dynamics Models

**What:** Dyna interleaves acting, model learning and planning: each real transition updates the value function and the model, then $n$ simulated transitions drawn from the model give extra value updates. Modern versions replace the table with an ensemble of probabilistic networks and feed the simulated data to an off-policy learner.

**Why/When:** Lets credit spread through the state space between real steps. Direct ancestor of MBPO; experience replay is the special case where the model is the stored data itself.

**Key eq:**

$$
Q(s,a)\leftarrow Q(s,a)+\eta\left[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\right]\quad\mathrm{on\ 1\ real\ and}\ n\ \mathrm{model\ transitions}
$$

$$
s_{t+1}=s_t+\Delta,\quad \Delta\sim\mathcal{N}(\mu_{\theta_b}(s_t,a_t),\Sigma_{\theta_b}(s_t,a_t)),\qquad \mathcal{L}_b=\tfrac12\left\Vert\Sigma_{\theta_b}^{-1/2}(\Delta-\mu_{\theta_b})\right\Vert^2+\tfrac12\log\det\Sigma_{\theta_b}
$$

**Example:**

```python
import random
def dyna(n_plan, L=30, g=0.95, lr=0.5):  # corridor 0..L, reward 1 on reaching L, epsilon = 0.1
    rng, Q, model, steps = random.Random(0), {(s, a): 0.0 for s in range(L + 1) for a in (-1, 1)}, {}, []
    def update(s, a, r, s2): Q[s, a] += lr * (r + g * (s2 != L) * max(Q[s2, -1], Q[s2, 1]) - Q[s, a])
    for _ in range(10):
        s = 0; steps.append(0)
        while s != L:
            a = rng.choice((-1, 1)) if rng.random() < 0.1 or Q[s, -1] == Q[s, 1] else (1 if Q[s, 1] > Q[s, -1] else -1)
            s2 = max(0, s + a); model[s, a] = (float(s2 == L), s2); update(s, a, *model[s, a]); s = s2; steps[-1] += 1
            for (x, b), (r, y) in rng.choices(list(model.items()), k=n_plan): update(x, b, r, y)
    return steps[:4], sum(steps[1:])  # first episodes, then the total for episodes 2-10
print({n: dyna(n) for n in (0, 5, 50)})  # {0: ([2017, 567, 456, 409], 6366), 5: ([1606, 312, 41, 32], 599), 50: ([670, 56, 32, 34], 316)}
```

**Gotchas & Edge Cases:**

- **Planning buys real steps:** on the 30-step corridor, episodes 2–10 take 6366 real steps without planning, 599 with 5 planning updates per step and 316 with 50. Going from 5 to 50 costs ten times the compute for about 1.9 times fewer steps.
- **Planning cannot help before the first reward:** until the goal is reached every simulated target is 0. The spread in first-episode length (2017, 1606, 670) is random-walk luck, not learning, so judge from episode two onward or average over seeds.
- **Storing the last outcome assumes determinism:** `model[s, a] = (r, s2)` keeps one sample. In a stochastic environment store counts or a distribution, otherwise planning treats the latest outcome as certain.
- **Stale models block improvement:** if the world changes for the better, a model that predicts the old world never proposes the new path. Dyna-Q+ adds a bonus $\kappa\sqrt{n_{\mathrm{elapsed}}}$ for pairs not tried recently.
- **Query only visited pairs, or know the uncertainty:** a table returns nothing for unseen pairs; a network always returns something. Penalize or cut off rollouts where ensemble members disagree.
- **Predict the change, not the next state:** consecutive states are nearly equal, so a network predicting $s_{t+1}$ reaches tiny loss by copying. Predict $\Delta$, normalize inputs and targets, and wrap angles as $(\sin,\cos)$.
- **Two uncertainties, two tools:** a Gaussian output head captures noise in the environment (aleatoric); disagreement across bootstrapped members captures lack of data (epistemic). A single probabilistic network cannot report the second. PETS found 5 members sufficient.
- **Bound the predicted variance:** out of distribution the log-variance head can collapse toward $-\infty$ or explode, which wrecks the likelihood. Use soft minimum and maximum bounds on it.
- **Model the termination too:** simulated rollouts that never terminate bootstrap from impossible states such as a fallen robot. Use the known termination function or learn a classifier.
- **Uniform planning wastes updates:** most sampled pairs have zero TD error. Prioritized sweeping updates predecessors of states whose value just changed.

**See:** [Deep Q-Networks and Replay Buffers](value_based.md#deep-q-networks-and-replay-buffers) · [Temporal Difference Learning and Bootstrapping](value_based.md#temporal-difference-learning-and-bootstrapping) · [Intrinsic Motivation and Curiosity Bonuses](exploration_rewards.md#intrinsic-motivation-and-curiosity-bonuses) · **Learn more:** [Dyna paper](http://incompleteideas.net/papers/sutton-91b.pdf) · [PETS paper](https://arxiv.org/abs/1805.12114)

---

### Compounding Model Error and Short-Horizon Rollouts

**What:** A learned model fed its own predictions drifts away from reality: each step adds error and propagates the earlier ones through the dynamics. How fast depends on the Lipschitz constant $L$ of the dynamics. MBPO limits the damage by branching short $k$-step rollouts from real replay states instead of simulating whole episodes.

**Why/When:** Decides the rollout length in any Dyna-style method, world model or learned simulator. The same mechanism causes drift in autoregressive video and trajectory prediction.

**Key eq:** ($\epsilon_\pi$: max TV shift between current and data-collecting policy; $\epsilon_{m'}$: model TV error under the current policy)

$$
\Vert\hat s_H-s_H\Vert\le\epsilon_m\sum_{i=0}^{H-1}L^i=\epsilon_m \frac{L^H-1}{L-1}\ \ (L\ne 1),\qquad \epsilon_m H\ \ (L=1)
$$

$$
J(\pi)\ge J_{\mathrm{branch}}(\pi)-2r_{\max}\left[\frac{\gamma^{k+1}\epsilon_\pi}{(1-\gamma)^2}+\frac{\gamma^k\epsilon_\pi}{1-\gamma}+\frac{k \epsilon_{m'}}{1-\gamma}\right]
$$

**Example:**

```python
eps = 0.01  # one-step model error; true dynamics s' = L * s, model s' = L * s + eps
def gap(L, H):
    s = m = 1.0
    for _ in range(H): s, m = L * s, L * m + eps
    return f"{m - s:.2g}"
print({L: [gap(L, H) for H in (5, 50)] for L in (0.9, 1.0, 1.1)})  # {0.9: ['0.041', '0.099'], 1.0: ['0.05', '0.5'], 1.1: ['0.061', '12']}
g, e_pi = 0.99, 0.1  # MBPO branched-rollout penalty over 2 * r_max; e_m = model error under the current policy
pen = lambda k, e_m: g ** (k + 1) * e_pi / (1 - g) ** 2 + g**k * e_pi / (1 - g) + k * e_m / (1 - g)
print([min(range(1000), key=lambda k: pen(k, e_m)) for e_m in (0.02, 0.05, 0.2)])  # [161, 69, 0]
```

**Gotchas & Edge Cases:**

- **Exponential growth needs $L\gt 1$:** with a one-step error of 0.01, 50 steps give 0.099 for contracting dynamics ($L=0.9$, capped at $\epsilon_m/(1-L)=0.1$), 0.5 for $L=1$, and 12 for $L=1.1$. "Errors compound exponentially" holds for unstable or contact-rich systems, not for all.
- **One-step loss hides the problem:** all three systems have identical one-step error. Validate with open-loop $H$-step prediction from held-out real states, at the horizon you will plan with.
- **Branch from real states:** starting every rollout at $s_0$ forces long horizons to reach late states. Starting from replay states covers them with $k$ of 1–5 and resets the error each time.
- **Best $k$ depends on model error:** minimizing the bound gives $k=161$ for error 0.02, 69 for 0.05 and 0 for 0.2. The bound is very loose, so use the trend, not the numbers; MBPO found $k=1$ hard to beat and grew $k$ to 15–25 on some tasks.
- **$\epsilon_{m'}$ is the error under the current policy:** it rises as the policy leaves the data-collecting one. Retrain the model often, and do not reuse a validation score from old data.
- **Policies exploit the model:** if return under the model climbs while real return stalls, the policy has found a modeling bug. Track both and shorten $k$ when they separate.
- **How you sample the ensemble matters:** a new random member each step prevents a rollout from exploiting one member's error; fixing the member for a whole rollout keeps epistemic and aleatoric spread separable. Averaging the members' means discards both.
- **Bootstrap at the end of the branch:** a $k$-step rollout is a truncation, not a termination. Use $V(\hat s_k)$ rather than 0.
- **Mix in real data:** training only on model samples lets their bias dominate. Keep a fraction of real transitions in every batch and tune it like a hyperparameter.
- **Multi-step training is not a free fix:** backpropagating through long unrolls improves long-horizon accuracy but brings exploding gradients when $L\gt 1$, the same issue as BPTT.

**See:** [Vanilla RNN and BPTT](../02_deep_learning/rnn_lstm.md#vanilla-rnn-and-bptt) · [Taylor Expansion and Lipschitz Smoothness](../00_math/calculus_autodiff.md#taylor-expansion-and-lipschitz-smoothness) · [Behavior Cloning and Covariate Shift](imitation_offline.md#behavior-cloning-and-covariate-shift) · **Learn more:** [MBPO paper](https://arxiv.org/abs/1906.08253) · [PETS paper](https://arxiv.org/abs/1805.12114)

---

### MPC and Cross-Entropy Method Planning

**What:** Model predictive control optimizes an action sequence over a finite horizon under the model, executes only the first action, observes the real next state and replans. The cross-entropy method (CEM) is a common gradient-free optimizer for it: sample action sequences from a Gaussian, keep the best few, refit the Gaussian to them, and repeat.

**Why/When:** Robotics and control with learned or analytic models, especially with constraints or changing goals. PETS and PlaNet both plan with CEM and train no policy network.

**Key eq:**

$$
a^{\ast}_{t:t+H-1}=\arg\max_{a_{t:t+H-1}}\ \mathbb{E}_{\hat P}\left[\sum_{k=0}^{H-1}\gamma^k r(\hat s_{t+k},a_{t+k})+\gamma^H V(\hat s_{t+H})\right],\qquad \mathrm{execute}\ a^{\ast}_t\ \mathrm{only}
$$

$$
A^{(j)}\sim\mathcal{N}(\mu_i,\mathrm{diag}(\sigma_i^2)),\qquad \mu_{i+1},\sigma_{i+1}=\mathrm{mean},\mathrm{std}\left\lbrace A^{(j)} : j\in\mathrm{elites}\right\rbrace
$$

**Example:**

```python
import numpy as np
def cem(x, v, mu, rng, sd=1.0, n=300, elite=30):  # double integrator, dt = 0.1, |u| <= 1, U is [n, H]
    for _ in range(5):
        U = np.clip(rng.normal(mu, sd, (n, len(mu))), -1, 1); V = v + 0.1 * U.cumsum(1); X = x + 0.1 * V.cumsum(1)
        E = U[np.argsort((X**2 + 0.1 * V**2).sum(1))[:elite]]; mu, sd = E.mean(0), E.std(0) + 0.05  # std floor
    return mu
def run(replan, x=1.0, v=0.0, mu=np.zeros(40)):
    rng = np.random.default_rng(0)
    for t in range(40):  # the real system has a wind of +0.3 that the model does not know about
        mu = cem(x, v, mu, rng) if replan or t == 0 else mu; v += 0.1 * (mu[0] + 0.3); x += 0.1 * v; mu = np.append(mu[1:], 0.0)
    return round(float(x), 2)
print(run(False), run(True))  # 2.44 0.1
```

**Gotchas & Edge Cases:**

- **Replanning is the feedback:** with an unmodeled wind, executing the first plan blindly ends at 2.44, farther out than the start at 1.0. Replanning every step with the same wrong model ends at 0.1. A constant offset remains, because the model still does not know about the wind; estimate the disturbance to remove it.
- **Variance collapse:** with few elites the standard deviation shrinks to zero within a few iterations and the search freezes on an early guess. Add a floor (0.05 above), smooth the updates, or use more elites.
- **Short horizons are myopic:** a plan of $H$ steps ignores everything after it and may drive toward a cliff at step $H+1$. Add a terminal value $V(\hat s_{t+H})$ or lengthen $H$, and remember that longer $H$ means more model error.
- **Warm-start by shifting:** reuse the previous solution moved one step forward and pad the end. Restarting from zero wastes iterations and makes the actions jitter between equally good plans.
- **Clipping distorts the distribution:** clipped samples pile up at the bounds and the refit standard deviation shrinks. Truncated sampling is cleaner; at minimum, fit to the actions that were actually simulated.
- **CEM scales badly with dimension:** the search space is $H\times d_a$. Tens of dimensions are fine, hundreds are not. Correlated noise, action repeat or a learned proposal policy helps.
- **A Gaussian averages two good routes:** elites passing left and right of an obstacle give a mean straight through it. Execute the best sample instead of the mean, or use a mixture.
- **Average over model uncertainty:** scoring each sequence on one sampled rollout rewards lucky noise. Use several particles per sequence, all candidates sharing the same noise.
- **Latency is part of the problem:** PlaNet uses 1000 candidates, 10 iterations and horizon 12, or 120,000 latent model steps per action. If planning takes longer than the control period, the first action is already stale.
- **Name collision:** this cross-entropy method is an optimizer from rare-event simulation. It is related to the [cross-entropy loss](../00_math/information_theory.md#cross-entropy) only through the KL projection used in the refit.

**See:** [Lagrange Multipliers and KKT](../00_math/calculus_autodiff.md#lagrange-multipliers-and-kkt) · [Compounding Model Error and Short-Horizon Rollouts](#compounding-model-error-and-short-horizon-rollouts) · [Latent Dynamics Planning and World-Model Link](#latent-dynamics-planning-and-world-model-link) · **Learn more:** [PETS paper](https://arxiv.org/abs/1805.12114) · [Cross-entropy method](https://en.wikipedia.org/wiki/Cross-entropy_method)

---

### Monte Carlo Tree Search and MuZero

**What:** MCTS builds a search tree by repeated simulation: select actions by an upper-confidence rule, expand a leaf, evaluate it, back the value up. AlphaZero uses a network for priors and leaf values and searches with the true rules. MuZero searches in a learned latent model trained only to predict reward, value and policy.

**Why/When:** Discrete actions with room for lookahead: board games, Atari, combinatorial search. The root visit counts also act as an improved policy target for training the network.

**Key eq:**

$$
a=\arg\max_a\ Q(s,a)+P(a\mid s) \frac{\sqrt{\sum_b N(s,b)}}{1+N(s,a)}\left(c_1+\log\frac{\sum_b N(s,b)+c_2+1}{c_2}\right),\qquad \pi_{\mathrm{MCTS}}(a)\propto N(s_0,a)^{1/T}
$$

$$
z_0=h_\theta(o_{\le t}),\quad (r_k,z_k)=g_\theta(z_{k-1},a_{t+k-1}),\quad (p_k,v_k)=f_\theta(z_k),\qquad \mathcal{L}=\sum_{k=0}^{K}\left(\ell^v_k+\ell^p_k\right)+\sum_{k=1}^{K}\ell^r_k+c\Vert\theta\Vert^2
$$

**Example:**

```python
import numpy as np
prior, q_true, c = np.array([0.7, 0.2, 0.1]), np.array([0.2, 0.5, 0.4]), 1.25
N, W = np.zeros(3), np.zeros(3); snap = []
for i in range(800):  # PUCT at the root; unvisited children start at Q = 0
    Q = W / np.maximum(N, 1); a = int(np.argmax(Q + c * prior * np.sqrt(N.sum()) / (1 + N)))
    N[a] += 1; W[a] += q_true[a]  # leaf value backed up along the path
    if i + 1 in (10, 50, 800): snap.append(N.astype(int).tolist())
print(snap)  # [[5, 5, 0], [16, 29, 5], [79, 689, 32]]
print([((N ** (1 / T)) / (N ** (1 / T)).sum()).round(3).tolist() for T in (1.0, 0.25)])  # [[0.099, 0.861, 0.04], [0.0, 1.0, 0.0]]
h = lambda x: np.sign(x) * (np.sqrt(abs(x) + 1) - 1) + 0.001 * x  # MuZero value scaling
print([round(float(h(x)), 2) for x in (1, 100, 10_000)])  # [0.42, 9.15, 109.0]
```

**Gotchas & Edge Cases:**

- **A strong prior needs simulations to overturn:** the prior puts 0.7 on an arm worth 0.2. After 10 simulations the visits are tied at `[5, 5, 0]`; after 800 the best arm has 689. With very small budgets the search mostly returns the network's own opinion.
- **Act on visit counts, not on the highest $Q$:** a child visited once can have a lucky value. Counts are robust because the selection rule keeps sending simulations to actions that hold up.
- **PUCT is not UCT:** UCT uses $c\sqrt{\log N_{\mathrm{parent}}/N_a}$ with no prior and must try every child once. PUCT weights exploration by the prior, so an action with prior 0 is never searched; add Dirichlet noise at the root during self-play.
- **Flip the sign in two-player games:** the value is from the perspective of the player to move, so it alternates during backup. Missing the flip makes the agent help its opponent.
- **Normalize $Q$ when rewards are unbounded:** the exploration term assumes $Q\in[0,1]$. MuZero rescales by the minimum and maximum seen in the tree; raw Atari scores would otherwise drown the prior.
- **Value scaling:** $h(x)=\mathrm{sign}(x)(\sqrt{\lvert x\rvert+1}-1)+0.001x$ maps 10,000 to 109.0. The linear term belongs outside the sign factor to keep $h$ odd and invertible; the MuZero appendix prints it inside. Apply the inverse to network outputs before using them in backups.
- **Latent states need not decode to anything:** MuZero has no reconstruction loss, so $z_k$ matches the real state only in what it predicts for reward, value and policy. Do not reuse it for a new reward function.
- **Learned models limit search depth:** training unrolls only $K=5$ steps. In Atari, returns stop improving at about 100 simulations per move, while in Go larger budgets keep helping.
- **Illegal moves and terminals:** MuZero masks legal actions only at the root; inside the tree the network simply learns not to *predict* actions absent from its trajectories (with $r_k$ predicting $r_{t+k-1}$). Terminal states are trained as absorbing states, so "no special treatment" applies only inside search.
- **Temperature applies to counts:** $T=1$ gives `[0.099, 0.861, 0.04]` and $T=0.25$ is almost greedy. Train the policy on the $T=1$ distribution or you teach false certainty.
- **Stochastic or partly observed worlds break the basic form:** a deterministic latent model plans for an average or lucky outcome. Chance nodes or belief states are needed for dice and hidden cards.

**See:** [Epsilon-Greedy, UCB, and Thompson Sampling](exploration_rewards.md#epsilon-greedy-ucb-and-thompson-sampling) · [Dynamic Programming and Policy Iteration](mdp_foundations.md#dynamic-programming-and-policy-iteration) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · **Learn more:** [MuZero paper](https://arxiv.org/abs/1911.08265) · [AlphaZero paper](https://arxiv.org/abs/1712.01815) · [Monte Carlo tree search](https://en.wikipedia.org/wiki/Monte_Carlo_tree_search)

---

### Latent Dynamics Planning and World-Model Link

**What:** For images, predicting future pixels is expensive and mostly irrelevant to control. Latent planning encodes observations into a compact state $z$, learns dynamics, reward and often value there, and plans entirely in that space. What the latent is trained to predict, whether pixels, reward or its own future, decides which information survives.

**Why/When:** Visual control and robotics. PlaNet runs CEM in a recurrent latent model; Dreamer instead trains an actor on imagined latent rollouts. RSSM details live in [Recurrent State-Space Models and Stochastic Latents](../16_world_models/latent_world_models.md#recurrent-state-space-models-and-stochastic-latents).

**Key eq:**

$$
z_t=e_\phi(o_{\le t},a_{\lt t}),\qquad \hat z_{t+1}\sim p_\theta(\cdot\mid \hat z_t,a_t),\qquad \hat r_t=r_\theta(\hat z_t,a_t)
$$

$$
a^{\ast}_{t:t+H-1}=\arg\max_{a_{t:t+H-1}}\ \mathbb{E}\left[\sum_{k=0}^{H-1}\gamma^k\hat r_{t+k}+\gamma^H V_\theta(\hat z_{t+H})\right],\qquad \hat z_t=z_t
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); n = 5000; z = rng.normal(size=n)  # z: the only reward-relevant state
mix = np.linalg.qr(rng.normal(size=(3, 3)))[0]  # observations rotate z together with loud distractors
X = np.column_stack([z, 10 * rng.normal(size=(n, 2))]) @ mix; r = 2 * z
def r2(f):  # variance of the reward explained by a linear readout of latent f
    return round(float(1 - np.var(r - f @ np.linalg.lstsq(f, r, rcond=None)[0]) / np.var(r)), 3)
_, S, Vt = np.linalg.svd(X, full_matrices=False); print((S**2 / (S**2).sum()).round(3).tolist())  # [0.503, 0.492, 0.005]
w = np.linalg.lstsq(X, r, rcond=None)[0]  # latent trained to predict reward instead of pixels
print(r2(X @ Vt[:2].T), r2((X @ w)[:, None]))  # 0.001 1.0
```

**Gotchas & Edge Cases:**

- **Reconstruction keeps what is loud, not what matters:** the best two-dimensional linear reconstruction captures 99.5% of the pixel variance yet explains 0.001 of the reward, because the relevant factor holds only 0.5% of the variance. A one-dimensional reward-predictive latent explains all of it.
- **Reward-only latents forget the rest:** they are efficient for one task but discard everything needed for a new reward, and they learn slowly when rewards are sparse. Reconstruction or contrastive terms provide signal before the first reward.
- **Latent-consistency losses can collapse:** if the encoder is trained only to match its own predicted next latent, a constant $z$ gives zero loss. Stop gradients on the target, use an EMA target encoder, and keep reward or value heads attached.
- **Encoded and imagined latents differ:** training feeds the model latents inferred from observations, while planning feeds it its own predictions. Good one-step decoding does not show that open-loop rollouts are usable; check decoded or reward predictions after $H$ steps without observations.
- **One frame is not a state:** velocity and occluded objects need memory. Use a recurrent or history-conditioned encoder, and reset its hidden state at episode boundaries.
- **Compounding error does not disappear in latent space:** it is only cheaper to roll out and harder to see. The horizon limits from [Compounding Model Error and Short-Horizon Rollouts](#compounding-model-error-and-short-horizon-rollouts) still apply.
- **Planners leave the latent manifold:** optimized action sequences reach codes the encoder never produces, where predicted reward is arbitrary. Penalize ensemble disagreement or stay close to a learned proposal policy.
- **Latent distances have no unit:** Euclidean distance in $z$ is not distance in the world, so a goal-reaching cost $\Vert z-z_g\Vert$ can prefer states that merely look alike. Learn the cost or train the latent metric.
- **Keep the two uses apart:** planning online (PlaNet, MuZero) costs compute at every action; learning a policy in imagination (Dreamer) costs it at training time and acts in one forward pass. Latency budgets usually decide.
- **Pretty videos are not evidence:** high-quality decoded frames say little about control. Evaluate by return, or by reward and value error at the planning horizon. Generative video models are covered in [Physical Plausibility vs Visual Fidelity in Video Models](../16_world_models/video_world_models.md#physical-plausibility-vs-visual-fidelity-in-video-models).

**See:** [SVD and Low-Rank Approximation](../00_math/linear_algebra.md#svd-and-low-rank-approximation) · [PCA](../01_classic_ml/dim_reduction.md#pca) · [MPC and Cross-Entropy Method Planning](#mpc-and-cross-entropy-method-planning) · [Monte Carlo Tree Search and MuZero](#monte-carlo-tree-search-and-muzero) · **Learn more:** [PlaNet paper](https://arxiv.org/abs/1811.04551) · [MuZero paper](https://arxiv.org/abs/1911.08265)
