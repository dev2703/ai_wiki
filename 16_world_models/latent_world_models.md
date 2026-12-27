# Latent World Models
> Scope: recurrent state-space models, Dreamer imagination training, TD-MPC latent planning, discrete-token transformers, latent collapse and reconstruction tradeoffs · **Related:** [README.md](README.md) · [video_world_models.md](video_world_models.md) · [jepa_predictive.md](jepa_predictive.md) · [world_models_for_robotics.md](world_models_for_robotics.md) · [model_based_rl.md](../06_rl/model_based_rl.md) · **Source:** original papers

### Recurrent State-Space Models and Stochastic Latents

**What:** A recurrent state-space model (RSSM) splits its state into a deterministic memory $h_t$, updated by a GRU, and a stochastic part $z_t$. A prior predicts $z_t$ from memory alone, while a posterior also sees the current observation. Training pulls the two together, so the model can keep rolling forward when observations stop.

**Why/When:** The world model inside PlaNet and Dreamer V1 to V3. It suits partial observability, futures that branch, and agents that need thousands of fast rollouts without decoding images.

**Key eq:** Action $a_t$, observation $x_t$, reward $r_t$, continue flag $c_t$, stop-gradient $\mathrm{sg}$. The loss is the DreamerV3 form with $\beta_{\mathrm{dyn}} = 1$ and $\beta_{\mathrm{rep}} = 0.1$, clipped at 1 nat (free bits):

$$
h_t = \mathrm{GRU}(h_{t-1}, z_{t-1}, a_{t-1}), \qquad \mathrm{posterior}\ q_\phi(z_t \mid h_t, x_t), \qquad \mathrm{prior}\ p_\phi(z_t \mid h_t)
$$

$$
\mathcal{L}_t = -\log p_\phi(x_t, r_t, c_t \mid h_t, z_t) + \beta_{\mathrm{dyn}} \max\left(1, D_{\mathrm{KL}}(\mathrm{sg}(q_\phi) \Vert p_\phi)\right) + \beta_{\mathrm{rep}} \max\left(1, D_{\mathrm{KL}}(q_\phi \Vert \mathrm{sg}(p_\phi))\right)
$$

**Example:**

```python
import torch
from torch.distributions import Categorical, kl_divergence
q0, p0, sg = torch.tensor([3.0, 0, 0, 0]), torch.tensor([0.0, 0, 0, 2.0]), torch.Tensor.detach  # posterior and prior logits
KL = lambda q, p: kl_divergence(Categorical(logits=q), Categorical(logits=p))
losses = {"plain": KL, "V2": lambda q, p: 0.8 * KL(sg(q), p) + 0.2 * KL(q, sg(p)),  # DreamerV2: KL balancing, no free bits
          "V3": lambda q, p: KL(sg(q), p).clamp(min=1) + 0.1 * KL(q, sg(p)).clamp(min=1)}  # DreamerV3: free bits on both terms
def report(f, scale):  # loss value, gradient norm on the prior, gradient norm on the posterior
    q, p = (scale * q0).requires_grad_(), (scale * p0).requires_grad_(); L = f(q, p); gq, gp = torch.autograd.grad(L, (q, p))
    return [round(v.item(), 2) for v in (L, gp.norm(), gq.norm())]
print({k: report(f, 1.0) for k, f in losses.items()})  # {'plain': [1.73, 1.02, 0.48], 'V2': [1.73, 0.82, 0.1], 'V3': [1.9, 1.02, 0.05]}
print({k: report(f, 0.5) for k, f in losses.items()})  # {'plain': [0.5, 0.55, 0.52], 'V2': [0.5, 0.44, 0.1], 'V3': [1.1, 0.0, 0.0]}
```

**Gotchas & Edge Cases:**

- **Balancing moves gradients, not the loss value:** plain KL and the DreamerV2 loss both read 1.73, yet the prior's gradient drops from 1.02 to 0.82 and the posterior's from 0.48 to 0.1. Swapped stop-gradients therefore go unnoticed in the loss curve, and they drag the posterior toward an untrained prior. The larger weight belongs to $D_{\mathrm{KL}}(\mathrm{sg}(q) \Vert p)$, which trains the prior.
- **Two recipes, do not merge them:** DreamerV2 uses weights 0.8 and 0.2 instead of free nats; it also scales the whole KL by 0.1 on Atari and 1.0 for continuous control. DreamerV3 uses 1 and 0.1 and clips each term at 1 nat; its first arXiv version had 0.5 for the dynamics term. Mixing constants gives a loss nobody has tested.
- **A KL that sits still can be healthy:** with half-size logits the true KL is 0.5, the V3 loss reads 1.1 and both gradients are 0. The clip hands capacity back to prediction once the KL is small enough. Log the KL before clipping.
- **Clip the whole state, not each variable:** the 1 nat limit applies to the KL summed over all 32 categorical variables. Clipping each one separately hands the posterior 32 free nats per step.
- **Overconfident categories make the KL spike:** when posterior and prior are sure of different classes, logits of 60 give a KL of 60 nats. Mixing 1% uniform probability into a 32-class output caps it at 7.98 nats per variable, which is why DreamerV3 does this.
- **A sampled class has no gradient:** Dreamer uses `sample + probs - probs.detach()`, which passes the one-hot sample forward and the gradient of the probabilities backward. The estimate is biased but has low variance.
- **Keep both paths:** PlaNet's agent did not learn at all without the stochastic part, and the deterministic path is what lets it remember over many steps.
- **The code is small:** 32 variables with 32 classes carry at most 160 bits per step, and everything new about a frame must pass through them. An uncompressed 64 by 64 RGB frame has 98,304 bits, so small objects compete with the background.
- **Sum the pixel loss, do not average it:** a Gaussian log-likelihood adds up 12,288 pixel values. Averaging instead makes the KL 12,288 times stronger relative to reconstruction, and the posterior stops using the image.
- **Stored states go stale:** DreamerV3 keeps latent states in the replay buffer to start training sequences, and overwrites them with fresh ones after each use. Without that refresh the memory $h_t$ comes from old weights.

**See:** [Latent Dynamics Planning and World-Model Link](../06_rl/model_based_rl.md#latent-dynamics-planning-and-world-model-link) · [Variational Autoencoders and the ELBO](../11_generative_models/autoencoders_vae.md#variational-autoencoders-and-the-elbo) · [Reparameterization Trick and Posterior Collapse](../11_generative_models/autoencoders_vae.md#reparameterization-trick-and-posterior-collapse) · [GRU](../02_deep_learning/rnn_lstm.md#gru) · [KL Divergence](../00_math/information_theory.md#kl-divergence) · **Learn more:** [PlaNet](https://arxiv.org/abs/1811.04551) · [DreamerV2](https://arxiv.org/abs/2010.02193) · [DreamerV3](https://arxiv.org/abs/2301.04104)

---

### Dreamer Imagination Rollouts and Actor-Critic Learning

**What:** Dreamer trains an actor and a critic purely on rollouts imagined by its world model. Each rollout starts from latent states of replayed experience and runs for about 15 steps with the prior, and the critic stands in for everything later. At run time the actor picks actions in one forward pass, without planning.

**Why/When:** Sample-efficient control from pixels when planning at every step is too slow. DreamerV3 handles more than 150 tasks with one set of hyperparameters.

**Key eq:** Imagined reward $r_t$, continue probability $c_t$, critic $v_t$, discount $\gamma$, mixing weight $\lambda$, entropy scale $\eta_{\mathrm{ent}}$. $S$ is a moving average of the 5th to 95th percentile range of the returns (DreamerV3 form):

$$
R_t^\lambda = r_t + \gamma c_t \left[(1 - \lambda) v_{t+1} + \lambda R_{t+1}^\lambda\right], \qquad R_H^\lambda = v_H
$$

$$
\mathcal{L}(\theta) = -\sum_t \left( \mathrm{sg}\left(\frac{R_t^\lambda - v_t}{\max(1, S)}\right) \log \pi_\theta(a_t \mid s_t) + \eta_{\mathrm{ent}} \mathcal{H}[\pi_\theta(\cdot \mid s_t)] \right)
$$

**Example:**

```python
import numpy as np
def lambda_return(r, v, g=0.997, lam=0.95):  # v has one more entry than r: the critic also values the last imagined state
    R = v[-1]
    for t in reversed(range(len(r))): R = r[t] + g * ((1 - lam) * v[t + 1] + lam * R)
    return round(float(R), 1)
H, true = 15, 1 / (1 - 0.997)  # reward 1 at every step, forever
print(round(true, 1), lambda_return(np.ones(H), np.full(H + 1, true)), lambda_return(np.ones(H), np.zeros(H + 1)))  # 333.3 333.3 10.5
symlog, symexp = lambda x: np.sign(x) * np.log1p(np.abs(x)), lambda x: np.sign(x) * np.expm1(np.abs(x))
B = symexp(np.linspace(-20, 20, 41)); y = np.array([0.0] * 9 + [1000.0])  # one episode in ten succeeds and returns 1,000
def two_hot(y): k = np.searchsorted(B, y, side="right"); w = (y - B[k - 1]) / (B[k] - B[k - 1]); return (1 - w) * np.eye(41)[k - 1] + w * np.eye(41)[k]
print(y.mean(), round(float(np.mean([two_hot(v) for v in y], 0) @ B), 1), round(float(symexp(symlog(y).mean())), 1))  # 100.0 100.0 1.0
```

**Gotchas & Edge Cases:**

- **The critic carries nearly all the value:** a constant reward of 1 is worth 333.3 at $\gamma = 0.997$. Fifteen imagined steps supply only 14.7 of that, about 4%, and with a zero critic the $\lambda$-return is 10.5. The critic learns from imagined rewards, so a biased reward head biases it too. DreamerV3 therefore also trains it on replayed trajectories with real rewards.
- **Squashed targets underrate rare rewards:** nine returns of 0 and one of 1,000 average 100. Two-hot targets over exponentially spaced bins recover 100.0, while squared error on symlog values settles at 1.0. That is why critic and reward head predict a distribution over bins.
- **Decode with raw bin values:** the expected value is the probability-weighted sum of the bins themselves. Averaging in symlog space and inverting afterwards turns a target of 100 into 88.5.
- **The order of summation matters:** the outer bins reach 485 million, so in 32-bit floats a uniform prediction summed left to right gives 1.0 instead of 0. Sum the positive and negative halves separately from small to large. DreamerV3 also initializes the output weights of both heads to zero.
- **Shrink large returns, never stretch small ones:** dividing by $\max(1, S)$ leaves tiny returns alone. Dividing by the standard deviation would blow noise of size 0.001 up to 1 under sparse rewards and drown the entropy bonus.
- **The actor gradient differs by version:** V1 backpropagates through the learned dynamics. V2 does so for continuous control but uses REINFORCE on Atari, and V3 uses REINFORCE for both (its first arXiv version still backpropagated for continuous actions). "Dreamer differentiates through its model" is not true in general.
- **Keep actor gradients out of the world model:** learning behavior must not update the dynamics or reward head. Otherwise the model learns to imagine easy rewards instead of real ones.
- **Predict when episodes end:** without the continue flag $c_t$ the agent keeps collecting imagined reward after it has fallen or died. Weight later steps by the product of the predicted flags.
- **Dreams start only where the agent has been:** rollouts branch from replayed states, so unvisited regions remain guesses. Keep adding fresh experience from the current policy; DreamerV3 mixes the newest trajectories into every batch.
- **Fix the horizon convention:** 15 imagined actions connect 16 states, and the last state has a value but no reward. DreamerV3's text says 16 and its table 15. An off-by-one error here silently drops the bootstrap.

**See:** [Compounding Model Error and Short-Horizon Rollouts](../06_rl/model_based_rl.md#compounding-model-error-and-short-horizon-rollouts) · [Generalized Advantage Estimation](../06_rl/policy_gradients.md#generalized-advantage-estimation) · [Policy Gradient Theorem and REINFORCE](../06_rl/policy_gradients.md#policy-gradient-theorem-and-reinforce) · [Dueling, Prioritized, and Distributional DQN](../06_rl/value_based.md#dueling-prioritized-and-distributional-dqn) · **Learn more:** [Dreamer](https://arxiv.org/abs/1912.01603) · [DreamerV2](https://arxiv.org/abs/2010.02193) · [DreamerV3](https://arxiv.org/abs/2301.04104)

---

### TD-MPC and Implicit Latent Dynamics Planning

**What:** TD-MPC plans in a latent space that is never decoded. An encoder, latent dynamics, reward, value and policy prior are trained together, so that predicted latents match the encoding of the next observation and predicted returns match too. At each step a short sampling-based search runs in that space, and a learned value covers everything after it.

**Why/When:** Continuous control where a decoder would waste capacity. TD-MPC2 used one set of hyperparameters on 104 tasks, and trained a single 317M-parameter agent on 80 tasks.

**Key eq:** Encoder $h$, dynamics $z_t' = d(z_t, a_t)$, EMA value $\bar Q$, policy prior $p$, per-step weight $\lambda_{\mathrm{c}}$, loss coefficients $c_z, c_r, c_q$, cross-entropy $\mathrm{CE}$. SimNorm applies a softmax with temperature $\tau_{\mathrm{s}}$ to each group of 8 latent entries:

$$
\mathcal{L} = \sum_{t=0}^{H} \lambda_{\mathrm{c}}^t \left( c_z \Vert z'_t - \mathrm{sg}(h(s'_t)) \Vert^2 + c_r \mathrm{CE}(\hat r_t, r_t) + c_q \mathrm{CE}(\hat q_t, q_t) \right), \qquad q_t = r_t + \gamma \bar Q(z'_t, p(z'_t))
$$

$$
\mathrm{SimNorm}(z) = [g_1, \ldots, g_{64}], \qquad g_i = \mathrm{softmax}(z^{(i)} / \tau_{\mathrm{s}}), \quad z^{(i)} \in \mathbb{R}^8
$$

**Example:**

```python
import torch
torch.manual_seed(0); torch.set_default_dtype(torch.float64); d, V = 512, 8
def simnorm(z): return z.view(*z.shape[:-1], d // V, V).softmax(-1).flatten(-2)  # softmax inside each group of 8
Q, start = torch.nn.init.orthogonal_(torch.empty(d, d)), torch.randn(1, d); probe = torch.linspace(-1, 1, d)
def unroll(norm, gain, steps=20):  # latent norm after 20 imagined steps, gradient norm of a linear probe at the first latent
    z0 = norm(start).requires_grad_(); z = z0
    for _ in range(steps): z = norm(gain * z @ Q)
    g, = torch.autograd.grad(z @ probe, z0); return [float(f"{v.item():.1g}") for v in (z.norm(), g.norm())]
print({g: unroll(lambda z: z, g) for g in (1.5, 10, 16)})  # {1.5: [70000.0, 40000.0], 10: [2e+21, 1e+21], 16: [3e+25, 2e+25]}
print({g: unroll(simnorm, g) for g in (1.5, 10, 16)})  # {1.5: [3.0, 2e-16], 10: [6.0, 5.0], 16: [7.0, 700.0]}
one_hot = simnorm(100 * start); print(round(one_hot.sum().item()), round(8**0.5, 2), round(one_hot.norm().item(), 2))  # 64 2.83 7.91
```

**Gotchas & Edge Cases:**

- **Free latents explode over an unroll:** a dynamics matrix that stretches by 1.5 per step grows the latent to 70,000 after 20 steps and its gradient to 40,000. With SimNorm the latent norm always stays between $\sqrt{8} = 2.83$ (uniform groups) and 8 (one-hot groups). The TD-MPC2 authors blame unconstrained latents for exploding gradients in the first version.
- **SimNorm bounds the latent, not the gradient:** with a stretch of 16 the gradient still reaches 700, and with 1.5 it vanishes to 2e-16. The Jacobian of a softmax has norm at most $1/2$, so the weights decide which way it goes. Keep unrolls short and clip gradients.
- **SimNorm is soft, not a discrete code:** there is no sampling and no straight-through estimator. The equation divides by the temperature, so small values push each group toward one-hot. The paper's appendix states the opposite limit, so follow the formula.
- **The latent target changed between versions:** TD-MPC encodes the next observation with a slow EMA encoder, TD-MPC2 with the current encoder behind a stop-gradient. Neither removes the constant solution; they only stop gradients from pulling the target toward the prediction.
- **Later steps barely count:** with $\lambda_{\mathrm{c}} = 0.5$ the losses at steps 0 to 3 weigh 1, 0.5, 0.25 and 0.125. This is close to one-step training, so measure multi-step error before planning farther than 3 steps.
- **The discount follows the episode length:** TD-MPC2 uses $\gamma = 0.95$ for 100-step episodes, 0.99 for 500 and 0.995 for 1,000. A copied $\gamma$ on a task of another length changes the problem. A 1,000-step DMControl episode with action repeat 2 counts as 500 and gets 0.99.
- **The value describes the policy prior, not the planner:** targets use $p(z'_t)$ because planning at every training state would be too slow. The planner picks better actions, so data and value come from two different policies, and some value error is built in.
- **Planning seeks out overestimated values:** the search maximizes $Q$ at the end of each plan. TD-MPC2 therefore trains five Q-functions and takes the smaller of two randomly chosen ones as the target.
- **Every action has a fixed price:** 512 candidates, 6 iterations and 3 steps make 9,216 latent steps, 13 times fewer than PlaNet's 120,000 but far more than one policy pass. Multiply by the control rate before choosing hardware.
- **There is no notion of failure:** the reported tasks have fixed length and no termination. On a robot that can fall, add a termination head, or the planner will plan straight through the fall.

**See:** [MPC and Cross-Entropy Method Planning](../06_rl/model_based_rl.md#mpc-and-cross-entropy-method-planning) · [Model-Predictive Planning in Learned World Models](world_models_for_robotics.md#model-predictive-planning-in-learned-world-models) · [Continuous Control with DDPG, TD3, and SAC](../06_rl/policy_gradients.md#continuous-control-with-ddpg-td3-and-sac) · [Double DQN and Overestimation Bias](../06_rl/value_based.md#double-dqn-and-overestimation-bias) · [Differentiable Physics Engines and Analytical Gradients](../18_physical_foundations/physics_based_ml.md#differentiable-physics-engines-and-analytical-gradients) · **Learn more:** [TD-MPC2](https://arxiv.org/abs/2310.16828) · [TD-MPC](https://arxiv.org/abs/2203.04955)

---

### Discrete Token World Models and Transformer Dynamics

**What:** A tokenizer compresses each frame into a short grid of discrete codes. A causal transformer then predicts the next frame's codes, the reward and the end of the episode from past codes and actions. The world model becomes a language model over a visual vocabulary.

**Why/When:** Useful when futures branch sharply and an explicit history helps; IRIS learned Atari games this way from about two hours of play. The price is many sequential decoding steps per imagined frame.

**Key eq:** Frame $t$ has tokens $z_t^1, \ldots, z_t^K$ from a codebook of size $V$. The context holds $L$ frames with one action token each, and a rollout has $H$ steps:

$$
p(z_{t+1} \mid z_{\le t}, a_{\le t}) = \prod_{k=1}^{K} p\left(z_{t+1}^k \mid z_{\le t}, a_{\le t}, z_{t+1}^{\lt k}\right)
$$

$$
\mathrm{context} = L(K + 1), \qquad \mathrm{decoder\ calls} = H K, \qquad \mathrm{bits\ per\ frame} = K \log_2 V
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0)
def balls(autoregressive, K=16, n=100_000):  # a ball reappears in one of K cells, all equally likely; one token per cell
    x = np.zeros((n, K), bool)
    for k in range(K):  # p(token k shows the ball), given the tokens already drawn or ignoring them
        p = (~x.any(1)) / (K - k) if autoregressive else 1 / K
        x[:, k] = rng.random(n) < p
    c = x.sum(1); return [round(float(v), 2) for v in ((c == 0).mean(), (c == 1).mean(), (c > 1).mean())]
print(balls(False), balls(True))  # [0.36, 0.38, 0.26] [0.0, 1.0, 0.0]
def budget(K, L=20, H=20, vocab=512):  # context tokens, sequential decoder calls per rollout, bits per frame
    return L * (K + 1), H * K, round(K * np.log2(vocab))
print(budget(16), budget(64))  # (340, 320, 144) (1300, 1280, 576)
```

**Gotchas & Edge Cases:**

- **Sampling a frame's tokens independently breaks objects:** if a ball is equally likely in each of 16 cells, independent draws give no ball in 36% of frames and several balls in 26%, although every token has the right probability. Conditioning each token on the earlier ones gives exactly one ball every time.
- **Sequential decoding is the bottleneck:** 16 tokens per frame cost 320 transformer calls for 20 imagined steps, and 64 tokens cost 1,280. An RSSM needs 20. Masked parallel decoding sits in between; Genie uses 25 refinement steps per frame.
- **The tokenizer decides what exists:** with 16 tokens IRIS often erased the player in Alien. Moving to 64 tokens raised scores by 36% on Alien, 121% on Asterix and 432% on BankHeist. Inspect reconstructions before blaming the transformer.
- **Context is a hard memory limit:** 20 frames of 17 tokens fill 340 positions, and anything older does not exist. A recurrent state forgets gradually, a window forgets all at once.
- **Cold sampling makes dreams too easy:** in the 2018 World Models paper, an agent trained in a dream at temperature 0.1 scored 2,086 there and 193 in the real game, below random play at 210, because dreamed monsters never fired. At 1.15 it scored 918 in the dream and 1,092 for real. Tune the temperature on real returns.
- **Per-token accuracy flatters the model:** if every token is right 99% of the time, a 16-token frame is fully right 85% of the time and a 20-step rollout 4%. Report rollout-level metrics.
- **Stagger the training:** IRIS starts the autoencoder after 5 epochs, the transformer after 25 and the policy after 50. Started together, the transformer would chase codes whose meaning still changes.
- **The policy inherits decoder errors:** IRIS shows its policy the decoded images. An object lost in decoding is lost for control, whatever the transformer predicted.
- **Check the action offset:** the sequence is frame, action, next frame. A shift by one can hide in the loss, because most tokens do not depend on the action, and the agent then controls with a delay it never notices.
- **Unused codes shrink the vocabulary:** if only 30 of 512 entries are in use, a frame carries 79 bits instead of 144. Track codebook usage during training.

**See:** [VQ-VAE and Discrete Codebook Collapse](../11_generative_models/autoencoders_vae.md#vq-vae-and-discrete-codebook-collapse) · [Causal and Padding Masks](../03_transformers/attention.md#causal-and-padding-masks) · [KV Cache Mechanics and Memory Sizing](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing) · [Action-Conditioned and Interactive Video World Models](video_world_models.md#action-conditioned-and-interactive-video-world-models) · **Learn more:** [IRIS](https://arxiv.org/abs/2209.00588) · [World Models (Ha and Schmidhuber)](https://arxiv.org/abs/1803.10122)

---

### Latent Representation Collapse and Reconstruction Tradeoffs

**What:** A latent trained only to predict its own future can satisfy the loss by becoming constant, so something must force it to keep information. Pixel reconstruction does that but weighs every pixel equally. Reconstruction-free models rely on prototypes, reward-based distances or a penalty on the shape of the latent distribution.

**Why/When:** Decides what a latent agent can see at all. It matters most when the important object is tiny, the background is busy, or a decoder is too expensive.

**Key eq:** LeWorldModel (LeWM) adds a normality penalty (SIGReg) to next-latent prediction. It projects the $N$ latents $z_n$ onto $M$ random unit directions $u_m$ and compares each characteristic function with the standard normal's $e^{-\omega^2/2}$, using a weight $w(\omega)$:

$$
\mathcal{L} = \Vert \hat z_{t+1} - z_{t+1} \Vert^2 + \frac{\lambda_{\mathrm{reg}}}{M} \sum_{m=1}^{M} \int w(\omega) \left\lvert \frac{1}{N} \sum_{n=1}^{N} e^{i \omega u_m^\top z_n} - e^{-\omega^2 / 2} \right\rvert^2 d\omega
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); n, d = 1024, 16; t = np.linspace(-4, 4, 17)
z0 = rng.normal(size=(n, d)); z1 = 0.9 * z0 + 0.19**0.5 * rng.normal(size=(n, d))  # healthy latents, unit variance, predictable
def sigreg(Z, M=256):  # Epps-Pulley distance from N(0, 1), averaged over M random unit directions
    U = rng.normal(size=(d, M)); P = Z @ (U / np.linalg.norm(U, axis=0))
    gap = np.abs(np.exp(1j * P[..., None] * t).mean(0) - np.exp(-t**2 / 2)) ** 2  # empirical vs Gaussian characteristic function
    return round(float((gap * np.exp(-t**2 / 2)).sum(-1).mean() * 0.5), 3)
def score(f): a, b = f(z0), f(z1); return float(f"{((b - 0.9 * a) ** 2).mean():.2g}"), sigreg(b)  # prediction loss, penalty
cases = (lambda z: z, lambda z: 0.01 * z, lambda z: np.repeat(z[:, :1], d, 1))  # healthy, shrunk, rank one
print([score(f) for f in cases])  # [(0.19, 0.001), (1.9e-05, 0.409), (0.19, 0.161)]
mse = 9 / 64**2  # erase a white 3 x 3 ball from a black 64 x 64 frame: share of pixels, MSE, equivalent error in gray levels
print(f"{mse:.2%}", round(mse, 4), round(255 * mse**0.5))  # 0.22% 0.0022 12
```

**Gotchas & Edge Cases:**

- **Shrinking is the easiest cheat:** scaling every latent by 0.01 cuts the prediction loss from 0.19 to 0.000019 without a better model. The normality penalty jumps from 0.001 to 0.409 and gives it away; it also catches the rank-one latent, at 0.161.
- **The penalty must outweigh what collapse saves:** with weight 0.1 the shrunk toy latent still has the lower total loss, 0.04 against 0.19, and break-even is near 0.47. The needed weight depends on the integration range and on whether the statistic is multiplied by the sample count, as in the classical test. Do not copy it between implementations.
- **Losing a tiny object costs almost nothing:** a white 3 by 3 ball on black covers 0.22% of a 64 by 64 frame. Erasing it adds an MSE of 0.0022, the same as an error of 12 gray levels out of 255 at every pixel. Raise the resolution, weight the region, or add a reward head.
- **A Gaussian latent is an assumption:** LeWM lost to PLDM and DINO-WM on its simplest task, Two-Room. The authors suspect that a world with so few degrees of freedom does not fit an isotropic Gaussian in a high-dimensional latent space.
- **The last normalization layer can block the penalty:** a LayerNorm output has a fixed length before its learned scale, 13.9 at 192 dimensions, and LeWM's authors found that this keeps the penalty from working. They add a projection with batch normalization after the encoder.
- **Simpler training, narrower evidence:** LeWM drops the EMA encoder, stop-gradient and pretrained features, and plans up to 48 times faster than DINO-WM because one token represents each frame. It was also slightly behind DINO-WM on the visually richer OGBench-Cube task.
- **Reward-based distances collapse without reward:** DBC trains latent distances to equal the reward difference plus the discounted distance between next-state distributions. As long as every observed reward is zero, one constant latent solves this perfectly.
- **Prototypes trade detail for robustness:** DreamerPro predicts which learned cluster an observation belongs to instead of its pixels, so a moving background costs less capacity. With few prototypes, fine position differences get little training signal.
- **A decoder is no guarantee either:** a strong decoder with access to memory $h_t$ can rebuild frames while ignoring $z_t$. That is posterior collapse, the opposite route to the same empty latent.
- **Test what the latent ignores:** LeWM's prediction error jumps significantly when an object teleports but not when its color changes. That is fine for pushing and fatal for sorting by color. Probe every variable the task needs.

**See:** [Joint-Embedding Predictive Architecture Foundations](jepa_predictive.md#joint-embedding-predictive-architecture-foundations) · [JEPA vs Generative Reconstruction World Models](jepa_predictive.md#jepa-vs-generative-reconstruction-world-models) · [Representation Collapse, Linear Probing, and kNN Eval](../12_computer_vision/self_supervised.md#representation-collapse-linear-probing-and-knn-eval) · [Reparameterization Trick and Posterior Collapse](../11_generative_models/autoencoders_vae.md#reparameterization-trick-and-posterior-collapse) · **Learn more:** [LeWorldModel (LeWM)](https://arxiv.org/abs/2603.19312) · [DreamerPro](https://arxiv.org/abs/2110.14565) · [Deep Bisimulation for Control (DBC)](https://arxiv.org/abs/2006.10742)
