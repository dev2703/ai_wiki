# Policy Optimization for LLMs
> Scope: LLM-specific deltas on top of canonical PPO and GAE: KL estimators, GRPO, DAPO, Dr. GRPO, RLOO, REINFORCE++, GSPO/CISPO ratios, optimizer settings and diagnostics · **Related:** [policy_gradients.md](../06_rl/policy_gradients.md) · [rlhf_pipeline.md](rlhf_pipeline.md) · [reward_models.md](reward_models.md) · [rl_training_systems.md](rl_training_systems.md) · **Source:** HG Ch. 5, 7 and §12.15 + post-training literature

### Token-Level LLM PPO and KL Penalty Variants

**What:** LLM PPO is ordinary clipped PPO with tokens as actions, plus a penalty for drifting from a frozen reference model. The KL is estimated from sampled tokens, and the choice of estimator ($k_1$, $k_2$, $k_3$) and of its location (inside the reward or inside the loss) changes the variance and even the KL direction being optimized.

**Why/When:** RLHF with a learned reward model, and every GRPO-style loss with a non-zero KL coefficient. The base algorithms live in [TRPO and Proximal Policy Optimization](../06_rl/policy_gradients.md#trpo-and-proximal-policy-optimization) and [Generalized Advantage Estimation](../06_rl/policy_gradients.md#generalized-advantage-estimation).

**Key eq:** PPO ratio $\rho_t = \pi_\theta / \pi_{\theta_{\mathrm{old}}}$, reference ratio $r = \pi_{\mathrm{ref}} / \pi_\theta$ on the sampled token (two different quantities), RM score $R_{\mathrm{RM}}$ on the last token $T$:

$$
\tilde r_t = \mathbf{1}[t = T] R_{\mathrm{RM}} - \beta_{\mathrm{KL}} \log \frac{\pi_\theta(y_t \mid s_t)}{\pi_{\mathrm{ref}}(y_t \mid s_t)}, \qquad L_t = \min(\rho_t A_t, \mathrm{clip}(\rho_t, 1 - \epsilon_{\mathrm{clip}}, 1 + \epsilon_{\mathrm{clip}}) A_t)
$$

$$
k_1 = -\log r, \quad k_2 = \frac{1}{2} (\log r)^2, \quad k_3 = r - \log r - 1 \ge 0, \qquad \mathbb{E}_{\pi_\theta}[k_1] = \mathbb{E}_{\pi_\theta}[k_3] = D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\mathrm{ref}})
$$

$$
\mathbb{E}_{\pi_\theta}[\nabla k_1] = 0, \qquad \mathbb{E}_{\pi_\theta}[\nabla k_2] = \nabla D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\mathrm{ref}}), \qquad \mathbb{E}_{\pi_\theta}[\nabla k_3] = \nabla D_{\mathrm{KL}}(\pi_{\mathrm{ref}} \Vert \pi_\theta)
$$

**Example:** Each row is (mean, std, gradient) for $k_1, k_2, k_3$; the last two lines are the exact gradients of $D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\mathrm{ref}})$ and $D_{\mathrm{KL}}(\pi_{\mathrm{ref}} \Vert \pi_\theta)$.

```python
import torch
ref = torch.tensor([0.6, 0.3, 0.1]).log(); z = torch.tensor([0.0, 0.5, 1.0], requires_grad=True)
lp = z.log_softmax(-1); pi = lp.detach().exp()       # pi: fixed weights of sampled tokens
lr = ref - lp; k1, k2, k3 = -lr, 0.5 * lr**2, lr.exp() - lr - 1   # log r, r = pi_ref / pi_theta
grad = lambda loss: [round(g, 3) for g in torch.autograd.grad(loss, z, retain_graph=True)[0].tolist()]
def row(k): m = (pi * k).sum(); return round(m.item(), 3), round((pi * (k - m)**2).sum().sqrt().item(), 3), grad(m)
print(row(k1))  # (0.611, 1.102, [0.0, 0.0, 0.0])
print(row(k2))  # (0.794, 0.578, [-0.332, -0.18, 0.512])
print(row(k3))  # (0.611, 0.416, [-0.414, 0.007, 0.406])
print(grad((lp.exp() * (lp - ref)).sum()))  # [-0.332, -0.18, 0.512]
print(grad((ref.exp() * (ref - lp)).sum()))  # [-0.414, 0.007, 0.406]
```

**Gotchas & Edge Cases:**

- **Unbiased value, different gradient:** $k_3$ estimates $D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\mathrm{ref}})$ without bias (`0.611`, with std `0.416` vs `1.102` for $k_1$). Backpropagated on sampled tokens, though, it yields the gradient of the **opposite** direction, $D_{\mathrm{KL}}(\pi_{\mathrm{ref}} \Vert \pi_\theta)$.
- **$k_1$ as a loss does nothing:** its expected gradient is exactly zero, so it only adds noise. Use $k_1$ detached inside the reward, where the score function supplies the gradient.
- **$k_2$ is the mirror case:** biased as a value (`0.794` vs `0.611`) but its loss gradient matches the reverse KL exactly. REINFORCE++ with baseline uses it for that reason.
- **Multiplying $k_3$ by a differentiable ratio repairs it:** $\rho_t k_3$ recovers the reverse-KL gradient even where $\rho_t = 1$. TRL's GRPO exposes this as `use_bias_correction_kl`, on by default in the 2026-12 main branch.
- **Unbiased only under $\pi_\theta$ samples:** rollouts come from $\pi_{\theta_{\mathrm{old}}}$. After the first minibatch step the plain average is no longer an estimate of the current policy's KL.
- **The diagnostic KL swaps roles:** `approx_kl = (rho - 1 - log rho).mean()` over old samples estimates $D_{\mathrm{KL}}(\pi_{\theta_{\mathrm{old}}} \Vert \pi_\theta)$, the update size. It says nothing about the distance to $\pi_{\mathrm{ref}}$.
- **$k_3$ is low-variance only near the reference:** at $\log r = 10$ one token contributes 22,015. veRL clamps $\log r$ to $\pm 20$ and the result to $\pm 10$; do the same or log the maximum.
- **Sum vs mean:** 0.02 nats per token over 300 tokens is a sequence KL of 6. With $\beta_{\mathrm{KL}} = 0.05$ the penalty is 0.3 when summed but 0.001 when averaged. Adaptive-KL targets such as 6 refer to the sum.
- **GAE decay hides the terminal reward:** at $\gamma = 1$ and $\lambda_{\mathrm{GAE}} = 0.95$, a reward 100 tokens ahead has direct weight $0.95^{100} = 0.0059$, so credit depends on the critic. Ahmadian et al. found $\lambda_{\mathrm{GAE}} = 1$ best in their RLHF setup.
- **Three frozen or moving policies:** $\pi_\theta$ trains, $\pi_{\theta_{\mathrm{old}}}$ refreshes every rollout, and $\pi_{\mathrm{ref}}$ normally stays at SFT (some runs refresh it deliberately, e.g. R1-Zero every 400 steps). Refreshing $\pi_{\mathrm{ref}}$ by accident removes the anchor without any error.
- **Whiten over response tokens only:** including prompt, padding or tool-output positions in the advantage mean and std shifts the sign of real advantages.

**See:** [TRPO and Proximal Policy Optimization](../06_rl/policy_gradients.md#trpo-and-proximal-policy-optimization) · [Generalized Advantage Estimation](../06_rl/policy_gradients.md#generalized-advantage-estimation) · [KL Divergence](../00_math/information_theory.md#kl-divergence) · [Four-Model RLHF Pipeline](rlhf_pipeline.md#four-model-rlhf-pipeline) · [Value and Reward Heads](../03_transformers/prediction_heads.md#value-and-reward-heads) · **Learn more:** [Approximating KL Divergence (Schulman)](http://joschu.net/blog/kl-approx.html) · [TRL PPO Trainer](https://huggingface.co/docs/trl/main/en/ppo_trainer)

---

### Group Relative Policy Optimization

**What:** GRPO drops the critic. It samples $G$ responses to the same prompt and uses the group's mean reward as the baseline and the group's standard deviation as the scale. Every token of a response receives the same advantage, which feeds a PPO-style clipped loss with an optional KL term.

**Why/When:** The default for verifiable-reward training (DeepSeekMath, DeepSeek-R1), because it removes the memory and the inaccuracy of a learned value model.

**Key eq:** Rewards $R_1, \dots, R_G$ for one prompt, token ratio $\rho_{i,t}$, response length $\lvert y_i \rvert$, std divisor $G - c$ with $c \in \lbrace 0, 1 \rbrace$:

$$
A_i = \frac{R_i - \bar R}{s + \epsilon_{\mathrm{std}}}, \qquad \bar R = \frac{1}{G} \sum_{j=1}^{G} R_j, \qquad s = \sqrt{\frac{1}{G - c} \sum_{j=1}^{G} (R_j - \bar R)^2}
$$

$$
\mathcal{L}_{\mathrm{GRPO}} = -\frac{1}{G} \sum_{i=1}^{G} \frac{1}{\lvert y_i \rvert} \sum_{t=1}^{\lvert y_i \rvert} \left[ \min(\rho_{i,t} A_i, \mathrm{clip}(\rho_{i,t}, 1 - \epsilon_{\mathrm{clip}}, 1 + \epsilon_{\mathrm{clip}}) A_i) - \beta_{\mathrm{KL}} k_{3,i,t} \right]
$$

**Example:**

```python
import torch
def adv(r, ddof, eps):
    r = torch.tensor(r); a = (r - r.mean()) / (r.std(correction=ddof) + eps)
    return [round(v, 3) for v in a.tolist()]
print(adv([1., 1., 1., 0., 0.], 0, 1e-4))  # [0.816, 0.816, 0.816, -1.224, -1.224]
print(adv([1., 1., 1., 0., 0.], 1, 1e-4))  # [0.73, 0.73, 0.73, -1.095, -1.095]
print(adv([1., 0.], 0, 1e-4), adv([0.51, 0.50], 0, 1e-4))  # [1.0, -1.0] [0.98, -0.98]
print(adv([1.] + [0.] * 15, 1, 1e-4)[:2])  # [3.749, -0.25]
print(adv([0.6] * 7, 1, 1e-4)[0], adv([0.6] * 7, 1, 1e-9)[0])  # 0.001 0.912
```

**Gotchas & Edge Cases:**

- **Papers and code use different divisors:** the DAPO and Dr. GRPO papers write `std` without specifying it, and REINFORCE++'s analysis and HG use the population form ($c = 0$). TRL, veRL and OpenRLHF all apply Bessel's correction ($c = 1$), so the same group gives `0.816` or `0.73`.
- **The gap depends on group size:** the $c = 1$ advantages are $\sqrt{(G-1)/G}$ times the $c = 0$ ones: 0.707 at $G = 2$, 0.935 at $G = 8$. Changing $G$ or framework therefore shifts the balance against $\beta_{\mathrm{KL}}$ and the gradient-clip threshold.
- **$\epsilon_{\mathrm{std}}$ sits outside the root and varies:** `1e-4` in TRL, `1e-6` in veRL, `1e-9` in OpenRLHF (as of 2026-12). Seven identical rewards of 0.6 leave float32 residue, so the example prints `0.001` with `1e-4` but `0.912` with `1e-9`. OpenRLHF zeroes such groups explicitly; do the same.
- **All-equal groups teach nothing:** if every rollout passes or every rollout fails, the advantage is 0 and the generation is wasted. With $\beta_{\mathrm{KL}} \gt 0$ those groups still emit a KL gradient, so they are not inert.
- **$G = 2$ erases reward magnitude:** rewards `(1, 0)` and `(0.51, 0.50)` give nearly the same advantages (`1.0` vs `0.98`). Fine for binary rewards, harmful for partial credit.
- **Rare successes get amplified:** one correct answer in 16 receives `3.749` while each failure gets `-0.25`. If that success is a verifier false positive, it dominates the update.
- **Advantages are relative, not absolute:** in a group where every answer is bad, the least bad one is still reinforced. A group mean cannot express that all of them should be suppressed.
- **Same prompt, same group:** sharding rollouts across GPUs and normalizing locally computes statistics on partial groups. Gather by prompt id, and beware of duplicate prompts merging into one group.
- **No token-level credit:** all tokens share $A_i$, so a correct prefix is punished with its wrong ending.
- **Defaults differ from the paper:** DeepSeekMath used $\beta_{\mathrm{KL}} = 0.04$ and 64 samples per question. TRL's 2026-12 main branch defaults to `beta=0.0` (the reference model is not loaded) and to `loss_type="dapo"`, not `"grpo"`.

**See:** [Baselines and Variance Reduction](../06_rl/policy_gradients.md#baselines-and-variance-reduction) · [Expectation, Variance, and Covariance](../00_math/probability_stats.md#expectation-variance-and-covariance) · [Rule-Based Verifiers for RLVR](reward_models.md#rule-based-verifiers-for-rlvr) · [DAPO and Dr GRPO Fixes](#dapo-and-dr-grpo-fixes) · [Notation and Convention Collisions](../STYLE.md#notation--convention-collisions) · **Learn more:** [DeepSeekMath (GRPO)](https://arxiv.org/abs/2402.03300) · [TRL GRPO Trainer](https://huggingface.co/docs/trl/en/grpo_trainer)

---

### DAPO and Dr GRPO Fixes

**What:** Both repair GRPO side effects. DAPO raises only the upper clip bound, resamples prompts whose rollouts all score alike, averages over tokens rather than responses, and penalizes overlong outputs. Dr. GRPO deletes two normalizers, the response length and the group std, because each one biases the gradient.

**Why/When:** Long chain-of-thought RL that shows entropy collapse, growing wrong answers, or batches dominated by solved prompts.

**Key eq:** Clipped token term $L_{i,t}$; lower and upper clip $\epsilon_{\mathrm{low}} = 0.2$, $\epsilon_{\mathrm{high}} = 0.28$; length limit $L_{\mathrm{max}}$ with penalty buffer $L_{\mathrm{cache}}$; set of correct responses $\mathcal{C}$, so dynamic sampling keeps only mixed groups:

$$
\mathcal{L}_{\mathrm{DAPO}} = -\frac{\sum_i \sum_t \min(\rho_{i,t} A_i, \mathrm{clip}(\rho_{i,t}, 1 - \epsilon_{\mathrm{low}}, 1 + \epsilon_{\mathrm{high}}) A_i)}{\sum_i \lvert y_i \rvert}, \qquad 0 \lt \sum_{i=1}^{G} \mathbf{1}[y_i \in \mathcal{C}] \lt G
$$

$$
R_{\mathrm{len}}(y) = \min\left(0, \frac{(L_{\mathrm{max}} - L_{\mathrm{cache}}) - \lvert y \rvert}{L_{\mathrm{cache}}}\right) \quad (\ge -1 \text{ for } \lvert y \rvert \le L_{\mathrm{max}}), \qquad \mathcal{L}_{\mathrm{DrGRPO}} = -\frac{1}{G L_{\mathrm{max}}} \sum_i \sum_t L_{i,t}, \quad A_i = R_i - \bar R
$$

**Example:**

```python
import torch
L = torch.tensor([100., 1000.]); G, L_max = 2, 2000   # response lengths; weight on each token below
print([round(v, 6) for v in (1 / (G * L)).tolist()])  # [0.005, 0.0005]
print(round((1 / L.sum()).item(), 6), 1 / (G * L_max))  # 0.000909 0.00025
def grad(ratio, A, hi, lo=0.2):                       # d objective / d log pi for one token
    lp = torch.tensor(ratio).log().requires_grad_(); rho = lp.exp()
    torch.min(rho * A, rho.clamp(1 - lo, 1 + hi) * A).backward(); return round(lp.grad.item(), 3)
print(grad(1.25, 1.0, 0.2), grad(1.25, 1.0, 0.28), grad(1.25, -1.0, 0.2), grad(1.25, -1.0, 0.28))  # 0.0 1.25 -1.25 -1.25
overlong = lambda n, L_max=20480, L_cache=4096: min(0.0, (L_max - L_cache - n) / L_cache)
print([overlong(n) for n in (16384, 18432, 20480)])  # [0.0, -0.5, -1.0]
```

**Gotchas & Edge Cases:**

- **Which way GRPO's length bias points:** dividing by $\lvert y_i \rvert$ gives a token in a 100-token answer 10 times the weight of one in a 1000-token answer. Short **correct** answers get larger updates and long **wrong** answers are under-penalized, so wrong answers drift longer.
- **Each bound acts on one sign:** at $\rho = 1.25$ with $A \gt 0$, raising $\epsilon_{\mathrm{high}}$ from 0.2 to 0.28 turns a zero gradient into `1.25`. For $A \lt 0$ nothing changes (`-1.25` both times), because only $1 - \epsilon_{\mathrm{low}}$ can clip there.
- **Do not widen $\epsilon_{\mathrm{low}}$ as well:** it lets the update push token probabilities toward zero, which shrinks the sampling space. DAPO keeps it at 0.2 on purpose.
- **Token averaging reduces, not removes, length bias:** $\sum_i \lvert y_i \rvert$ is still random and correlated with the sampled responses. Only a constant normalizer such as $L_{\mathrm{max}}$ removes the bias completely.
- **Dr. GRPO needs both switches:** in TRL (as of 2026-12), `loss_type="dr_grpo"` changes only the length normalizer. Without `scale_rewards="none"` the group std division stays on.
- **The constant shrinks the loss:** with 500-token answers and $L_{\mathrm{max}} = 8192$, per-token weights drop about 16 times. Adam absorbs a constant factor, but the gradient-clip threshold, the KL weight and an entropy bonus do not.
- **Micro-batch token means are wrong:** dividing each accumulation step by its own token count reweights responses again. Use the global token count across ranks and accumulation steps; under `DistributedDataParallel`, multiply by `world_size` (`loss_sum * world_size / global_tokens`) because DDP averages gradients across ranks (omitting it shrinks gradients by `1 / world_size`; see [PyTorch, NumPy, and Systems API Traps](../99_cheatsheets/notation_glossary.md#pytorch-numpy-and-systems-api-traps)).
- **Dynamic sampling hides cost and shifts data:** at a 5% pass rate with $G = 8$, only 34% of groups are mixed, so about 3 prompts are generated per one kept. The kept set also over-represents medium difficulty; log the rejection rate.
- **Library gap:** HG notes that TRL's DAPO options cover clipping, token loss and truncation masking but not dynamic sampling. Filter prompts yourself, or use the paper's veRL-based code.
- **Overlong shaping interacts with the reward scale:** DAPO's $-1$ at $\lvert y \rvert = L_{\mathrm{max}}$ (clamp at $-1$ if outputs exceed $L_{\mathrm{max}}$) is added to a $\pm 1$ correctness reward, so a correct answer at 20,480 tokens nets 0. With 0/1 rewards the same penalty is relatively twice as strong.
- **Masking truncated rollouts removes a signal:** they stop polluting the gradient, but nothing discourages length. If a whole batch is truncated the denominator is 0, so clamp it to at least 1.
- **DAPO keeps the std and drops the KL:** it is not a superset of Dr. GRPO, and with no KL anchor, drift is bounded only by clipping, learning rate and early stopping.

**See:** [Group Relative Policy Optimization](#group-relative-policy-optimization) · [Rule-Based Verifiers for RLVR](reward_models.md#rule-based-verifiers-for-rlvr) · [Difficulty Calibration and Failure-Driven Curricula](synthetic_data.md#difficulty-calibration-and-failure-driven-curricula) · [Rollout Generation Bottleneck and Stragglers](rl_training_systems.md#rollout-generation-bottleneck-and-stragglers) · **Learn more:** [DAPO](https://arxiv.org/abs/2503.14476) · [Understanding R1-Zero-Like Training (Dr. GRPO)](https://arxiv.org/abs/2503.20783)

---

### RLOO and REINFORCE++ Baselines

**What:** RLOO is plain REINFORCE on whole responses, with each sample's baseline equal to the mean reward of the **other** samples for that prompt, which keeps the gradient unbiased. REINFORCE++ instead normalizes advantages over the global batch, optionally after subtracting the group mean, so no per-prompt std is needed.

**Why/When:** Critic-free RLHF where the reward scale matters or the group size is small, and when GRPO's per-prompt std makes easy and hard prompts dominate.

**Key eq:** Rewards $R_1, \dots, R_G$ for one prompt, group mean $\bar R$, whole-batch statistics $\mu_{\mathcal{B}}, s_{\mathcal{B}}$:

$$
A_i^{\mathrm{RLOO}} = R_i - \frac{1}{G - 1} \sum_{j \ne i} R_j = \frac{G}{G - 1} (R_i - \bar R), \qquad \hat g = \frac{1}{G} \sum_{i=1}^{G} A_i^{\mathrm{RLOO}} \nabla_\theta \log \pi_\theta(y_i \mid x)
$$

$$
A_i^{\mathrm{global}} = \frac{A_i' - \mu_{\mathcal{B}}}{s_{\mathcal{B}} + \epsilon_{\mathrm{std}}}, \qquad A_i' = R_i \quad \mathrm{or} \quad A_i' = R_i - \bar R
$$

**Example:** Exact expected gradients for a two-outcome policy with pass rate $p$: the true value, then RLOO, mean-centred and GRPO (std-normalized) estimates.

```python
import itertools, numpy as np
def expected_grad(p, G=12):                           # exact: enumerate all 2^G groups
    out = np.zeros(3)
    for a in itertools.product([0., 1.], repeat=G):   # a = 1 is correct, reward = a
        a = np.array(a); w = np.prod(np.where(a == 1, p, 1 - p))
        c = a - a.mean(); score = a - p               # score = d log pi / d logit
        for i, A in enumerate((c * G / (G - 1), c, c / (a.std(ddof=1) + 1e-4))):
            out[i] += w * np.mean(A * score)          # RLOO, mean-centered, GRPO
    return round(p * (1 - p), 4), [round(float(v), 4) for v in out]
print(expected_grad(0.5))  # (0.25, [0.25, 0.2292, 0.4571])
print(expected_grad(0.02))  # (0.0196, [0.0196, 0.018, 0.0592])
```

**Gotchas & Edge Cases:**

- **The std creates the real bias:** RLOO matches the true gradient, and mean-centring only scales it by $(G-1)/G$ for every prompt (`0.2292 / 0.25 = 11/12`). GRPO's std inflates the gradient 1.83 times at $p = 0.5$ and 3.02 times at $p = 0.02$, so extreme prompts get extra weight.
- **Self-inclusive mean is a rescale, not a disaster:** because the factor $G/(G-1)$ is constant, the learning rate can absorb it as long as $G$ is fixed. With variable group sizes it becomes a per-prompt weight.
- **RLOO vs GRPO variance is a trade, not a win:** in the same toy at $G = 8$, relative variance (variance over squared mean) is 0.036 for RLOO and 0.016 for GRPO at $p = 0.5$, and 5.91 vs 5.74 at $p = 0.02$. GRPO is less noisy around a **different** target that approaches $\sqrt{p(1-p)}$ only as $G \to \infty$ (small groups fall well below at extreme $p$: `0.047` at $G = 8$, `0.059` at $G = 12$ vs `0.14` at $p = 0.02$); more samples shrink RLOO's noise but not GRPO's bias.
- **Leave-one-out can add variance at tiny $G$:** for a 0/1 reward at $p = 0.5$, the exact gradient variance at $G = 2$ is 0.0625 with RLOO vs 0.0312 with no baseline. At $G = 4$ it is 0.0104 vs 0.0156, and RLOO wins from there.
- **Unbiased only for plain REINFORCE on fresh i.i.d. samples:** ratio clipping, several epochs per batch, deduplicated rollouts or beam-style diverse decoding all break the guarantee.
- **$G = 1$ divides by zero:** RLOO is undefined for a single rollout. veRL falls back to a zero baseline there, which is raw REINFORCE for that prompt.
- **RLOO is not scale-free:** multiply rewards by 10 and the gradient grows by 10. Fix the reward range or the gradient clip will silently pick the step size.
- **Global whitening without a group mean mixes in difficulty:** with one sample per prompt, easy prompts get positive advantages and hard ones negative regardless of answer quality. Subtract the group mean first when $G \gt 1$.
- **"Global" must mean all ranks:** whitening on each GPU separately brings back the small-sample noise REINFORCE++ is meant to avoid. All-reduce the sums, the squared sums and the counts.
- **Token-weighted whitening:** veRL tiles the score over response tokens before whitening, so long responses dominate the mean and std, and group-centred advantages no longer average to exactly zero.
- **Sum log-probs over the response:** RLOO's $\log \pi_\theta(y \mid x)$ is a sum. Replacing it with a per-token mean reintroduces the length bias that Dr. GRPO removes.
- **REINFORCE++ changed across revisions:** the paper now covers a batch-normalized variant ($k \ge 1$) and a "w/ Baseline" variant ($k \gt 1$, with a $k_2$ KL loss). State which one a result refers to.

**See:** [Policy Gradient Theorem and REINFORCE](../06_rl/policy_gradients.md#policy-gradient-theorem-and-reinforce) · [Baselines and Variance Reduction](../06_rl/policy_gradients.md#baselines-and-variance-reduction) · [Log-Derivative Trick](../00_math/calculus_autodiff.md#log-derivative-trick) · [DAPO and Dr GRPO Fixes](#dapo-and-dr-grpo-fixes) · **Learn more:** [Back to Basics (RLOO)](https://arxiv.org/abs/2402.14740) · [REINFORCE++](https://arxiv.org/abs/2501.03262)

---

### Sequence-Level and Clipped Importance Ratios

**What:** GRPO clips one importance ratio per token although the reward belongs to the whole response. GSPO clips a single length-normalized sequence ratio instead, while CISPO caps the ratio as a constant weight so clipped tokens keep a gradient. Truncated or masked importance sampling corrects rollout-engine mismatch.

**Why/When:** Several updates per rollout batch, asynchronous RL with stale samples, MoE policies, and rollouts from an engine whose log-probs differ from the trainer's.

**Key eq:** Token ratio $\rho_{i,t}$, stop-gradient $\mathrm{sg}$, cap $\rho_{\mathrm{max}}$, sampling distribution $\mu$ of the rollout engine, truncation constant $C$:

$$
\rho_i^{\mathrm{seq}} = \left(\frac{\pi_\theta(y_i \mid x)}{\pi_{\theta_{\mathrm{old}}}(y_i \mid x)}\right)^{1 / \lvert y_i \rvert} = \exp\left(\frac{1}{\lvert y_i \rvert} \sum_{t} \log \rho_{i,t}\right), \qquad J_{\mathrm{GSPO}} = \frac{1}{G} \sum_i \min(\rho_i^{\mathrm{seq}} A_i, \mathrm{clip}(\rho_i^{\mathrm{seq}}, 1 - \epsilon_{\mathrm{low}}, 1 + \epsilon_{\mathrm{high}}) A_i)
$$

$$
J_{\mathrm{CISPO}} = \frac{1}{\sum_i \lvert y_i \rvert} \sum_i \sum_t \mathrm{sg}(\min(\rho_{i,t}, \rho_{\mathrm{max}})) A_i \log \pi_\theta(y_{i,t} \mid s_{i,t}), \qquad w_{\mathrm{TIS}} = \min\left(C, \frac{\pi_\theta(y_i \mid x)}{\mu(y_i \mid x)}\right)
$$

**Example:**

```python
import torch
lr = torch.full((500,), 0.01)                                 # log ratio of 500 tokens, each +1%
print(round(lr.exp()[0].item(), 4), round(lr.sum().exp().item(), 1), round(lr.mean().exp().item(), 4))  # 1.0101 148.4 1.0101
def grad(ratio, A, kind):                                     # d objective / d log pi of one token
    lp = torch.tensor(ratio).log().requires_grad_(); rho = lp.exp()
    if kind == "ppo": J = torch.min(rho * A, rho.clamp(0.8, 1.2) * A)
    if kind == "cispo": J = rho.clamp(max=1.2).detach() * A * lp
    J.backward(); return round(lp.grad.item(), 3)
print([grad(r, 1.0, "ppo") for r in (0.5, 1.0, 1.5)], [grad(r, 1.0, "cispo") for r in (0.5, 1.0, 1.5)])  # [0.5, 1.0, 0.0] [0.5, 1.0, 1.2]
```

**Gotchas & Edge Cases:**

- **Token clipping does not bound the sequence:** 500 tokens that each move by 1% sit deep inside a $\pm 0.2$ band, yet the response probability changes by a factor of `148.4`. GSPO sees the geometric mean, `1.0101`.
- **GSPO needs tiny clip ranges:** the paper uses 3e-4 below and 4e-4 above. Reusing 0.2 effectively disables clipping. Even at 1.0004, a 2000-token response may change its probability 2.2 times.
- **$\rho_i^{\mathrm{seq}}$ is not an exact importance weight:** taking the root of order $\lvert y_i \rvert$ trades unbiasedness for lower variance. The exact correction is the raw product, which explodes with length.
- **At $\rho = 1$ all variants agree up to normalization:** with a single update per batch on matching log-probs, no ratio is clipped and GSPO's gradient equals length-averaged GRPO. The differences appear only with reused, stale or mismatched rollouts.
- **CISPO keeps the gradient PPO drops:** at $\rho = 1.5$ and $A \gt 0$, PPO gives `0.0` and CISPO `1.2`. MiniMax-M1 introduced it because rare fork tokens ("However", "Wait") were being clipped out.
- **Forgetting the stop-gradient changes the objective:** differentiating $\rho \log \pi_\theta$ adds a spurious $\rho \log \pi_\theta \nabla \log \pi_\theta$ term. Detach the clamped ratio.
- **Cap conventions collide:** TRL's `cispo` (as of 2026-12) caps the weight at `epsilon_high` itself (documented default 5.0), while veRL caps it at `1 + clip_ratio_high` and floors at `1 - clip_ratio_low`. Passing DAPO's 0.28 to TRL's CISPO caps every weight at 0.28.
- **GSPO clip fraction is not comparable:** the paper reports about 0.15 of tokens clipped for GSPO vs 0.0013 for GRPO on the same task. An alarm tuned on token-level PPO will fire constantly.
- **Loss types must match the ratio level:** TRL (as of 2026-12) pairs `importance_sampling_level="sequence"` with `loss_type="grpo"` and warns for `dapo`, `dr_grpo`, `bnpo` and `cispo`, whose token sums reweight responses by length. Its default `loss_type` is `dapo`, so set both.
- **Two denominators, two jobs:** $\pi_{\theta_{\mathrm{old}}}$ measures policy movement since the rollout, while $\mu$ measures engine mismatch. Using the engine's log-probs as `old_logp` mixes the two into one ratio.
- **MoE routing breaks token ratios:** a changed expert choice shifts individual token probabilities sharply. The GSPO paper needed routing replay to make GRPO converge on MoE models, but not for GSPO.
- **Average over the mask:** compute the mean log-ratio over response tokens only, with the length clamped to at least 1, or padding zeros pull $\rho_i^{\mathrm{seq}}$ toward 1.

**See:** [Monte Carlo and Importance Sampling](../00_math/probability_stats.md#monte-carlo-and-importance-sampling) · [On-Policy vs Off-Policy Learning](../06_rl/mdp_foundations.md#on-policy-vs-off-policy-learning) · [Async RL, Off-Policy Staleness, and DualKV](rl_training_systems.md#async-rl-off-policy-staleness-and-dualkv) · [Sparse Mixture of Experts](../03_transformers/moe.md#sparse-mixture-of-experts) · **Learn more:** [GSPO](https://arxiv.org/abs/2507.18071) · [MiniMax-M1 / CISPO (arXiv:2506.13585)](https://arxiv.org/abs/2506.13585)

---

### LLM RL Optimizer Settings and Training Diagnostics

**What:** RL fine-tuning uses AdamW with a learning rate 10 to 100 times below SFT, a short warmup, a mostly constant schedule, little or no weight decay and strict gradient clipping. The loss value says little, so health is read from reward, KL, clip fraction, entropy, response length and the step-0 ratio.

**Why/When:** Setting up PPO, GRPO or DPO runs, and finding out why reward stalls, collapses or rises while outputs get worse.

**Key eq:** Learning rate $\eta$, rollout temperature $T$, logits $z$, valid response tokens $\mathcal{M}$, clip fraction $f_{\mathrm{clip}}$, entropy weight $c_{\mathrm{ent}}$, Adam averaging window $W_{\mathrm{Adam}}$ in steps:

$$
\eta \approx 10^{-6}, \quad (\beta_1, \beta_2) = (0.9, 0.95), \quad \mathrm{wd} = 0, \quad \Vert g \Vert \le 1, \qquad W_{\mathrm{Adam}} \approx \frac{1}{1 - \beta_2}
$$

$$
f_{\mathrm{clip}} = \frac{1}{\lvert \mathcal{M} \rvert} \sum_{t \in \mathcal{M}} \mathbf{1}[\lvert \rho_t - 1 \rvert \gt \epsilon_{\mathrm{clip}}], \qquad \mathcal{L} = \mathcal{L}_{\mathrm{policy}} - c_{\mathrm{ent}} H(\pi_\theta), \qquad \pi_\theta = \mathrm{softmax}(z / T)
$$

**Example:** Diagnostics are (approx KL, clip fraction) at step 0, first with matching and then with mismatched temperature.

```python
import torch
torch.manual_seed(0); T = 0.7
z = 3 * torch.randn(20000, 50)                        # logits at 20000 token positions
a = torch.multinomial((z / T).softmax(-1), 1)         # rollout sampled at T = 0.7
old = (z / T).log_softmax(-1).gather(1, a)
def diag(T_train):                                    # same weights, so rho should be 1
    lr = (z / T_train).log_softmax(-1).gather(1, a) - old; rho = lr.exp()
    return round((rho - 1 - lr).mean().item(), 2), round(((rho - 1).abs() > 0.2).float().mean().item(), 2)
print(diag(0.7), diag(1.0))  # (0.0, 0.0) (0.08, 0.56)
w = torch.tensor(1.0, dtype=torch.bfloat16)
print((w - 1e-6).item() == 1.0, (w.float() - 1e-6).item() == 1.0)  # True False
```

**Gotchas & Edge Cases:**

- **Temperature mismatch looks like a huge update:** rolling out at $T = 0.7$ and scoring at $T = 1$ clips 56% of tokens before any training. Divide trainer logits by the rollout $T$, and assert that the step-0 ratio is about 1.
- **Sampler filters renormalize:** with top-p, top-k or min-p, the engine may report log-probs over the filtered set. Turn filters off for rollouts or apply the same candidate mask in the trainer.
- **Kernel mismatch remains at equal $T$:** FlashAttention vs paged attention, BF16 vs FP32 logits and a different batch layout all move log-probs. Log the engine-vs-trainer gap (mean and 99th percentile), cast LM-head logits to FP32, and correct with truncated importance weights if needed.
- **$\beta_2 = 0.95$ is advice, not a default:** HG recommends it because its window is about 20 steps, against about 1000 for 0.999, and RL gradients are non-stationary. TRL configs still list `adam_beta2=0.999` (as of 2026-12). With very small batches 0.95 is noisy, so HG suggests 0.99.
- **Weight decay pulls toward zero, not toward $\pi_{\mathrm{ref}}$:** it is not a substitute for the KL penalty and works against it. HG sets it to 0.
- **BF16 weights swallow the update:** `1 - 1e-6` stays exactly 1 in BF16. Keep FP32 master weights, or learning rates near 1e-6 train nothing.
- **Clipping keeps direction and loses magnitude:** a grad norm pinned at the threshold means every step is normalized and $\eta$ alone sets the step length. Lower $\eta$ or fix outlier advantages instead of raising the threshold.
- **Warmup is short:** HG uses 20 steps for PPO and GRPO and 50 for DPO, and DAPO used 20 rollout steps, then a constant $\eta = 10^{-6}$. Long warmup wastes expensive rollouts.
- **The policy loss is not a progress metric:** with centred advantages at $\rho = 1$ and one weight per response it is about 0 by construction. Judge progress on held-out reward or accuracy.
- **Reading clip fraction:** it must be 0 at the first update. Near 0 for the whole run suggests timid updates or a single epoch; a sustained large value suggests a high $\eta$, too many epochs or a log-prob mismatch.
- **Entropy cuts both ways:** a fast fall signals collapse onto one template, while a rise with falling reward signals gibberish. An entropy bonus lifts all tail tokens in a vocabulary of 100k, so keep $c_{\mathrm{ent}}$ tiny or 0, and compute $H$ at the rollout temperature over response tokens only.
- **Reward up, length up, accuracy flat:** the classic signature of reward hacking or length bias. Plot reward next to mean length, truncation rate and the pass rate of an independent verifier.

**See:** [AdamW and Decoupled Weight Decay](../02_deep_learning/optimizers.md#adamw-and-decoupled-weight-decay) · [Learning Rate Warmup and Schedules](../02_deep_learning/optimizers.md#learning-rate-warmup-and-schedules) · [Gradient Clipping and Mixed Precision](../02_deep_learning/optimizers.md#gradient-clipping-and-mixed-precision) · [Temperature Scaling and Stochastic Sampling](../04_llm_training/decoding.md#temperature-scaling-and-stochastic-sampling) · [Colocated vs Disaggregated RL Architectures](rl_training_systems.md#colocated-vs-disaggregated-rl-architectures) · [Reward Overoptimization and Goodhart Dynamics](reward_models.md#reward-overoptimization-and-goodhart-dynamics) · **Learn more:** [DAPO](https://arxiv.org/abs/2503.14476) · [TRL GRPO Trainer](https://huggingface.co/docs/trl/en/grpo_trainer)
