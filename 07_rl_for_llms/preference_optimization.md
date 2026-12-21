# Preference Optimization
> Scope: DPO derivation and gradient mechanics, online and iterative DPO, IPO, SimPO, KTO, ORPO, and the failure modes each one adds or removes · **Related:** [reward_models.md](reward_models.md) · [rlhf_pipeline.md](rlhf_pipeline.md) · [policy_optimization.md](policy_optimization.md) · [sft.md](../04_llm_training/sft.md) · **Source:** HG Ch. 6, Ch. 8, and §12.15 + original papers

### Direct Preference Optimization

**What:** DPO trains the policy directly on (prompt, chosen, rejected) triples, with no reward model and no rollouts. It inverts the closed-form optimum of KL-regularized RL to express the reward through the policy, then plugs that into Bradley-Terry. The intractable normalizer cancels, leaving a logistic loss on log-prob ratios.

**Why/When:** The cheapest alignment step after SFT when preference pairs already exist. Prefer RL when a verifier or fresh on-policy exploration is available.

**Key eq:** Start from the optimal KL-regularized policy, solve for $r$, and substitute into $P(y_w \succ y_l) = \sigma(r_w - r_l)$:

$$
\pi^\ast(y \mid x) = \frac{\pi_{\mathrm{ref}}(y \mid x)}{Z(x)} \exp\left(\frac{r(x, y)}{\beta_{\mathrm{KL}}}\right) \quad \Rightarrow \quad r(x, y) = \beta_{\mathrm{KL}} \log \frac{\pi^\ast(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} + \beta_{\mathrm{KL}} \log Z(x)
$$

$$
r(x, y_w) - r(x, y_l) = \beta_{\mathrm{KL}} \log \frac{\pi^\ast(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta_{\mathrm{KL}} \log \frac{\pi^\ast(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}
$$

$$
\mathcal{L}_{\mathrm{DPO}} = -\mathbb{E}\left[\log \sigma\left(\beta_{\mathrm{KL}} \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta_{\mathrm{KL}} \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right)\right]
$$

**Example:** The first line checks the inversion on three responses with true rewards `[0, 0.1, 0.2]`; the second computes the loss for one pair, then its value at initialization.

```python
import torch, torch.nn.functional as F
beta = 0.1; ref = torch.tensor([0.5, 0.3, 0.2]); r = torch.tensor([0.0, 0.1, 0.2])
w = ref * (r / beta).exp(); Z = w.sum(); pi = w / Z           # optimal KL-regularized policy
rhat = beta * (pi / ref).log()                                # implicit reward = r - beta * log Z
f = lambda v: [round(x, 3) for x in v.tolist()]
print(f(pi), f(rhat), round(beta * Z.log().item(), 3), f(rhat - rhat[0]))  # [0.179, 0.292, 0.529] [-0.103, -0.003, 0.097] 0.103 [0.0, 0.1, 0.2]
lw, lw_ref, ll, ll_ref = torch.tensor([-15.3, -16.1, -12.8, -12.5])   # summed response log-probs
margin = beta * ((lw - lw_ref) - (ll - ll_ref))
print(round(margin.item(), 3), round(-F.logsigmoid(margin).item(), 4), round(-F.logsigmoid(torch.tensor(0.)).item(), 4))  # 0.11 0.6397 0.6931
```

**Gotchas & Edge Cases:**

- **$Z(x)$ cancels only within one prompt:** the implicit rewards `[-0.103, -0.003, 0.097]` miss the true ones by a constant 0.103, and only the gaps are exact. Pairs built from two different prompts leave $\log Z(x_1) - \log Z(x_2)$ in the loss.
- **The first loss must be 0.6931:** at initialization $\pi_\theta = \pi_{\mathrm{ref}}$, so the margin is 0 and the loss is $\log 2$. Any other value means a wrong reference checkpoint, active dropout, or a template or mask mismatch.
- **Sum log-probs, do not average:** the derivation is over whole responses. Averaging per token is a different objective (Tülu 3 uses it on purpose) and effectively rescales $\beta_{\mathrm{KL}}$ by length.
- **Mask the prompt:** only response tokens belong in the sums. Shared prefix tokens cancel in the difference, but a mask that is off by one on just one side does not.
- **$\beta_{\mathrm{KL}}$ runs opposite to intuition:** a small value means a **weak** anchor, so the policy must move further from $\pi_{\mathrm{ref}}$ to reach the same margin. The paper uses 0.1 for dialogue and 0.5 for summarization.
- **The reference should have produced the data:** if the pairs come from another model, run SFT on the chosen responses first (as the paper does) and use that model as $\pi_{\mathrm{ref}}$. Otherwise both responses are out of distribution from the start.
- **The equivalence holds at the optimum only:** with a finite dataset and a limited model, DPO is not PPO with less code. Responses that never appear in a pair get no direct supervision.
- **Use a small learning rate:** the paper uses `1e-6` and HG suggests `5e-7`. An SFT-sized `2e-5` can destroy fluency while the preference loss still falls.
- **Pre-compute reference log-probs:** they are constant, so one pass over the dataset frees a full model copy. Recompute them after any change to the tokenizer, template, truncation length or precision.
- **Truncation breaks pairs silently:** if the maximum length cuts off the only part where chosen and rejected differ, the margin is 0 and the pair teaches nothing.

**See:** [KL-Regularized Objective and Optimal Policy](rlhf_pipeline.md#kl-regularized-objective-and-optimal-policy) · [Bradley-Terry Pairwise Preference Modeling](reward_models.md#bradley-terry-pairwise-preference-modeling) · [SFT Objective and Completion-Only Masking](../04_llm_training/sft.md#sft-objective-and-completion-only-masking) · [KL Divergence](../00_math/information_theory.md#kl-divergence) · **Learn more:** [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) · [TRL DPO Trainer](https://huggingface.co/docs/trl/en/dpo_trainer)

---

### DPO Gradient Mechanics and Implicit Reward

**What:** The DPO gradient pushes the chosen log-prob up and the rejected one down with the **same** weight, the model's current probability of ranking the pair wrongly. Since only the margin is constrained, both log-probs can fall together, with the lost mass moving to responses that nobody labelled.

**Why/When:** Reading DPO logs, diagnosing likelihood displacement, and explaining why the loss improves while generations get worse.

**Key eq:** Implicit reward $\hat r_\theta$, without the prompt-only constant:

$$
\hat r_\theta(x, y) = \beta_{\mathrm{KL}} \log \frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}, \qquad \mathcal{L}_{\mathrm{DPO}} = -\log \sigma(\hat r_w - \hat r_l)
$$

$$
\nabla_\theta \mathcal{L}_{\mathrm{DPO}} = -\beta_{\mathrm{KL}} \sigma(\hat r_l - \hat r_w) \left[\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\right]
$$

**Example:** One shared parameter moves the chosen, rejected and an unseen response. Each line shows their log-probs in that order, then the gradient weight $\sigma(\hat r_l - \hat r_w)$.

```python
import torch, torch.nn.functional as F
phi = torch.tensor([1., 0., 2.]); base = torch.tensor([0., 0., 1.])   # chosen, rejected, unseen
ref = base.log_softmax(-1); beta = 1.0
def state(th):                                        # one shared parameter th moves all three
    lp = (base + th * phi).log_softmax(-1); d = lp - ref; return lp, beta * (d[0] - d[1])
def show(th): lp, h = state(th); return [round(v, 2) for v in lp.tolist()], round(torch.sigmoid(-h).item(), 3)
th = torch.tensor(0., requires_grad=True); opt = torch.optim.SGD([th], lr=0.05)
print(show(th))  # ([-1.55, -1.55, -0.55], 0.5)
for _ in range(300): opt.zero_grad(); (-F.logsigmoid(state(th)[1])).backward(); opt.step()
print(show(th))  # ([-3.63, -6.23, -0.03], 0.069)
```

**Gotchas & Edge Cases:**

- **Both log-probs can drop while the loss improves:** the chosen response falls from `-1.55` to `-3.63` and the rejected one to `-6.23`. The unseen response rises from 58% to 97% of the mass.
- **The loss is blind to a joint shift:** adding $-5$ to both log-probs leaves the DPO loss exactly unchanged. Log `chosen_logps` and `rejected_logps` separately, never only the margin.
- **Similar pairs are the risky ones:** when chosen and rejected share most features, their gradients nearly cancel and the remainder is an uncontrolled direction. Near-duplicate pairs need closer monitoring.
- **The weight fades on easy pairs:** a margin of 5 gives $\sigma(-5) = 0.0067$, while a margin of $-5$ gives 0.9933. Mislabelled or very hard pairs therefore dominate late training.
- **$\beta_{\mathrm{KL}}$ appears twice:** outside as a gradient scale, which Adam largely normalizes away, and inside the sigmoid, where it decides how fast pairs saturate. Changing it is not equivalent to changing the learning rate.
- **Implicit reward accuracy is not generation quality:** `rewards/accuracies` measures ranking on the given pairs. It can approach 1.0 while sampled outputs become longer or degenerate.
- **Rewards start at exactly zero:** at step 0 every $\hat r$ is 0, so accuracy is meaningless there (all ties). Do not read an initial 0% or 50% as a data problem.
- **Falling chosen reward is not always failure:** $\hat r_w \lt 0$ only says the policy assigns the chosen text less probability than the reference did. Judge by samples, and act when the drop is large or keeps accelerating.
- **An anchor on the winner fixes the direction:** adding an NLL term on $y_w$ gives the chosen log-prob its own upward gradient. This is the change behind Iterative RPO.
- **Length leaks into the margin:** summed log-ratios grow with token count, so a long response contributes larger $\lvert \hat r \rvert$. Check the margin against the length difference before trusting it.

**See:** [Logistic Regression](../01_classic_ml/linear_models.md#logistic-regression) · [Log-Derivative Trick](../00_math/calculus_autodiff.md#log-derivative-trick) · [Direct Preference Optimization](#direct-preference-optimization) · [ORPO and DPO Failure Modes](#orpo-and-dpo-failure-modes) · **Learn more:** [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) · [Iterative Reasoning Preference Optimization](https://arxiv.org/abs/2404.19733)

---

### Online and Iterative DPO

**What:** Offline DPO learns from a fixed set of pairs. Online DPO samples responses from the current policy at every step and ranks them with a reward model, judge or verifier. Iterative DPO does the same in rounds: generate, label, train, then start the next round from the new model.

**Why/When:** Offline DPO has plateaued, a scorer is available, and a full PPO or GRPO stack is too expensive.

**Key eq:** Scorer $R$, candidates $y_{1:K}$, round $m$ with its own reference $\pi_{\mathrm{ref}} = \pi_m$, NLL weight $\alpha_{\mathrm{NLL}}$:

$$
y_{1:K} \sim \pi_\theta(\cdot \mid x), \qquad y_w = \arg\max_{k} R(x, y_k), \qquad y_l = \arg\min_{k} R(x, y_k)
$$

$$
\mathcal{L}_{\mathrm{IRPO}} = -\log \sigma(\hat r_w - \hat r_l) - \alpha_{\mathrm{NLL}} \frac{\log \pi_\theta(y_w \mid x)}{\lvert y_w \rvert}, \qquad \pi_{\mathrm{ref}} = \pi_m
$$

**Example:** Expected reward (maximum 1) of the reference, then after 600 steps of DPO on pairs sampled from the reference vs from the current policy.

```python
import torch, torch.nn.functional as F
r = torch.arange(6.) / 5; ref = torch.tensor([3., 2., 1., 0., -1., -2.]).log_softmax(-1)
def run(online, K=4, beta=0.1):
    torch.manual_seed(0); z = ref.clone().requires_grad_(); opt = torch.optim.Adam([z], lr=0.05)
    for _ in range(600):
        lp = z.log_softmax(-1); src = lp.detach() if online else ref   # who generates the pairs
        y = torch.multinomial(src.exp(), 64 * K, replacement=True).view(64, K)
        w, l = y.gather(1, r[y].argmax(1, True)), y.gather(1, r[y].argmin(1, True))
        d = lp - ref; loss = -(F.logsigmoid(beta * (d[w] - d[l])) * (w != l)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return round((z.softmax(-1) * r).sum().item(), 3)
print(round((ref.exp() * r).sum().item(), 3), run(False), run(True))  # 0.113 0.371 0.999
```

**Gotchas & Edge Cases:**

- **Offline pairs cannot show what the reference never samples:** the best response has 0.43% probability under $\pi_{\mathrm{ref}}$, so offline DPO stops at `0.371`. Online sampling follows the moving policy and reaches `0.999`.
- **Online DPO can overshoot the regularized optimum:** in the same toy, the exact KL-regularized solution has expected reward 0.887, yet best-vs-worst labelling pushes to `0.999`. Hard labels ignore reward gaps, so they do not recover $\pi^\ast$.
- **It inherits reward hacking:** once a learned scorer sits in the loop, Goodhart effects return. Hold out an independent judge, as you would for PPO.
- **Ties must be skipped:** if all $K$ candidates score the same, argmax and argmin return an arbitrary pair, or the same item twice. The example masks `w == l`; binary verifiers need at least one pass and one fail.
- **Which reference, which round:** Iterative RPO resets $\pi_{\mathrm{ref}}$ to the previous round's model. That permits more total drift than anchoring to the SFT model, because each round's penalty starts from a new point and nothing bounds the distance to the SFT model.
- **The NLL term is not optional for reasoning:** in Iterative RPO, one round on GSM8K reaches 73.1% with it and 61.8% without. Several rounds move the base model from 55.6% to 81.6%, with shrinking gains.
- **Best-vs-worst favours easy contrasts:** large $K$ gives pairs that differ in obvious ways and saturate quickly. Mixing in closer pairs keeps the gradient informative.
- **Moving the reference inside a round:** in TR-DPO, TRL applies a 0.6 soft mix every 512 steps (as of 2026-12); a hard-copy variant also exists. Pre-computed reference log-probs become invalid after each sync.
- **Generation now dominates cost:** the main advantage of DPO, no rollouts, is gone. Compare against GRPO, which uses all $K$ samples rather than two.
- **Stale samples blur the line:** generating a large buffer and training on it for many steps is iterative, not online. Report the sync interval with the result.

**See:** [Reward Overoptimization and Goodhart Dynamics](reward_models.md#reward-overoptimization-and-goodhart-dynamics) · [On-Policy vs Off-Policy Learning](../06_rl/mdp_foundations.md#on-policy-vs-off-policy-learning) · [Rejection Sampling Fine-Tuning and STaR](synthetic_data.md#rejection-sampling-fine-tuning-and-star) · [Group Relative Policy Optimization](policy_optimization.md#group-relative-policy-optimization) · **Learn more:** [Iterative Reasoning Preference Optimization](https://arxiv.org/abs/2404.19733) · [TR-DPO (arXiv:2404.09656)](https://arxiv.org/abs/2404.09656)

---

### IPO and SimPO Objectives

**What:** IPO replaces DPO's logistic loss with a squared loss that pulls the log-ratio gap to a finite target, so near-certain labels cannot push the policy arbitrarily far from the reference. SimPO drops the reference model and uses the length-normalized log-prob as the reward, with a target margin.

**Why/When:** IPO for small, clean or deterministic preference sets where DPO overfits. SimPO when memory is tight or length exploitation is the main problem.

**Key eq:** Log-ratio gap $h$; $\gamma_{\mathrm{margin}}$ is SimPO's target margin, not the RL discount $\gamma$, and $\beta_{\mathrm{SimPO}}$ is a reward scale, not a KL weight:

$$
h_\theta = \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}, \qquad \mathcal{L}_{\mathrm{IPO}} = \mathbb{E}\left[\left(h_\theta - \frac{1}{2 \beta_{\mathrm{KL}}}\right)^2\right]
$$

$$
\mathcal{L}_{\mathrm{SimPO}} = -\mathbb{E}\left[\log \sigma\left(\frac{\beta_{\mathrm{SimPO}}}{\lvert y_w \rvert} \log \pi_\theta(y_w \mid x) - \frac{\beta_{\mathrm{SimPO}}}{\lvert y_l \rvert} \log \pi_\theta(y_l \mid x) - \gamma_{\mathrm{margin}}\right)\right]
$$

**Example:** First line: (label agreement rate, optimal DPO gap, optimal IPO gap). Second line: raw log-prob difference, SimPO reward gap, SimPO loss.

```python
import math
beta = 0.1                                            # KL strength in DPO and IPO
dpo = lambda p: round(math.log(p / (1 - p)) / beta, 1)   # optimal log-ratio gap at label rate p
ipo = lambda p: round((2 * p - 1) / (2 * beta), 2)
print([(p, dpo(p), ipo(p)) for p in (0.6, 0.9, 0.999)])  # [(0.6, 4.1, 1.0), (0.9, 22.0, 4.0), (0.999, 69.1, 4.99)]
lp_w, n_w, lp_l, n_l = -60.0, 40, -45.0, 25           # summed log-prob and token count
b, gamma_margin = 2.5, 0.5                            # SimPO reward scale and target margin
gap = b * lp_w / n_w - b * lp_l / n_l
print(lp_w - lp_l, gap, round(math.log1p(math.exp(-(gap - gamma_margin))), 4))  # -15.0 0.75 0.5759
```

**Gotchas & Edge Cases:**

- **DPO's optimum diverges with clean labels:** at 99.9% agreement the optimal gap is 69.1 nats and it tends to infinity at 100%, for any $\beta_{\mathrm{KL}}$. IPO's gap is capped at $1 / (2 \beta_{\mathrm{KL}})$, here 5.
- **IPO punishes overshoot too:** a pair whose gap already exceeds the target gets a gradient that shrinks it. Falling accuracy late in IPO training may be this pull-back, not a bug.
- **Small $\beta_{\mathrm{KL}}$ makes IPO targets extreme:** the target is 5 at 0.1 but 50 at 0.01, and the squared loss gives large gradients at the start. Do not reuse a DPO sweep.
- **TRL averages IPO log-ratios per token:** (as of 2026-12) the target of 5 at $\beta_{\mathrm{KL}} = 0.1$ is then 5 nats **per token**, a factor of 148 in each token's probability ratio. Tune the coefficient again when switching between summed and averaged versions.
- **Raw and normalized scores can disagree:** the chosen response is 15 nats less likely in total, yet its per-token average gives a SimPO gap of $+0.75$. That is the purpose of normalization, and also why SimPO logs do not compare with DPO logs.
- **Three different betas:** $\beta_{\mathrm{KL}} = 0.1$ in DPO and IPO, but the SimPO paper uses 2.0 to 2.5. Leaving 0.1 in place makes the SimPO sigmoid nearly flat.
- **$\gamma_{\mathrm{margin}}$ has a sweet spot:** the paper finds that quality rises and then falls as the margin grows. Its settings vary by model, for example 1.4 for Llama-3-Instruct and 1.6 for Mistral-Base.
- **SimPO has no anchor:** without $\pi_{\mathrm{ref}}$, only a small learning rate, few steps and varied data limit forgetting. Track a general benchmark alongside the preference metric.
- **No log 2 sanity check:** SimPO's first loss depends on the data and the margin, so the DPO start-up test does not apply. Compare against a hand-computed pair instead.
- **TRL routes SimPO through CPO:** (as of 2026-12) use `loss_type="simpo"` **and** `cpo_alpha=0.0`; the default 1.0 adds an NLL term and trains the CPO-SimPO mix. The library's default `beta` of 0.1 also has to be changed.

**See:** [KL-Regularized Objective and Optimal Policy](rlhf_pipeline.md#kl-regularized-objective-and-optimal-policy) · [Label Smoothing and Mixup](../02_deep_learning/regularization_norm.md#label-smoothing-and-mixup) · [Direct Preference Optimization](#direct-preference-optimization) · [Notation and Convention Collisions](../STYLE.md#notation--convention-collisions) · **Learn more:** [IPO (A General Theoretical Paradigm)](https://arxiv.org/abs/2310.12036) · [SimPO](https://arxiv.org/abs/2405.14734)

---

### KTO and Unpaired Preference Learning

**What:** KTO learns from single responses marked desirable or undesirable, with no pairs needed. Borrowing from prospect theory, it scores each response's log-ratio relative to a reference point $z_{\mathrm{ref}}$ estimated from the batch, and passes it through a sigmoid that saturates for extreme gains and losses.

**Why/When:** Thumbs-up/down logs, moderation labels, or pass/fail results, where comparing two answers to one prompt is not possible.

**Key eq:** Log-ratio $u = \log (\pi_\theta(y \mid x) / \pi_{\mathrm{ref}}(y \mid x))$, desirable set $\mathcal{D}$ and undesirable set $\mathcal{U}$ of sizes $n_D, n_U$, class weights $\lambda_D, \lambda_U$ (unrelated to $\lambda_{\mathrm{GAE}}$), $z_{\mathrm{ref}}$ detached, mismatched pairs $(x_i, y_i')$ from the microbatch:

$$
\mathcal{L}_{y \in \mathcal{D}} = \lambda_D \left(1 - \sigma(\beta_{\mathrm{KL}} (u - z_{\mathrm{ref}}))\right), \qquad \mathcal{L}_{y \in \mathcal{U}} = \lambda_U \left(1 - \sigma(\beta_{\mathrm{KL}} (z_{\mathrm{ref}} - u))\right)
$$

$$
z_{\mathrm{ref}} = \max\left(0, \frac{1}{m} \sum_{i=1}^{m} \log \frac{\pi_\theta(y_i' \mid x_i)}{\pi_{\mathrm{ref}}(y_i' \mid x_i)}\right), \qquad \frac{\lambda_D n_D}{\lambda_U n_U} \in \left[1, \frac{3}{2}\right]
$$

**Example:** Loss and gradient for one desirable and two undesirable responses, then the batch-size-1 failure at a log-ratio of 100.

```python
import torch
def kto(lr, good, z, beta=0.1, lam_D=1.0, lam_U=1.0):   # lr = summed log(pi / pi_ref)
    v = torch.sigmoid(beta * torch.where(good, lr - z, z - lr))
    return torch.where(good, lam_D, lam_U) * (1 - v)
lr = torch.tensor([4., -2., 6.], requires_grad=True); good = torch.tensor([True, False, False])
z = torch.tensor([1.5, 0.5, 1.0]).mean().clamp(min=0)   # log-ratios of mismatched (x_i, y_j)
loss = kto(lr, good, z); loss.sum().backward()
print([round(v, 3) for v in loss.tolist()], [round(v, 4) for v in lr.grad.tolist()])  # [0.426, 0.426, 0.622] [-0.0244, 0.0244, 0.0235]
x = torch.tensor([100.], requires_grad=True)          # batch size 1: the "mismatched" pair is itself
l1 = kto(x, torch.tensor([True]), x.detach().clamp(min=0)); l1.sum().backward()
print(l1.item(), round(x.grad.item(), 4))  # 0.5 -0.025
```

**Gotchas & Edge Cases:**

- **Batch size 1 breaks the reference point:** the only "mismatched" pair is the matched one, so $z_{\mathrm{ref}} = u$. The loss is stuck at `0.5` and the gradient at its maximum `-0.025` even at a log-ratio of 100, so nothing saturates. TRL raises an error at batch size 1 (as of 2026-12).
- **Gradient accumulation does not help:** $z_{\mathrm{ref}}$ is computed per microbatch. TRL's docs (as of 2026-12) suggest a per-step batch of at least 4 and an effective batch of 16 to 128.
- **$z_{\mathrm{ref}}$ must be detached:** otherwise the model can lower the loss by moving the reference point instead of the responses.
- **Weights must offset the class imbalance:** with 1 desirable per 10 undesirable examples and $\lambda_U = 1$, the paper's `[1, 3/2]` range gives $\lambda_D$ between 10 and 15 (note TRL's docs suggest `1:1` to `4:3`). The default of 1 for both lets the majority class win.
- **Loss aversion is a choice:** the effective ratio normally favours desirable examples slightly, but the authors suggest $\lambda_U \gt \lambda_D$ when avoiding harm matters more. Copying one setting between helpfulness and safety data is wrong.
- **Extreme examples are ignored in both directions:** at a log-ratio 100 away from $z_{\mathrm{ref}}$ with $\beta_{\mathrm{KL}} = 0.1$, the gradient is about 4.5e-5 of the coefficient. That gives robustness to noisy labels, but a badly wrong response is barely corrected as well.
- **The max with 0 matters early:** the noisy batch estimate can be negative although a KL cannot. The clamp keeps the reference point valid while $\pi_\theta \approx \pi_{\mathrm{ref}}$.
- **Shuffling can leak pairs:** if prompt $x_i$ and response $y_i'$ come from the same prompt, the pair is not mismatched. Duplicate prompts in a small batch bias $z_{\mathrm{ref}}$.
- **Splitting paired data discards information:** turning pairs into singles forgets which answer beat which. "Rejected" also becomes "undesirable", although both answers may be good.
- **All one class is legal but dangerous:** with only undesirable examples the loss pushes probability away and says nothing about where it should go. Keep desirable examples in every effective batch.

**See:** [Bradley-Terry Pairwise Preference Modeling](reward_models.md#bradley-terry-pairwise-preference-modeling) · [KL Divergence](../00_math/information_theory.md#kl-divergence) · [Direct Preference Optimization](#direct-preference-optimization) · [Helpfulness-Safety Tradeoff and Over-Refusal](../04_llm_training/hallucination_safety.md#helpfulness-safety-tradeoff-and-over-refusal) · **Learn more:** [KTO](https://arxiv.org/abs/2402.01306) · [TRL KTO Trainer](https://huggingface.co/docs/trl/en/kto_trainer)

---

### ORPO and DPO Failure Modes

**What:** ORPO merges SFT and preference training into one stage: the usual NLL on the chosen response plus a penalty on the odds ratio between chosen and rejected. It needs no reference model. The NLL term counteracts DPO's chosen-log-prob drop at small $\lambda_{\mathrm{ORPO}}$.

**Why/When:** Starting from a base model with preference pairs and little memory, or choosing a remedy when a DPO run degrades.

**Key eq:** Length-normalized probability $\bar P$ and preference weight $\lambda_{\mathrm{ORPO}}$:

$$
\bar P_\theta(y \mid x) = \exp\left(\frac{1}{\lvert y \rvert} \sum_t \log \pi_\theta(y_t \mid s_t)\right), \qquad \mathrm{odds}_\theta(y \mid x) = \frac{\bar P_\theta(y \mid x)}{1 - \bar P_\theta(y \mid x)}
$$

$$
\mathcal{L}_{\mathrm{ORPO}} = \mathbb{E}\left[\mathcal{L}_{\mathrm{SFT}}(x, y_w) - \lambda_{\mathrm{ORPO}} \log \sigma\left(\log \frac{\mathrm{odds}_\theta(y_w \mid x)}{\mathrm{odds}_\theta(y_l \mid x)}\right)\right]
$$

**Example:** Log odds ratio, preference loss and total loss; gradients on the chosen and rejected mean log-prob; then the two numerical traps.

```python
import torch, torch.nn.functional as F
def log_odds(lp): return lp - torch.log(-torch.expm1(lp))     # log(P / (1 - P)), P = exp(mean logp)
lam = 0.1; lw, ll = torch.tensor(-0.5, requires_grad=True), torch.tensor(-1.2, requires_grad=True)
lo = log_odds(lw) - log_odds(ll); l_or = -F.logsigmoid(lo); loss = -lw + lam * l_or
loss.backward()
print(round(lo.item(), 4), round(l_or.item(), 4), round(loss.item(), 4))  # 1.2744 0.2466 0.5247
print(round(lw.grad.item(), 4), round(ll.grad.item(), 4))  # -1.0555 0.0313
x = torch.tensor(-1e-8)                               # chosen response almost certain
print(torch.log1p(-torch.exp(x)).item(), round(torch.log(-torch.expm1(x)).item(), 2))  # -inf -18.42
print(log_odds(torch.tensor(-200.)).item())  # -200.0
```

**Gotchas & Edge Cases:**

- **SFT dominates the gradient:** at $\lambda_{\mathrm{ORPO}} = 0.1$ the chosen side receives `-1.0555`, of which 1.0 is plain SFT, and the rejected side only `0.0313`. ORPO is mostly SFT with a small contrastive push.
- **The chosen text must be worth imitating:** because the SFT term copies $y_w$, a "less bad" chosen answer is learned as a target. DPO would only use it as a relative signal.
- **$\log(1 - P)$ needs care:** `log1p(-exp(x))` returns `-inf` when the chosen response is almost certain, while `log(-expm1(x))` gives `-18.42`. Compute the odds in FP32.
- **Use the mean log-prob:** with a summed log-prob of $-200$, $1 - P$ is 1 to machine precision and the log odds are just $-200$. The odds ratio then reduces to a plain likelihood ratio with a length bias.
- **A large $\lambda_{\mathrm{ORPO}}$ brings back DPO's problem:** in the paper's analysis, at 1.0 both chosen and rejected log-probs fall, while at 0.1 the chosen one rises. TRL calls this weight `beta`, with default 0.1 (as of 2026-12).
- **No reference, no KL bound:** ORPO saves the frozen model (2 forward passes per pair instead of 4), but nothing measures or limits drift from the starting checkpoint.
- **DPO likelihood displacement:** both log-probs sink and unseen text gains mass. Add an NLL term on the winner, use closer-to-policy data, or stop earlier.
- **DPO length drift:** if chosen answers are longer on average, outputs grow. Balance lengths, use a length-normalized objective, and report win rate at matched length.
- **DPO overfitting:** a training loss close to 0 with a flat evaluation win rate means memorized pairs. One epoch is HG's default; IPO or label smoothing caps the margin.
- **DPO off-distribution pairs:** when neither response is likely under $\pi_{\mathrm{ref}}$, the margin can be satisfied without changing what the model actually generates. Check the reference log-probs of the chosen responses first.
- **Preference tuning rarely adds capability:** pairs reorder what the model can already produce. Missing knowledge needs data or retrieval, not a stronger preference loss.

**See:** [SFT Objective and Completion-Only Masking](../04_llm_training/sft.md#sft-objective-and-completion-only-masking) · [Catastrophic Forgetting and Alignment Tax](../04_llm_training/sft.md#catastrophic-forgetting-and-alignment-tax) · [DPO Gradient Mechanics and Implicit Reward](#dpo-gradient-mechanics-and-implicit-reward) · [Alignment Tax, Mode Collapse, and Theoretical Limits](rlhf_pipeline.md#alignment-tax-mode-collapse-and-theoretical-limits) · **Learn more:** [ORPO](https://arxiv.org/abs/2403.07691) · [TRL ORPO Trainer](https://huggingface.co/docs/trl/en/orpo_trainer)
