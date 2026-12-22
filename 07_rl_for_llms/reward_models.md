# Reward Models and Verifiers
> Scope: Bradley-Terry preference fitting, reward-model readout and training tricks, PRM vs ORM (canonical), rule-based RLVR verifiers, multi-objective and listwise rewards, overoptimization · **Related:** [rlhf_pipeline.md](rlhf_pipeline.md) · [policy_optimization.md](policy_optimization.md) · [preference_optimization.md](preference_optimization.md) · **Source:** HG Ch. 10 + reward-modeling literature

### Bradley-Terry Pairwise Preference Modeling

**What:** Bradley-Terry (BT) gives each response a latent score and models the chance that one beats another as the sigmoid of the score difference. Maximum likelihood on (chosen, rejected) pairs is therefore logistic regression on score gaps, which turns human comparisons into a scalar reward.

**Why/When:** The loss behind most RLHF reward models, the assumption that lets DPO drop the reward model, and the statistics behind Elo-style chatbot leaderboards.

**Key eq:** Scores $r_\psi$, prompt $x$, chosen $y_w$, rejected $y_l$, sigmoid $\sigma(\cdot)$, any per-prompt offset $c(x)$:

$$
P(y_w \succ y_l \mid x) = \sigma(r_\psi(x, y_w) - r_\psi(x, y_l)) = \frac{e^{r_\psi(x, y_w)}}{e^{r_\psi(x, y_w)} + e^{r_\psi(x, y_l)}}
$$

$$
\mathcal{L}_{\mathrm{BT}} = -\mathbb{E}\left[\log \sigma(r_\psi(x, y_w) - r_\psi(x, y_l))\right], \qquad \mathcal{L}_{\mathrm{BT}}(r_\psi + c(x)) = \mathcal{L}_{\mathrm{BT}}(r_\psi)
$$

**Example:**

```python
import torch, torch.nn.functional as F
wins = torch.tensor([[0., 8, 9], [2, 0, 7], [1, 3, 0]])      # wins[i, j] = times i beat j
s = torch.zeros(3, requires_grad=True); opt = torch.optim.LBFGS([s], max_iter=100)
def nll(r): return -(wins * F.logsigmoid(r[:, None] - r[None, :])).sum() / wins.sum()
def closure(): opt.zero_grad(); loss = nll(s); loss.backward(); return loss
opt.step(closure); r = s.detach() - s.detach().mean()        # pick the zero-mean gauge
print([round(v, 3) for v in r.tolist()])  # [1.197, -0.179, -1.018]
print(round(nll(r).item(), 4), round(nll(r + 50).item(), 4))  # 0.4788 0.4788
print(round(torch.sigmoid(r[0] - r[2]).item(), 3))  # 0.902
```

**Gotchas & Edge Cases:**

- **The offset is free per prompt, not just globally:** adding 50 to every score leaves the loss at `0.4788`, and $c(x)$ may differ for every prompt. Comparing raw scores across prompts, checkpoints or reward models is meaningless; compare gaps within one prompt, or percentiles against a fixed reference set.
- **The scale is not free:** multiplying scores by $k$ changes every probability. A gap of 1 means $P = 0.731$ and a gap of 2.197 means $P = 0.9$, so rescaling a trained RM breaks its calibration and changes the effective KL weight in RL.
- **Perfect separation has no finite optimum:** if one item wins every comparison, its maximum-likelihood score is $+\infty$. Neural RMs show the same thing as scores that keep growing after training accuracy saturates; stop early or penalize score magnitude.
- **Cycles cannot be represented:** A over B, B over C, C over A with equal counts forces equal scores and $P = 0.5$ everywhere. A real intransitive preference looks like pure noise to a scalar RM.
- **Disconnected comparisons are not identified:** two groups of items never compared with each other have an arbitrary relative offset. Prompts are exactly such groups, which is why cross-prompt gaps carry no trained meaning.
- **Label noise sets a loss floor:** with 10% flipped labels, the best achievable loss is the label entropy, 0.325 nats, and the best pair accuracy is 90%. Training loss well below the floor is memorized noise.
- **Ties are not in the model:** use a soft target of 0.5 (which pulls the gap to 0), drop the pair, or use a tie-aware extension. Breaking ties at random only adds label noise.
- **Pooling hides disagreement:** BT assumes pairs are independent with one shared score. Mixing annotator groups with opposite tastes fits the average and under-serves both; log agreement and consider per-group or multi-attribute heads.
- **Position bias enters through collection:** raters and LLM judges favour a slot, often the first. Randomize the order, or label both orders and drop inconsistent pairs.
- **A single score is not a probability:** $\sigma(r_\psi(x, y))$ of one response is not the chance it is good, because the offset is arbitrary. Only differences go through the sigmoid.

**See:** [Value and Reward Heads](../03_transformers/prediction_heads.md#value-and-reward-heads) · [Logistic Regression](../01_classic_ml/linear_models.md#logistic-regression) · [MLE and MAP](../00_math/probability_stats.md#mle-and-map) · [Direct Preference Optimization](preference_optimization.md#direct-preference-optimization) · [Four-Model RLHF Pipeline](rlhf_pipeline.md#four-model-rlhf-pipeline) · **Learn more:** [Bradley-Terry model](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model)

---

### Reward Model Architectures and Training Tricks

**What:** A reward model is usually an SFT-initialized LLM whose vocabulary head is replaced by one linear unit, read at the last real token (the EOS) because only that position has seen the whole response. Centering, margins and length control then tame offset, over-confidence and verbosity bias.

**Why/When:** Training the scorer for PPO, RLOO, online DPO or Best-of-N, and debugging one that ranks held-out pairs well but misbehaves inside RL.

**Key eq:** Head $w \in \mathbb{R}^{d}$, last real position $t_{\mathrm{EOS}}$, gap $\Delta = r_w - r_l$, margin $m$, centering weight $c_{\mathrm{ctr}}$:

$$
r_\psi(x, y) = w^\top h_{t_{\mathrm{EOS}}}, \qquad \mathcal{L}_{\mathrm{logistic}} = -\log \sigma(\Delta - m), \qquad \mathcal{L}_{\mathrm{hinge}} = \max(0, m - \Delta)
$$

$$
\mathcal{L}_{\mathrm{TRL}} = -\log \sigma(\Delta) + c_{\mathrm{ctr}} (r_w + r_l)^2
$$

**Example:**

```python
import torch
EOS = PAD = 2                                                 # common setup: pad reuses eos
ids  = torch.tensor([[5, 6, 7, 2, 2, 2], [5, 6, 7, 8, 9, 2]])  # right-padded prompt + response
mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]])  # the real EOS keeps mask = 1
score = torch.arange(12.).view(2, 6)                          # scalar head output at every position
last = mask.size(1) - 1 - mask.flip(1).argmax(1)              # last real token, left or right pad
print(last.tolist(), score.gather(1, last[:, None]).squeeze(1).tolist())  # [3, 5] [3.0, 11.0]
print(score[:, -1].tolist())  # [5.0, 11.0]
print(((ids != PAD).sum(1) - 1).tolist())  # [2, 4]
```

**Gotchas & Edge Cases:**

- **Reading the last column scores a pad:** `score[:, -1]` returns position 5 for the short row instead of its EOS at position 3. The score is finite, so nothing crashes. Derive the index from the attention mask.
- **`pad_token = eos_token` breaks id-based lookup:** counting `ids != PAD` also skips the real EOS and lands one token early, at `[2, 4]` instead of `[3, 5]`. Hugging Face sequence-classification heads pick the rightmost token that differs from `pad_token_id`, so they read the pre-EOS token in this setup. Use a dedicated pad token, and the same readout in training and inference.
- **Truncated responses have no EOS:** the RM scores a mid-sentence state it never saw in training, and can score it highly. Assign a fixed penalty or mask such rollouts, and log the truncation rate.
- **Length bias is learned, then exploited:** annotators prefer longer answers, so score correlates with token count and RL finds that direction first. Check the score-length correlation within each prompt, balance lengths across chosen and rejected, or regress length out on held-out data.
- **Dividing the score by length is ill-defined:** the offset is arbitrary. Scores `(2, 0.4)` at lengths `(200, 50)` give ratios `(0.010, 0.008)`; add 10 to both scores and the ratios become `(0.060, 0.208)`, which flips the ranking.
- **Centering fixes the gauge, not the ranking:** TRL penalizes the squared **sum** $(r_w + r_l)^2$ and recommends a coefficient of `1e-2` (as of 2026-12). It stops drift but improves no preference, and it is redundant downstream of GRPO, whose group mean removes the offset anyway.
- **The two margins behave differently:** the logistic margin shifts the curve and always keeps a non-zero gradient, while the hinge goes exactly to zero once $\Delta \ge m$. A large fixed $m$ on near-tie pairs forces false confidence.
- **Score in FP32:** BF16 spacing between 8 and 16 is 0.0625, so 8.03 and 8.05 become `8.0` and `8.0625`. Small quality gaps turn into ties or fake jumps before advantage normalization.
- **Template mismatch shifts every score:** a doubled BOS, a missing system prompt or a different chat template between RM training and RL scoring is a silent distribution shift. Tokenize through one shared function.
- **Default learning rate:** TRL's `RewardConfig` lists `1e-4` (as of 2026-12), while HG's recipe uses `1e-5` for a full 8B fine-tune. Set it explicitly, and expect overfitting after 1 to 2 epochs.

**See:** [Value and Reward Heads](../03_transformers/prediction_heads.md#value-and-reward-heads) · [Special Tokens and Chat Templates](../03_transformers/tokenization.md#special-tokens-and-chat-templates) · [Causal and Padding Masks](../03_transformers/attention.md#causal-and-padding-masks) · [Bradley-Terry Pairwise Preference Modeling](#bradley-terry-pairwise-preference-modeling) · **Learn more:** [TRL Reward Modeling](https://huggingface.co/docs/trl/en/reward_trainer)

---

### Outcome vs Process Reward Models

**What:** An outcome reward model (ORM) predicts from the finished solution whether the final answer is correct. A process reward model (PRM) scores every reasoning step given the steps before it, then reduces the step scores to one number. PRMs localize errors, at the price of step labels that are costly or noisy.

**Why/When:** Reranking and step-level search on math and code, and dense rewards for long reasoning. Best-of-N selection itself is covered in [Best-of-N Sampling and Majority Voting](../08_reasoning/test_time_scaling.md#best-of-n-sampling-and-majority-voting).

**Key eq:** Steps $s_{1:K}$, step score $p_k$, step-correctness indicator $c_k$, final answer $a$, gold answer $a^\ast$, and answers $a_1, \dots, a_N$ reached by $N$ completions sampled from step $k$:

$$
\mathrm{ORM}(x, y) = P(a = a^\ast \mid x, y), \qquad p_k = P(c_k = 1 \mid x, s_{1:k}), \qquad R_{\mathrm{prod}} = \prod_{k=1}^{K} p_k, \quad R_{\mathrm{min}} = \min_{k} p_k
$$

$$
y_k^{\mathrm{soft}} = \frac{1}{N} \sum_{j=1}^{N} \mathbf{1}[a_j = a^\ast], \qquad y_k^{\mathrm{hard}} = \mathbf{1}[y_k^{\mathrm{soft}} \gt 0]
$$

**Example:**

```python
import numpy as np
agg = lambda p: [round(float(f(p)), 3) for f in (np.prod, np.min, np.mean)]   # p = P(step ok)
print(agg([0.95, 0.90, 0.95]))  # [0.812, 0.9, 0.933]
print(agg([0.97] * 12))  # [0.694, 0.97, 0.97]
print(agg([0.99, 0.30, 0.99, 0.99]))  # [0.291, 0.3, 0.818]
hits = np.array([0, 0, 1, 0, 0, 0, 0, 0])      # 8 completions from one step: gold answer reached?
print(int(hits.any()), hits.mean())  # 1 0.125
```

**Gotchas & Edge Cases:**

- **The product penalizes length:** twelve steps at 0.97 multiply to `0.694`, below three shakier steps at `0.812`. The min reverses that order (`0.97` vs `0.9`). Choose the reduction deliberately and never compare product scores across very different step counts.
- **The mean hides the fatal step:** one step at 0.30 among three at 0.99 still averages `0.818`, yet a single wrong step usually ruins the answer. Prefer min or product for selection.
- **Published choices differ:** Lightman et al. use the product with neutral steps counted as positive (78.2% vs 77.6% for the min), while Math-Shepherd uses the min. Copying a threshold from one to the other is wrong.
- **Read the headline number correctly:** on the MATH subset, 78.2% (PRM), 72.4% (ORM) and 69.6% (majority vote) are best-of-1860 **selection** results. They do not show that PRM rewards beat ORM rewards inside an RL loop.
- **ORMs reward lucky reasoning:** a flawed derivation that lands on the right answer gets label 1. This false-positive rate is highest when the answer space is small (yes/no, multiple choice, small integers).
- **Monte Carlo labels measure recoverability, not correctness:** the hard label is 1 if any of 8 completions succeeds, although the soft value is only `0.125`. A strong completer rescues a wrong step, and a weak one fails after a correct step. At $N = 8$ the soft label's standard error reaches 0.18.
- **Labels go stale with the completer:** step values are defined under the policy that generated the completions. Re-estimate after the generator changes much.
- **Adding step scores to the reward changes the optimum:** the policy can farm many trivial, obviously correct steps. Only a potential difference $\gamma \Phi(s') - \Phi(s)$ (with $\gamma$ the discount) preserves the optimal policy.
- **Scores after the first error are extrapolation:** PRM800K-style supervision stops at the first incorrect step, so later step scores have no training signal. Truncate there or use the min.
- **Step boundaries are part of the model:** a PRM trained on newline-separated steps misfires when the policy writes long paragraphs or different markers. Read the score at the same delimiter token used in training.
- **Cost depends on use:** scoring all steps of a finished solution takes one causal forward pass, but step-level beam search calls the PRM at every expansion.

**See:** [Potential-Based Reward Shaping](../06_rl/exploration_rewards.md#potential-based-reward-shaping) · [Long-Horizon Credit Assignment and Step Rewards](agentic_rl.md#long-horizon-credit-assignment-and-step-rewards) · [Chain-of-Thought and Self-Consistency](../04_llm_training/prompting.md#chain-of-thought-and-self-consistency) · [Rule-Based Verifiers for RLVR](#rule-based-verifiers-for-rlvr) · **Learn more:** [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) · [Math-Shepherd](https://arxiv.org/abs/2312.08935)

---

### Rule-Based Verifiers for RLVR

**What:** Reinforcement learning with verifiable rewards (RLVR) replaces the learned reward model with a program: parse the final answer, normalize it, compare it with ground truth, or run unit tests. It removes reward-model error, but the parser and the test suite become the attack surface.

**Why/When:** Math, code, format and instruction-constraint training, as in DeepSeek-R1 and Tülu 3, where correctness can be checked cheaply and automatically.

**Key eq:** Parser $\mathrm{ext}(y)$ returning an answer or $\varnothing$, normalizer $\nu$, gold answer $a^\ast$, tests $u_1, \dots, u_M$:

$$
R_{\mathrm{math}} = \mathbf{1}[\mathrm{ext}(y) \ne \varnothing] \cdot \mathbf{1}[\nu(\mathrm{ext}(y)) = \nu(a^\ast)], \qquad R_{\mathrm{code}} = \prod_{m=1}^{M} \mathbf{1}[u_m(y) = 1]
$$

**Example:**

```python
import re
from fractions import Fraction
def norm(s):
    s = s.strip().rstrip(".").replace(",", "")
    try: return Fraction(s)                                   # exact: "0.50" == "1/2"
    except (ValueError, ZeroDivisionError): return s
def verify(text, gold):
    hits = re.findall(r"<answer>(.*?)</answer>", text, re.S)
    return float(len(hits) == 1 and norm(hits[0]) == norm(gold))   # exactly one final answer
print(verify("<answer>1,000</answer>", "1000"), verify("<answer>0.50</answer>", "1/2"))  # 1.0 1.0
print(verify("<answer>3</answer><answer>4</answer>", "4"), verify("It is 4.", "4"))  # 0.0 0.0
print(verify("<answer>1,2</answer>", "12"))  # 1.0
```

**Gotchas & Edge Cases:**

- **Normalization errs both ways:** stripping commas fixes `1,000` but also makes the pair `1,2` equal to `12`, a false positive that returns `1.0` above. Match on the expected answer type (integer, tuple, set, interval) before normalizing.
- **False negatives punish correct reasoning:** string equality rejects `0.50` against `1/2`, and `Fraction` raises on `50%` or `\frac{1}{2}`. Hand-audit a sample of zero-reward rollouts at every checkpoint, not only at launch.
- **Answer spraying:** taking the first, last or any matching tag lets the policy emit several candidates. Require exactly one final answer, as the example does.
- **Exit code 0 is not a pass:** if the harness appends asserts to the submission and checks only the return code, a submission calling `sys.exit(0)` never reaches the asserts and still "passes". Run tests from a separate process that must print an unpredictable success token.
- **Fractional test credit invites partial hacks:** `passed / M` rewards hard-coding the visible cases. Prefer all-or-nothing plus hidden tests, and guard $M = 0$ (divides by zero in `passed / M`, and the empty product equals `1`, silently passing everything).
- **Format reward can dominate:** if tags alone earn as much as correctness, the policy learns empty, well-formed answers. Keep format small, or multiply it in as a gate.
- **Never `eval` model output:** parsing answers with Python `eval` or an unrestricted symbolic parser runs attacker-controlled text and can hang on huge exponents. Sandbox it, set a timeout, and score timeouts as failures.
- **Reward convention matters without a baseline:** with plain REINFORCE, 0/1 rewards give no gradient to failures, while DAPO's $\pm 1$ pushes them down. Group-centred methods cancel the shift, but Dr. GRPO and RLOO still feel the doubled scale.
- **Hard prompts give no signal:** at a 5% pass rate and 8 rollouts, 66% of groups are all wrong and yield zero advantage. Filter by pass rate, add curriculum, or raise the group size.
- **Verifiable is not the goal itself:** an exact-match reward is indifferent to unsafe, unreadable or language-switching reasoning. Track those separately.

**See:** [RLHF vs RLVR Paradigms](rlhf_pipeline.md#rlhf-vs-rlvr-paradigms) · [Programmatic Verifier Co-Generation](synthetic_data.md#programmatic-verifier-co-generation) · [Sandboxed Execution Environments and Determinism](agentic_rl.md#sandboxed-execution-environments-and-determinism) · [Structured Output Prompting](../04_llm_training/prompting.md#structured-output-prompting) · [Reward Hacking and Specification Gaming](../06_rl/exploration_rewards.md#reward-hacking-and-specification-gaming) · **Learn more:** [Tülu 3 (RLVR)](https://arxiv.org/abs/2411.15124)

---

### Multi-Objective and Listwise Reward Aggregation

**What:** Real training mixes several rewards (correctness, style, safety), so the aggregation rule decides which one the policy follows. Listwise models such as Plackett-Luce generalize Bradley-Terry from pairs to full rankings, choosing the best remaining item by softmax at each position.

**Why/When:** Combining verifiers with learned RMs in GRPO, and training RMs on ranked groups of 4 to 8 responses instead of isolated pairs.

**Key eq:** Reward $n$ of response $i$ is $r_n^{(i)}$, with group mean $\mu_n$, group std $s_n$ (divisor $G - 1$ in the example below, or $G$ in population-std implementations), weight $w_n$, and batch mean/std $\mu_{\mathcal{B}}, s_{\mathcal{B}}$; ranking $\pi$ lists items best to worst:

$$
A_{\mathrm{sum}}^{(i)} = \frac{\sum_n w_n r_n^{(i)} - \mu}{s + \epsilon_{\mathrm{std}}}, \qquad \tilde A_{\mathrm{GDPO}}^{(i)} = \sum_n w_n \frac{r_n^{(i)} - \mu_n}{s_n + \epsilon_{\mathrm{std}}}, \qquad A_{\mathrm{GDPO}}^{(i)} = \frac{\tilde A_{\mathrm{GDPO}}^{(i)} - \mu_{\mathcal{B}}}{s_{\mathcal{B}} + \epsilon_{\mathrm{std}}}
$$

$$
P_{\mathrm{PL}}(\pi \mid x) = \prod_{i=1}^{K-1} \frac{e^{r(y_{\pi(i)})}}{\sum_{j=i}^{K} e^{r(y_{\pi(j)})}}, \qquad K = 2: \quad P_{\mathrm{PL}} = \sigma(r(y_{\pi(1)}) - r(y_{\pi(2)}))
$$

**Example:**

```python
import torch
z = lambda v: (v - v.mean()) / (v.std() + 1e-6)               # std divisor N-1
correct = torch.tensor([1., 1., 0., 0.]); style = torch.tensor([9., 1., 9., 1.])   # style is 0-10
show = lambda v: [round(x, 2) for x in v.tolist()]
print(show(z(correct + 0.3 * style)))  # [1.13, -0.47, 0.47, -1.13]
print(show(z(correct) + 0.3 * z(style)))  # [1.13, 0.61, -0.61, -1.13]
def pl_nll(r):                                                # r sorted best -> worst
    return -sum(r[i] - torch.logsumexp(r[i:], 0) for i in range(len(r) - 1))
r = torch.tensor([2.0, 1.0, 0.0])
print(round(pl_nll(r).item(), 4), round(pl_nll(r + 7).item(), 4))  # 0.7209 0.7209
print(round(pl_nll(r[:2]).item(), 4), round(-torch.nn.functional.logsigmoid(r[0] - r[1]).item(), 4))  # 0.3133 0.3133
```

**Gotchas & Edge Cases:**

- **Raw sums follow the widest scale:** with a 0 to 10 style score at weight 0.3, the correct but plain answer gets advantage `-0.47` and the wrong but stylish one `+0.47`. Normalizing each reward first (GDPO) restores `+0.61` and `-0.61`.
- **Normalizing a sum erases which goal was met:** summed rewards `(0, 1)` and `(0, 2)` produce identical normalized advantages, so meeting one objective and meeting both look the same.
- **Weights do not transfer:** after per-reward normalization every term has unit spread, so $w_n$ is a relative importance. Weights tuned on raw sums silently mean something else.
- **Constant rewards need a guard:** if every response in a group satisfies the format check, that term's std is 0. A tiny $\epsilon$ can then turn float residue into a large fake advantage.
- **Compensation is often undesirable:** a weighted sum lets high helpfulness buy off a safety violation. Use a gate (multiply by the safety indicator), a constraint, or lexicographic order for hard requirements.
- **Averaging an ensemble keeps shared errors:** RMs fine-tuned from one base model make correlated mistakes, so the mean removes only independent noise. Taking the minimum is more conservative.
- **Plackett-Luce has the BT gauge freedom:** adding 7 to all scores leaves the loss at `0.7209`, so listwise training does not yield an absolute reward scale either.
- **Rankings are directional:** Plackett-Luce picks best first. For scores `(3, 1, 0)` the NLL is 0.483, but fitting the reversed ranking with negated scores gives 0.476. Mixing worst-first data into a best-first loss is a silent bug.
- **Pairs from one ranking are not independent:** ranking 5 items yields 10 pairs from one judgement. Summing 10 BT losses overstates the evidence and overweights long lists.
- **Partial rankings and ties:** for a top-3 of 8, keep only the first three factors, each with **all** remaining items in its denominator. Plain Plackett-Luce has no ties; drop them or break them at random.
- **Rank-only advantages discard margins:** replacing scores by ranks resists miscalibrated RMs, but gives a near-tie the same push as a large gap.

**See:** [Group Relative Policy Optimization](policy_optimization.md#group-relative-policy-optimization) · [Bradley-Terry Pairwise Preference Modeling](#bradley-terry-pairwise-preference-modeling) · [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · [Helpfulness-Safety Tradeoff and Over-Refusal](../04_llm_training/hallucination_safety.md#helpfulness-safety-tradeoff-and-over-refusal) · **Learn more:** [GDPO (arXiv:2601.05242)](https://arxiv.org/abs/2601.05242) · [TRL GRPO Trainer](https://huggingface.co/docs/trl/en/grpo_trainer)

---

### Reward Overoptimization and Goodhart Dynamics

**What:** Optimizing hard against a proxy reward first raises true quality, then lowers it while the proxy keeps climbing. Gao et al. fit the true ("gold") reward as a function of distance from the initial policy, $d = \sqrt{D_{\mathrm{KL}}(\pi \Vert \pi_{\mathrm{init}})}$, with one curve for best-of-n and another for RL.

**Why/When:** Choosing a KL budget, a best-of-n size or an early-stopping point, and explaining why a rising reward curve comes with worse human evaluations. The Best-of-N KL formula is exact when no ties occur among the $n$ samples (duplicates included) and is an upper bound otherwise.

**Key eq:** Fitted coefficients $\alpha_{\mathrm{RM}}, \beta_{\mathrm{RM}}$ (one pair per method; unrelated to the learning rate or to $\beta_{\mathrm{KL}}$):

$$
R_{\mathrm{BoN}}(d) = d(\alpha_{\mathrm{BoN}} - \beta_{\mathrm{BoN}} d), \quad d^\ast = \frac{\alpha_{\mathrm{BoN}}}{2 \beta_{\mathrm{BoN}}}, \qquad R_{\mathrm{RL}}(d) = d(\alpha_{\mathrm{RL}} - \beta_{\mathrm{RL}} \log d), \quad d^\ast = e^{\alpha_{\mathrm{RL}} / \beta_{\mathrm{RL}} - 1}
$$

$$
D_{\mathrm{KL}}(\pi_{\mathrm{BoN}} \Vert \pi_{\mathrm{init}}) = \log n - \frac{n - 1}{n}
$$

**Example:**

```python
import math
a_bon, b_bon, a_rl, b_rl = 1.0, 0.25, 1.0, 0.5                # toy coefficients, not fitted values
bon = lambda d: d * (a_bon - b_bon * d)                       # d = sqrt(KL(pi || pi_init))
rl = lambda d: d * (a_rl - b_rl * math.log(d))
d1, d2 = a_bon / (2 * b_bon), math.exp(a_rl / b_rl - 1)       # stationary points
print(d1, d1 ** 2, bon(d1), bon(2 * d1))  # 2.0 4.0 1.0 0.0
print(round(d2, 3), round(d2 ** 2, 3), round(rl(d2), 3))  # 2.718 7.389 1.359
kl_bon = lambda n: math.log(n) - (n - 1) / n                  # exact KL of best-of-n without ties, in nats
print([round(kl_bon(n), 3) for n in (1, 4, 16, 64, 1024)])  # [0.0, 0.636, 1.835, 3.175, 5.932]
print(next(n for n in range(1, 10**6) if kl_bon(n) >= d1 ** 2))  # 148
```

**Gotchas & Edge Cases:**

- **The quadratic is the best-of-n law only:** $\alpha_{\mathrm{BoN}} d - \beta_{\mathrm{BoN}} d^2$ does not describe RL, whose fitted form is $d(\alpha_{\mathrm{RL}} - \beta_{\mathrm{RL}} \log d)$. Coefficients from one cannot be reused in the other.
- **$d$ is the square root of the KL:** in the toy example the peak sits at $d = 2$, which is 4 nats, not 2. Plotting against raw KL changes the shape of the curve.
- **Past the peak you give everything back:** the best-of-n curve returns to 0 at $2 d^\ast$ (here $d = 4$, 16 nats), and beyond that the policy is worse than where it started.
- **The proxy curve does not show the peak:** proxy reward keeps rising while gold falls, so training reward alone cannot tell you when to stop. Track an independent judge, human samples or a held-out RM.
- **Best-of-n drifts slowly:** its KL is only `3.175` nats at $n = 64$ and `5.932` at $n = 1024$. Reaching 4 nats takes $n = 148$. Exact when no ties occur among the $n$ samples (duplicates included); otherwise an upper bound, and a pass/fail verifier saturates at $\ln(1/p)$ (see [Best-of-N Sampling and Majority Voting](../08_reasoning/test_time_scaling.md#best-of-n-sampling-and-majority-voting)). RL has no such logarithmic brake, so watch its KL directly.
- **KL is not a common currency:** at equal KL, RL both optimizes and overoptimizes more slowly than best-of-n. Do not compare methods at matched KL and conclude that one is safer.
- **A KL penalty may act like early stopping:** in Gao et al. it did not measurably improve the gold-vs-KL frontier, although they note this could be hyperparameter-sensitive. It limits how far you go rather than fixing the RM.
- **More RM data first:** below roughly 2,000 comparisons their RMs stayed close to chance. Beyond that, more data and more RM parameters both improved peak gold reward, while policy size had only a weak effect.
- **Per-token vs per-sequence KL:** $D_{\mathrm{KL}}$ here is the whole-response sum. A logged mean of 0.02 nats per token over 300 tokens is already 6 nats.
- **Code edge case:** $d \log d \to 0$ as $d \to 0$, but `d * math.log(d)` raises at `d = 0`. Special-case the starting point.
- **Refresh the RM on-policy:** its errors concentrate where the policy has moved. Label fresh samples from the current policy and retrain; ensembles help only against errors the members do not share.

**See:** [KL-Regularized Objective and Optimal Policy](rlhf_pipeline.md#kl-regularized-objective-and-optimal-policy) · [Reward Hacking and Specification Gaming](../06_rl/exploration_rewards.md#reward-hacking-and-specification-gaming) · [KL Divergence](../00_math/information_theory.md#kl-divergence) · [Sampling Diversity and Best-of-N Link](../04_llm_training/decoding.md#sampling-diversity-and-best-of-n-link) · [Best-of-N Sampling and Majority Voting](../08_reasoning/test_time_scaling.md#best-of-n-sampling-and-majority-voting) · **Learn more:** [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) · [Goodhart's law](https://en.wikipedia.org/wiki/Goodhart%27s_law)
