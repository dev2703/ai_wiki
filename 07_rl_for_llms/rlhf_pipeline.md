# RLHF Pipeline and Alignment Foundations
> Scope: token-level MDP, the four-model RLHF setup, KL-regularized objective, RLHF vs RLVR, alignment limits · **Related:** [reward_models.md](reward_models.md) · [policy_optimization.md](policy_optimization.md) · [rl_training_systems.md](rl_training_systems.md) · **Source:** HG Ch. 4 and §8.7 + post-training literature

### Text Generation as a Token-Level MDP

**What:** Autoregressive generation is a finite-horizon Markov Decision Process: the state is the prompt plus tokens so far, the action is the next token, the transition appends it, and the LLM softmax is the policy. Reward usually arrives only when the response ends.

**Why/When:** The bridge that lets policy gradients (PPO, GRPO, RLOO, REINFORCE++) fine-tune a language model without a separate policy network.

**Key eq:** Prompt $x$, response $y_{1:T}$, vocabulary $\mathcal{V}$, discount $\gamma = 1$, baseline $b_t$, return-to-go $G_t$:

$$
s_t = (x, y_{1:t-1}), \quad a_t = y_t \in \mathcal{V}, \quad \pi_\theta(y \mid x) = \prod_{t=1}^{T} \pi_\theta(y_t \mid x, y_{1:t-1})
$$

$$
\nabla_\theta J = \mathbb{E}_{y \sim \pi_\theta}\left[\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(y_t \mid s_t) \left(G_t - b_t\right)\right]
$$

**Example:**

```python
import torch
logits = torch.zeros(1, 6, 8)                  # [B, L, V]: uniform over V=8
ids = torch.tensor([[1, 2, 3, 4, 5, 0]])       # 3 prompt tokens, then 4, 5, EOS=0
mask = torch.tensor([[0, 0, 1, 1, 1]])         # response targets AFTER the shift
logp = logits[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
rew = torch.zeros(1, 5); rew[0, -1] = 1.0      # sparse terminal reward
G = rew.flip(1).cumsum(1).flip(1) * mask       # gamma = 1 return-to-go
print(G.tolist())                              # [[0.0, 0.0, 1.0, 1.0, 1.0]]
print(round((logp * mask).sum().item(), 4))    # -6.2383
print([round(0.99 ** k, 4) for k in (10, 1000)])  # [0.9044, 0.0]
```

**Gotchas & Edge Cases:**

- **Off-by-one shift:** logits at position $t-1$ score token $t$. Gathering `logits[:, t]` with `ids[:, t]` trains the model to repeat its input; slice `logits[:, :-1]` against `ids[:, 1:]`.
- **Prompt and padding in the loss:** only sampled response tokens are actions. Unmasked prompt, pad or (in agentic runs) tool-output tokens receive reward credit for text the policy never chose.
- **Discount below 1 erases long reasoning:** with $\gamma = 0.99$ a terminal reward 1000 tokens away is multiplied by about $4 \times 10^{-5}$. Use $\gamma = 1$ for finite responses; $\gamma \lt 1$ is an implicit length penalty.
- **Truncation is not termination:** a response cut at `max_tokens` has no EOS and often no final answer. Decide explicitly (zero reward, mask out, or bootstrap with a critic) and log the truncation rate.
- **Deterministic transition, stochastic everything else:** appending a token is deterministic, but sampled actions, LLM judges, flaky unit tests and agentic tool outputs are not, so one rollout per prompt gives a very noisy return.
- **Behaviour policy differs from the softmax:** temperature, top-p, top-k, repetition penalties and grammar constraints sample from a distribution $\mu \ne \pi_\theta$. Record the log-prob under what was actually sampled, or turn the filters off during rollouts.
- **Terminal reward gives no token credit:** every token shares the same $G_t = r$, so one arithmetic slip and a correct derivation are punished alike. Use a baseline to cut variance, or step-level process rewards.
- **Left padding for batched generation:** right-padded prompts generate from pad tokens. Left-pad, pass the attention mask and matching position ids, then re-check indices if the training collator right-pads.
- **Dropout in log-prob passes:** `train()` mode with dropout makes the rollout and update log-probs disagree at identical weights. Set dropout to 0 for RL.

**See:** [Markov Decision Processes and Returns](../06_rl/mdp_foundations.md#markov-decision-processes-and-returns) · [Temperature Scaling and Stochastic Sampling](../04_llm_training/decoding.md#temperature-scaling-and-stochastic-sampling) · [Log-Derivative Trick](../00_math/calculus_autodiff.md#log-derivative-trick) · [Token-Level LLM PPO and KL Penalty Variants](policy_optimization.md#token-level-llm-ppo-and-kl-penalty-variants) · **Learn more:** [Deep RL from Human Preferences (arXiv:1706.03741)](https://arxiv.org/abs/1706.03741)

---

### Four-Model RLHF Pipeline

**What:** PPO-style RLHF runs four networks: the trainable **actor** $\pi_\theta$, a frozen SFT **reference** $\pi_{\mathrm{ref}}$ anchoring the KL penalty, a trainable **critic** $V_\phi$ estimating return per token, and a frozen **reward model** $r_\psi$ scoring finished responses. Stages: SFT, reward-model training, RL, then evaluation and iteration.

**Why/When:** The InstructGPT recipe for chat alignment, and the baseline that DPO, GRPO and RLOO simplify by dropping models.

**Key eq:** Per-token reward fed to GAE, with $\beta_{\mathrm{KL}}$ the KL weight and $\mathbb{1}$ the indicator of the final token:

$$
r_t = \mathbb{1}[t = T] \cdot r_\psi(x, y) - \beta_{\mathrm{KL}} \log \frac{\pi_\theta(y_t \mid s_t)}{\pi_{\mathrm{ref}}(y_t \mid s_t)}
$$

**Example:**

```python
import torch
lp     = torch.tensor([-1.0, -0.5, -2.0])    # actor pi_theta: trained
lp_ref = torch.tensor([-1.5, -0.5, -1.0])    # reference pi_ref: frozen SFT copy
V      = torch.tensor([ 0.5,  0.8,  1.0])    # critic V_phi(s_t): trained
beta, rm = 0.1, 2.0                          # KL weight; frozen reward model score
r = -beta * (lp - lp_ref); r[-1] += rm
G = r.flip(0).cumsum(0).flip(0)              # gamma = lambda_GAE = 1
print([round(v, 2) for v in r.tolist()])         # [-0.05, -0.0, 2.1]
print([round(v, 2) for v in G.tolist()])         # [2.05, 2.1, 2.1]
print([round(v, 2) for v in (G - V).tolist()])   # [1.55, 1.3, 1.1]
```

**Gotchas & Edge Cases:**

- **Reference is not the old policy:** $\pi_{\mathrm{ref}}$ anchors the KL term and stays frozen; $\pi_{\theta_{\mathrm{old}}}$ is the rollout-time actor in the PPO ratio and changes every iteration. Swapping them silently removes one of the two constraints.
- **Critic is a separate training problem:** an untrained critic injects noise into advantages. Stiennon et al. and InstructGPT initialize it from the reward model; a shared actor-critic backbone saves memory but lets value-loss gradients damage the policy.
- **Models need not match in size:** InstructGPT trained a 175B actor with 6B reward and value models. Size the reward model for judgement quality and throughput, not symmetry.
- **Reward offset is arbitrary:** pairwise-trained scores are shift-invariant, so normalize before RL (InstructGPT biases the reward model so labeler demonstrations average 0). An unnormalized offset destabilizes the critic and interacts with length.
- **Frozen means eval mode:** reference and reward model need `eval()`, no gradients and an identical chat template and tokenizer. A template mismatch changes scores and KL without any error.
- **SFT sets the starting support:** RL mostly reweights behaviour the SFT policy can already sample. If no rollout ever succeeds, there is no reward signal; fix SFT or the task difficulty first.
- **KL drift needs a dashboard:** HG suggests watching sequence KL to the reference around 3–10 nats, with more than 15 as an explosion warning. Treat these as heuristics that scale with response length.
- **Variants drop models, not the problem:** GRPO and RLOO remove the critic, RLVR replaces the reward model with a verifier, DPO drops online rollouts. Each still needs a reward or preference signal and usually a reference anchor.

**See:** [Value and Reward Heads](../03_transformers/prediction_heads.md#value-and-reward-heads) · [Bradley-Terry Pairwise Preference Modeling](reward_models.md#bradley-terry-pairwise-preference-modeling) · [Token-Level LLM PPO and KL Penalty Variants](policy_optimization.md#token-level-llm-ppo-and-kl-penalty-variants) · [Four-Model Memory Footprint and Placement](rl_training_systems.md#four-model-memory-footprint-and-placement) · [SFT as RL Ceiling and Format Priming](../04_llm_training/sft.md#sft-as-rl-ceiling-and-format-priming) · **Learn more:** [InstructGPT (arXiv:2203.02155)](https://arxiv.org/abs/2203.02155) · [Learning to Summarize from Human Feedback (arXiv:2009.01325)](https://arxiv.org/abs/2009.01325) · [Hugging Face: Illustrating RLHF](https://huggingface.co/blog/rlhf)

---

### KL-Regularized Objective and Optimal Policy

**What:** RLHF maximizes reward minus a KL penalty toward a reference. With unrestricted policies the optimum has a closed form: the reference reweighted by exponentiated reward. $\beta_{\mathrm{KL}}$ sets how far probability mass can move from the reference.

**Why/When:** Underlies the PPO KL term, DPO's implicit reward, rejection-sampling targets and every analysis of reward overoptimization.

**Key eq:**

$$
J(\pi) = \mathbb{E}_{y \sim \pi}\left[r(x, y)\right] - \beta_{\mathrm{KL}} D_{\mathrm{KL}}\left(\pi(\cdot \mid x) \Vert \pi_{\mathrm{ref}}(\cdot \mid x)\right)
$$

$$
\pi^{\ast}(y \mid x) = \frac{1}{Z(x)} \pi_{\mathrm{ref}}(y \mid x) \exp\left(\frac{r(x, y)}{\beta_{\mathrm{KL}}}\right), \qquad Z(x) = \mathbb{E}_{y \sim \pi_{\mathrm{ref}}}\left[\exp\left(\frac{r(x, y)}{\beta_{\mathrm{KL}}}\right)\right]
$$

**Example:**

```python
import numpy as np
ref, r = np.array([0.5, 0.3, 0.2]), np.array([0.0, 1.0, 2.0])
kl = lambda p, q: float((p * np.log(p / q)).sum())
for beta in (10.0, 1.0, 0.1):
    pi = ref * np.exp((r - r.max()) / beta); pi /= pi.sum()
    print(beta, pi.round(3).tolist(), round(float((pi - ref) @ r), 4),
          round(beta * (kl(pi, ref) + kl(ref, pi)), 4))  # gain == beta * Jeffreys
# 10.0 [0.465, 0.308, 0.227] 0.0623 0.0623
# 1.0 [0.179, 0.292, 0.529] 0.6501 0.6501
# 0.1 [0.0, 0.0, 1.0] 1.2999 1.2999
```

**Gotchas & Edge Cases:**

- **Direction matters:** the penalty is reverse KL, $D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\mathrm{ref}})$, sampled from the policy, so it is mode-seeking. Forward KL needs reference samples and covers mass instead.
- **Only $r / \beta_{\mathrm{KL}}$ matters:** multiplying reward scores by 10 is the same as dividing $\beta_{\mathrm{KL}}$ by 10. Re-tune $\beta_{\mathrm{KL}}$ after any reward-model retrain or reward normalization change.
- **Prompt-only offsets cancel:** adding $c(x)$ to the reward leaves $\pi^{\ast}$ unchanged because $Z(x)$ absorbs it. It still changes critic targets and unbaselined gradient variance.
- **No mass outside the reference support:** $\pi^{\ast}$ is zero wherever $\pi_{\mathrm{ref}}$ is zero, and near-zero reference probability needs a very large reward to overcome.
- **Extremes are degenerate:** $\beta_{\mathrm{KL}} \to \infty$ returns the reference; $\beta_{\mathrm{KL}} \to 0$ collapses onto the best-scoring response inside the support, including any reward-model exploit.
- **The closed form is an ideal:** it assumes any conditional distribution is representable and optimization converges. PPO, GRPO and DPO with shared weights and finite samples land below this frontier.
- **Per-token estimates are noisy:** $\log \pi_\theta - \log \pi_{\mathrm{ref}}$ on a sampled token is unbiased for sequence KL after summing and averaging, yet individual values are often negative. That is not a bug.
- **KL in reward differs from KL in loss:** in the reward it propagates through returns and advantages to earlier tokens; as a loss term it regularizes each state directly. Adding both double-penalizes.
- **Published values do not transfer:** InstructGPT used $\beta_{\mathrm{KL}} = 0.02$, Stiennon et al. 0.05 and DeepSeek-R1-Zero 0.001 (with periodic reference replacement), under different reward scales and estimators.

**See:** [KL Divergence](../00_math/information_theory.md#kl-divergence) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · [Token-Level LLM PPO and KL Penalty Variants](policy_optimization.md#token-level-llm-ppo-and-kl-penalty-variants) · [Reward Overoptimization and Goodhart Dynamics](reward_models.md#reward-overoptimization-and-goodhart-dynamics) · **Learn more:** [Learning to Summarize from Human Feedback (arXiv:2009.01325)](https://arxiv.org/abs/2009.01325) · [DeepSeek-R1 (arXiv:2501.12948)](https://arxiv.org/abs/2501.12948)

---

### RLHF vs RLVR Paradigms

**What:** **RLHF** optimizes a learned proxy of human (or AI) preferences to align behaviour. **RLVR** (RL from verifiable rewards) optimizes programmatic checks such as answer matching or unit tests to grow capability. Both share the policy, policy-gradient update and usually a KL anchor; the reward source differs.

**Why/When:** RLHF for helpfulness, safety and style; RLVR for math, code and agentic reasoning (DeepSeek-R1-style training).

**Key eq:**

$$
r_{\mathrm{RLHF}}(x, y) = r_\psi(x, y) \in \mathbb{R}, \qquad r_{\mathrm{RLVR}}(x, y) = \mathbb{1}\left[\mathrm{verify}(x, y)\right] \in \lbrace 0, 1 \rbrace
$$

**Example:**

```python
import re
def verify(completion, gold):            # RLVR reward: exact match on the last box
    boxes = re.findall(r"\\boxed\{([^{}]*)\}", completion)
    return float(bool(boxes) and boxes[-1].strip() == gold)
cases = [r"so \boxed{42}",               # correct
         r"so \boxed{42.0}",             # false negative: string compare
         "the answer is 42",             # false negative: format
         r"\boxed{7} or \boxed{42}"]     # hedging passes: exploit
print([verify(c, "42") for c in cases])  # [1.0, 0.0, 0.0, 1.0]
```

**Gotchas & Edge Cases:**

- **Verifiable is not unhackable:** models special-case visible tests, edit test files, hard-code outputs or emit many guesses. Use hidden tests, sandboxing and single-answer rules.
- **False negatives train the wrong lesson:** string equality rejects `42.0`, equivalent fractions and reordered sets. Normalize or use symbolic and numeric equivalence, and audit rejected samples.
- **Binary rewards give flat batches:** if every rollout of a prompt passes or fails, group-baseline advantages are all zero. Filter or re-weight by difficulty.
- **RLAIF is still RLHF machinery:** Constitutional AI replaces human harmlessness labels with AI comparisons under written principles, then trains a preference model. It inherits proxy error and adds the labeler's biases.
- **SFT is optional only in some recipes:** DeepSeek-R1-Zero applied GRPO with rule-based rewards to the base model; R1 added cold-start SFT, partly for readability and language mixing. Do not assume a small base model will bootstrap.
- **Format rewards can dominate:** tags and boxes are easy to earn, so a large format bonus teaches well-formatted wrong answers. Keep it small relative to correctness.
- **Verifier infrastructure fails as reward 0:** timeouts, crashed sandboxes and missing dependencies look like wrong answers. Separate "infra error" (drop the sample) from "incorrect".
- **Mixing paradigms needs calibration:** adding an unbounded reward-model score to a 0/1 verifier lets style outweigh correctness. Normalize, clip or gate the style term on correctness.

**See:** [Rule-Based Verifiers for RLVR](reward_models.md#rule-based-verifiers-for-rlvr) · [Outcome vs Process Reward Models](reward_models.md#outcome-vs-process-reward-models) · [Group Relative Policy Optimization](policy_optimization.md#group-relative-policy-optimization) · [Reward Hacking and Specification Gaming](../06_rl/exploration_rewards.md#reward-hacking-and-specification-gaming) · **Learn more:** [DeepSeek-R1 (arXiv:2501.12948)](https://arxiv.org/abs/2501.12948) · [Constitutional AI (arXiv:2212.08073)](https://arxiv.org/abs/2212.08073)

---

### Alignment Tax, Mode Collapse, and Theoretical Limits

**What:** Alignment tax is capability lost to post-training; mode collapse is lost response diversity. For the exact KL-regularized optimum, the gain in the optimized reward over the base model equals $\beta_{\mathrm{KL}}$ times the Jeffreys divergence; if that reward is a flawed proxy, pushing harder can lower true reward.

**Why/When:** Choosing KL strength, reward ensembles and stopping points, and explaining why benchmark reward rises while human-rated quality falls.

**Key eq:** $J_D$ is the Jeffreys divergence, $w$ the normalized weight $\exp(r / \beta_{\mathrm{KL}})$ divided by its base-model mean:

$$
\mathbb{E}_{\pi^{\ast}}[r] - \mathbb{E}_{\pi_{\mathrm{base}}}[r] = \beta_{\mathrm{KL}} J_D(\pi_{\mathrm{base}} \Vert \pi^{\ast}) = \mathrm{Cov}_{\pi_{\mathrm{base}}}(r, w)
$$

$$
J_D(P \Vert Q) = D_{\mathrm{KL}}(P \Vert Q) + D_{\mathrm{KL}}(Q \Vert P)
$$

**Example:**

```python
import numpy as np
base  = np.array([0.60, 0.39, 0.01])     # answers: okay, good, exploit
true  = np.array([0.0, 1.0, -5.0])
proxy = np.array([0.0, 1.0,  2.0])       # reward model over-rates the exploit
for beta in (1.0, 0.5, 0.2, 0.1):
    p = base * np.exp(proxy / beta); p /= p.sum()
    H = -float((p * np.log(p)).sum())    # policy entropy (nats)
    print(beta, round(float(p @ proxy), 3), round(float(p @ true), 3), round(H, 3))
# 1.0 0.697 0.398 0.803
# 0.5 0.987 0.038 0.794
# 0.2 1.788 -3.743 0.526
# 0.1 1.998 -4.989 0.013
```

**Gotchas & Edge Cases:**

- **Proxy up, truth down:** above, proxy reward rises at every step while true reward turns sharply negative. Plot a held-out judge or human eval against KL, never training reward alone.
- **Weak regularization amplifies errors exponentially:** HG's summary of Monteiro Paes et al. gives true-reward loss growing exponentially in proxy error and in $1 / \beta_{\mathrm{KL}}$. Too strong a penalty instead caps capability.
- **Ensembles only cancel independent errors:** averaging $K$ reward models approaches the truth at $O(1 / \sqrt{K})$ when errors are unbiased; biases shared through one base model or dataset survive.
- **Practical optimizers trail the frontier:** in the study HG reports, best-of-N sampling tracked it closely while PPO, GRPO and DPO stayed well below; reaching high KL took N near 10,000 per prompt.
- **Mode collapse is invisible per sample:** each answer looks good while openings, structure and solutions converge. Track distinct n-grams, self-BLEU, entropy and length at fixed temperature.
- **Do not confuse tax with forgetting:** if a lost skill returns under few-shot or a different system prompt it was suppressed, otherwise it was overwritten. InstructGPT mixed pretraining gradients into PPO (PPO-ptx) to limit regressions.
- **Over-refusal is an alignment tax:** safety reward that never penalizes false refusals teaches refusing benign requests. Include benign-but-sensitive prompts in evaluation.
- **Scoring is not oversight:** every learned reward is a proxy. Constitutional AI, debate and AI-assisted evaluation move the bottleneck rather than remove it, so keep red-teaming and monitoring.

**See:** [Catastrophic Forgetting and Alignment Tax](../04_llm_training/sft.md#catastrophic-forgetting-and-alignment-tax) · [Helpfulness-Safety Tradeoff and Over-Refusal](../04_llm_training/hallucination_safety.md#helpfulness-safety-tradeoff-and-over-refusal) · [Reward Overoptimization and Goodhart Dynamics](reward_models.md#reward-overoptimization-and-goodhart-dynamics) · [Sampling Diversity and Best-of-N Link](../04_llm_training/decoding.md#sampling-diversity-and-best-of-n-link) · **Learn more:** [InstructGPT (arXiv:2203.02155)](https://arxiv.org/abs/2203.02155) · [Constitutional AI (arXiv:2212.08073)](https://arxiv.org/abs/2212.08073) · [Theoretical Limits of LM Alignment (arXiv:2605.07105)](https://arxiv.org/abs/2605.07105) · [Wikipedia: RLHF](https://en.wikipedia.org/wiki/Reinforcement_learning_from_human_feedback)
