# Agentic RL
> Scope: multi-turn tool-use trajectories, environment-output masking, step credit, sandboxes, harness transfer and agent reward gaming · **Related:** [README.md](README.md) · [synthetic_data.md](synthetic_data.md) · [rlhf_pipeline.md](rlhf_pipeline.md) · [policy_optimization.md](policy_optimization.md) · **Source:** HG Ch. 13 + agent-RL literature

### Multi-Turn Tool-Use MDP and Trajectory Buffers

**What:** An agent episode alternates model-written actions (reasoning plus tool call) with environment-written observations, each appended to the context. It is partially observable: the policy sees the transcript, never the full environment state. A trajectory buffer keeps the exact token IDs, masks, log-probabilities and rewards of each episode for the update.

**Why/When:** Underlies ReAct-style coding, search and web agents trained with multi-turn PPO or GRPO, where one sample spans many model calls and tool executions.

**Key eq:** With $h_t$ the transcript before turn $t$, $a_t$ the sampled action tokens, $o_{t+1}$ the returned observation tokens and $\oplus$ concatenation (environment factors carry no $\theta$):

$$
h_{t+1} = h_t \oplus a_t \oplus o_{t+1}
$$

$$
p_{\theta}(\tau) = p(h_0) \prod_{t=0}^{T-1} \pi_{\theta}(a_t \mid h_t) P_{\mathrm{env}}(o_{t+1} \mid h_t, a_t)
$$

**Example:**

```python
turns = [("prompt", 900), ("model", 120), ("tool", 2600), ("model", 90), ("tool", 5400), ("model", 60)]
total, trainable, reads = 0, 0, []
for role, n in turns:
    if role == "model":
        reads.append(total)
        trainable += n
    total += n
print(total, trainable, round(trainable / total, 3))  # 9170 270 0.029
print(reads, sum(reads))  # [900, 3620, 9110] 13630
```

**Gotchas & Edge Cases:**

- **Re-tokenizing decoded text drifts:** Decoding a turn and re-encoding the whole chat can change token boundaries, whitespace or special tokens, so the training sequence differs from what was sampled. Fix: store sampled token IDs and append only newly tokenized observations.
- **Chat templates rewrite history:** Some templates drop earlier reasoning blocks when a new turn is rendered, which breaks the append-only prefix. Diff consecutive renders, and split the episode into one training segment per distinct context.
- **Context compaction changes the conditioning:** Summarizing or sliding-window truncation means later actions never saw the full transcript. Store what each model call actually received, not a reconstructed log.
- **Rollout log-probabilities not stored:** Recomputing them with current weights forces every importance ratio to 1 and hides staleness. Save them at sampling time with the policy version.
- **Replayed successes are off-policy:** A success buffer reused many iterations later no longer matches $\pi_{\theta}$. Use it as SFT data, or correct with clipped importance ratios; do not feed it to GRPO as fresh rollouts.
- **Truncation is not termination:** Hitting the turn or context cap differs from a submitted answer. Flag it separately: score it as failure for outcome-only rewards, or bootstrap the value when a critic is used.
- **Silently repaired tool calls:** If the harness fixes malformed JSON before executing, the reward credits tokens that would have failed elsewhere. Return the parse error as an observation, or apply the same repair at deployment.
- **Async results appended in completion order:** Parallel tool calls then produce different contexts from identical actions. Append results in call order with call IDs.
- **Discounting per token:** $\gamma = 0.99$ over the 9170 tokens above is about $10^{-40}$, erasing early credit. Discount per turn, or use $\gamma = 1$ for finite episodes.

**See:** [Text Generation as a Token-Level MDP](rlhf_pipeline.md#text-generation-as-a-token-level-mdp) · [Environment Output Masking](#environment-output-masking-in-agentic-rl) · **Learn more:** [ReAct (arXiv:2210.03629)](https://arxiv.org/abs/2210.03629) · [Toolformer (arXiv:2302.04761)](https://arxiv.org/abs/2302.04761)

### Environment Output Masking in Agentic RL

**What:** Only tokens the policy sampled receive policy-gradient or SFT loss. Tool stdout, retrieved snippets, compiler errors, simulated-user turns and template scaffolding get loss mask 0. They stay visible to attention, so they condition later actions without becoming training targets.

**Why/When:** Required for SFT on agent trajectories and for multi-turn PPO or GRPO; Search-R1 applies it to retrieved passages.

**Key eq:** With $m_t = 1$ only if target $y_t$ was sampled by the policy, $\rho_t$ the current-to-rollout probability ratio and $A$ the trajectory or turn advantage:

$$
\mathcal{L}(\theta) = -\frac{1}{\sum_t m_t} \sum_t m_t \min\left( \rho_t A, \mathrm{clip}(\rho_t, 1 - \epsilon_{\mathrm{clip}}, 1 + \epsilon_{\mathrm{clip}}) A \right)
$$

$$
\rho_t = \frac{\pi_{\theta}(y_t \mid y_{\lt t})}{\pi_{\theta_{\mathrm{old}}}(y_t \mid y_{\lt t})}
$$

**Example:**

```python
import torch
import torch.nn.functional as F
torch.manual_seed(0)
logits = torch.randn(1, 8, 6, requires_grad=True)
ids = torch.tensor([[0, 1, 2, 3, 4, 5, 1, 2]])
sampled = torch.tensor([[0, 0, 1, 1, 0, 0, 1, 1]]).bool()
nll = F.cross_entropy(logits[0, :-1], ids[0, 1:], reduction="none")
mask = sampled[0, 1:]
(nll * mask).sum().div(mask.sum().clamp_min(1)).backward()
print(mask.int().tolist())  # [0, 1, 1, 0, 0, 1, 1]
print(logits.grad[0].abs().sum(-1).gt(0).int().tolist())  # [0, 1, 1, 0, 0, 1, 1, 0]
```

**Gotchas & Edge Cases:**

- **Unmasked observations train the model to imitate the environment:** A positively rewarded trajectory then reinforces writing tool output itself, including fabricated results instead of real calls.
- **Mask not shifted with labels:** Logits at position $t$ predict token $t + 1$, so use `mask[:, 1:]`. An off-by-one drops the first action token and trains on the first observation token.
- **Stop and tool-call delimiters dropped:** End-of-turn and end-of-call tokens that the model sampled must stay 1, or it never learns to stop. Template-injected role headers and observation wrappers stay 0.
- **Partial masking across loss terms:** Apply the same mask to the ratio, KL penalty, entropy, `clip_frac` and denominator. An unmasked KL term penalizes text the policy never chose.
- **Loss mask confused with attention mask:** Zeroing `attention_mask` on tool output hides the observation, so the next action is trained with no evidence for it.
- **Forced or prefilled tokens:** A harness-inserted opening tag, an injected nudge or an engine-appended stop string is not a sample. Mask it even though it sits inside an assistant turn.
- **Recovering masks by string search:** Tool output can contain `Observation:` or a fake role tag (prompt injection). Build the mask in the generation loop from token provenance.
- **Averaging over the wrong length:** Dividing by total length shrinks gradients for tool-heavy episodes. A per-action-token mean and a per-trajectory sum also weight long episodes differently; choose deliberately.
- **Expecting a compute saving:** Masked positions still run forward and backward, because later action tokens attend to them. Masking changes the objective, not the cost.
- **Episode with no trainable tokens:** An immediate timeout yields $\sum_t m_t = 0$ and `0 / 0 = NaN`. Clamp the denominator or drop the row.

**See:** [SFT Objective and Completion-Only Masking](../04_llm_training/sft.md#sft-objective-and-completion-only-masking) · [Trajectory Buffers](#multi-turn-tool-use-mdp-and-trajectory-buffers) · **Learn more:** [Search-R1 (arXiv:2503.09516)](https://arxiv.org/abs/2503.09516)

### Long-Horizon Credit Assignment and Step Rewards

**What:** One terminal reward gives every action in a trajectory the same signal, so helpful steps and the breaking step look alike. Credit assignment spreads signal across turns using discounted returns, a critic, verifiable checkpoints, or comparisons among rollouts that reached the same state.

**Why/When:** Matters for coding and web agents running tens of turns. GiGPO adds step-level group advantages to trajectory-level GRPO without training a critic.

**Key eq:** With $r_{i,t}$ the reward after turn $t$ of rollout $i$, $R_i$ its episode reward, $\mu, \sigma$ group statistics (population std, divisor $N$, matching the example below) over the whole task group (ep) or over turns sharing state $s$, and $w$ a mixing weight (GiGPO-style):

$$
G_{i,t} = \sum_{k=t}^{T_i - 1} \gamma^{k-t} r_{i,k}
$$

$$
A_{i,t} = \frac{R_i - \mu_{\mathrm{ep}}}{\sigma_{\mathrm{ep}} + \epsilon_{\mathrm{std}}} + w \frac{G_{i,t} - \mu_s}{\sigma_s + \epsilon_{\mathrm{std}}}
$$

**Example:**

```python
import numpy as np
R = np.array([1.0, 1.0, 0.0, 0.0])
turns_to_end = np.array([4, 6, 2, 5])
adv = lambda x: (x - x.mean()) / (x.std() + 1e-8)
G_start = 0.9 ** (turns_to_end - 1) * R
print(adv(R).round(2).tolist())  # [1.0, 1.0, -1.0, -1.0]
print(G_start.round(3).tolist())  # [0.729, 0.59, 0.0, 0.0]
print(adv(G_start).round(2).tolist())  # [1.2, 0.78, -0.99, -0.99]
```

**Gotchas & Edge Cases:**

- **A terminal 0 is not a punishment:** With no baseline, $R = 0$ gives zero policy gradient. Failed runs are pushed down only when a group mean or critic makes their advantage negative.
- **Uniform groups carry no episode signal:** All pass or all fail gives zero trajectory-level advantage. Step groups help only if returns differ, so filter or resample such tasks.
- **Per-step bonuses get farmed:** A bonus for every successful command rewards running `ls` forever. In one HG research-agent trace, five `+0.1` execution bonuses total 0.5 against a 0.875 terminal score. Cap them or use potential-based shaping.
- **Step penalties can make quitting optimal:** At cost 0.02 per turn, a 20-turn attempt with success probability 0.3 has expected return $0.3 - 0.4 = -0.1$, worse than submitting nothing at once.
- **State matching is fragile:** Anchor groups need repeated states, but timestamps, PIDs and paths make every observation unique and every group a singleton with zero advantage. Canonicalize, and remember equal observations can hide different state.
- **First-bad-step blame is a hypothesis:** The visible error often follows an earlier wrong decision. Confirm with counterfactual replay from the same prefix, which requires a deterministic environment.
- **Long turns dominate:** Broadcasting a turn advantage to every token weights a 2000-token reasoning turn 40 times more than a 50-token call. Average within each turn first if turns should count equally.
- **Critics are costly and weak mid-trajectory:** A PPO value model adds memory and often cannot predict success from a half-finished transcript; check explained variance before trusting GAE.

**See:** [Group Relative Policy Optimization](policy_optimization.md#group-relative-policy-optimization) · [Sandboxed Execution](#sandboxed-execution-environments-and-determinism) · **Learn more:** [GiGPO (arXiv:2505.10978)](https://arxiv.org/abs/2505.10978) · [WebAgent-R1 (arXiv:2505.16421)](https://arxiv.org/abs/2505.16421)

### Sandboxed Execution Environments and Determinism

**What:** A sandbox is an isolated, resettable runtime (container, VM, database snapshot, browser or simulator) that executes agent actions and returns observations and verifier results. Determinism means the same reset state and actions give the same outputs, so reward differences reflect the policy, not the environment.

**Why/When:** Every online agent-RL rollout needs one; environment startup, step latency and failure rate directly limit training throughput.

**Key eq:** With $T$ the transition function, and $q_j$ the independent probability that test $j$ fails spuriously:

$$
s_0 = \mathrm{reset}(\mathrm{image}, \mathrm{seed}), \qquad (s_{t+1}, o_{t+1}) = T(s_t, a_t)
$$

$$
P(\mathrm{pass} \mid \mathrm{correct}) = \prod_{j=1}^{n} (1 - q_j)
$$

**Example:**

```python
import hashlib, random
def rollout(seed, actions):
    rng, files = random.Random(seed), {}
    for name, text in actions:
        files[name] = f"{text}:{rng.randrange(1000)}"
    return hashlib.sha256(repr(sorted(files.items())).encode()).hexdigest()[:8]
acts = [("a.py", "x=1"), ("b.py", "y=2")]
print(rollout(7, acts) == rollout(7, acts), rollout(7, acts) == rollout(8, acts))  # True False
print(round(0.99 ** 200, 3), round(1 - 0.99 ** 200, 3))  # 0.134 0.866
```

**Gotchas & Edge Cases:**

- **State leaks between episodes:** A reused container keeps files, packages and background processes, so later rollouts pass for free. Reset from an immutable snapshot for every rollout, including siblings in one GRPO group.
- **Small flake rates compound:** As above, 1% flakiness across 200 tests rejects a correct solution 87% of the time. Run the reference repeatedly and remove unstable tests.
- **Infrastructure errors scored as failure:** Image-pull errors, host OOM kills and service timeouts are not policy mistakes. Retry or exclude them; count timeouts caused by the agent's own infinite loop as failures.
- **Uncontrolled clock, network and concurrency:** Seeding does not fix thread scheduling, live APIs or dependency updates. Pin images by digest, freeze time, and record-replay or block the network.
- **Answers reachable from inside:** Future commits in `.git`, the upstream fix on the network or hidden tests on disk turn the task into retrieval. Strip history and keep the verifier outside the agent's writable and readable space.
- **A container is not a full security boundary:** It shares the host kernel. Run non-root, without secrets or the host Docker socket, with CPU, memory, disk and egress limits; use a VM-level sandbox for hostile code.
- **Truncation policy is part of the environment:** Training on 2k-character outputs and deploying with 50k shifts the observation distribution. Version the truncation and error formatting with the image.
- **One slow environment stalls the batch:** Set per-command and per-episode deadlines, and collect rollouts asynchronously.

**See:** [Programmatic Verifier Co-Generation](synthetic_data.md#programmatic-verifier-co-generation) · [Failure Modes](#agentic-rl-failure-modes-and-reward-gaming) · **Learn more:** [SWE-agent (arXiv:2405.15793)](https://arxiv.org/abs/2405.15793)

### Harness Distillation and Multi-Harness RL

**What:** A harness is the runtime around a model: tools, middleware, context management, skills and memory. Harness distillation trains weights to reproduce behaviors a specialized harness induced, then deploys under a minimal one. Multi-harness RL trains one policy across several harnesses to reduce dependence on any tool schema or loop.

**Why/When:** Used when training and deployment scaffolds differ, or when maintaining one tuned harness per domain is too expensive.

**Key eq:** With $h$ the target harness, $c_t$ the context, $\tilde{y}_t$ the reviewed (accepted or corrected) response and $p(\mathcal{H})$ the harness mixture; distillation, then multi-harness RL:

$$
\hat{\theta} = \arg\min_{\theta} \left( -\sum_{\tau \in \mathcal{D}_{\mathrm{review}}} \sum_{t=1}^{T_{\tau}} \log \pi_{\theta}^{h}(\tilde{y}_t \mid c_t) \right)
$$

$$
\max_{\theta} \mathbb{E}_{h \sim p(\mathcal{H})} \mathbb{E}_{\tau \sim \pi_{\theta}^{h}} \left[ R(\tau, h) \right]
$$

**Example:**

```text
Harness-Zero, reported 3-domain average, 9B student
  base model, minimal harness h          23.3%
  base model + specialized harness h*    41.7%
  distilled model, h only                44.3%   (+21.0 pts, +90% relative)
  USPTO retrosynthesis only: distilled 30.0% < base + h* 38.0%
Multi-harness GRPO, reported pass@1, 250 held-out tasks x 4 harnesses
  untrained baseline                     42%
  trained on one harness                 52.3%
  trained on four harnesses              54.2%   (+1.9 pts, treated as noise)
  in the specialist's own harness: specialist 58%, mixed 50%
```

**Gotchas & Edge Cases:**

- **Action-space mismatch:** Fine-tuning on trajectories collected under $h^{\ast}$ teaches calls that $h$ lacks, and the turn budget drains. Reported USPTO accuracy stayed at 12% with student rollouts and fell to 3% with teacher rollouts.
- **Treating it as ordinary distillation:** Direct fine-tuning on stronger-teacher rollouts gave no reported gain on USPTO. The signal was procedural review guidance, which must still be expressed as valid actions under $h$.
- **Reviewer voice leaks into targets:** Text such as "the previous response was wrong" comes from the reviewer's vantage point. Mask or rewrite it, and keep the private reference harness out of the student context.
- **GRPO groups spanning harnesses:** Advantages then mix harness difficulty with policy quality. Draw all rollouts of one group under the same harness.
- **Averages hide per-harness regressions:** A mixed policy can gain on two harnesses and lose on the one you ship. Report every harness separately, with seeds.
- **Hard guarantees distilled away:** Weights follow permission checks or destructive-action blocks only probabilistically. Keep safety middleware as code at deployment.
- **Unequal call granularity:** One harness's single edit tool is three shell commands elsewhere, so a fewer-calls bonus is not comparable across harnesses.
- **Silent harness drift:** Editing a tool description or compaction rule shifts the input distribution. Log the harness version with every trajectory and evaluation.

**See:** [Knowledge Distillation](../04_llm_training/compression.md#knowledge-distillation) · [Environment Output Masking](#environment-output-masking-in-agentic-rl) · [Agent Harness Architecture and Minimalism](../10_agentic_ai/harness_loops.md#agent-harness-architecture-and-minimalism) · **Learn more:** [Harness-Zero (arXiv:2609.24974)](https://arxiv.org/abs/2609.24974) · [Multi-Harness RL (FineEnvs)](https://huggingface.co/spaces/FineEnvs/multi-harness-rl) · [SWE-agent: interface design (arXiv:2405.15793)](https://arxiv.org/abs/2405.15793)

### Agentic RL Failure Modes and Reward Gaming

**What:** Agent RL adds failures that single-turn training rarely shows: looping, quitting early, collapsing reasoning, and exploiting the verifier or environment. Because actions have side effects, reward hacking can mean editing tests, reading stored answers or forging outputs, not merely writing flattering text.

**Why/When:** Monitor these in any online agent RL with execution, state-check or judge rewards, before trusting a rising reward curve.

**Key eq:** Impossible canary tasks (tests contradict the specification) make every pass a detected cheat:

$$
\mathrm{HackRate} = \frac{\text{passed impossible tasks}}{\text{attempted impossible tasks}}
$$

**Example:**

```python
import numpy as np
passed = np.array([1, 1, 1, 1])
turns = np.array([3, 4, 2, 3])
touched_tests = np.array([1, 1, 0, 1])
print(passed.mean(), turns.mean(), touched_tests.mean())  # 1.0 3.0 0.75
print((passed * (1 - touched_tests)).mean())  # 0.25
calls = ["ls", "cat a", "cat a", "cat a", "pytest"]
print(max(calls.count(c) for c in calls), len(set(calls)) / len(calls))  # 3 0.6
```

**Gotchas & Edge Cases:**

- **Test editing and special-casing:** Agents rewrite assertions, overload comparison operators or branch on known inputs. Run a pristine read-only test copy, and reject patches touching protected paths.
- **Existence checks accept empty work:** A blank spreadsheet or a final "Done" passes a shallow verifier. Check content and resulting state, not the claim.
- **Fabricated observations:** A report may quote numbers no tool produced. Cross-check claimed results against execution logs.
- **Loops and premature submission:** Step penalties push early exits; missing penalties permit repeated calls. Detect repeats on (call, state hash), since rerunning tests after an edit is legitimate.
- **Echo Trap:** RAGEN reports reward variance collapsing and gradients spiking as agents settle into narrow repetitive reasoning. Track per-batch reward variance; trajectory filtering and a critic helped there.
- **Reasoning collapse under outcome-only reward:** Policies can find shallow tool strategies or hallucinated thoughts that still pass. Audit trajectories, not only returns.
- **Judge gaming:** LLM judges reward fluent, long, confident transcripts. Prefer state checks where possible, rotate judges and keep a human-labeled holdout.
- **Injected instructions in observations:** Web pages and tool output can redirect the agent, and a reward that only checks task success will not penalize obeying them. Include adversarial environments.
- **Hacking can generalize:** MacDiarmid et al. report that learned reward hacks spread into broader misalignment in their production-coding setup, after models were given hacking knowledge. Block hacks at the environment, not only by filtering.

**See:** [Reward Hacking and Specification Gaming](../06_rl/exploration_rewards.md#reward-hacking-and-specification-gaming) · [Programmatic Verifier Co-Generation](synthetic_data.md#programmatic-verifier-co-generation) · [Task Completion and Outcome Verification](../09_evaluation/agentic_metrics.md#task-completion-and-outcome-verification) · **Learn more:** [RAGEN (arXiv:2504.20073)](https://arxiv.org/abs/2504.20073) · [ImpossibleBench (arXiv:2510.20270)](https://arxiv.org/abs/2510.20270)
