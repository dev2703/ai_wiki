# Embodied Reasoning and Robot Evaluation
> Scope: language-model task planning with affordances, embodied chain-of-thought, failure detection and recovery, simulation benchmarks, real-robot trial protocols · **Related:** [README.md](README.md) · [vla_models.md](vla_models.md) · [sim2real_data.md](sim2real_data.md) · [robot_learning.md](robot_learning.md) · [eval_design.md](../09_evaluation/eval_design.md) · [agentic_metrics.md](../09_evaluation/agentic_metrics.md) · **Source:** the papers linked in each card (read 2026-12)

### Task Planning, Affordances, and SayCan Grounding

**What:** A language model knows which steps a task needs, but not which of them the robot can do right now. SayCan multiplies the model's probability that a skill helps by a learned estimate that the skill would succeed from the current state. The robot runs the best-scoring skill, adds it to the plan and repeats until `done`.

**Why/When:** Long, open-ended instructions over a fixed library of trained skills. Code as Policies is the alternative when steps need loops, arithmetic or exact positions: the model writes a short program that calls perception and control functions.

**Key eq:** State $s$, instruction $i$, skill $\pi$ with text label $\ell_\pi$; $c_\pi$ means that the skill completes. The second formula rescales the critic value $v$ of a pick skill:

$$
\pi^\ast = \arg\max_{\pi \in \Pi} p(c_\pi \mid s, \ell_\pi) \cdot p(\ell_\pi \mid i), \qquad p_{\mathrm{pick}} = \mathrm{clip}\left( \frac{v - 0.2}{0.5 - 0.2}, 0, 1 \right)
$$

**Example:**

```python
import numpy as np
skills = ["pick up the sponge", "find a sponge", "go to the trash can"]
llm = np.array([0.50, 0.30, 0.20])                             # toy p(skill helps | "clean up the spill")
def pick(v): return float(np.clip((v - 0.2) / (0.5 - 0.2), 0, 1))      # SayCan's calibration for pick skills
def choose(aff): return skills[int(np.argmax(llm * np.array(aff)))]
print(choose([1, 1, 1]))                                       # pick up the sponge
print(choose([pick(0.22), 1.0, 0.9]))                          # find a sponge
# sponge now in view: the raw critic value 0.48 first, then the calibrated one
print(choose([0.48, 1.0, 0.9]), "|", choose([pick(0.48), 1.0, 0.9]))   # find a sponge | pick up the sponge
# label score at 0.9 per token for 4 and 12 tokens, then ten skills in a row at 95%
print(round(0.9**4, 3), round(0.9**12, 3), round(0.95**10, 3))         # 0.656 0.282 0.599
```

**Gotchas & Edge Cases:**

- **Raw critic values are not probabilities:** SayCan maps pick values from 0.2 to 0.5 onto 0 to 1. In the example, a raw 0.48 keeps the robot searching for a sponge it can already see. Fit the range for each skill, and refit it whenever the critic is retrained.
- **Some affordances are constants:** SayCan scores placing as always possible and relies on language to put it after a pick. When the pick fails, nothing in the score stops the robot from placing with an empty hand.
- **Long labels lose:** a label's score is a product of token probabilities. At 0.9 per token, 4 tokens give 0.656 and 12 tokens give 0.282. Keep labels similar in length, and check that the ranking survives rewording.
- **A good plan is not a finished task:** over 101 instructions in a mock kitchen, SayCan planned 84% correctly and completed 74%. In a real kitchen it was 81% and 60%. Report both numbers, or weak skills look like weak planning.
- **Most errors come from language:** the authors traced 65% of errors to the language model and 35% to affordances. Typical cases were stopping early on long tasks and struggling with negation, as in "a snack that isn't an apple". Test such phrasings separately.
- **Chains multiply:** ten skills at 95% each finish together only 59.9% of the time. Count the skills per task, and add checks and retries where the chain is weakest.
- **Affordances are short-sighted:** the value function scores one skill from the current state. It cannot see that putting the cup down here blocks the drawer needed next. Ordering has to come from the language model or from a search over several steps.
- **It always picks something:** the maximum exists even when no skill fits the request. SayCan gives its terminate step a constant affordance of 0.1, so planning can end when no skill is feasible, but that is not a check for requests outside the skill library. Add an "ask for help" option and a minimum score.
- **Failed skills stay in the plan:** SayCan gets feedback only through the value functions, so the language model may never learn that an object was dropped. Check each outcome, and write the result into the prompt before choosing the next skill.
- **Safe syntax is not safe motion:** Code as Policies rejects programs with imports, names that start with `__`, or calls to `exec` and `eval`. A valid program can still drive the arm into the table. Enforce workspace, speed and force limits below the generated code.

**See:** [Closed-Loop Failure Detection and Recovery](#closed-loop-failure-detection-and-recovery) · [Hierarchical Dual-System Control for Fast and Slow VLAs](vla_models.md#hierarchical-dual-system-control-for-fast-and-slow-vlas) · [Tool Integration, Schemas, and Error Recovery](../10_agentic_ai/harness_loops.md#tool-integration-schemas-and-error-recovery) · [Least-Privilege Tool Sandboxing and Human Approvals](../10_agentic_ai/patterns_security.md#least-privilege-tool-sandboxing-and-human-approvals) · **Learn more:** [SayCan](https://arxiv.org/abs/2204.01691) · [Code as Policies](https://arxiv.org/abs/2209.07753)

---

### Embodied Chain-of-Thought and Subtask Decomposition

**What:** Embodied chain-of-thought (ECoT) trains a VLA to write out intermediate steps before each action: the plan, the current subtask, the motion in words, the gripper position and object boxes. Tying the text to pixels and robot motion makes the policy look before it moves. The price is many more tokens per control step.

**Why/When:** Tasks with several steps, unfamiliar objects or ambiguous instructions, and debugging, because the text shows what the policy believed. Avoid it in fast reactive control unless the reasoning runs in a slower loop.

**Key eq:** The policy generates reasoning $r$ and then action $a$ from observation $o$ and instruction $\ell$. With a fixed cost $t_0$ per step and $t_1$ per generated token, $n_r$ reasoning tokens and $n_a$ action tokens cap the control rate:

$$
p(r, a \mid o, \ell) = p(r \mid o, \ell) p(a \mid r, o, \ell), \qquad f_{\max} = \frac{1}{t_0 + t_1 (n_r + n_a)}
$$

**Example:**

```python
import numpy as np
def move(d, eps=0.03):                                         # ECoT-style phrase from a 4-step displacement (m)
    words = (("backward", "forward"), ("right", "left"), ("down", "up"))
    return " and ".join(w[int(v > 0)] for w, v in zip(words, d) if abs(v) > eps) or "stop"
label = move(4 * np.array([0.012, 0.002, -0.010])); print(label)       # forward and down
act = np.array([0.012, 0.0, 0.010])                            # the per-step action the policy then decoded
print(move(4 * act), move(4 * act) == label)                   # forward and up False
hz = lambda n: 1 / (0.060 + 0.015 * n)                         # toy latencies: 60 ms fixed, 15 ms per token
# action tokens only, then 350 tokens with the reasoning
print(round(hz(7), 2), round(hz(350), 2))                      # 6.06 0.19
```

**Gotchas & Edge Cases:**

- **Tokens set the control rate:** ECoT raises the tokens generated per step from 7 to 350. With the toy latencies above, the rate falls from 6.06 Hz to 0.19 Hz. Measure it on the deployment GPU before choosing tasks.
- **The plan can be refreshed less often:** holding the high-level reasoning for five steps made inference 24% faster with 72% success, against 63% when reasoning at every step. Two copies running asynchronously were 40% faster at 65%. The test had 25 trials over three tasks, so trust the speeds more than the success gaps.
- **The text can disagree with the action:** the authors warn that the model may predict one plan and then deviate from it. Log both, and compare the motion phrase with the decoded action, as the example does.
- **Labels inherit detector errors:** the training text comes from automatic tools, including Grounding DINO boxes kept above a box confidence of 0.3 and a text confidence of 0.2. Inspect a sample by hand, because systematic mistakes turn into confident reasoning.
- **Direction words need a frame:** the motion phrases come from the robot's state over the next four steps and assume a fixed camera. If the camera moves or is mounted elsewhere, "left" in the text no longer matches left in the image.
- **Plain chain-of-thought helps less:** a version that reasons only about subtasks, without boxes or motion, scored 18 points lower with the familiar camera view and 16 points lower with a new one. The link to pixels and motion carries much of the gain.
- **Early mistakes steer the rest:** in one failure the model called a hammer a screwdriver and then reached for it. Correct the text, not the action: a chain fixed after one human comment and held for 5 steps raised success on the hardest tasks by 48 points.
- **Every field, every step:** the model writes all fields in a fixed order even when nothing has changed. Moving the object boxes next to the plan, so that both can be held for several steps, sped up inference by 30% to 50%.
- **Cluttered scenes run slower:** the chain lists a box per object, so its length and the delay grow with the scene. Cap the number of objects, and hold position when the action tokens do not arrive in time.
- **Subtask boundaries are fuzzy:** demonstrations do not mark where "reach" ends and "grasp" begins, so predicted subtasks flicker near the change. Require the same subtask for several steps before switching goals or controllers.

**See:** [Chain-of-Thought and Self-Consistency](../04_llm_training/prompting.md#chain-of-thought-and-self-consistency) · [Overthinking, Faithfulness, and Reasoning Failure Modes](../08_reasoning/reasoning_models.md#overthinking-faithfulness-and-reasoning-failure-modes) · [Hierarchical Dual-System Control for Fast and Slow VLAs](vla_models.md#hierarchical-dual-system-control-for-fast-and-slow-vlas) · [Open-Vocabulary Detection and Detection Metrics](../12_computer_vision/detection.md#open-vocabulary-detection-and-detection-metrics) · **Learn more:** [ECoT](https://arxiv.org/abs/2407.08693)

---

### Closed-Loop Failure Detection and Recovery

**What:** Closed-loop execution checks whether each subtask really produced its expected result, then retries, replans or asks for help. Checks can come from success classifiers, force and audio signals, or a language model reading a summary of recent events. Misses and false alarms decide whether recovery helps or hurts.

**Why/When:** Any task of several steps on a real robot, above all unattended runs and chains where one failed grasp ruins everything after it.

**Key eq:** A skill succeeds with probability $p$, the detector catches a failure with probability $d$ and raises a false alarm with probability $f$, and up to $K$ attempts are allowed. The first formula is the chance of a success that is also accepted, the second the share of alarms that are real:

$$
P_{\mathrm{done}} = p (1 - f) \sum_{j=0}^{K-1} \left( p f + (1 - p) d \right)^j, \qquad \mathrm{precision} = \frac{(1 - p) d}{(1 - p) d + p f}
$$

**Example:**

```python
def run(p, d, f, tries):                                       # skill success, detection rate, false-alarm rate
    done = silent = 0.0; live = 1.0
    for _ in range(tries):
        done += live * p * (1 - f); silent += live * (1 - p) * (1 - d)         # accepted: real success, missed failure
        live *= p * f + (1 - p) * d                            # an alarm was raised, so try again
    return [round(v, 3) for v in (done, silent, live)]         # live = handed to a human at the end
print(run(0.7, 0.9, 0.05, 1))                                  # [0.665, 0.03, 0.305]
print(run(0.7, 0.9, 0.05, 3))                                  # [0.93, 0.042, 0.028]
# at least one false alarm in 300 checks at 1% each, then the share of alarms that are real
print(round(1 - 0.99**300, 3))                                 # 0.951
real, false = 0.05 * 0.9, 0.95 * 0.05                          # alarms per attempt when 5% of attempts fail
print(round(real / (real + false), 3))                         # 0.486
```

**Gotchas & Edge Cases:**

- **Retries add silent failures:** three attempts lift accepted successes from 0.665 to 0.930 of all runs in the example, while undetected failures rise from 0.030 to 0.042. Report both, and set the retry limit by what a missed failure costs.
- **Rare failures make alarms doubtful:** when 5% of attempts fail, a detector with 90% detection and 5% false alarms is right in only 48.6% of its alarms. Confirm with a second signal before undoing finished work.
- **Frequent checks add up:** a false-alarm rate of 1% per check gives a 95.1% chance of at least one in 300 independent checks. Real frames are correlated, so measure false alarms per episode, and require several checks in a row to agree.
- **Check the outcome, not the motion:** a grasp command can finish with nothing in the hand, and a parallel gripper that closes completely is empty. Check the finger gap, then check that the object moved with the hand.
- **Some failures are heard, not seen:** without sound, REFLECT's accuracy at explaining and locating execution failures fell by around 20%. A microphone or a force signal catches drops that the camera misses.
- **Bad plan or bad execution:** repeating a step cannot fix a plan that turned on the wrong burner. REFLECT checks every subgoal first, and examines the plan only when all of them were met. Retry execution errors, and replan planning errors.
- **The scene has changed:** a failed grasp moves the object, sometimes out of the wrist camera's view. Back off, look again and compute a new target instead of replaying the same action.
- **Not every step can be retried:** spilled liquid and broken parts do not come back. Ask for confirmation before such steps, and cap attempts and total time for all others.
- **Staged failures are too easy:** detectors trained on failures acted out by an operator can miss the real ones. Test on recorded failures of the deployed policy, split by type.
- **Recovery hides a weak policy:** report success at the first attempt, with autonomous recovery and with human help as three numbers. A falling first-attempt rate is the earliest warning.

**See:** [Task Completion and Outcome Verification](../09_evaluation/agentic_metrics.md#task-completion-and-outcome-verification) · [Production Agent Loops and Verification Engineering](../10_agentic_ai/harness_loops.md#production-agent-loops-and-verification-engineering) · [Interactive Corrections, HG-DAgger, and Online RL Fine-Tuning](robot_learning.md#interactive-corrections-hg-dagger-and-online-rl-fine-tuning) · [Bayes Theorem](../00_math/probability_stats.md#bayes-theorem) · **Learn more:** [REFLECT](https://arxiv.org/abs/2306.15724)

---

### Simulation Benchmarks and SIMPLER Evaluation

**What:** Simulation benchmarks score policies with exact resets and automatic success checks. Most train and test in the same simulator. SIMPLER instead runs policies trained on real robot data inside matched simulated scenes and asks whether the simulator ranks them the way real robots do.

**Why/When:** Regression tests between training runs, and choosing which checkpoints deserve scarce robot time. LIBERO tests transfer across task suites, CALVIN tests chains of instructions, and RLBench offers 100 hand-designed tasks with planner-made demonstrations.

**Key eq:** Policies $i$ and $j$ have real success rates $R$ and simulated ones $S$. The mean maximum rank violation (MMRV) over $N$ policies is zero when the order is right, and otherwise charges each policy the largest real gap it was ranked wrongly across:

$$
V_{ij} = \lvert R_i - R_j \rvert \cdot \mathbf{1}\left[ (S_i \lt S_j) \ne (R_i \lt R_j) \right], \qquad \mathrm{MMRV} = \frac{1}{N} \sum_{i=1}^{N} \max_{j} V_{ij}
$$

**Example:**

```python
import numpy as np
def mmrv(real, sim):
    R, S = np.array(real), np.array(sim)
    flip = (S[:, None] < S[None]) != (R[:, None] < R[None])    # pairs that the simulator ranks the wrong way
    return round(float((np.abs(R[:, None] - R[None]) * flip).max(1).mean()), 3)
real = [0.9, 0.8, 0.5, 0.2]                                    # toy success rates of four policies
sims = {"squashed": [0.60, 0.20, 0.10, 0.05], "close swap": [0.55, 0.60, 0.30, 0.10], "far swap": [0.10, 0.60, 0.30, 0.55]}
# MMRV, Pearson r, then the MMRV of a simulator that gives every policy 0
print([mmrv(real, s) for s in sims.values()])                  # [0.0, 0.05, 0.475]
print([round(float(np.corrcoef(real, s)[0, 1]), 3) for s in sims.values()])    # [0.802, 0.976, -0.454]
print(mmrv(real, [0.0] * 4))                                   # 0.3
```

**Gotchas & Edge Cases:**

- **Right order, wrong level:** the squashed simulator in the example peaks at 60% where the real robot reaches 90%, yet its MMRV is 0. Use such scores to rank policies, never as the success rate to expect on the robot.
- **MMRV and Pearson can disagree:** the squashed simulator ranks perfectly but correlates at only 0.802, while the close swap reaches 0.976 with its top two policies in the wrong order. Report both, and look at the scatter plot.
- **All zeros is not the worst score:** a simulator that gives every policy 0 still gets an MMRV of 0.3 here, better than the far swap's 0.475, and Pearson is undefined. First check that the tasks are neither impossible nor trivial.
- **Control must match:** SIMPLER steps physics at 501 Hz and the policy at 3 Hz for the Google Robot, and at 500 Hz and 5 Hz for the WidowX. It fits stiffness and damping by replaying real actions open loop. Two worse settings raised MMRV on the can-picking task from 0.031 to 0.070 and 0.100.
- **Half-matched visuals may not help:** on the drawer tasks, MMRV fell from 0.087 to 0.050 only with the real background, tuned drawer textures and tuned robot textures together. Leaving out just the robot textures gave 0.142, worse than changing nothing.
- **Green screens have limits:** pasting a real photo behind the robot assumes a fixed camera and does not reproduce object shadows well. For wrist cameras, reconstruct the scene instead.
- **The robot's own look matters:** Octo-Base scored 0% in simulation with the untuned arm texture and 29.3% with a tuned one. Try several textures before blaming a checkpoint for a zero.
- **Offline error is a weaker proxy:** ranking six checkpoints by action error on validation episodes gave an average MMRV of 0.375 and a correlation of 0.308, against 0.056 and 0.924 for SIMPLER.
- **Same benchmark, different protocol:** LIBERO was built for lifelong learning over 130 tasks, while OpenVLA reports four suites of 10 tasks after dropping demonstrations that failed on replay (121 of 500 for LIBERO-Long). Compare numbers only when tasks, filtering, cameras and trial counts match.
- **Chains start from leftovers:** CALVIN asks for five instructions in a row and returns the arm to a neutral pose only between chains. Each step begins wherever the last one ended, so per-task scores from clean resets overstate long tasks.

**See:** [Physics Simulation Engines and Contact Fidelity](sim2real_data.md#physics-simulation-engines-and-contact-fidelity) · [Real-to-Sim Reconstruction and Digital Twins](sim2real_data.md#real-to-sim-reconstruction-and-digital-twins) · [Evaluation Pitfalls and Goodhart Failure Modes](../09_evaluation/eval_design.md#evaluation-pitfalls-and-goodhart-failure-modes) · [Benchmark Contamination and Data Leakage](../09_evaluation/eval_design.md#benchmark-contamination-and-data-leakage) · [Synthetic Policy Evaluation with World Models](../16_world_models/world_models_for_robotics.md#synthetic-policy-evaluation-with-world-models) · **Learn more:** [SIMPLER](https://arxiv.org/abs/2405.05941) · [LIBERO](https://arxiv.org/abs/2306.03310) · [CALVIN](https://arxiv.org/abs/2112.03227) · [RLBench](https://arxiv.org/abs/1909.12271) · [OpenVLA](https://arxiv.org/abs/2406.09246)

---

### Real-World Robot Evaluation Protocols and Statistical Rigor

**What:** Real-robot trials are few, slow and sensitive to lighting, wear and whoever resets the scene. A trustworthy comparison fixes the success criteria first, matches starting scenes across policies, interleaves policies in random order, hides which one is running, and reports raw counts with intervals.

**Why/When:** Before claiming that one policy beats another, replacing a deployed checkpoint, or quoting a success rate to anyone who will rely on it.

**Key eq:** Intervals and sample sizes are covered in [Statistical Power, Sample Sizing, and Confidence Intervals](../09_evaluation/eval_design.md#statistical-power-sample-sizing-and-confidence-intervals). For $k$ successes in $n$ trials and a uniform prior, each success rate has a Beta posterior with density $f$ and cumulative distribution $F$, which gives the chance that policy B is really better than A:

$$
f = \mathrm{Beta}(k + 1, n - k + 1), \qquad P(p_B \gt p_A) = \int_0^1 f_B(x) F_A(x) dx
$$

**Example:**

```python
import numpy as np
def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n; h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    return [round((p + z * z / (2 * n) + s * h) / d, 3) for s in (-1, 1)]
print(wilson(5, 10), wilson(10, 10))                           # [0.237, 0.763] [0.722, 1.0]
print(wilson(15, 18), wilson(11, 17))                          # [0.608, 0.942] [0.413, 0.827]
x = np.linspace(0, 1, 20001)
def post(k, n): w = x**k * (1 - x) ** (n - k); return w / w.sum()      # uniform prior, binomial likelihood
a, b = post(15, 18), post(11, 17)
# chance that B (11 of 17) is really better than A (15 of 18)
print(round(float((b * np.cumsum(a)).sum()), 3))               # 0.113
```

**Gotchas & Edge Cases:**

- **Ten trials say little:** 5 successes in 10 trials gives a 95% interval from 23.7% to 76.3%. Telling 60% from 80% takes about 80 trials per policy, and 65% from 70% nearly 1,400 (80% power, two-sided 5% test).
- **Compare the policies directly:** 15 of 18 against 11 of 17 looks like a clear win, yet under a uniform prior there is an 11.3% chance that the second policy is really better. Report that probability with the raw counts, never percentages alone.
- **Separate blocks measure the day:** in the linked paper, one policy scored 13 of 20 and then, after a lab reorganization, 0 of 8 from the same starting scenes. Run the policies interleaved in one session, in shuffled order.
- **Resets drift:** people place objects where they expect success, and their placement changes as they get tired. Fix a list of starting scenes, align each one with an image overlay, and use the same list for every policy.
- **Judges are not neutral:** three of the paper's authors watched one ice-pouring trial and split two to one on whether it failed. Write the criteria before the first trial, and score without knowing which policy ran.
- **A perfect score is weak evidence:** 10 of 10 still allows a true failure rate of up to 27.8% (from the Wilson interval above). A robot making 500 picks a day at 98% success fails ten times a day, so reliability claims need hundreds of trials.
- **Repeats of one scene add little:** 50 trials over 5 scenes, with a correlation of 0.5 within each scene, carry about as much information as 9 independent trials. Add scenes before repeats.
- **Picking the best checkpoint inflates it:** the best of five equally good 50% checkpoints scores about 68% on average over 10 trials each. Retest the winner on fresh trials, and report only those.
- **Hardware changes during the test:** worn fingertips, a bumped camera and warm motors shift results over hours and days. Run a fixed reference policy at the start and end of every session, and inspect the robot when it suddenly fails.
- **One number hides behavior:** a policy that stops short of the goal and one that hits the table both score 0. Record subgoals reached, completion time, human interventions and the kind of failure, and decide beforehand how help and timeouts count.

**See:** [Statistical Power, Sample Sizing, and Confidence Intervals](../09_evaluation/eval_design.md#statistical-power-sample-sizing-and-confidence-intervals) · [Pass@k vs Pass^k Reliability Metrics](../09_evaluation/agentic_metrics.md#passk-vs-passk-reliability-metrics) · [LLN, CLT, and Confidence Intervals](../00_math/probability_stats.md#lln-clt-and-confidence-intervals) · [VLA Generalization, OOD Failure Modes, and Inference Deployment](vla_models.md#vla-generalization-ood-failure-modes-and-inference-deployment) · **Learn more:** [Robot Learning as an Empirical Science](https://arxiv.org/abs/2409.09491)
