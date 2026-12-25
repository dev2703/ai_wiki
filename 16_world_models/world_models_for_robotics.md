# World Models for Robotics
> Scope: sampling-based planning in learned models, policy evaluation without hardware, synthetic and counterfactual data, inverse dynamics and latent actions, latency and safety limits · **Related:** [README.md](README.md) · [latent_world_models.md](latent_world_models.md) · [video_world_models.md](video_world_models.md) · [jepa_predictive.md](jepa_predictive.md) · [15_robotics_embodied/README.md](../15_robotics_embodied/README.md) · **Source:** original papers

### Model-Predictive Planning in Learned World Models

**What:** The robot imagines many action sequences inside the world model, scores the outcomes, executes the start of a good plan, then observes and replans. Model predictive path integral control (MPPI) averages all candidates with weights that fall exponentially with cost, instead of keeping a hard elite set as the cross-entropy method (CEM) does.

**Why/When:** Useful when goals or costs change at test time and real trials are expensive: DINO-WM and V-JEPA 2-AC plan with CEM, TD-MPC2 with an MPPI variant. If planning is too slow, training a policy in imagination moves the cost out of the control loop.

**Key eq:** Candidate $i$ has actions $A^{(i)}$ and predicted cost $S_i$; $\lambda_{\mathrm{MPPI}}$ is a temperature in cost units, and $\kappa$ penalizes the spread over ensemble members $b$:

$$
w_i = \frac{e^{-(S_i - S_{\min}) / \lambda_{\mathrm{MPPI}}}}{\sum_j e^{-(S_j - S_{\min}) / \lambda_{\mathrm{MPPI}}}}, \qquad A \leftarrow \sum_i w_i A^{(i)}, \qquad S_i = \mathrm{mean}_b S_i^{(b)} + \kappa \ \mathrm{std}_b S_i^{(b)}
$$

**Example:**

```python
import numpy as np
def mppi(S, lam): e = np.exp(-(S - S.min()) / lam); return e / e.sum()  # shift by the best cost, then a softmax
S = np.array([1000.0, 1001.0, 1003.0])  # trajectory costs
print(np.exp(-S).sum(), [mppi(S, lam).round(2).tolist() for lam in (0.1, 1.0, 100.0)])  # 0.0 [[1.0, 0.0, 0.0], [0.71, 0.26, 0.04], [0.34, 0.33, 0.33]]
def plan(seed, kappa):  # true cost (a - 0.5)^2, learned by 5 bootstrapped tanh-feature models from data on [-1, 1]
    rng = np.random.default_rng(seed); X = rng.uniform(-1, 1, 60); Y = (X - 0.5) ** 2 + 0.05 * rng.normal(size=60); A = rng.uniform(-4, 4, 1000); P = []
    for _ in range(5):
        w, b, i = rng.normal(0, 2, 50), rng.uniform(-2, 2, 50), rng.integers(60, size=60); F = np.tanh(np.outer(X[i], w) + b)
        P.append(np.tanh(np.outer(A, w) + b) @ np.linalg.solve(F.T @ F + 1e-3 * np.eye(50), F.T @ Y[i]))
    return (mppi(np.mean(P, 0) + kappa * np.std(P, 0), 0.05) @ A - 0.5) ** 2  # true cost of the executed action
print({k: round(float(np.mean([plan(s, k) > 0.5 for s in range(300)])), 2) for k in (0, 1, 3)})  # {0: 0.7, 1: 0.37, 3: 0.05}
```

**Gotchas & Edge Cases:**

- **Subtract the best cost first:** with costs near 1,000 the raw weights underflow to a sum of exactly 0.0, and normalizing divides by zero. After the shift the same costs give weights 0.71, 0.26 and 0.04.
- **Temperature has the unit of the cost:** on these three costs, 0.1 keeps only the best plan and 100 averages all of them almost equally. Rescaling a reward term therefore changes the planner. Watch the effective sample size $1/\sum_i w_i^2$, which goes from 1.0 to 1.8 to 3.0 here.
- **Papers disagree on the direction:** MPPI divides the cost by its parameter, so small means sharp, and the information-theoretic MPC paper still calls it an inverse temperature. TD-MPC multiplies the return by its temperature, so large means sharp. Copying a value between them reverses its effect.
- **The planner hunts for model errors:** the toy models saw actions in $[-1, 1]$ but the search covers $[-4, 4]$. Trusting the ensemble mean, 70% of plans end with true cost above 0.5. A penalty of 3 standard deviations cuts this to 5%.
- **Disagreement cannot see shared mistakes:** members with the same architecture and data can extrapolate the same wrong way, and then the penalty stays small. Bound the actions to the range of the data as well.
- **Independent noise makes jerky commands:** averaging a few surviving samples passes their step-to-step noise to the motors. The information-theoretic MPC paper reports chattering and smooths the control sequence; sampling correlated noise also works.
- **Working horizons are short:** V-JEPA 2-AC planned one step ahead with a dense goal distance, TD-MPC2 three steps with a learned value at the end. A short horizon without either signal cannot see the goal.
- **A goal distance ignores the route:** matching a goal image says nothing about collisions, contact force or a cup knocked over on the way. Add those terms to the cost, and enforce hard limits outside the model.
- **Planning is not the only way to use the model:** DayDreamer taught a quadruped to roll over, stand and walk in about one hour of real time without a simulator. It trains a policy on imagined rollouts in one thread while another thread acts, so each action costs one forward pass.

**See:** [MPC and Cross-Entropy Method Planning](../06_rl/model_based_rl.md#mpc-and-cross-entropy-method-planning) · [TD-MPC and Implicit Latent Dynamics Planning](latent_world_models.md#td-mpc-and-implicit-latent-dynamics-planning) · [Action-Conditioned JEPA and Latent Planning](jepa_predictive.md#action-conditioned-jepa-and-latent-planning) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · **Learn more:** [MPPI](https://arxiv.org/abs/1509.01149) · [Information-theoretic MPC](https://arxiv.org/abs/1707.02342) · [DINO-WM](https://arxiv.org/abs/2411.04983) · [DayDreamer](https://arxiv.org/abs/2206.14176)

---

### Synthetic Policy Evaluation with World Models

**What:** Run a policy in closed loop inside a video world model: the model generates the next frames from the policy's actions, and a judge scores the final video. The aim is to rank policies without robot time, so agreement with real rankings matters, not realism.

**Why/When:** Comparing checkpoints when each real trial costs minutes and a manual reset, as in WorldGym and WorldEval. Use it to decide what to test on hardware, not to replace the final hardware test.

**Key eq:** Rank-violation metrics (MMRV) are defined in [Simulation Benchmarks and SIMPLER Evaluation](../15_robotics_embodied/embodied_reasoning_eval.md#simulation-benchmarks-and-simpler-evaluation). Here $\hat p$ corrects a synthetic success mean $\bar m_{\mathrm{synth}}$ using $n$ paired trials with real outcome $y_k$ and synthetic outcome $m_k$:

$$
\hat p = \bar m_{\mathrm{synth}} + \frac{1}{n} \sum_{k=1}^{n} (y_k - m_k)
$$

**Example:**

```python
import numpy as np
real, wm = np.array([0.185, 0.2, 0.706]), np.array([0.155, 0.2382, 0.674])  # success rates of three policies (WorldGym paper)
def mmrv(r, s): return float((np.abs(r[:, None] - r) * ((s[:, None] < s) != (r[:, None] < r))).max(1).mean())
score = lambda s: (round(float(np.corrcoef(real, s)[0, 1]), 3), round(mmrv(real, s), 3))  # Pearson r, MMRV
print(score(wm), score(np.array([0.24, 0.16, 0.674])))  # (0.992, 0.0) (0.986, 0.01)
# chance that r exceeds 0.9 for three policies with unrelated scores
print(round(float(np.arccos(0.9) / np.pi), 3)); rng = np.random.default_rng(0)  # 0.144
def estimates(n=40, N=2000):  # 40 real rollouts, each paired with a synthetic one, plus 2,000 synthetic only
    y = rng.random(n + N) < 0.6; m = y ^ (rng.random(n + N) < np.where(y, 0.03, 0.4))  # 40% of failures look like successes
    return y[:n].mean(), m[n:].mean(), m[n:].mean() + y[:n].mean() - m[:n].mean()  # real, synthetic, corrected
R = np.array([estimates() for _ in range(4000)]); print(R.mean(0).round(2).tolist(), R.std(0).round(3).tolist())  # [0.6, 0.74, 0.6] [0.076, 0.01, 0.063]
```

**Gotchas & Edge Cases:**

- **High correlation can still pick the wrong policy:** an invented world model that swaps the two close policies keeps Pearson $r$ at 0.986, because the third policy is far away. MMRV rises from 0 to 0.01 and shows the error. Report both.
- **Three policies prove little:** for completely unrelated scores, $r$ exceeds 0.9 in 14.4% of cases ($\arccos(0.9)/\pi$) with three policies. Use many checkpoints and tasks, and give an interval.
- **Do not resolve gaps smaller than the model's error:** in WorldGym's table the real and synthetic means differ by 3.3 points on average. The two weaker policies are only 1.5 points apart in reality, so their order could easily have flipped.
- **More synthetic rollouts sharpen the wrong number:** when 40% of failures look like successes, 2,000 rollouts report 0.74 with a standard deviation of 0.01, while the true rate is 0.6. Only paired real trials reveal the bias.
- **A few paired trials go further:** adding the average real-minus-synthetic difference from 40 pairs gives an unbiased 0.6 with standard deviation 0.063, against 0.076 for the 40 real trials alone. That is worth about 1.5 times as many real trials, and more if the model errs less.
- **The judge has its own error rates:** WorldGym measured a true-positive rate of 0.81 and a false-positive rate of 0.03 for its vision-language judge on real RT-1 videos (not generated ones). True success rates of 0.2 and 0.7 then read as 0.19 and 0.58, so gaps between policies shrink. Label a sample by hand.
- **Check action following before anything else:** a model that ignores actions gives every policy the same score. In WorldEval the average rank violation was 0.19 when the policy's own latents drove the video, 0.29 with vector-quantized actions and 0.42 with one-hot actions.
- **The policy sees generated frames:** artifacts can break a good policy, and clean generated scenes can flatter a weak one. First replay recorded real action sequences and compare the videos with what really happened.
- **Failures the model never saw do not occur:** if slips, drops or jams are missing from its training data, every policy looks safe. Include failed trials in training, and test on hardware anything that matters for safety.
- **Late frames are the least reliable ones:** success is usually judged at the end of a rollout, exactly where drift is largest. Split long tasks into stages and score each from a real start frame.

**See:** [Simulation Benchmarks and SIMPLER Evaluation](../15_robotics_embodied/embodied_reasoning_eval.md#simulation-benchmarks-and-simpler-evaluation) · [Statistical Power, Sample Sizing, and Confidence Intervals](../09_evaluation/eval_design.md#statistical-power-sample-sizing-and-confidence-intervals) · [Long-Horizon Drift, Exposure Bias, and Error Accumulation](video_world_models.md#long-horizon-drift-exposure-bias-and-error-accumulation) · [Physical Plausibility vs Visual Fidelity in Video Models](video_world_models.md#physical-plausibility-vs-visual-fidelity-in-video-models) · **Learn more:** [WorldEval](https://arxiv.org/abs/2505.19017) · [WorldGym](https://arxiv.org/abs/2506.00613)

---

### World Models for Data Augmentation and Counterfactual Rollouts

**What:** A world model can generate experience nobody recorded: new objects, scenes and behaviors, or an answer to "what if the robot had acted differently". Augmentation needs plausible, correctly labeled samples. Counterfactuals need more, because the model must know what an action causes and not only what usually accompanies it.

**Why/When:** Robot data is scarce, and failures are rare or dangerous to collect. DreamGen trains manipulation policies on generated videos; a counterfactual rollout replays a logged scene with a changed action.

**Key eq:** Outcome $o'$, action $a$, and a cause $h$ that influenced the logged action but was not recorded. Fitting the log gives the left side, and imposing an action on every scene needs the right side. A counterfactual about one logged episode $e$ also replaces $p(h)$ by $p(h \mid e)$:

$$
p(o' \mid a) = \sum_h p(o' \mid a, h) \ p(h \mid a) \qquad \neq \qquad p(o' \mid \mathrm{do}(a)) = \sum_h p(o' \mid a, h) \ p(h)
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); n = 200_000
hazard = rng.random(n) < 0.2  # visible to the driver, missing from the recorded observations
brake = rng.random(n) < np.where(hazard, 0.9, 0.1)  # the driver brakes mostly because of the hazard
risk = lambda h, b: np.where(h, np.where(b, 0.3, 0.9), 0.01)  # crash probability: braking helps whenever there is a hazard
crash = rng.random(n) < risk(hazard, brake); acts = (True, False)  # brake, do not brake
logged = [crash[brake == b].mean() for b in acts]  # what a model fitted to the log predicts for each action
forced = [risk(hazard, np.full(n, b)).mean() for b in acts]  # what happens when the action is imposed
adjusted = [sum(crash[(brake == b) & (hazard == h)].mean() * (hazard == h).mean() for h in acts) for b in acts]
print([[round(float(v), 3) for v in row] for row in (logged, forced, adjusted)])  # [[0.209, 0.034], [0.068, 0.188], [0.068, 0.188]]
```

**Gotchas & Edge Cases:**

- **The log can reverse cause and effect:** crashes follow braking 20.9% of the time and coasting 3.4%, because the driver brakes when something is wrong. Imposed on every scene, braking gives 6.8% and coasting 18.8%. A model fitted to this log advises against the brakes, and more data makes it more certain.
- **Adjustment needs the cause on record:** averaging over the hazard recovers 6.8% and 18.8% exactly as they should be. Give the model everything the demonstrator could see, including history, audio and side cameras.
- **Randomized actions break the link:** a small share of trials with random or perturbed actions identifies what actions do, whatever the demonstrator was thinking. Mark those trials so the model can weight them.
- **Success-only demonstrations teach optimism:** a model that never saw a failed grasp imagines that every grasp works. V-JEPA 2-AC was trained on trajectories with both successes and failures.
- **Generated video has no labels for action, state or force:** DreamGen fills in actions with an inverse dynamics model or latent actions, and sets the robot state to zeros. Label errors are systematic, so audit them on real clips with known actions.
- **More samples help slowly:** DreamGen saw policy performance rise about linearly in the logarithm of the number of generated trajectories, so each doubling buys the same gain at twice the price. Its 240,000 simulation samples took 54 hours on 1,500 GPUs, about 20 GPU-minutes each.
- **Generalization is real but partial:** starting from pick-and-place demonstrations in one environment, DreamGen reports 43.2% success on new behaviors in the seen environment and 28.5% in unseen ones. New initial frames still had to be collected by hand.
- **Filter for physics, not looks:** a sharp clip in which the object jumps into the gripper teaches a wrong contact. Automatic judges miss such errors too, so inspect a sample of what the filter accepts.
- **Keep real data in every batch:** where DreamGen had real demonstrations for a task, it trained on real and generated trajectories in equal shares. Training on generated data alone lets its artifacts define normal behavior.
- **Counterfactuals get weaker with every step:** the first imagined step leans on a real frame, later ones on the model alone. Branch from logged states, keep the rollouts short, and drop those that leave the data.

**See:** [Compounding Model Error and Short-Horizon Rollouts](../06_rl/model_based_rl.md#compounding-model-error-and-short-horizon-rollouts) · [Conditional Probability and Independence](../00_math/probability_stats.md#conditional-probability-and-independence) · [Offline RL and Distribution Shift](../06_rl/imitation_offline.md#offline-rl-and-distribution-shift) · [Action-Conditioned and Interactive Video World Models](video_world_models.md#action-conditioned-and-interactive-video-world-models) · **Learn more:** [DreamGen](https://arxiv.org/abs/2505.12705) · [WorldGym](https://arxiv.org/abs/2506.00613)

---

### Inverse Dynamics Models and Video-to-Action Pretraining

**What:** An inverse dynamics model (IDM) infers the action that connects two observations. Trained on a small labeled set, it can label huge amounts of action-free or generated video, which then trains a policy. Latent-action models go further and invent a discrete action code from frame pairs alone.

**Why/When:** Video is abundant and robot actions are not: VPT labeled about 70,000 hours of Minecraft video this way. UniPi and DreamGen use an IDM to turn generated video into robot commands, and LAPA pretrains a policy on latent codes.

**Key eq:** The IDM $q_\psi$ sees both sides of the action, a policy $\pi$ only the past. A latent-action model quantizes the change over a gap of $k$ steps into a code $z_t$, with decoder $D$ and stop-gradient $\mathrm{sg}$:

$$
\hat a_t = q_\psi(o_{t-k}, \ldots, o_{t+k}) \quad \mathrm{vs} \quad \pi(a_t \mid o_{\le t}), \qquad z_t = \mathrm{VQ}(e(o_t, o_{t+k})), \quad \min \Vert D(\mathrm{sg}(o_t), z_t) - o_{t+k} \Vert^2
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); n = 4000; s = rng.normal(size=(n, 2)); B, cam = rng.normal(size=(2, 16)), rng.normal(size=16)
act = rng.normal(size=(n, 3)); act[:, 2] = np.abs(act[:, 2])  # random play: dx, dy, grip force
see = lambda p: p @ B + 0.05 * rng.normal(size=(n, 16)); o0, o1 = see(s), see(s + 0.3 * act[:, :2])  # force leaves no trace
def r2(F, h=n // 2):  # held-out R2 of a linear readout for dx, dy, force
    F = np.column_stack([F, np.ones(n)]); W = np.linalg.lstsq(F[:h], act[:h], rcond=None)[0]
    return [round(float(v), 1) + 0.0 for v in 1 - ((act[h:] - F[h:] @ W) ** 2).mean(0) / act[h:].var(0)]
print(r2(o0), r2(np.column_stack([o0, o1])))  # [0.0, 0.0, 0.0] [1.0, 1.0, 0.0]
def latent_actions(D):  # 8 discrete codes from k-means on frame differences, no action labels
    for i in range(30): c = np.array([D[z == k].mean(0) for k in range(8)]) if i else D[:8]; z = ((D[:, None] - c) ** 2).sum(-1).argmin(1)
    return np.eye(8)[z]
print({m: r2(latent_actions(o1 - o0 + m * rng.normal(size=(n, 1)) * cam)) for m in (0, 1)})  # {0: [0.9, 0.7, 0.0], 1: [0.2, 0.0, 0.0]}
```

**Gotchas & Edge Cases:**

- **Knowing the outcome makes the task easy:** in random play the current frame explains none of the action ($R^2 = 0$), while the frame pair explains the motion fully (1.0). VPT's IDM reached 90.6% keypress accuracy from 1,962 labeled hours, and the paper calls it two orders of magnitude more data-efficient than behavior cloning.
- **An IDM is not a policy:** it needs the future frame, so it cannot act by itself. Use it offline for labels, or pair it with a model that proposes the next frames.
- **Forces are invisible:** the grip force stays at $R^2 = 0$ even with both frames, and pushing a wall harder changes no pixel. Record force, torque or touch for contact tasks, because no amount of video fixes this.
- **Latent codes describe whatever moves most:** with a moving camera whose effect is about three times the robot's, the 8 codes drop from 0.9 and 0.7 to 0.2 and 0.0 on the true motion. LAPA also found codes for camera movement. Prefer static cameras, stabilize the video, or condition on camera pose.
- **Codes are not commands:** a latent code has no unit and no robot attached. LAPA drops its latent-action head after pretraining and fine-tunes on a small set of labeled robot data.
- **Codebook size is a trade-off:** too few codes merge different motions (8 codes stop at 0.9 above), too many start to encode appearance. LAPA uses $8^4 = 4096$ combinations, against $256^7$ for binning each of 7 action dimensions into 256 tokens.
- **Fix the time gap in seconds, not frames:** LAPA set the gap to 0.6 seconds for robot video and 2.4 for slower human video, and saw performance drop at very large gaps. Mixing frame rates without resampling gives one code several speeds.
- **Coarse motion transfers, fine contact does not:** LAPA reached for the right object more often than a model pretrained with action labels, but was worse at grasping, mostly by closing the gripper too early.
- **Generated video is out of distribution for the IDM:** it was trained on real frames, and still returns confident actions for a hand that melts or an object that jumps. Check limits and smoothness before execution. UniPi ran its plans open loop in all experiments, so nothing corrected such errors.
- **Finished pixels may be unnecessary:** Video Prediction Policy uses a single forward pass of a video diffusion model as its visual encoder, in under 160 ms, and learns the actions from those features.

**See:** [Behavior Cloning and Covariate Shift](../06_rl/imitation_offline.md#behavior-cloning-and-covariate-shift) · [VQ-VAE and Discrete Codebook Collapse](../11_generative_models/autoencoders_vae.md#vq-vae-and-discrete-codebook-collapse) · [Action-Conditioned and Interactive Video World Models](video_world_models.md#action-conditioned-and-interactive-video-world-models) · [Teleoperation, Demonstrations, and Imitation in Robotics](../15_robotics_embodied/robot_learning.md#teleoperation-demonstrations-and-imitation-in-robotics) · **Learn more:** [VPT](https://arxiv.org/abs/2206.11795) · [LAPA](https://arxiv.org/abs/2410.11758) · [UniPi](https://arxiv.org/abs/2302.00111) · [Video Prediction Policy](https://arxiv.org/abs/2412.14803)

---

### Deployment Limits, Latency, and Safety of Embodied World Models

**What:** A world model in the loop adds delay, compute and a new way to be wrong. The world keeps moving while the model thinks, so its actions apply to a scene that has already changed. Imagined safety is evidence and not a guarantee, so independent limits must guard the robot.

**Why/When:** Decides where the model runs: offline for data and evaluation, at a slow planning level, or inside the control loop. DreamZero needed a 38-fold speedup to run a 14B video-action model in closed loop.

**Key eq:** Latency $L$, control rate $f_c$, delay in steps $d = f_c L$, chunk duration $T_c$. For $x_{t+1} = x_t - k x_{t-d}$ the loop is stable only below the gain $k_{\max}$. Idle share assumes inference runs while the previous chunk executes:

$$
k_{\max}(d) = 2 \sin\left(\frac{\pi}{2(2d + 1)}\right), \qquad \mathrm{idle} = \max\left(0, 1 - \frac{T_c}{L}\right)
$$

**Example:**

```python
import numpy as np
def swing(delay, gain=0.5, steps=60):  # drive x to 0 with x' = x + u, where u uses an observation `delay` steps old
    x, u = [1.0], [0.0] * delay
    for t in range(steps): u.append(-gain * x[-1]); x.append(x[-1] + u[t])
    return round(max(abs(v) for v in x[-10:]), 2)  # what is left of the initial error of 1.0
print({d: swing(d) for d in range(6)})  # {0: 0.0, 1: 0.0, 2: 0.04, 3: 4.02, 4: 31.7, 5: 77.69}
print({d: round(float(2 * np.sin(np.pi / (4 * d + 2))), 3) for d in range(6)})  # {0: 2.0, 1: 1.0, 2: 0.618, 3: 0.445, 4: 0.347, 5: 0.285}
def cost(latency, hz=30, speed=0.5, chunk=1.6):  # control steps elapsed, cm moved, idle share with asynchronous 1.6 s chunks
    return round(latency * hz, 1), round(100 * latency * speed, 1), round(max(0.0, 1 - chunk / latency), 2)
print({t: cost(t) for t in (5.7, 0.59, 0.15)})  # {5.7: (171.0, 285.0, 0.72), 0.59: (17.7, 29.5, 0.0), 0.15: (4.5, 7.5, 0.0)}
```

**Gotchas & Edge Cases:**

- **Delay destabilizes a good controller:** gain 0.5 removes the error with 0 or 1 steps of delay, but with 3 steps the error grows to 4 and with 5 to 78. The largest stable gain falls from 2.0 to 0.445 at 3 steps. Lower the gain, or predict the state at the time the action will execute.
- **A chunk rate is not a reaction time:** DreamZero generates chunks at about 7 Hz while the robot executes 48-step chunks at 30 Hz. Each new chunk still rests on an observation about 0.15 s old, which is 7.5 cm of travel at 0.5 m/s. Inside a chunk nothing reacts to a slipped object, so switch to the newer chunk as soon as it is ready.
- **Naive inference leaves the robot waiting:** 5.7 seconds for a chunk that lasts 1.6 seconds means idling 72% of the time, even when inference runs in parallel with execution. At 0.59 seconds the overlap is complete.
- **Read the hardware behind a speedup:** the 38-fold figure needs GB200 hardware, two GPUs that split the guidance passes, and a model trained to act after one denoising step. The same paper reports 9.6-fold on H100s, or about 0.6 seconds.
- **Feed back real frames:** DreamZero overwrites its generated frames with real observations after each chunk, which stops errors from accumulating across chunks. A model that keeps conditioning on its own video drifts.
- **Garbage output is not a safety alarm:** WorldEval shows one dangerous motion, both arms raised, for which the video collapsed into a mosaic. That signals an unfamiliar input and is not a calibrated detector. The dangerous case is a clean, plausible and wrong video.
- **No average score certifies safety:** an October 2025 review sorts failures into classes such as temporal consistency, physical conformity and grasp consistency. None of the scene-generation models it scored averaged 3 on its 4-point scale. Test every class that matters for your task on its own.
- **Keep the safety layer outside the model:** a model that never saw a person step in cannot predict one. Speed and force limits, collision checks and the emergency stop must run at control rate and must not depend on the prediction.
- **Give cost its own channel:** a penalty mixed into the reward can be traded away for task progress. SafeDreamer learns a separate cost model with a Lagrange multiplier and reports nearly zero cost, but on simulated Safety-Gymnasium tasks.
- **Check memory, precision and size against the task:** DreamZero's authors report about 6 seconds of visual memory and weak results below centimeter precision. A 14B model needs 28 GB for 16-bit weights alone, so it usually runs off the robot and inherits the network's delays and dropouts.

**See:** [Action-Conditioned JEPA and Latent Planning](jepa_predictive.md#action-conditioned-jepa-and-latent-planning) · [Long-Horizon Drift, Exposure Bias, and Error Accumulation](video_world_models.md#long-horizon-drift-exposure-bias-and-error-accumulation) · [Distillation, Consistency Models, and Reflow](../11_generative_models/flow_matching.md#distillation-consistency-models-and-reflow) · [Observation Conditioning, History Windows, and Real-Time Latency](../15_robotics_embodied/policy_architectures.md#observation-conditioning-history-windows-and-real-time-latency) · [State Estimation, Contact Dynamics, and Safety Limits](../15_robotics_embodied/robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) · **Learn more:** [DreamZero: World Action Models are Zero-shot Policies](https://arxiv.org/abs/2602.15922) · [Safety challenge of world models for embodied agents](https://arxiv.org/abs/2510.05865) · [SafeDreamer](https://arxiv.org/abs/2307.07176)
