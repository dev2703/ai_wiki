# Robotics and VLA Frontier
> Scope: generalist robot policies and zero-shot claims, RL and preference post-training, humanoid whole-body control, touch, force and sound, robot data scaling and its bottlenecks (snapshot as of 2026-12) · **Related:** [README.md](README.md) · [world_models.md](world_models.md) · [reasoning_agents.md](reasoning_agents.md) · [vla_models.md](../15_robotics_embodied/vla_models.md) · [robot_learning.md](../15_robotics_embodied/robot_learning.md) · **Source:** primary papers and project pages linked in each card

### Generalist VLA Scaling and Open-World Zero-Shot Control

**What:** Generalist policies from 2025 and 2026 drop the rule that every task needs demonstrations on the robot that runs it. They pool data from many robots, people and the web, add richer prompts or predicted video, and try new homes, instructions and task-robot pairs zero-shot. As of 2026-12 this works often enough to be useful, not often enough to trust.

**Why/When:** Choosing between zero-shot use, a handful of demonstrations and full fine-tuning for a new task, and reading launch claims. The basics are in [Vision-Language-Action Model Paradigm](../15_robotics_embodied/vla_models.md#vision-language-action-model-paradigm).

**Key eq:** Action chunk $a$, observation $o$, prompt $C$ with language, episode metadata and goal images. pi0.7 drops parts of $C$ at random in training, which allows guidance with weight $\beta$ at run time. Over $M$ tasks with success rates $p_j$ and $n$ trials each, mean success differs from coverage (solved at least once):

$$
\nabla_a \log \hat\pi = \nabla_a \log \pi_\theta(a \mid o, C) + \beta \left( \nabla_a \log \pi_\theta(a \mid o, C) - \nabla_a \log \pi_\theta(a \mid o, C_{\mathrm{drop}}) \right)
$$

$$
\mathrm{mean} = \frac{1}{M} \sum_{j} p_j \ \le \ \mathrm{coverage}_n = \frac{1}{M} \sum_{j} \left( 1 - (1 - p_j)^n \right)
$$

**Example:**

```python
import numpy as np
from math import lgamma, exp
def coverage(n, a=0.6, b=0.9):                                 # task success rates follow Beta(0.6, 0.9), mean 0.4
    return round(1 - exp(lgamma(b + n) + lgamma(a + b) - lgamma(b) - lgamma(a + b + n)), 2)
print([coverage(n) for n in (1, 3, 10, 50)])                   # [0.4, 0.62, 0.8, 0.92]
rng = np.random.default_rng(0); true = rng.beta(2, 1, 200_000) # success after fine-tuning, all candidate tasks
score = rng.binomial(10, true) / 10; kept = score >= 0.8       # a benchmark that keeps tasks scoring at least 80%
print([round(float(v), 2) for v in (true.mean(), score[kept].mean(), true[kept].mean())])    # [0.67, 0.91, 0.85]
# pi0.7's guidance weights in the convention where 1 means no guidance
print([round(1 + beta, 1) for beta in (1.3, 1.7, 2.2)])        # [2.3, 2.7, 3.2]
```

**Gotchas & Edge Cases:**

- **Coverage is not success:** NVIDIA's GR00T 2 page (vendor self-report, November 2026) headlines 40 of 50 unseen tasks as succeeding zero-shot. The same page puts the mean over trials at 40%. Coverage rises with the number of tries alone, from 0.4 with one trial to 0.8 with ten and 0.92 with fifty in the example. Ask for the mean and for trials per task.
- **Tasks picked by their result:** the whitepaper linked from that page (December 2026) says that the 50 tasks were chosen among those the model learns from five episodes, so its 95% five-shot rate is high partly by construction. In the example, tasks kept for scoring at least 80% average 0.91, while all candidates average 0.67. Look for the selection rule before the score.
- **Unseen still costs points:** pi0.7 (CoRL, November 2026) often passes 90% on tasks from its training data and reaches 60% to 80% on unseen tasks or task-robot pairs. Plan for retries and a human fallback.
- **"Unseen" is hard to prove:** pi0.7's authors warn that related skills may sit elsewhere in so large a dataset, under another label or inside another task. GR00T 2's 50 tasks do appear in other robots' data or in human video. Search the training data for the motion and the object, not only for the task name.
- **Metadata decides whether more data helps:** trained on growing sets of mixed quality, pi0.7 kept improving when it saw labels for speed, quality and mistakes, and could get worse without them. At run time it is prompted for quality 5, no mistakes and a short episode. Your own data needs such labels before that prompt means anything.
- **Guidance weights follow two conventions:** pi0.7 adds $\beta$ on top of the conditional prediction, so its 1.3, 1.7 and 2.2 equal 2.3, 2.7 and 3.2 on the scale of pi\*0.6, where 1 means no guidance. Copying a number across code bases changes how aggressive the arm gets.
- **Goal images add a second model to trust:** pi0.7 can follow pictures of the near future from a 14B image generator, refreshed every 4 seconds or when the subtask changes. They were decisive for a task that reverses a habit in the data. A wrong picture steers the arm just as well, so log them and compare with text-only runs.
- **Transfer shrinks as bodies differ:** in Gemini Robotics 1.5 (technical report, October 2025) the humanoid gained most from other robots' data, but the Motion Transfer recipe added less there than on the two arm platforms. pi0.7 folded shirts on an arm it had no folding data for in 80% of trials, against 80.6% for expert operators. They had never folded shirts with that arm either, so this is not parity with a trained operator.
- **New rooms count more than new hours:** pi0.5 (CoRL, September 2025), trained on 104 locations, did about as well in unseen mock homes as a control trained on data from those homes. In pi0.7, removing the 20% of data with the most varied tasks hurt unseen tasks clearly more than removing a random 20%. Collect breadth first.
- **A better arm does not fix the planner:** in Gemini Robotics 1.5's long-horizon tests the total failure rate was 22%, and wrong plans or badly timed success checks caused 13 of those 22 points. Sort failures into planning, checking and acting before you buy more demonstrations.

**See:** [VLA Generalization, OOD Failure Modes, and Inference Deployment](../15_robotics_embodied/vla_models.md#vla-generalization-ood-failure-modes-and-inference-deployment) · [Cross-Embodiment Action Spaces and Morphology Alignment](../15_robotics_embodied/vla_models.md#cross-embodiment-action-spaces-and-morphology-alignment) · [Hierarchical Dual-System Control for Fast and Slow VLAs](../15_robotics_embodied/vla_models.md#hierarchical-dual-system-control-for-fast-and-slow-vlas) · [Classifier-Free Guidance and Guidance Schedules](../11_generative_models/diffusion.md#classifier-free-guidance-and-guidance-schedules) · [Benchmark Contamination and Data Leakage](../09_evaluation/eval_design.md#benchmark-contamination-and-data-leakage) · [World Action Models and Unified Video-Policy Foundation Models](world_models.md#world-action-models-and-unified-video-policy-foundation-models) · **Learn more:** [pi0.7](https://arxiv.org/abs/2604.15483) · [pi0.5](https://arxiv.org/abs/2504.16054) · [Gemini Robotics 1.5](https://arxiv.org/abs/2510.03342) · [GR00T 2 project page and whitepaper](https://research.nvidia.com/labs/gear/gr00t-2/) · [pi\*0.6](https://arxiv.org/abs/2511.14759)

---

### Post-Training VLAs with Online RL and Preference Feedback

**What:** A policy that only imitates rarely beats its demonstrations. RL post-training learns from the robot's own outcomes: RECAP conditions the whole VLA on how good each action was, and RL Token trains a small actor-critic on frozen VLA features. Preference methods skip the reward and learn from pairs of a good and a bad action.

**Why/When:** When more demonstrations stop helping, mostly for precision, speed and the last failures before deployment. Earlier recipes such as HIL-SERL are in [Interactive Corrections, HG-DAgger, and Online RL Fine-Tuning](../15_robotics_embodied/robot_learning.md#interactive-corrections-hg-dagger-and-online-rl-fine-tuning).

**Key eq:** RECAP (the method behind pi\*0.6) marks an action with $I = 1$ when its advantage $A$ beats a threshold $\epsilon_\ell$ for task $\ell$, and sharpens with $\beta$. RL Token keeps a chunk $a$ near the VLA's proposal $\tilde a$ with weight $\beta_{\mathrm{BC}}$. FlowPRO scores the preferred $a^w$ and the rejected $a^l$ by how far their flow loss $L_\theta$ drops below that of the reference policy, and adds an imitation loss on $a^w$ to the second line:

$$
I = \mathbf{1}[A(o, a) \gt \epsilon_\ell], \qquad \hat\pi(a \mid o) \propto \pi(a \mid o) \left( \frac{\pi(a \mid I = 1, o)}{\pi(a \mid o)} \right)^{\beta}, \qquad \mathcal{L}_{\mathrm{actor}} = -Q(x, a) + \beta_{\mathrm{BC}} \Vert a - \tilde a \Vert^2
$$

$$
r(a) = \frac{\beta_r}{2} \left( L_{\mathrm{ref}}(a) - L_\theta(a) \right), \qquad \mathcal{L}_{\mathrm{PRO}} = -\log \sigma\left( r(a^w) - r(a^l) \right) - \frac{1}{2} \sum_{a \in \lbrace a^w, a^l \rbrace} \left[ \log \sigma(r(a)) + \log \sigma(-r(a)) \right]
$$

**Example:**

```python
import torch, torch.nn.functional as F
torch.set_default_dtype(torch.float64); good, bad, ref = torch.tensor([0.3, -0.3, 0.0])    # one action dimension
def reward(m, a): return (ref - a)**2 - (m - a)**2             # implicit reward of action a when the policy outputs m
def train(prox, sft):                                          # 0 and 0 is plain DPO, 1 and 1 is FlowPRO's full loss
    m = torch.zeros((), requires_grad=True); opt = torch.optim.Adam([m], lr=0.01)
    for _ in range(1000):
        rw, rl = reward(m, good), reward(m, bad)
        near = sum(F.logsigmoid(r) + F.logsigmoid(-r) for r in (rw, rl))    # keeps both rewards close to 0
        loss = -F.logsigmoid(rw - rl) - prox * near / 2 + sft * (m - good)**2
        opt.zero_grad(); loss.backward(); opt.step()
    return [round(v.item(), 2) for v in (m, rw, rw - rl)]      # policy output, reward of the good action, margin
print(train(0, 0), train(1, 1))                                # [3.46, -9.9, 4.15] [0.44, 0.07, 0.53]
```

**Gotchas & Edge Cases:**

- **A growing margin can hide a worse policy:** plain DPO in the example widens the reward gap to 4.15 while the output runs to 3.46, more than eleven times as far as the good action at 0.3, whose own reward falls to -9.9. FlowPRO (CoRL, November 2026) saw this on a real packing task: from familiar starting positions, plain DPO cut success from 80% to 13%, and the full loss reached 94%. Log both rewards, not only the gap.
- **"Positive" is relative to the dataset:** RECAP (RSS, July 2026) sets its threshold per task so that about 30% of demonstrations count as positive in pretraining and about 40% of rollouts in fine-tuning. For one laundry task, where imitation was reliable but slow, it is 10%. When the data mix changes, the same label means something else, so recompute it.
- **Corrections are assumed to be good:** RECAP marks every human correction as positive without checking it. A clumsy takeover is then imitated on purpose. Review corrections, and trim the first moments after the handover.
- **Strong guidance means aggressive motion:** RECAP's authors warn that a high $\beta$ pushes actions to the edge of what was learned. They rely on the threshold instead, and stay between 1.5 and 2.5 where guidance is useful. Tune it with speed and torque limits active.
- **One decision per control step is too many:** the critical phases in RL Token (CoRL, November 2026) last 250 to 1,000 steps at 50 Hz, with one reward at the end. Chunks of ten steps leave 25 to 100 decisions. The version without chunks did not reliably match the base policy, and two single-step baselines failed to learn the same task.
- **The 3x is for the hardest segment:** RL Token speeds up insertion and fastening phases by up to 3 times. If such a phase takes 10 s of a 60 s task, the whole task gets only 11% shorter. Full tasks also succeed less often than isolated phases, because earlier grasps still fail. Report both.
- **The actor may just copy the VLA:** RL Token shows the actor the VLA's proposal and also pulls it toward that proposal. In training the proposal is blanked at random, so the actor keeps a path of its own. Removing the pull was the most harmful ablation, so keep both parts.
- **Flow policies have no ready-made likelihood:** PPO needs the probability of the sampled action, which a deterministic flow sampler gives only through a costly ODE solve. piRL (arXiv, October 2025) injects learned or fixed noise, so each denoising step becomes a Gaussian. Neither wins everywhere: averaged over four simulation benchmarks, learned noise led with pi0 (80.3% to 78.7%) and fixed noise with pi0.5 (86.6% to 84.7%).
- **Two papers, opposite winners:** GRAPE (ICRA, June 2026) found that comparing whole trajectories beats step-wise DPO for OpenVLA, 50.3% to 39.3% in its real-robot tests. FlowPRO found that comparing single states beats trajectories by 3 to 7 points for flow models. It rewinds the robot, so both actions start from the same state. Align the pairs before you choose the loss.
- **Autonomous practice still needs people:** RECAP relies on humans for success labels, corrections and resets. Each round of its box-assembly task used 600 autonomous trials and 360 with interventions, and a significant gain in throughput came only after the second round. Count operator hours next to robot hours.

**See:** [Offline-to-Online Robot RL and Visual Reward Learning](../15_robotics_embodied/robot_learning.md#offline-to-online-robot-rl-and-visual-reward-learning) · [Discrete Action Tokens vs Continuous Action Experts](../15_robotics_embodied/vla_models.md#discrete-action-tokens-vs-continuous-action-experts) · [Direct Preference Optimization](../07_rl_for_llms/preference_optimization.md#direct-preference-optimization) · [ORPO and DPO Failure Modes](../07_rl_for_llms/preference_optimization.md#orpo-and-dpo-failure-modes) · [TRPO and Proximal Policy Optimization](../06_rl/policy_gradients.md#trpo-and-proximal-policy-optimization) · [Decision Transformer and Return-Conditioned Policies](../06_rl/imitation_offline.md#decision-transformer-and-return-conditioned-policies) · **Learn more:** [pi\*0.6 and RECAP](https://arxiv.org/abs/2511.14759) · [RL Token](https://arxiv.org/abs/2604.23073) · [FlowPRO](https://arxiv.org/abs/2606.05468) · [GRAPE](https://arxiv.org/abs/2411.19309) · [piRL](https://arxiv.org/abs/2510.25889) · [HIL-SERL](https://arxiv.org/abs/2410.21845)

---

### Humanoid Whole-Body Locomotion and Dexterous Manipulation

**What:** Humanoid systems such as Psi0 and GR00T 2 Lightning stack three layers. A slow model plans a chunk of motion from images and language, a controller trained by RL in simulation turns it into balanced joint targets at 50 to 60 Hz, and motor loops run faster still. For the middle layer, as of 2026-12, tracking human motion capture is replacing hand-written rewards.

**Why/When:** Carrying while walking, squatting to reach, stepping on a pedal, and any job where arms and legs share one balance. A bolted-down arm does not need the middle layer.

**Key eq:** A tracker earns reward for small errors $e_k$ in body positions, rotations and velocities, with weights $w_k$ and tolerances $\sigma_k$. ASAP then uses RL to learn a correction $\Delta_\phi$ to the action that makes the simulator $f$ reproduce real transitions (the goal in the second line), and fine-tunes the policy $\pi$ inside the corrected simulator:

$$
r_t = \sum_k w_k \exp\left( -\frac{\Vert e_{k,t} \Vert^2}{\sigma_k^2} \right), \qquad s_{t+1} = f\left( s_t, a_t + \Delta_\phi(s_t, a_t) \right), \quad a_t = \pi(s_t)
$$

$$
\min_\phi \sum_t \left\Vert f\left( s_t^{\mathrm{real}}, a_t^{\mathrm{real}} + \Delta_\phi(s_t^{\mathrm{real}}, a_t^{\mathrm{real}}) \right) - s_{t+1}^{\mathrm{real}} \right\Vert^2
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); x, a = rng.uniform(-1, 1, (2, 100))    # logged joint angles (rad) and commands
def sim(x, a): return x + 0.5 * a                              # simulator: full motor strength, no load
def real(x, a): return x + 0.5 * (0.6 * a - 0.2 * x)           # robot: 60% strength and a load that pulls back
w = np.linalg.lstsq(np.c_[x, a], 2 * (real(x, a) - sim(x, a)), rcond=None)[0]    # learned action correction
print(w.round(2).tolist())                                     # [-0.2, -0.4]
naive = lambda x, r: (r - x) / 0.5                             # policy that is exact in the raw simulator
tuned = lambda x, r: (naive(x, r) - w[0] * x) / (1 + w[1])     # policy that is exact in the corrected simulator
both = lambda x, r: (1 + w[1]) * tuned(x, r) + w[0] * x        # tuned policy, correction left on by mistake
def rmse(plant, policy, x=0.0):                                # follow a sine of 1 rad for 200 steps
    return round(float(np.mean([((x := plant(x, policy(x, r))) - r)**2 for r in np.sin(0.1 * np.arange(200))]))**0.5, 3)
print(rmse(sim, naive), rmse(real, naive), rmse(real, tuned), rmse(real, both))    # 0.0 0.106 0.0 0.106
```

**Gotchas & Edge Cases:**

- **The interface can matter more than the planner:** in SONIC's real tests (Science Robotics, August 2026), a VLA that predicted the controller's motion tokens averaged 68% on three whole-body tasks. Predicting explicit body poses instead gave 27%, and 0% against 60% on the most complex task. Such tokens belong to one controller version, so release the two together.
- **Feet carry the sim-to-real gap:** over 124 motions on a real Unitree G1, SONIC's mean joint error rose only from 22.3 to 25.7 mm, but at the feet from 29.0 to 53.7 mm. Test stepping, stairs and pedals separately.
- **Milliseconds matter in the lower loop:** GR00T 2 Lightning's planning delay of 124 ms (vendor whitepaper, December 2026) is only 7 steps at 50 Hz, and its 80-step chunk covers it. Nothing covers the tracking loop. In BeyondMimic's hardware tests (Science Robotics, August 2026), 5 ms of added delay caused one failure, and with 10 ms two of three trials failed. Measure worst-case jitter on the robot's own computer.
- **Collecting real data breaks robots:** ASAP (RSS, June 2025) broke two G1 robots while collecting it. Correcting all 23 joints would have needed more than 400 motion clips, so it learned a correction for 4 ankle joints from 100. Start with the joints that differ most.
- **Switch the correction off on the robot:** in the example, a policy tuned in the corrected simulator tracks without error on the real joint. Leaving the correction active there brings back the full 0.106 rad. ASAP deploys the policy alone.
- **Scale buys robustness more than precision:** from 1.2M to 42M parameters, SONIC's failures on unseen motions fell from 2.0% to 0.4%, while its joint error fell by only 14%, from 27.7 to 23.8 mm. A bigger tracker does not give you millimeter hands.
- **"Success" can mean that it did not fall:** SONIC counts a motion as tracked unless the root or an end effector is off by more than 0.25 m in height. With a VLA on top, its five real tasks averaged 75% over 10 to 20 trials each. Ask which of the two a number refers to.
- **Smoother is not more successful:** real-time chunking removed jitter in Psi0 (RSS, July 2026), yet the ablation task stayed at 9 of 10 trials with and without it, and GR00T N1.6 went from 7 to 6. Justify it by safety and speed, not by success.
- **Human video matters, and ten trials are coarse:** Psi0 pretrains on about 800 hours of egocentric human video and 30 hours of robot data. With a tenth of the main human set, one task fell from 8 to 1 of 10 trials and another only from 7 to 6. Repeat such ablations on several tasks.
- **Compression that suits grippers can ruin fingers:** GR00T 2 Lightning (vendor whitepaper, December 2026) predicts a video grid four times smaller so that it fits on the robot. After post-training it scored 6.7 points lower on gripper tasks, but fell from 68.6% to 34.3% on dexterous ones. NVIDIA has not isolated the cause. Retest the hands after every speedup.

**See:** [Control Loops, PID, Impedance, and Whole-Body Control](../15_robotics_embodied/robotics_basics.md#control-loops-pid-impedance-and-whole-body-control) · [Domain Randomization and System Identification](../15_robotics_embodied/sim2real_data.md#domain-randomization-and-system-identification) · [Hierarchical Dual-System Control for Fast and Slow VLAs](../15_robotics_embodied/vla_models.md#hierarchical-dual-system-control-for-fast-and-slow-vlas) · [Observation Conditioning, History Windows, and Real-Time Latency](../15_robotics_embodied/policy_architectures.md#observation-conditioning-history-windows-and-real-time-latency) · [TRPO and Proximal Policy Optimization](../06_rl/policy_gradients.md#trpo-and-proximal-policy-optimization) · [Reward Hacking and Specification Gaming](../06_rl/exploration_rewards.md#reward-hacking-and-specification-gaming) · **Learn more:** [SONIC](https://arxiv.org/abs/2511.07820) · [Psi0](https://arxiv.org/abs/2603.12263) · [ASAP](https://arxiv.org/abs/2502.01143) · [BeyondMimic](https://arxiv.org/abs/2508.08241) · [GR00T 2 project page and whitepaper](https://research.nvidia.com/labs/gear/gr00t-2/)

---

### Tactile, Force, and Audio Multimodal Embodied Foundation Models

**What:** A camera cannot see grip force, slip or the inside of a bag. These models feed touch images, force readings or contact sound into a pretrained VLA, so that contact can steer the motion. The hard part is fusion: a policy raised on vision tends to ignore the new sensor or to be thrown off by it.

**Why/When:** Insertion, wiping, tool use and grasping out of sight, or whenever a VLA reaches the right place and fails on contact. As of 2026-12 large generalists still lean on cameras: the GR00T 2 whitepaper (December 2026) says that the model takes no touch input.

**Key eq:** FuSe adds two losses that tie touch and sound to language. FTP-1 keeps a separate tactile stream $h$: action tokens $a$ read keys and values from vision and language $v$ and from $h$, while $v$ never reads $h$. An event of length $d$ is hit by one sample every $T$ seconds with probability $d / T$:

$$
\mathcal{L} = \mathcal{L}_{\mathrm{BC}} + \beta_{\mathrm{gen}} \mathcal{L}_{\mathrm{gen}} + \lambda_{\mathrm{con}} \mathcal{L}_{\mathrm{contrast}}, \qquad \mathrm{out}_a = \mathrm{softmax}\left( \frac{Q_a [K_v; K_h; K_a]^\top}{\sqrt{d_k}} \right) [V_v; V_h; V_a]
$$

$$
P(\mathrm{hit}) = \min\left( 1, \frac{d}{T} \right) = \frac{20 \ \mathrm{ms}}{200 \ \mathrm{ms}} = 0.1
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); n, t = 20_000, np.arange(200)  # 1 kHz force readings within one step of a 5 Hz policy
def windows(slip):                                             # the grip force drops by `slip` newtons for 20 ms
    load, start = rng.normal(3, 1, (n, 1)), rng.integers(-19, 200, (n, 1))
    return load, load + rng.normal(0, 0.1, (n, 200)) - slip * ((t >= start) & (t < start + 20))
inputs = {"latest": lambda load, x: -x[:, -1], "latest, tared": lambda load, x: load[:, 0] - x[:, -1],
          "window range": lambda load, x: np.ptp(x, axis=1)}   # what the policy is given to notice the slip
quiet, slips = windows(0.0), windows(1.0)
def caught(f): return round(float((f(*slips) > np.quantile(f(*quiet), 0.99)).mean()), 2)    # at 1% false alarms
print({name: caught(f) for name, f in inputs.items()})         # {'latest': 0.02, 'latest, tared': 0.1, 'window range': 1.0}
```

**Gotchas & Edge Cases:**

- **Adding touch can lower success:** in FTP-1's real-robot tests on familiar sensors (CoRL, November 2026), pi0.5 without touch averaged 45.3%. Two models with touch but no tactile pretraining scored 35.8% and 41.6%, and FTP-1 62.5%. Always run the no-touch baseline.
- **Fuse after the vision-language model:** in ForceVLA's ablation (NeurIPS, December 2025), force added before the backbone gave 55% with a linear layer and 0% with a mixture of experts. Added after it, plain concatenation gave 60% and the experts 80%. Without force the score was 45%. New inputs disturb a pretrained backbone, so attach them behind it.
- **The mixture of experts is not settled:** ForceVLA credits its expert routing, while FTP-1's authors saw no consistent gain from it and use a separate 300M-parameter tactile expert. Sensors and tasks differ, so try the simpler design first.
- **The new sensor gets ignored:** FuSe (ICRA, May 2025) found that a policy fine-tuned with the action loss alone leans on its old inputs, which is why it adds language losses for touch and sound. Feed the sensor's average reading at test time. If success does not move, the policy is not using it.
- **Some touch benchmarks are solved without touch:** pi0.5 without tactile input lifted the bottle in 97% and the can in 72% of UniVTAC simulation trials. Leaving out those two tasks lowers FTP-1's average from 66.7% to 59.5%. Report a vision-only score per task.
- **Sensor rate and policy rate differ:** in the example, a 5 Hz policy that gets only the latest force value catches a 20 ms slip in 2% of cases, and in 10% once the resting load is subtracted. The range over the whole window catches all of them. Feed a window or a fast encoder, not one sample.
- **Sound arrives late and carries motor noise:** ManiWAV (CoRL, November 2024) measured 0.23 s of audio delay on its robot and compensates for it. Mixing background sounds and recorded motor noise into the training data worked better than cleaning the sound at test time. Record the motors again for every new robot.
- **The window length depends on the task:** ManiWAV's pouring policy did worse with 1 s of sound, which held too little information, and with 10 s, which was too much to learn from. It uses 2 to 3 s.
- **"Unseen sensor" still means new training:** on two sensors missing from its pretraining data, FTP-1 averages 46.6% against 15.0% for pi0.5, but it trains a new encoder for each on 50 to 100 demonstrations per task. Budget those demonstrations.
- **Raw readings are not comparable:** touch sensors differ from unit to unit, so FuSe subtracts a static background image from every reading, and Sparsh (CoRL, November 2024) does the same for two of its three sensors. ForceVLA uses estimated forces, which its authors say may miss the precision of a direct measurement. Zero every sensor before a session.

**See:** [Control Loops, PID, Impedance, and Whole-Body Control](../15_robotics_embodied/robotics_basics.md#control-loops-pid-impedance-and-whole-body-control) · [State Estimation, Contact Dynamics, and Safety Limits](../15_robotics_embodied/robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) · [Closed-Loop Failure Detection and Recovery](../15_robotics_embodied/embodied_reasoning_eval.md#closed-loop-failure-detection-and-recovery) · [Inverse Dynamics Models and Video-to-Action Pretraining](../16_world_models/world_models_for_robotics.md#inverse-dynamics-models-and-video-to-action-pretraining) · [Contrastive Learning and InfoNCE Loss](../12_computer_vision/self_supervised.md#contrastive-learning-and-infonce-loss) · [Sparse Mixture of Experts](../03_transformers/moe.md#sparse-mixture-of-experts) · **Learn more:** [FuSe](https://arxiv.org/abs/2501.04693) · [FTP-1](https://arxiv.org/abs/2606.13102) · [ForceVLA](https://arxiv.org/abs/2505.22159) · [ManiWAV](https://arxiv.org/abs/2406.19464) · [Sparsh](https://arxiv.org/abs/2410.24090) · [GR00T 2 project page and whitepaper](https://research.nvidia.com/labs/gear/gr00t-2/)

---

### Robot Data Scaling Laws, Human Video Transfer, and Real-World Bottlenecks

**What:** Robot learning now has its own scaling curves: for a single task, error falls as a power law in the number of distinct rooms and objects, not in demonstrations. For pretraining, error on human hand motion falls with the logarithm of video hours. As of 2026-12 each curve rests on a handful of points, and slow real-world tests limit how well it can be checked.

**Why/When:** Planning a collection campaign, choosing between teleoperation, handheld grippers and human video, and deciding how many trials a claim needs. Dataset basics are in [Robot Datasets, OXE, and Scaling Data Collection](../15_robotics_embodied/sim2real_data.md#robot-datasets-oxe-and-scaling-data-collection).

**Key eq:** $S$ is the score in new places after training on $M$ environment-object pairs (one mouse-placing task), and $D$ is egocentric video in thousands of hours. Telling success rates $p$ and $q$ with mean $m$ apart takes $n$ trials per policy (two-sided 5% test, 80% power):

$$
1 - S = 1.263 M^{-0.683}, \qquad L_{\mathrm{val}}(D) = 0.024 - 0.003 \ln D
$$

$$
n = \left( \frac{1.96 \sqrt{2 m (1 - m)} + 0.8416 \sqrt{p (1 - p) + q (1 - q)}}{p - q} \right)^2
$$

**Example:**

```python
import numpy as np
M = 2.0 ** np.arange(6); gap = 1.263 * M**-0.683               # the printed fit at 1, 2, 4, ..., 32 environment-object pairs
need = (1.263 / 0.01) ** (1 / 0.683)                           # pairs for a score of 0.99
slope, c = np.polyfit(np.log(M), np.log(gap - 0.03), 1)        # refit the same points with 3% error that never goes away
def floored(m): return 0.03 + np.exp(c) * m**slope
print(round(need), round(float(np.abs(floored(M) / gap - 1).max()), 3), round(float(floored(need)), 3))    # 1193 0.038 0.036
def loss(D): return round(float(0.024 - 0.003 * np.log(D)), 4) # EgoScale's printed fit
print(loss(1), loss(20), loss(1000), round(float(np.exp(8))))  # 0.024 0.015 0.0033 2981
def trials(p, q):                                              # trials per policy to tell success rates p and q apart
    m = (p + q) / 2; s = 1.96 * (2 * m * (1 - m))**0.5 + 0.8416 * (p * (1 - p) + q * (1 - q))**0.5
    return int(np.ceil((s / (p - q))**2))
print(trials(0.95, 0.99), trials(0.99, 0.999))                 # 285 1059
```

**Gotchas & Edge Cases:**

- **Rooms and objects beat repeats:** in Data Scaling Laws (ICLR, April 2025), performance leveled off at about 400, 800 and 1,600 demonstrations for 8, 16 and 32 environment-object pairs, or 50 per pair. The number of demonstrations itself showed no clear power law. After about 50, or more for very dexterous tasks, move to a new room with a new object.
- **Six points cannot show a floor:** the authors predict that a score of 0.99 takes 1,191 pairs (1,193 from the rounded coefficients) and leave the test to future work. A curve that can never get below 3% error stays within 3.8% of their formula from 1 to 32 pairs (at 1 pair the formula itself gives a negative score), yet predicts 0.036 instead of 0.01 out there. Do not budget from the extrapolation.
- **Check the units:** EgoScale (CoRL, November 2026) states $D$ in hours, but its constants match its own plot only in thousands of hours: 0.024 at 1,000 hours and 0.015 at 20,000, where the plotted point is 0.0139 because the printed slope is rounded. Plugging in 1000 gives 0.0033, and the largest set, 20,854 hours, gives a negative loss.
- **A line in log hours has to end:** taken literally, EgoScale's printed fit reaches zero error at 2,981 thousand hours, and every further drop of 0.001 costs 1.4 times the data. The slope of the plotted points, 0.0034, puts zero near 1,200 thousand hours already. The authors stop at 20,854 hours and do not extrapolate.
- **Human video needs a little aligned robot data:** between pretraining and the task, EgoScale adds 50 hours of human and 4 hours of robot data recorded with matched cameras and motion capture. Its one-shot tests failed when either stage was missing. Labels for finger joints mattered too, and wrist motion alone did poorly.
- **Four levels, one run each:** GR00T 2 (vendor whitepaper, December 2026) reached 18%, 27%, 28% and 41% success on 72 tasks with 0%, 1%, 10% and 100% of its multi-view human video. The whitepaper calls the step from 1% to 10% noise. It also says that nobody knows how many robot hours an hour of human video is worth.
- **Clean data beats more data:** fine-tuning on 528 verified AgiBot World trajectories scored 0.59, against 0.41 with 482 unchecked ones added. The same paper (IROS, October 2025) fits its pretraining law to three dataset sizes, and the curve is flat: ten times the trajectories multiply the score by 1.29.
- **Wearable-data claims are hard to check:** Generalist's GEN-1 (vendor blog, April 2026) reports 99% average success after about one hour of robot data per task. Its base model saw over 500,000 hours from wearable devices and no robot data. The average covers three tasks, and the post admits that others fall short. Treat it as a company claim until outsiders can test the model.
- **Reliability is the real bottleneck:** telling 95% from 99% success takes 285 trials per policy, and 99% from 99.9% takes 1,059. At 3 minutes per trial, the first comparison alone fills 28.5 hours of robot time.
- **Fixed test sets misrank generalists:** in RoboArena (CoRL, September 2025), a standard protocol with 17 tasks correlated at 0.69 with an exhaustive ranking, and blind pairwise tests in varied scenes at 0.98. Even the best of the seven policies averaged less than 50 of 100 progress points.

**See:** [Real-World Robot Evaluation Protocols and Statistical Rigor](../15_robotics_embodied/embodied_reasoning_eval.md#real-world-robot-evaluation-protocols-and-statistical-rigor) · [Data Quality, Action Normalization, and Leakage in Robot Learning](../15_robotics_embodied/sim2real_data.md#data-quality-action-normalization-and-leakage-in-robot-learning) · [Neural Scaling Laws and Chinchilla](../04_llm_training/pretraining_scaling.md#neural-scaling-laws-and-chinchilla) · [Statistical Power, Sample Sizing, and Confidence Intervals](../09_evaluation/eval_design.md#statistical-power-sample-sizing-and-confidence-intervals) · [Arena Leaderboards and Bradley-Terry Elo Ratings](../09_evaluation/llm_as_judge.md#arena-leaderboards-and-bradley-terry-elo-ratings) · [Closing the Sim-to-Real Verification Gap with Learned Evaluators](world_models.md#closing-the-sim-to-real-verification-gap-with-learned-evaluators) · **Learn more:** [Data Scaling Laws in Imitation Learning](https://arxiv.org/abs/2410.18647) · [EgoScale](https://arxiv.org/abs/2602.16710) · [RoboArena](https://arxiv.org/abs/2506.18123) · [AgiBot World](https://arxiv.org/abs/2503.06669) · [GEN-1](https://generalistai.com/blog/gen-1) · [GR00T 2 project page and whitepaper](https://research.nvidia.com/labs/gear/gr00t-2/)
