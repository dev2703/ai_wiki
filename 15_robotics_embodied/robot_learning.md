# Robot Learning
> Scope: what teleoperated demonstrations really record, action chunking and temporal ensembling, multimodal demonstrations, human corrections, offline-to-online RL and visual rewards; the general theory of behavior cloning and DAgger lives in [imitation_offline.md](../06_rl/imitation_offline.md) · **Related:** [README.md](README.md) · [robotics_basics.md](robotics_basics.md) · [policy_architectures.md](policy_architectures.md) · [imitation_offline.md](../06_rl/imitation_offline.md) · **Source:** original papers

### Teleoperation, Demonstrations, and Imitation in Robotics

**What:** A person drives the robot with a leader arm, a VR controller or a handheld gripper while cameras and joint states are recorded, and a policy learns to copy the actions. The learning step is ordinary behavior cloning. The robotics part is deciding which signal counts as the action, how fast to sample it, and how varied the data should be.

**Why/When:** The default way to teach manipulation from tens of demonstrations, and a main data source for robot foundation models. ACT needed 50 demonstrations of 8 to 14 seconds for most of its tasks.

**Key eq:** $q^L$ is the leader position, which is the commanded target, $q^F$ the measured follower position, $H$ the number of predicted steps and $k$ the stiffness of the low-level controller. The policy regresses the leader because the size of the contact force $f$ lives in the gap:

$$
\min_\theta \ \mathbb{E}_{(o_t, q^L) \sim \mathcal{D}} \Vert \pi_\theta(o_t) - q^L_{t:t+H-1} \Vert_1, \qquad \lvert f_t \rvert \approx k \lvert q^L_t - q^F_t \rvert
$$

**Example:**

```python
import numpy as np
def follow(targets, surface=30.0, gain=0.6):               # gripper finger in mm, the object stops it at 30 mm
    x, path = 50.0, []
    for u in targets: x = max(x + gain * (u - x), surface); path.append(x)
    return np.array(path)
leader = np.array([45, 40, 35, 30, 24, 24, 24, 24.0])      # the operator keeps closing 6 mm past the surface
reached = follow(leader); replay = follow(reached)         # replay: measured positions used as action labels
print(reached.round(1).tolist())                           # [47.0, 42.8, 38.1, 33.2, 30.0, 30.0, 30.0, 30.0]
print(replay.round(1).tolist())                            # [48.2, 45.0, 40.9, 36.3, 32.5, 31.0, 30.4, 30.2]
def squeeze(target, x): return round(float(2.0 * (x[-1] - target[-1]) * (x[-1] <= 30)), 1)  # stiffness 2 N/mm
print(squeeze(leader, reached), squeeze(reached, replay))  # 12.0 0.0
```

**Gotchas & Edge Cases:**

- **Record the command, not the reached pose:** the gap between leader and follower is what makes the controller push, so ACT uses leader joints as labels. In the example, labels taken from the measured finger turn a 12 N squeeze into 0 N.
- **Measured labels also add lag:** the follower already trails the leader, and replaying it trails twice. In the example the finger touches at step 5, while the replay is still 0.2 mm short at step 8. If only measured states were logged, use a later state as the label.
- **The operator sees more than the policy:** a person watching the scene directly uses depth, touch and views that no camera records, so the labels look random given the images. Teleoperate through the robot's cameras, or check that the recordings alone are enough to solve the task.
- **Slow teleoperation changes the behavior:** in ALOHA's study with six people, going from 50 Hz to 5 Hz made tasks 62% slower, with zip-tie threading rising from 20 to 33 s. Hesitant data teaches a hesitant policy.
- **Pauses teach the robot to freeze:** while the operator thinks, the label is "stay here", and a single-step policy can stick in that state. Trim idle frames or predict chunks longer than the pause, but keep the waits a task needs, such as pouring.
- **Operators disagree:** two people grasp the same cup differently. That is fine for a multimodal output head and harmful for plain regression. Agree on a protocol, and store the operator with each episode so you can filter or condition on it.
- **Variety beats count:** 50 demonstrations from one start pose teach one start pose. Vary object pose, robot start, lighting and distractors on purpose, and write down the covered range, because that is where the policy will work.
- **Perfect demonstrations hide recovery:** a policy that has only seen success cannot return from a miss. Start some episodes from near-failures and cut the part that caused them. Keep failed episodes out of cloning, but save them for training success classifiers.
- **Clocks drift apart:** a 30 fps camera that is one frame late is 33 ms off, or 1.7 control steps at 50 Hz. Timestamp every sensor at capture on one clock, then resample to a fixed rate.
- **Joint copying or IK:** a leader arm with matching kinematics maps joint to joint and avoids inverse-kinematics (IK) failures near singularities, as in ALOHA, but ties the data to that arm. VR and handheld grippers record poses that transfer, and need a check that the arm can reach them.

**See:** [Behavior Cloning and Covariate Shift](../06_rl/imitation_offline.md#behavior-cloning-and-covariate-shift) · [Action Spaces, Proprioception, and State Representations](robotics_basics.md#action-spaces-proprioception-and-state-representations) · [Robot Datasets, OXE, and Scaling Data Collection](sim2real_data.md#robot-datasets-oxe-and-scaling-data-collection) · **Learn more:** [ACT and ALOHA](https://arxiv.org/abs/2304.13705) · [Mobile ALOHA](https://arxiv.org/abs/2401.02117)

---

### Action Chunking and Temporal Ensembling

**What:** The policy predicts the next $H$ actions at once and executes some or all of them before looking again. Fewer decisions leave fewer chances for errors to compound, and a chunk can carry the robot through a pause. Temporal ensembling instead queries at every step and averages the overlapping predictions for the current moment.

**Why/When:** ACT, Diffusion Policy and most vision-language-action models output chunks. The price is reaction time, which chunk length, replanning and ensembling trade against smoothness.

**Key eq:** $H$ is the chunk length (the ACT paper calls it $k$) and $m$ sets the decay. $A_t$ lists the predictions for step $t$ from the $n \le H$ chunks that cover it, ordered from the oldest chunk to the newest:

$$
\hat a_{t:t+H-1} = \pi_\theta(o_t), \qquad a_t = \frac{\sum_{i=0}^{n-1} w_i A_t[i]}{\sum_{i=0}^{n-1} w_i}, \qquad w_i = e^{-m i}, \quad i = 0 \ \text{is the oldest}
$$

**Example:**

```python
import numpy as np
H, hz = 100, 50                                            # chunk length in steps and control rate
def weights(m): w = np.exp(-m * np.arange(H)); return w / w.sum()  # index 0 is the oldest prediction
def reaction(m):                                           # steps until predictions made after a change hold half the weight
    return int(np.argmax(np.cumsum(weights(m)[::-1]) >= 0.5)) + 1
print([reaction(m) for m in (0.0, 0.01, 0.1)], reaction(0.01) / hz)  # [50, 63, 94] 1.26
print(weights(0.01)[[0, -1]].round(4).tolist())            # [0.0157, 0.0058]
loss, real = np.full(H, 0.2), np.arange(H) < 10            # last chunk of an episode: 10 real steps, 90 padded
print(round(float((loss * real).mean()), 3), round(float((loss * real).sum() / real.sum()), 3))  # 0.02 0.2
```

**Gotchas & Edge Cases:**

- **The oldest prediction weighs most:** index 0 belongs to the oldest chunk, so a larger $m$ reacts more slowly. With $H = 100$ at 50 Hz and $m = 0.01$, predictions made after a change hold half the weight only after 63 steps, or 1.26 s. With $m = 0$ that takes 50 steps, and with $m = 0.1$ it takes 94.
- **Tune seconds, not steps:** ACT's success rose from 1% with single steps to 44% with $H = 100$, then tapered slightly for longer chunks. That is a result about 2 s chunks at 50 Hz. The same 100 steps last 20 s at 5 Hz.
- **Long chunks are blind:** nothing seen during the executed part can change it, so a dropped object can go unnoticed until the next query. Execute a prefix and replan, and choose its length from how fast the scene can change.
- **Ensembling needs inference inside one control step:** ACT takes about 10 ms per query, which fits a 20 ms period. Diffusion policies and vision-language-action models usually do not fit, so they execute part of a chunk instead.
- **Averages of good actions can be bad:** when overlapping chunks pass an obstacle on different sides, the mean goes through it. Ensembling helped ACT by 3.3% and hurt the retrieval baseline VINN by 20%. Averaging quaternions, Euler angles or binary gripper commands fails too.
- **Chunk boundaries jump:** a new chunk starts from a new observation and perhaps a new plan, which the motors see as a velocity spike. Blend the overlap, or generate the new chunk to continue the old one, as real-time chunking does.
- **Masked loss still divides by the padding:** ACT's released code computes `(all_l1 * ~is_pad.unsqueeze(-1)).mean()`. A chunk with 10 real steps out of 100 then counts one tenth, 0.02 instead of 0.2 in the example. Divide by the number of real steps if the end of the task matters.
- **The style variable matters for human data:** ACT trains as a conditional VAE with KL weight 10 and sets the latent to zero at test time. Dropping that objective cut success from 35.3% to 2% on human demonstrations, and changed almost nothing on scripted ones.
- **Base and arms answer at different speeds:** if a mobile base lags by $d$ steps, Mobile ALOHA runs the first $H - d$ arm actions together with the last $H - d$ base actions of the chunk. Without the shift the arm reaches before the base arrives.
- **A chunk only covers what fits in it:** a pause shorter than $H$ needs no memory, because the chunk plays through it. A longer pause, or a state that the task visits twice, still needs history or a progress signal.

**See:** [Observation Conditioning, History Windows, and Real-Time Latency](policy_architectures.md#observation-conditioning-history-windows-and-real-time-latency) · [Variational Autoencoders and the ELBO](../11_generative_models/autoencoders_vae.md#variational-autoencoders-and-the-elbo) · [Behavior Cloning and Covariate Shift](../06_rl/imitation_offline.md#behavior-cloning-and-covariate-shift) · **Learn more:** [ACT and ALOHA](https://arxiv.org/abs/2304.13705) · [Mobile ALOHA](https://arxiv.org/abs/2401.02117)

---

### Multimodal Action Distributions and Mode Averaging

**What:** People solve the same scene in different ways, so the actions recorded for one observation form several separate peaks. A regression head returns a blend that nobody demonstrated. A robot policy needs an output head that can represent the peaks, and an execution rule that stays with the one it picked.

**Why/When:** Passing an obstacle on either side, several valid grasps, mixed operators, or subtasks in any order. How separate the peaks are decides between regression, mixtures, bins, tokens and diffusion heads.

**Key eq:** $c$ is a constant prediction, $a$ and $a'$ are independent draws from the demonstrations, $w_j$ are mixture weights, and $E_\theta$ is the energy of an implicit policy:

$$
\arg\min_c \mathbb{E} \Vert a - c \Vert^2 = \mathbb{E}[a], \qquad \mathbb{E} \Vert a - a' \Vert^2 = 2 \mathbb{E} \Vert a - \mathbb{E}[a] \Vert^2
$$

$$
p_\theta(a \mid o) = \sum_{j=1}^{M} w_j(o) \mathcal{N}\left( a; \mu_j(o), \sigma_j^2(o) I \right), \qquad \hat a = \arg\min_a E_\theta(o, a)
$$

**Example:**

```python
import numpy as np
from math import comb
def clears(chunk, steps=10, need=5):                       # obstacle ahead: 5 net sideways steps are enough to miss it
    n = steps // chunk                                     # one independent left-or-right choice per chunk
    return sum(comb(n, r) for r in range(n + 1) if abs(2*r - n) * chunk >= need) / 2**n
print([round(clears(c), 3) for c in (1, 2, 5, 10)])        # [0.109, 0.375, 0.5, 1.0]
a = np.array([1.0] * 7 + [-1.0] * 3)                       # 70% of demonstrations pass right, 30% left
print(float(a.mean()), float(np.median(a)))                # 0.4 1.0
mean_mse, sampler_mse = ((a - a.mean())**2).mean(), ((a[:, None] - a[None])**2).mean()
print(round(float(mean_mse), 2), round(float(sampler_mse), 2))  # 0.84 1.68
```

**Gotchas & Edge Cases:**

- **A correct distribution can still fail:** choosing a side anew at every step clears the obstacle only 10.9% of the time, while one choice per ten-step chunk always clears it. This is the worst case, where the image does not reveal the side already taken. Commit through chunks, or show the policy its recent path.
- **MSE ranks policies backwards:** a perfect sampler always has twice the MSE of the useless mean, 1.68 against 0.84 in the example. Choose checkpoints by rollouts, or by the distance to the nearest demonstrated action.
- **L1 is not a cure:** the median picks the majority side at a 70/30 split. At 50/50 every value between the two modes has the same L1 loss, so the network may land anywhere in between.
- **Independent bins mix modes:** with one categorical per dimension, the modes $(-1, -1)$ and $(1, 1)$ also produce $(-1, 1)$ and $(1, -1)$, together half of the time. Decode the dimensions one after another, or cluster whole action vectors.
- **Clusters need a check:** Behavior Transformer predicts a k-means bin with a focal loss, plus an offset that is trained only for the true bin. Rare but decisive actions, such as closing the gripper, may get no center of their own. In the Diffusion Policy paper it also switches between modes within one rollout.
- **Mixture heads collapse:** a component that sits on one repeated value can shrink its variance and drive the loss toward minus infinity, and gripper channels invite this. Put a floor under $\sigma_j$ and watch the mixture weights.
- **Implicit policies are sharp but delicate:** an energy model represents sudden switches well. It needs sampled negatives in training, typically 256 per example, and a search over actions at test time. The Diffusion Policy authors found its training unstable and its checkpoints hard to choose.
- **False multimodality:** two labels for one image often mean missing input, such as history, force, the instruction or a time offset. A stronger head then flips between task phases at random. Add the missing signal first.
- **The popular mode may be blocked:** taking the most likely bin or component ignores that the usual side is occupied today. Sample several candidates and score them with a collision check or a learned value.
- **Smoothing brings the average back:** temporal ensembling, moving averages and chunk blending all mix modes that the network kept apart. Inspect the executed path, not only the network output.

**See:** [Behavior Cloning and Covariate Shift](../06_rl/imitation_offline.md#behavior-cloning-and-covariate-shift) · [Energy-Based Models and Partition Functions](../11_generative_models/flows_ebms.md#energy-based-models-and-partition-functions) · [Diffusion Policy for Visuomotor Control](policy_architectures.md#diffusion-policy-for-visuomotor-control) · [Autoregressive Action Tokenization and FAST](policy_architectures.md#autoregressive-action-tokenization-and-fast) · **Learn more:** [Implicit Behavioral Cloning](https://arxiv.org/abs/2109.00137) · [Behavior Transformers](https://arxiv.org/abs/2206.11251)

---

### Interactive Corrections, HG-DAgger, and Online RL Fine-Tuning

**What:** The robot runs its own policy while a person watches and takes over when it is about to fail. HG-DAgger retrains by imitation on those correction segments, and human-in-the-loop RL feeds them to an off-policy learner that can improve beyond the demonstrations. Both collect data exactly where the policy goes wrong.

**Why/When:** When more passive demonstrations stop helping, because failures happen in states that demonstrations never visit. HIL-SERL reports 1 to 2.5 hours of real-robot training per task, starting from 20 to 30 demonstrations.

**Key eq:** The gate $g_t$ is 1 while the person holds control and $a_t^h$ is their command. The doubt of $N$ ensemble members is the norm of their per-dimension variances. Residual RL instead adds a learned correction to a fixed controller $\pi_{\mathrm{base}}$:

$$
a_t = g_t a_t^h + (1 - g_t) \pi_\theta(o_t), \qquad \mathcal{D} \leftarrow \mathcal{D} \cup \lbrace (o_t, a_t^h) : g_t = 1 \rbrace, \qquad \mathrm{doubt}_t = \Vert \mathrm{diag} \ \mathrm{Cov}(\pi_1(o_t), \dots, \pi_N(o_t)) \Vert_2
$$

$$
a_t = \pi_{\mathrm{base}}(o_t) + \pi_\theta(o_t) \quad \text{(residual RL)}
$$

**Example:**

```python
import numpy as np
human = [None, None, -0.3, -0.2, None, 0.4]                # operator command, None while hands are off
policy = [0.1, 0.2, 0.5, 0.6, 0.1, -0.5]
executed = [p if h is None else h for h, p in zip(human, policy)]
rl_buffer = executed                                       # HIL-SERL: every executed step
demo_buffer = [h for h in human if h is not None]          # HIL-SERL: corrections go here as well
print(executed, len(rl_buffer), len(demo_buffer))          # [0.1, 0.2, -0.3, -0.2, 0.1, 0.4] 6 3
members = np.array([[0.10, 0.2], [0.14, 0.2], [0.06, 0.5]])  # 3 ensemble members, 2 action dimensions
doubt = float(np.linalg.norm(members.var(axis=0)))         # divisor N; with N - 1 this is 0.03
log = [0.09, 0.07, 0.05, 0.045, 0.04, 0.03, 0.012, 0.018]  # doubt at each past takeover, oldest first
threshold = float(np.mean(log[-(len(log) // 4):]))         # HG-DAgger: mean of the last quarter
print(round(doubt, 4), round(threshold, 4), doubt > threshold)  # 0.02 0.015 True
```

**Gotchas & Edge Cases:**

- **Log what ran, not what the policy proposed:** during a takeover the next state follows from the human command. Storing the policy's proposal with that next state teaches a critic false dynamics.
- **Hand over control instead of relabeling:** in classic DAgger the expert labels states while the novice may be driving, and people label poorly when the robot does not respond to them. HG-DAgger gives the person full control and records labels only during that time.
- **Two buffers, two rules:** HIL-SERL stores corrections in both the demonstration and the RL buffer, and the policy's own steps only in the RL buffer. Each batch takes half from each, so one bad entry in the small demonstration buffer is replayed many times.
- **The steps before a takeover are the mistake:** do not clone them, and trim the first moments of the takeover while the person is still reacting. An RL learner can use them, because it learns from the outcome.
- **Rescues that finish the task inflate the value:** the HIL-SERL authors warn that long interventions leading to success make the critic overestimate, especially early in training. Correct briefly, then give control back.
- **Takeover jumps:** the input device and the robot are rarely in the same pose at the switch. Use relative control or align the device first, or every correction starts with a jerk that the policy then learns.
- **Late or missed takeovers:** human gating only works when trouble is visible in time, so slow the robot down. HG-DAgger also learns a doubt threshold that marks risky states. Normalize the action dimensions first, because the doubt adds variances of radians, meters and gripper values.
- **Residual policies start by breaking the base:** random initial outputs disturb a working controller. Initialize the last layer to zero, train the critic alone at first, and bound the residual. Residual RL stores the residual in replay, not the executed sum, so the critic must be given the residual too.
- **Corrections drown or take over:** 300 correction steps among 30,000 demonstration steps are 1% of a uniform batch. Training on them alone forgets everything else. Sample a fixed share, and rerun the full evaluation after each round.
- **Success with help is not autonomy:** report autonomous success and interventions per hour separately. The intervention rate also depends on the patience of the operator, so keep the person and the takeover rule fixed when comparing policies.

**See:** [DAgger and Interactive Imitation Learning](../06_rl/imitation_offline.md#dagger-and-interactive-imitation-learning) · [Continuous Control with DDPG, TD3, and SAC](../06_rl/policy_gradients.md#continuous-control-with-ddpg-td3-and-sac) · [Closed-Loop Failure Detection and Recovery](embodied_reasoning_eval.md#closed-loop-failure-detection-and-recovery) · **Learn more:** [DAgger](https://arxiv.org/abs/1011.0686) · [HG-DAgger](https://arxiv.org/abs/1810.02890) · [HIL-SERL](https://arxiv.org/abs/2410.21845) · [Residual RL for Robot Control](https://arxiv.org/abs/1812.03201) · [Residual Policy Learning](https://arxiv.org/abs/1812.06298)

---

### Offline-to-Online Robot RL and Visual Reward Learning

**What:** Offline-to-online RL starts from logged robot data and keeps improving from the robot's own trials. The old data supplies early successes, and a normalized critic keeps values bounded for actions it has never seen. Real scenes rarely provide a reward, so it is learned from images, as a success classifier or as distance to a goal image.

**Why/When:** Precise or contact-rich tasks where imitation levels off, and every real trial costs time, wear and a reset.

**Key eq:** The critic has last-layer weights $w$ on $d$ features after LayerNorm (LN) without learned scale. $\phi$ is a frozen image encoder, $o_g$ the goal image and $S$ the similarity to the goal:

$$
Q(o, a) = w^\top \mathrm{relu}(\mathrm{LN}(h(o, a))) \ \Rightarrow \ \lvert Q \rvert \le \sqrt{d} \Vert w \Vert, \qquad \mathrm{batch} = \tfrac{1}{2} \text{offline} + \tfrac{1}{2} \text{online}
$$

$$
S(o) = -\Vert \phi(o) - \phi(o_g) \Vert_2, \qquad r_t = S(o_{t+1}) - S(o_t), \qquad \sum_{t=0}^{T-1} r_t = S(o_T) - S(o_0)
$$

**Example:**

```python
import torch, torch.nn.functional as F
W = torch.tensor([[1., -2., 0.5, 3.], [0.5, 1., -1., 2.]]); b = torch.tensor([1., -1., 2., 0.5])
def q(scale, norm):                                        # one hidden layer, action = scale * (1, 1)
    h = torch.tensor([scale, scale]) @ W + b               # shape [4]
    h = F.layer_norm(h, (4,)) if norm else h               # after LayerNorm the feature norm is sqrt(4) = 2
    return round(float(F.relu(h).sum()), 2)                # output weights are all 1, so |Q| <= 2 * 2
print([q(s, False) for s in (1., 10., 1000.)])             # [9.5, 66.5, 6501.5]
print([q(s, True) for s in (1., 10., 1000.)])              # [1.59, 1.7, 1.7]
def rewards(dist): return [round(x - y, 1) for x, y in zip(dist, dist[1:])]  # drop in distance to the goal
direct, detour = [1.0, 0.7, 0.4, 0.0], [1.0, 1.6, 0.9, 1.4, 0.0]
print(rewards(direct), round(sum(rewards(direct)), 1))     # [0.3, 0.3, 0.4] 1.0
print(rewards(detour), round(sum(rewards(detour)), 1))     # [-0.6, 0.7, -0.5, 1.4] 1.0
```

**Gotchas & Edge Cases:**

- **Critics explode away from the data:** without normalization the example's value grows from 9.5 to 6501.5 as the action scales up, while LayerNorm holds it at 1.7. A policy that maximizes the critic goes looking for exactly these phantom values.
- **The bound grows with width:** RLPD states the bound as the norm of $w$ alone, which assumes features of unit norm. PyTorch's LayerNorm gives features of norm $\sqrt{d}$, so 16 for 256 units, and its learned scale and bias loosen it further. It stays finite, which is what matters.
- **Half of every batch is old data:** RLPD samples 50/50 for the whole run, with no pretraining and no cloning term. Old data with another action convention, camera or reward therefore spoils half of every batch for good. Convert and relabel it first.
- **Many updates per step overfit the critic:** RLPD takes 20 gradient steps per environment step, which it supports with ten critics and a minimum over a random one or two of them. Lower the ratio if you use fewer critics. Real robots train asynchronously, so log the ratio you actually get.
- **Expect a dip at the switch:** a policy trained offline often gets worse when online updates begin, because its values are corrected on new states. Fill the online buffer before the first update and keep the offline data in the mix.
- **The discount is a time constant:** at 10 Hz, $\gamma = 0.97$ looks about 3.3 s ahead and $\gamma = 0.985$ about 6.7 s; HIL-SERL's tasks use 0.96 to 0.985. At 50 Hz the same values see a fifth of that. Set $\gamma$ from the task duration.
- **Success classifiers get exploited:** with 1% false positives per frame, 63% of 100-step episodes contain at least one false success if the errors are independent. HIL-SERL's classifiers generally pass 95% accuracy, with extra false-positive examples collected where needed. Also require several positive frames in a row.
- **Difference rewards ignore the route:** the VIP reward telescopes, so the detour earns the same undiscounted return of 1.0 as the direct path. Discounting or a time penalty restores the preference for speed.
- **A goal image says little:** VIP only covers tasks that one image can specify, so order and force are invisible. Lighting, a moved camera or the arm in the way also change the score without progress. Plot the reward on logged successes and failures before training on it.
- **Timeouts are not failures:** when an episode stops at a time limit, keep bootstrapping from the last state. Treat only real success or failure as terminal, or the critic learns that states near the limit are worthless.

**See:** [Offline RL and Distribution Shift](../06_rl/imitation_offline.md#offline-rl-and-distribution-shift) · [Conservative Q-Learning and Implicit Q-Learning](../06_rl/imitation_offline.md#conservative-q-learning-and-implicit-q-learning) · [Potential-Based Reward Shaping](../06_rl/exploration_rewards.md#potential-based-reward-shaping) · [Reward Hacking and Specification Gaming](../06_rl/exploration_rewards.md#reward-hacking-and-specification-gaming) · [Layer Normalization](../02_deep_learning/regularization_norm.md#layer-normalization) · **Learn more:** [RLPD](https://arxiv.org/abs/2302.02948) · [VIP](https://arxiv.org/abs/2210.00030) · [HIL-SERL](https://arxiv.org/abs/2410.21845)
