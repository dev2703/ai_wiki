# Policy Architectures
> Scope: diffusion action heads, few-step flow and consistency policies, FAST action tokens, point-cloud and equivariant policies, observation conditioning and real-time execution; $t$ is the control step, denoising step $k$ counts down from noise to clean actions at 0 as in [diffusion.md](../11_generative_models/diffusion.md), and flow time runs from noise at 0 to actions at 1 as in [flow_matching.md](../11_generative_models/flow_matching.md) · **Related:** [README.md](README.md) · [robotics_basics.md](robotics_basics.md) · [robot_learning.md](robot_learning.md) · [vla_models.md](vla_models.md) · **Source:** original papers and their released code

### Diffusion Policy for Visuomotor Control

**What:** The policy generates a short future action sequence by denoising Gaussian noise, conditioned on recent images and robot state. Sampling lets it settle on one demonstrated behavior instead of averaging several. It predicts $T_p$ steps, executes $T_a$ of them, then replans from a fresh observation.

**Why/When:** A strong default for imitation learning with tens to a few hundred demonstrations, and the base of many 3D, equivariant and few-step variants.

**Key eq:** $O_t$ holds the last $T_o$ observations and $A_t^k$ is the action chunk at denoising step $k$, clean at $k = 0$ and pure noise at $k = K$:

$$
A_t^k = \sqrt{\bar\alpha_k} A_t^0 + \sqrt{1 - \bar\alpha_k} \epsilon, \qquad L = \mathbb{E}_{k, \epsilon} \Vert \epsilon - \epsilon_\theta(O_t, A_t^k, k) \Vert^2
$$

$$
\text{execute} \ A_t^0[i] \ \text{for} \ T_o - 1 \le i \lt T_o - 1 + T_a, \qquad T_o - 1 + T_a \le T_p
$$

**Example:**

```python
import numpy as np
To, Ta, Tp = 2, 8, 16                                      # observation steps, executed steps, predicted steps
now = 10; covered = now - To + 1 + np.arange(Tp)           # control steps that the predicted chunk covers
print(covered[[0, -1]].tolist(), covered[To-1:To-1+Ta].tolist())  # [9, 24] [10, 11, 12, 13, 14, 15, 16, 17]
x = np.array([0.0] * 90 + [0.30] * 10)                     # one action axis in meters: mostly idle, rare 30 cm reaches
def zscore(v): return (v - x.mean()) / x.std()             # mean 0.03, std 0.09
def minmax(v): return 2 * (v - x.min()) / (x.max() - x.min()) - 1
print(round(float(zscore(x).max()), 2), float(minmax(x).max()))  # 3.0 1.0
largest = np.clip(zscore(x).max(), -1, 1)                  # the sampler clips its prediction to [-1, 1]
print(round(float(largest * x.std() + x.mean()), 2))       # 0.12
```

**Gotchas & Edge Cases:**

- **The chunk starts in the past:** index 0 lines up with the oldest observation, so the released code executes `action_pred[:, To-1 : To-1+Ta]`. With $T_o = 2$, executing from index 0 replays the previous action.
- **Normalizer and sampler must agree:** the sampler clips every prediction to $[-1, 1]$. With standardized actions the 30 cm reach in the example sits at 3.0 and comes out as 12 cm. Scale each dimension to $[-1, 1]$ by its minimum and maximum instead.
- **Constant dimensions blow up:** min-max scaling divides by a range close to zero. The paper shifts such dimensions without scaling them, and leaves rotation entries as they are.
- **Position targets beat velocity targets here:** the paper finds position control consistently better, and less sensitive to latency. Its convolutional network also over-smooths fast-changing actions, so use the transformer version for those.
- **Execution length balances two failures:** short execution reacts quickly but jitters and can stall on idle frames, while long execution ignores disturbances. Eight steps worked best on most of the paper's tasks. Think in seconds when your control rate differs.
- **Evaluate the averaged weights:** results depend on an exponential moving average of the weights. BatchNorm statistics do not match those averaged weights, so the paper replaces BatchNorm with GroupNorm in its ResNet.
- **Encode images once per chunk:** visual features do not change during denoising, so compute them outside the loop. The paper also swaps global average pooling for spatial softmax, because averaging throws away where things are.
- **Fewer test steps need a matching sampler:** training uses 100 steps, and DDIM with 10 steps took about 0.1 s on an RTX 3080. Running the 100-step update on every tenth step applies the wrong noise levels.
- **Every call draws a new sample:** the same image can give a left chunk and then a right one. Fix the seed to debug, vary it to evaluate, and report success over many seeds.
- **Loss does not rank checkpoints:** the noise-prediction error averages over noise levels and says little about task success. Compare rollouts, or at least the error of sampled actions on held-out episodes.

**See:** [Forward Noising and DDPM Reverse Process](../11_generative_models/diffusion.md#forward-noising-and-ddpm-reverse-process) · [DDIM and High-Order Diffusion Samplers](../11_generative_models/diffusion.md#ddim-and-high-order-diffusion-samplers) · [Multimodal Action Distributions and Mode Averaging](robot_learning.md#multimodal-action-distributions-and-mode-averaging) · [Action Chunking and Temporal Ensembling](robot_learning.md#action-chunking-and-temporal-ensembling) · **Learn more:** [Diffusion Policy](https://arxiv.org/abs/2303.04137)

---

### Flow-Matching and Consistency Action Policies

**What:** These policies keep a generative action head but need only a few network calls. Flow matching is trained on straight lines from noise to actions, so a handful of Euler steps is usually enough. Consistency policies learn to jump from any noise level straight to clean actions, in one to three calls.

**Why/When:** When denoising, not the image encoder, limits the control rate, as with small policies on a laptop GPU. Flow matching is also the usual continuous action head of vision-language-action (VLA) models such as pi0.

**Key eq:** $x$ is the chunk being generated, moved from noise $x_0$ to actions $x_1$ by $n$ Euler steps along the velocity $v_\theta$. The consistency model $f_\theta$ uses denoising step $k$, clean at $k = 0$. The last formula is the worst-case reaction time when the robot waits for each inference:

$$
x_{(j+1)/n} = x_{j/n} + \tfrac{1}{n} v_\theta\left( x_{j/n}, \tfrac{j}{n}, o \right), \quad x_0 \sim \mathcal{N}(0, I), \quad \hat a = x_1, \qquad f_\theta(A^k, k, o) \approx A^0 \ \text{for every} \ k
$$

$$
t_{\mathrm{infer}} = t_{\mathrm{encode}} + n t_{\mathrm{step}}, \qquad t_{\mathrm{react}} \le 2 t_{\mathrm{infer}} + T_a \Delta t
$$

**Example:**

```python
def infer(encode, step, n): return encode + n * step       # milliseconds for one chunk with n denoising steps
vla = [round(infer(18 + 44, 14 / 5, n), 1) for n in (5, 1)]  # pi0.5 on an RTX 4090: images 18, prefill 44, five steps 14
small = [infer(6, 14, n) for n in (10, 1)]                 # DP3 and FlowPolicy totals, made-up split
print(vla, round(vla[0] / vla[1], 2))                      # [76.0, 64.8] 1.17
print(small, round(small[0] / small[1], 1))                # [146, 20] 7.3
def react(infer_ms, executed, dt): return 2 * infer_ms + executed * dt  # event just after an observation
print([react(t, 8, 100) for t in (100, 20)])               # [1000, 840]
print([react(20, executed, 100) for executed in (8, 2)])   # [840, 240]
```

**Gotchas & Edge Cases:**

- **Fewer steps only speed up the denoiser:** going from five steps to one takes pi0.5 from 76 to 64.8 ms, because images and prefill already cost 62 ms (timings from the real-time chunking paper). The small policy drops from 146 to 20 ms, which matches the DP3 and FlowPolicy totals below, but its split is made up. Profile before distilling.
- **Faster inference is not faster reaction:** with eight executed steps at 10 Hz, cutting inference from 100 to 20 ms moves the worst case only from 1000 to 840 ms. Use the saved time to replan after two steps, which gives 240 ms.
- **Direction, sign and time sampling flip together:** the pi0 paper puts noise at time 0. The released openpi code puts it at time 1, steps with a negative `dt`, and draws training times from Beta(1.5, 1) with mean 0.6, which favors noise only in its own convention. Port all three together.
- **Few steps can lose modes unnoticed:** a flow that was neither straightened nor distilled returns roughly the mean action in one Euler step, and a distilled one can drop a mode while the success rate stays the same. Draw 100 chunks at one ambiguous scene and compare the split with the many-step model.
- **The student copies the teacher:** a distilled policy inherits the teacher's normalization, chunk length and blind spots, so fix those first. Consistency Policy distills a diffusion teacher, while FlowPolicy trains a consistency flow without one.
- **Smaller starting noise trades variety for success:** Consistency Policy starts from noise with standard deviation 1 instead of the maximum training noise level. On the Square task this raised one-step success from 0.90 to 0.92 and three-step from 0.91 to 0.96. The authors note that larger noise keeps more modes.
- **Half precision shows up in millimeters:** BF16 values between 0.5 and 1 are 0.0039 apart, which is 2 mm when the normalized range covers ±0.5 m, and Euler steps add their rounding. Run the sampling loop and the denormalization in FP32, even if the backbone stays in BF16.
- **Flow samples are not clipped:** diffusion samplers often clip the clean estimate at every step, and a plain Euler loop does not. Normalized actions can therefore leave $[-1, 1]$, so clamp after denormalizing and log how often it happens.
- **Warm starts carry old mistakes:** starting from a re-noised copy of the last chunk saves steps and keeps the plan smooth. It also keeps the plan after a disturbance has made it wrong, so restart from pure noise when the scene changes.
- **Latency numbers do not travel:** in its own tests FlowPolicy needs about 20 ms where DP3 needs about 146 ms, but figures from different papers use different hardware. Synchronize the GPU before reading the clock, drop warm-up calls, and report a high percentile.

**See:** [Conditional Flow Matching Objective](../11_generative_models/flow_matching.md#conditional-flow-matching-objective) · [Distillation, Consistency Models, and Reflow](../11_generative_models/flow_matching.md#distillation-consistency-models-and-reflow) · [Discrete Action Tokens vs Continuous Action Experts](vla_models.md#discrete-action-tokens-vs-continuous-action-experts) · **Learn more:** [Consistency Policy](https://arxiv.org/abs/2405.07503) · [FlowPolicy](https://arxiv.org/abs/2412.04987) · [Real-Time Execution of Action Chunking Flow Policies](https://arxiv.org/abs/2506.07339)

---

### Autoregressive Action Tokenization and FAST

**What:** To train a policy by next-token prediction, continuous actions must become tokens. One bin per dimension and time step works at low control rates but gives long, repetitive sequences at high ones. FAST instead applies a discrete cosine transform (DCT) to each action dimension of a chunk, rounds the coefficients, and compresses them with byte-pair encoding (BPE).

**Why/When:** Autoregressive VLAs, and any language-model backbone that should learn fast, dexterous motion with a plain cross-entropy loss.

**Key eq:** For one action dimension of a normalized chunk $a_0, \dots, a_{H-1}$, with $c_0 = 1 / \sqrt{2}$, $c_j = 1$ otherwise, and rounding scale $s = 10$ (the paper's $\gamma$). $q_j^{(m)}$ is coefficient $j$ of dimension $m$ out of $D$:

$$
C_j = \sqrt{\frac{2}{H}} c_j \sum_{i=0}^{H-1} a_i \cos \frac{\pi j (2 i + 1)}{2 H}, \qquad q_j = \mathrm{round}(s C_j), \qquad \text{tokens} = \mathrm{BPE}\left( q_0^{(1)}, \dots, q_0^{(D)}, q_1^{(1)}, \dots, q_{H-1}^{(D)} \right)
$$

**Example:**

```python
import numpy as np
def dct(H):                                                # orthonormal DCT-II matrix, shape [H, H]
    i, j = np.arange(H), np.arange(H)[:, None]
    C = np.sqrt(2 / H) * np.cos(np.pi * j * (2*i + 1) / (2*H)); C[0] /= 2**0.5; return C
def fast(signal, hz, scale=10):                            # 1 s chunk of one normalized action dimension
    a = signal((np.arange(hz) + 0.5) / hz); C = dct(hz); q = np.round(scale * C @ a)
    return int((q != 0).sum()), hz, round(float(np.abs(C.T @ q / scale - a).max()), 3)
def smooth(t): return 0.6 * np.sin(3*t) + 0.2 * np.cos(9*t)
def gripper(t): return np.where(t < 0.7, 1.0, -1.0)        # one sharp switch at 0.7 s
assert np.allclose(dct(50) @ dct(50).T, np.eye(50))        # orthonormal, so the transpose is the inverse
print(fast(smooth, 5), fast(smooth, 50))                   # (5, 5, 0.03) (7, 50, 0.064)
print(fast(gripper, 5), fast(gripper, 50))                 # (5, 5, 0.062) (46, 50, 0.067)
```

**Gotchas & Edge Cases:**

- **Per-step bins fail quietly at high rates:** at 50 Hz neighboring tokens are almost equal, so copying the last one already gives a low loss and little is learned about the task.
- **The saving depends on the rate:** for one-second chunks the paper goes from 35 to 20 tokens on 5 Hz BridgeV2 data, and from 700 to 53 on 50 Hz shirt folding. In the example, smooth motion keeps 5 of 5 coefficients at 5 Hz and 7 of 50 at 50 Hz.
- **Sharp switches are expensive:** a gripper that closes at 0.7 s needs 46 of 50 coefficients, against 7 for smooth motion. Rounding also leaves ripples around the switch, so threshold the decoded gripper value.
- **Rounding error spreads over the chunk:** every coefficient touches every time step, so no error stays local. The smooth example is off by up to 0.064 in normalized units. A larger scale is more precise and costs more tokens.
- **Invalid strings decode to a jump:** the model can emit the wrong number of coefficients. The released processor then returns all zeros, which denormalize to the midpoint of the 1st and 99th percentiles. That is a jump for absolute targets and a drift for deltas, not "hold still". Catch the failure, hold and replan.
- **Order matters:** the lowest frequency of every dimension comes first, then the next one, so the model commits to the overall shape before the details. The authors found this more stable. For an array of shape `[H, D]` it is plain row-major `flatten()`.
- **Shape is not in the tokens:** decoding needs the chunk length, action dimension, scale and normalization that encoding used. The token count changes from chunk to chunk, so it cannot serve as a check.
- **A new robot can fall outside the tokenizer:** coefficients are shifted by a minimum found during fitting, and anything lower is clamped without a warning. Encode and decode your own data before training.
- **Decoding is slow:** 30 to 60 tokens through the full 2B backbone took about 750 ms per chunk on an RTX 4090, against about 100 ms for the diffusion version. Run inference while the previous chunk executes.
- **Percentile scaling has two edges:** mapping the 1st and 99th percentiles to -1 and 1 keeps outliers from squeezing the rest. A dimension that rarely moves has two equal percentiles and divides by zero, so guard the range.

**See:** [BPE and Byte-Level BPE](../03_transformers/tokenization.md#bpe-and-byte-level-bpe) · [Discrete Action Tokens vs Continuous Action Experts](vla_models.md#discrete-action-tokens-vs-continuous-action-experts) · [VQ-VAE and Discrete Codebook Collapse](../11_generative_models/autoencoders_vae.md#vq-vae-and-discrete-codebook-collapse) · **Learn more:** [FAST](https://arxiv.org/abs/2501.09747)

---

### 3D Point-Cloud and Equivariant Visuomotor Policies

**What:** 3D policies take points in a metric robot frame instead of raw pixels, so camera placement and color matter less. Equivariant policies build in a symmetry: turn the scene about the vertical axis, and the predicted motion turns with it, without rotated demonstrations. Both trade generality for sample efficiency.

**Why/When:** Ten to a hundred demonstrations, tabletop tasks where objects appear at any angle, and setups where the camera moves.

**Key eq:** $g$ is a rotation about the gravity axis with 4×4 matrix $T_g$, $X$ the current and $Y$ the target end-effector pose. An equivariant policy obeys the first line, and how $g$ acts on an action depends on how the action is written:

$$
\pi(g \cdot o) = g \cdot \pi(o)
$$

$$
\text{absolute:} \ Y \to T_g Y, \qquad \text{world-frame delta:} \ Y X^{-1} \to T_g (Y X^{-1}) T_g^{-1}, \qquad \text{body-frame delta:} \ X^{-1} Y \to X^{-1} Y
$$

**Example:**

```python
import numpy as np
def T(axis, deg, p):                                       # rotation about axis 0, 1 or 2, then translation p
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg)); i, j = [(1, 2), (2, 0), (0, 1)][axis]
    M = np.eye(4); M[i, i] = M[j, j] = c; M[i, j], M[j, i] = -s, s; M[:3, 3] = p; return M
def same(a, b): return bool(np.allclose(a, b))
X, Y = T(0, 30, [0.4, 0.1, 0.2]), T(1, 50, [0.5, 0.3, 0.1])  # current and target end-effector pose
g, inv = T(2, 90, [0, 0, 0]), np.linalg.inv                # rotate the whole scene 90 degrees about gravity
world, body = Y @ inv(X), inv(X) @ Y                       # two ways to write the same motion as a delta
world_g, body_g = (g @ Y) @ inv(g @ X), inv(g @ X) @ (g @ Y)  # the same deltas in the rotated scene
print(same(world_g, g @ world @ inv(g)), same(world_g, g @ world), same(body_g, body))  # True False True
S, R, p = np.diag([5, 2.5]), g[:2, :2], np.array([0.1, 0.2])  # S scales x and y by different factors
print((S @ R @ p).round(2).tolist(), (R @ S @ p).round(2).tolist())  # [-1.0, 0.25] [-0.5, 0.5]
```

**Gotchas & Edge Cases:**

- **Crop before downsampling:** if the object has 200 of 100,000 scene points, a random 512 keeps about one of them, against about 26 after cropping to a 4,000-point workspace. In DP3's ablation, removing the crop cut average success from 78.3% to 45.3%.
- **Points need a robot frame:** camera-frame points move whenever the camera does. Transform them with the calibrated extrinsics, and redo the crop box after every change. A 2° calibration error shifts points by 3.5 cm at 1 m.
- **Color can hurt or be essential:** DP3 drops color and scores 78.3% on average, against 72.0% with it. A task that says "pick the red block" needs it back.
- **Encoder details outweigh the idea:** in DP3's ablation a standard PointNet averaged 15.7% and the version without T-Net and BatchNorm 72.3%. Either part alone was enough to ruin it. In the full model, predicting noise instead of clean actions cost 11.3 points.
- **Each action encoding rotates differently:** absolute poses take $T_g$ once, world-frame deltas take it on both sides, and body-frame deltas do not change. The `False` above is the absolute rule applied to a world delta: it still gives a valid pose, just the wrong one.
- **Per-axis normalization breaks the symmetry:** scaling x and y by different factors does not commute with rotation, as the last two vectors in the example show. Share one scale between x and y.
- **The symmetry is only approximate:** gravity leaves rotations about the vertical axis. A tilted camera, the robot base, joint limits and the arm itself do not turn with the objects. The Equivariant Diffusion Policy authors name this mismatch as a limitation, and it is worse for tilted camera images than for voxel grids.
- **Pick the rotation center:** turning about the world origin and about the workspace center are different operations. Subtract the center or the gripper position first, and add it back to the predicted position.
- **Discrete groups cover discrete angles:** a network built on eight rotations is only constrained at multiples of 45°. Angles in between rely on interpolation and learning, so test at 22.5°.
- **Depth has holes:** glass, shiny metal and thin edges return missing or flying points, which simulated depth rarely shows. Max pooling lets one stray point change the feature, so filter outliers and add such noise in simulation.

**See:** [Coordinate Frames, SE3 Transforms, and Rotations](robotics_basics.md#coordinate-frames-se3-transforms-and-rotations) · [Monocular Depth Estimation and Point Clouds](../12_computer_vision/geometry_3d.md#monocular-depth-estimation-and-point-clouds) · [Epsilon, x0, and v-Prediction Parameterizations](../11_generative_models/diffusion.md#epsilon-x0-and-v-prediction-parameterizations) · **Learn more:** [DP3](https://arxiv.org/abs/2403.03954) · [Equivariant Diffusion Policy](https://arxiv.org/abs/2407.01812)

---

### Observation Conditioning, History Windows, and Real-Time Latency

**What:** Three choices connect a policy to a moving robot: how observations enter the action network, how many past frames it sees, and what the robot does while the network computes. More history can hurt, because the policy learns to copy itself. A chunk also arrives late, so its first actions are already outdated.

**Why/When:** Choosing FiLM or cross-attention, setting the number of observation steps, and deploying any policy whose inference takes longer than one control step.

**Key eq:** FiLM predicts a scale change $\Delta g$ and a shift $b$ from the observation (the paper's $\Delta\gamma$ and $\beta$). Inference takes $\delta$ seconds, or $d$ control steps of length $\Delta t$, rounded up. (The real-time chunking paper writes a floor, but its own delay of about 6 steps for 107 to 117 ms at 50 Hz is rounded up.) A new inference starts after $s$ executed steps, $H$ is the chunk length, and $W_i$ is how strongly real-time chunking (RTC) ties entry $i$ of the new chunk to the old plan:

$$
\mathrm{FiLM}(h \mid o) = (1 + \Delta g(o)) \odot h + b(o), \qquad d = \left\lceil \frac{\delta}{\Delta t} \right\rceil, \qquad d \le s \le H - d
$$

$$
W_i = 1 \ (i \lt d), \qquad W_i = c_i \frac{e^{c_i} - 1}{e - 1}, \ c_i = \frac{H - s - i}{H - s - d + 1} \ (d \le i \lt H - s), \qquad W_i = 0 \ (i \ge H - s)
$$

**Example:**

```python
import numpy as np
H, s, d = 50, 25, 5                                        # chunk length, steps run when inference starts, delay in steps
old = 100 + np.arange(H)                                   # entry j of the old chunk is meant for control step 100 + j
new = 100 + s + np.arange(H)                               # the new chunk starts at its observation, control step 125
assert (new[:H - s] == old[s:]).all()                      # entry i of the new chunk overlaps entry i + s of the old one
print(old[s + d - 1], new[0], new[d])                      # 129 125 130
i = np.arange(H); c = (H - s - i) / (H - s - d + 1)
W = np.where(i < d, 1, np.where(i < H - s, c * np.expm1(c) / np.expm1(1), 0))
print(W[[0, 4, 5, 10, 15, 24, 25]].round(3).tolist())      # [1.0, 1.0, 0.882, 0.433, 0.169, 0.001, 0.0]
```

**Gotchas & Edge Cases:**

- **Skip the outdated actions:** after a delay of five steps, the robot has run the old chunk through step 129. Starting the new chunk at entry 0 sends it back to step 125. Start at entry $d$, which is step 130.
- **RTC freezes execution, not the network output:** the first $d$ actions run from the old chunk in any case. The new chunk is only guided toward them, with weight 1 there and a fade to 0 after. Fixing just the first $d$ entries did worse in the paper, most of all when $d$ is small.
- **The delay must fit the chunk:** $d \le s \le H - d$ means that inference may take at most half a chunk. With 50 steps of 20 ms that is 500 ms, and beyond it the robot runs out of actions.
- **Guidance costs time:** RTC raised pi0.5 inference from 76 to 97 ms on an RTX 4090, because each denoising step backpropagates through the model. A policy wrapped in `torch.no_grad()` therefore fails. With few steps the guidance weight must also be capped, at 5 in the paper, or chunks diverge.
- **Plan for the slow call:** networks and shared GPUs jitter, so RTC uses the longest recent delay. An estimate that is too low moves the switch past the part tied to the old plan, so the motion can jump. One that is too high only reacts a little later.
- **Waiting changes the dynamics:** a robot that pauses for every inference moves in a way no demonstration showed. In the RTC paper the same motion ran 20% faster than with synchronous inference.
- **Causal confusion from history:** more input can make a worse policy. In one driving study, adding history improved validation perplexity from 0.989 to 0.834 but raised interventions from 1.30 to 2.94 per 100 m, because the model leaned on its own past. Choose the window by closed-loop rollouts, not by validation loss.
- **Ways to stop the copying:** drop past frames and past actions at random in training, predict chunks instead of reading a long history, or collect expert labels on states the policy itself reaches.
- **FiLM should start near the identity:** predict $\Delta g$ and use $1 + \Delta g$, because a scale centered on zero wipes out activations and gradients early in training. It is a safe default, though the paper saw no significant effect on its own benchmark. A zero-initialized last layer then starts from the unconditioned network.
- **Frame spacing is part of the input:** two frames 20 ms apart show almost no motion, and the same two at 200 ms do. Keep the training spacing at deployment, and fill the window at the start of an episode the same way, usually by repeating the first frame.

**See:** [Action Chunking and Temporal Ensembling](robot_learning.md#action-chunking-and-temporal-ensembling) · [Behavior Cloning and Covariate Shift](../06_rl/imitation_offline.md#behavior-cloning-and-covariate-shift) · [Cross-Attention](../03_transformers/attention.md#cross-attention) · [VLA Generalization, OOD Failure Modes, and Inference Deployment](vla_models.md#vla-generalization-ood-failure-modes-and-inference-deployment) · **Learn more:** [FiLM](https://arxiv.org/abs/1709.07871) · [Real-Time Execution of Action Chunking Flow Policies](https://arxiv.org/abs/2506.07339) · [Causal Confusion in Imitation Learning](https://arxiv.org/abs/1905.11979)
