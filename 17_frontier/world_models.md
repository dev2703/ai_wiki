# World Model Frontier
> Scope: real-time interactive video worlds, world action models, 3D memory and physics solvers, scaling of latent predictors, learned policy evaluators (snapshot as of 2026-12) · **Related:** [README.md](README.md) · [robotics_vla.md](robotics_vla.md) · [architectures_efficiency.md](architectures_efficiency.md) · [video_world_models.md](../16_world_models/video_world_models.md) · [world_models_for_robotics.md](../16_world_models/world_models_for_robotics.md) · **Source:** primary papers and project pages linked in each card

### Real-Time Interactive Video World Models and Autoregressive Diffusion

**What:** An interactive world model generates the next short chunk of video from past frames and live input, fast enough to play. The usual recipe is an autoregressive video diffusion model, distilled to a few denoising steps and trained on its own rollouts. As of 2026-12 more GPUs buy speed, memory needs its own mechanism, and places that leave the view are often invented anew.

**Why/When:** Playable worlds, training agents, and testing policies, whenever something must act inside the video. Rollout training and action conditioning are covered in [Long-Horizon Drift, Exposure Bias, and Error Accumulation](../16_world_models/video_world_models.md#long-horizon-drift-exposure-bias-and-error-accumulation).

**Key eq:** A chunk of $F$ frames takes $K$ denoising steps of $t_{\mathrm{step}}$ each plus decoding $t_{\mathrm{dec}}$, here done in turn. An input that just misses one chunk waits for that chunk and for its own. Matrix-Game 3.0 decodes on a separate GPU, so its rate is $F / \max(K t_{\mathrm{step}}, t_{\mathrm{dec}})$ and the wait is at most $3F / \mathrm{fps}$. It looks up the old frame $j$ whose camera frustum $V_j$ overlaps most with that of the new view $i$:

$$
\mathrm{fps} = \frac{F}{K t_{\mathrm{step}} + t_{\mathrm{dec}}}, \qquad t_{\mathrm{react}} \le \frac{2F}{\mathrm{fps}}, \qquad j^{\ast} = \arg\max_j \frac{\mathrm{Vol}(V_i \cap V_j)}{\mathrm{Vol}(V_i)}
$$

**Example:**

```python
import numpy as np
yaw = np.r_[0:181:5, 175:-1:-5]                                # the camera pans 180 degrees away and back, 5 degrees per frame
def revisit_error(window, k, noise=0.02):                      # context: the last `window` frames plus k retrieved ones
    rng, memory = np.random.default_rng(0), []
    for y in yaw:
        view, frame = (y + np.arange(90)) % 360, np.full(360, np.nan)    # 90 columns of a 360-column world
        old = sorted(memory[:-window], key=lambda f: -np.isfinite(f[view]).sum())[:k]    # largest view overlap first
        for f in old + memory[-window:]: frame[view] = np.where(np.isfinite(f[view]), f[view] + noise * rng.normal(size=90), frame[view])
        new = view[np.isnan(frame[view])]; frame[new] = rng.normal(size=len(new)); memory.append(frame)    # invent the rest
    return round(float(np.mean((memory[0][:90] - memory[-1][:90])**2))**0.5, 2)
print(len(yaw), revisit_error(4, 0), revisit_error(4, 1))      # 73 1.36 0.07
```

**Gotchas & Edge Cases:**

- **Steady is not the same as remembered:** with only the last four frames as context, the toy camera returns to a scene that differs by 1.36 from the one it left, and two unrelated scenes differ by about 1.41. One retrieved frame cuts this to 0.07. LingBot-World 2.0 (arXiv, July 2026) shows an hour without visible decay, yet its authors say that revisited regions tend to be regenerated, not recalled, and that characters and art style can slowly drift.
- **Count the GPUs behind the frame rate:** Matrix-Game 3.0 (technical report, April 2026) reaches up to 40 FPS at 720p with a 5B model on nine GPUs, eight for the transformer and one for the decoder. That is 4.4 FPS per GPU. Ask for the rate on hardware you have.
- **Memory lookup can be the bottleneck:** in the same report, taking the view-overlap search off the GPU cuts 40 FPS to 6.6. The pool of old frames also grows with every chunk, so measure speed at the end of a long session.
- **Some frames are interpolated:** LingBot-World 2.0 streams 720p at 60 fps after a refiner that upsamples the decoded frames and synthesizes intermediate ones. Interpolated frames cannot react to input. Measure the rate of action-conditioned frames instead.
- **Frame rate is not reaction time:** Matrix-Game 3.0 denoises ten latent frames together, and the README of its code counts 40 video frames per pass. That is one second at 40 FPS during which a new key press changes nothing, and a press that just misses a chunk waits up to two seconds plus decoding. Shorter chunks react sooner and cost throughput.
- **Retrieval copies old mistakes:** a retrieved frame is usually a generated one with errors of its own. Matrix-Game 3.0 adds recorded model errors to recent and retrieved frames in training, so that the model learns to correct them. A frame from before a door was opened will still show it closed.
- **Genie numbers are vendor statements:** Google DeepMind gave 720p at 24 fps and a visual memory of up to about one minute for Genie 3 (blog, August 2025), without an architecture. Genie 4 (vendor model card and developer docs, November 2026) stays at 720p and up to 24 fps, shows key presses after roughly 0.2 to 0.5 seconds and ends a session after 120 seconds. Its docs say that it holds a rolling window of frames, not a 3D scene, so landmarks can shift or reset once you look away for 8 seconds or more.
- **Rollouts far beyond training still decay:** Self Forcing (NeurIPS, December 2025) reports visible degradation once videos run much longer than those seen in training. LingBot-World 2.0 distills on long self-generated rollouts for this reason. Evaluate at the session length you need.
- **Reuse the cache, but train for it:** recomputing the attention cache at every window shift slowed Self Forcing to 4.6 FPS, against 16.1 with a rolling cache. The rolling version flickered until the model was [trained for it](../16_world_models/video_world_models.md#long-horizon-drift-exposure-bias-and-error-accumulation).
- **Good-looking collisions can be wrong:** LingBot-World 2.0 learns from pixels without geometry or collision, and its authors sometimes see characters and objects pass through each other. Check contact rules before you train an agent in such a world.

**See:** [Action-Conditioned and Interactive Video World Models](../16_world_models/video_world_models.md#action-conditioned-and-interactive-video-world-models) · [Distillation, Consistency Models, and Reflow](../11_generative_models/flow_matching.md#distillation-consistency-models-and-reflow) · [KV Cache Mechanics and Memory Sizing](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing) · [Attention Sinks and Sliding Window](../03_transformers/attention.md#attention-sinks-and-sliding-window) · [Pinhole Camera Model, Intrinsics, and Extrinsics](../12_computer_vision/geometry_3d.md#pinhole-camera-model-intrinsics-and-extrinsics) · [Native Sparse Attention and Sub-Quadratic Long-Context Backbones](architectures_efficiency.md#native-sparse-attention-and-sub-quadratic-long-context-backbones) · **Learn more:** [Self Forcing](https://arxiv.org/abs/2506.08009) · [Genie 3](https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/) · [Genie 4 model card](https://deepmind.google/models/model-cards/genie-4/) · [Genie 4 developer docs](https://aistudio.google.com/docs/genie) · [Matrix-Game 3.0](https://arxiv.org/abs/2604.08995) · [Matrix-Game 3.0 code](https://github.com/SkyworkAI/Matrix-Game/tree/main/Matrix-Game-3) · [LingBot-World 2.0](https://arxiv.org/abs/2607.07534)

---

### World Action Models and Unified Video-Policy Foundation Models

**What:** A world action model (WAM) starts from a pretrained video generator and predicts future frames and robot actions together. The video half supplies motion and physics, the action half learns which commands produce the predicted motion. Video without action labels can therefore teach the policy, which is the main difference from a vision-language-action (VLA) model.

**Why/When:** New motions and new robots with little action data. As of 2026-12 the price is more compute per action than a VLA needs. The building blocks are in [Inverse Dynamics Models and Video-to-Action Pretraining](../16_world_models/world_models_for_robotics.md#inverse-dynamics-models-and-video-to-action-pretraining).

**Key eq:** Observations $o$, actions $a$, instruction $\ell$, horizon $H$. The joint prediction splits into video prediction and inverse dynamics. A cascaded WAM trains two models for this, and a joint WAM trains one velocity field $u_\theta$ on noisy video latents $z^\tau$ and actions $a^\tau$, from noise at $\tau = 0$ to data at $\tau = 1$:

$$
p(o_{t+1:t+H}, a_{t:t+H-1} \mid o_{\le t}, \ell) = p(o_{t+1:t+H} \mid o_{\le t}, \ell) \ p(a_{t:t+H-1} \mid o_{\le t+H})
$$

$$
\mathcal{L} = \mathbb{E} \left\Vert u_\theta\left( [z^\tau, a^\tau], \tau, o_{\le t}, \ell \right) - [z - \epsilon_z, a - \epsilon_a] \right\Vert^2, \qquad [z^\tau, a^\tau] = \tau [z, a] + (1 - \tau) [\epsilon_z, \epsilon_a]
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); fit = lambda X, Y: np.linalg.lstsq(X, Y, rcond=None)[0]
B = rng.normal(size=(3, 20)); skill, other = rng.normal(size=(2, 20, 3)) / 20**0.5    # 3 motors move 20 image features
def step(x, a): return x + a @ B + 0.05 * rng.normal(size=x.shape)
x = rng.normal(size=(2000, 20)); future = fit(x, step(x, x @ skill))    # video of the new skill, no action labels
p, a = rng.normal(size=(60, 20)), rng.normal(size=(60, 3)); idm = fit(np.hstack([p, step(p, a)]), a)    # random robot play
t = rng.normal(size=(1000, 20)); clone = t @ fit(x[:10], x[:10] @ skill)    # behavior cloning from 10 labeled steps
def r2(pred, goal): return round(float(1 - ((pred - t @ goal)**2).mean() / (t @ goal).var()), 2)
print(r2(clone, skill), r2(np.hstack([t, t @ future]) @ idm, skill))    # 0.54 1.0
wrong = np.hstack([t, step(t, t @ other)]) @ idm               # the predicted video shows another skill
print(r2(wrong, skill), r2(wrong, other))                      # -0.95 1.0
```

**Gotchas & Edge Cases:**

- **A wrong video becomes a wrong motion:** when the predicted frames show another skill, the toy model performs that one perfectly ($R^2 = 1.0$) and misses the requested one ($-0.95$). DreamZero (CoRL, November 2026) reports the same: most failures came from the video, and the policy faithfully followed it. Compare predicted frames with the next real ones, and stop when they part.
- **Progress is not completion:** on unseen tasks with a Franka arm, DreamZero averaged 49% task progress but 22.5% success. The two VLA baselines reached 31% and 33% progress, with 12.5% and 7.5% success. Quote both numbers.
- **Size buys better video first:** DreamZero's 14B version scored 50% on easy pick-and-place and its 5B version 21%, because the small one hallucinated more. The 14B model needs two GB200 GPUs to run at 7 Hz. Budget for the size that was tested.
- **Fewer denoising steps hurt the actions:** going from four steps to one dropped DreamZero from 83% to 52% on table bussing, since leftover noise in the video reaches the actions. Training it to denoise actions while the video stays noisy brought back 74% at the same speed.
- **You can skip the video at run time:** UVA (RSS, June 2025) trains on both but decodes only actions, in 95 ms per sequence on an RTX 3080. You then lose the imagined future as something to inspect. The GR00T 2 whitepaper (December 2026) calls it an open question whether prediction helps mainly in training or also while acting.
- **Video-only transfer is real and barely measured:** 12 minutes of human video raised DreamZero from 38.3% to 54.3% progress on nine unseen tasks, with standard errors of 7.6 and 10.4 points. Repeat it on more tasks before you plan a data budget around it.
- **Vary the data instead of repeating it:** with 500 hours each, diverse robot data gave 50% and repetitive data 33% on the same easy tasks. The video half arrives pretrained, while the action half needs many different motions.
- **Latency figures leave things out:** GR00T 2's median of 153 ms per chunk on an RTX 5090 (vendor whitepaper, December 2026) excludes camera encoding that finished before the request. The 124 ms of its onboard version includes it. Time the whole path from camera to motor.
- **Planning in imagination needs failures and time:** Cosmos Policy (ICLR, April 2026) gained 12.5 points on two hard tasks by scoring several proposals on their predicted futures. It first had to train on 648 policy rollouts, failures included, and it takes about 5 seconds per chunk on eight H100 GPUs.
- **A gap on a chart may be noise:** with simulated data added, the GR00T 2 Lightning WAM reached 63.3% in new scenes and the older GR00T 1.7 VLA 40.0%. That is 19 against 12 of 30 trials, which the vendor whitepaper (December 2026) calls suggestive ($p \approx 0.12$). The project page shows the gap without that note.

**See:** [World Models for Data Augmentation and Counterfactual Rollouts](../16_world_models/world_models_for_robotics.md#world-models-for-data-augmentation-and-counterfactual-rollouts) · [Deployment Limits, Latency, and Safety of Embodied World Models](../16_world_models/world_models_for_robotics.md#deployment-limits-latency-and-safety-of-embodied-world-models) · [DiT Video Architectures and Spatiotemporal Attention](../16_world_models/video_world_models.md#dit-video-architectures-and-spatiotemporal-attention) · [Conditional Flow Matching Objective](../11_generative_models/flow_matching.md#conditional-flow-matching-objective) · [Behavior Cloning and Covariate Shift](../06_rl/imitation_offline.md#behavior-cloning-and-covariate-shift) · [Generalist VLA Scaling and Open-World Zero-Shot Control](robotics_vla.md#generalist-vla-scaling-and-open-world-zero-shot-control) · **Learn more:** [DreamZero: World Action Models are Zero-shot Policies](https://arxiv.org/abs/2602.15922) · [UVA](https://arxiv.org/abs/2503.00200) · [Cosmos Policy](https://arxiv.org/abs/2601.16163) · [GR00T 2 project page and whitepaper](https://research.nvidia.com/labs/gear/gr00t-2/) · [World action model survey](https://arxiv.org/abs/2605.12090)

---

### 3D-Consistent and Physics-Grounded Generative Simulators

**What:** Video generators paint plausible frames but keep no explicit map of the world. These systems add one: a store of 3D points that is rendered into each new view to guide generation, or a physics solver that computes coarse motion for the video model to refine. Geometry fixes layout and revisits, physics fixes the response to forces.

**Why/When:** Scenes that must look the same on return, exact camera paths, and "what if I push it" questions. Pure video models are the better choice when only a few seconds from one viewpoint matter.

**Key eq:** A pixel $\tilde p$ with depth $d$ is lifted into the world by the camera-to-world pose $(R, t)$ and intrinsics $K$. Points sorted front to back with opacity $\alpha_k$ give the coverage $A$ of a new view. Ithaca stores a generated point $x$, seen at pixel $\pi(x)$, only where the memory is still empty:

$$
x = R \ d \ K^{-1} \tilde p + t, \qquad A = \sum_k \alpha_k \prod_{j \lt k} (1 - \alpha_j), \qquad \mathrm{store}\ x \iff A(\pi(x)) \lt \tfrac{1}{2}
$$

**Example:**

```python
import numpy as np
f, W = 500.0, 832; u = np.arange(W) - W / 2 + 0.5              # focal length and image width in pixels
box = np.abs(u) < 100; z = np.where(box, 1.0, 4.0)             # a box 1 m away in front of a wall at 4 m
def project(z, shift=0.0, turn=0.0):                           # lift pixels with depth z, view from a moved (m) or turned (deg) camera
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn)); x = z * u / f - shift
    return f * (c * x - s * z) / (s * x + c * z)
def error(**cam): e = np.abs(project(1.05 * z, **cam) - project(z, **cam)); return [round(float(e[m].max()), 1) for m in (box, ~box)]
print(error(shift=0.2), error(turn=30))                        # [4.8, 1.2] [0.0, 0.0]
def unseen(**cam): return round(float((np.abs(project(z, **cam)[:, None] - u).min(0) > 1).mean()), 2)    # no point within a pixel
print(unseen(turn=30), unseen(shift=0.2))                      # 0.4 0.12
print([round(2.0**2 / (2 * mu * 9.81), 2) for mu in (0.3, 0.5)])    # [0.68, 0.41]
```

**Gotchas & Edge Cases:**

- **Depth errors appear when the camera moves sideways:** a 5% depth error shifts the near box by 4.8 pixels and the wall by 1.2 after a 20 cm step, and by nothing when the camera only turns. Demos that pan in place hide bad depth. Test with sideways motion and near objects.
- **Every turn opens a hole:** after a 30 degree turn, 40% of the columns in the example have no stored point. The video model invents them, and only what is written back can be found again.
- **Write the inventions back:** in Ithaca (arXiv preprint, 3 December 2026), switching this off raised the revisit error on long paths from 0.226 to 0.590 (LPIPS). Short out-and-back loops showed no significant change. Test on paths that leave the input view completely and return.
- **Append or rebuild, each has a price:** Ithaca keeps stored points except where two segments meet, so an early depth mistake tends to stay. Its authors note that Spatia, an earlier model that rebuilds the cache from all frames, can change the geometry of a place between two visits. Decide which failure your use can live with.
- **The map assumes that nothing moves:** Ithaca's points stay where they were first seen. The long-term spatial memory model (NeurIPS, December 2025) filters moving things out of its map, and after abrupt camera jumps the filter also deletes static parts. GEN3C (CVPR, June 2025) needs an existing video to supply object motion.
- **PSNR rewards blur:** on Ithaca's own long-path test, the larger GEN3C matched its PSNR at the return to the start, 16.48 against 16.68 dB. The regions GEN3C had invented measured a sharpness of 102 against 309, with real frames near 300. Add a sharpness or perceptual score.
- **Explicit 3D is not real time yet:** Ithaca needs 9.9 minutes for 585 frames on one RTX PRO 6000, about one frame per second. The interactive models in the first card reach 24 to 60. Check speed before you promise a playable demo.
- **The physics is a guess:** PhysGen (ECCV, October 2024) asks GPT-4V for mass, friction and elasticity, and WonderPlay (ICCV, October 2025) also takes material values from a vision-language model, with optional manual tuning. Guessing a friction of 0.5 where it is 0.3 cuts a slide at 2 m/s from 0.68 m to 0.41 m. Measure whatever a robot depends on.
- **The video model can overrule the solver:** WonderPlay updates the simulated scene from the refined video. That adds detail the solver lacks and gives up its guarantees. It was judged by people, who preferred it in about 70% to 80% of comparisons, and by automatic scores such as a GPT-4o realism rating, not against measured motion. Check contacts and momentum yourself.
- **Solvers cover a short list of cases:** PhysGen moves rigid objects within the image plane. WonderPlay knows six material types, each uniform inside an object. For hinges, motors or tools, use a robot simulator.

**See:** [Physical Plausibility vs Visual Fidelity in Video Models](../16_world_models/video_world_models.md#physical-plausibility-vs-visual-fidelity-in-video-models) · [Real-to-Sim Reconstruction and Digital Twins](../15_robotics_embodied/sim2real_data.md#real-to-sim-reconstruction-and-digital-twins) · [Physics Simulation Engines and Contact Fidelity](../15_robotics_embodied/sim2real_data.md#physics-simulation-engines-and-contact-fidelity) · [Pinhole Camera Model, Intrinsics, and Extrinsics](../12_computer_vision/geometry_3d.md#pinhole-camera-model-intrinsics-and-extrinsics) · [3D Gaussian Splatting and Differentiable Rasterization](../12_computer_vision/geometry_3d.md#3d-gaussian-splatting-and-differentiable-rasterization) · [Monocular Depth Estimation and Point Clouds](../12_computer_vision/geometry_3d.md#monocular-depth-estimation-and-point-clouds) · **Learn more:** [GEN3C](https://arxiv.org/abs/2503.03751) · [Ithaca](https://arxiv.org/abs/2612.06631) · [Video World Models with Long-term Spatial Memory](https://arxiv.org/abs/2506.05284) · [WonderPlay](https://arxiv.org/abs/2505.18151) · [PhysGen](https://arxiv.org/abs/2409.18964)

---

### Scaling Predictive Latent World Models and Action-Conditioned JEPAs

**What:** These models predict the next features of a frozen video encoder and plan by searching for actions whose predicted features reach a goal image. In October 2026 RoboJEPA scaled the action-conditioned predictor to 8B parameters and fitted a law that forecasts its rollout error from training compute. Better prediction alone does not let a planner see farther ahead.

**Why/When:** Deciding whether the next dollar goes to compute, data or planning, and judging claims about zero-shot robot planning. V-JEPA 2-AC and the planning loop are covered in [Action-Conditioned JEPA and Latent Planning](../16_world_models/jepa_predictive.md#action-conditioned-jepa-and-latent-planning).

**Key eq:** Rollout error $\mathcal{E}$ against training compute $C$ in FLOPs, with a floor $\mathcal{E}_\infty$ and fitted $A, \alpha, \gamma$. RoboJEPA scores a plan $a$ by the $L_1$ distance from its last imagined step to the features $z^g$ of a goal image. The planning-limits study cited below takes the closest of all $K$ imagined steps $\hat z$ instead, by cosine:

$$
\mathcal{E}(C) = \mathcal{E}_\infty + A C^{\alpha - \gamma \ln C}, \qquad J(a) = \min_{1 \le k \le K} \left( 1 - \cos(\hat z_{t+k}(a), z^g) \right)
$$

**Example:**

```python
import numpy as np; err = lambda C, g=0.0220: 0.217 + 7.1e-18 * np.exp((1.815 - g * np.log(C)) * np.log(C))    # RoboJEPA, DROID fit
print([round(float(err(C)), 4) for C in (1e21, 1e22, 9.5e22, 9.5e23)], round(float(err(9.5e22, g=0.02205)), 4))    # [0.2593, 0.2353, 0.2235, 0.2188] 0.2226
wall, goal, moves = {(2, y) for y in range(-3, 4)}, (4, 0), ((1, 0), (-1, 0), (0, 1), (0, -1))
def mpc(K, targets, p=(0, 0)):                                 # plans K steps in a perfect simulator, executes one, replans
    for gx, gy in (t for t in targets for _ in range(12)):     # 12 control steps per target
        reach, best = {p: p}, (np.hypot(p[0] - gx, p[1] - gy), 0, p)    # cell -> first move that leads there
        for k in range(K):
            reach = {(x + i, y + j): f if k else (x + i, y + j) for (x, y), f in reach.items() for i, j in moves if (x + i, y + j) not in wall}
            best = min(best, min((np.hypot(x - gx, y - gy), k + 1, f) for (x, y), f in reach.items()))
        p = best[2]
    return p == goal
print(mpc(5, [goal] * 3), mpc(12, [goal]), mpc(5, [(1, 4), (3, 4), goal]))    # False True True
```

**Gotchas & Edge Cases:**

- **Near the floor, compute buys little:** RoboJEPA's fit (arXiv, October 2026) gives an error of 0.2235 at its largest training budget of 9.5e22 FLOPs and puts the floor at 0.217. Ten times the compute leads to 0.2188, about 2% less. The floor belongs to the recipe: over DROID and RoboCasa, a final phase with ten-step rollouts and sharper images lowered it from 0.194 to 0.185. The authors see their models close to data saturation and ask for more varied data.
- **Do not copy rounded coefficients:** $\gamma$ multiplies $\ln^2 C$, about 2,800 here, so moving it from 0.0220 to 0.02205 cuts the reducible error by 13%. Below roughly 8e17 FLOPs the formula even says that more compute hurts. Refit the law on your own runs, and stay inside their range.
- **Train the rollout you will plan with:** with two-step rollouts in training, larger RoboJEPA models were not reliably better at reaching around a simulated obstacle, and the 300M model beat the 1B one. With ten-step rollouts and sharper images in the final phase, results followed compute again.
- **A perfect model can still plan badly:** the toy planner owns an exact simulator. With 5-step rollouts it stops at the wall, with 12 it gets around. A preprint on planning limits (arXiv, September 2026) saw this on 16 Meta-World tasks: even with the real simulator, success fell from 92% to 41% when the target moved from 5 to 20 steps ahead.
- **A bigger predictor does not see farther:** in that study an 81 times larger predictor lowered the loss and left the usable range at about ten control steps, while tasks took 16 to 53. Longer imagined rollouts or nearer targets did help.
- **Subgoals do much of the work:** expert subgoals five steps ahead raised success there from 30% to 76%. In deployment nobody hands them out, so ask where a paper's subgoals come from. RoboJEPA plans from one final image.
- **The encoder decides whether scaling works:** RoboJEPA's predictor often collapsed at larger sizes on V-JEPA 2 features and scaled on those of its successor, V-JEPA 2.1. The authors suspect the better dense features of the newer encoder. Train two sizes before you commit to an encoder.
- **Planning can need a cluster:** on the real robot, RoboJEPA pools at least 256 action samples at 16 per GPU, so 16 GPUs or more (its hyperparameter table lists 4,096 samples per search round), and a plan still takes several seconds. LeWorldModel (NeurIPS, December 2026) sits at the other end, with 15M parameters trained on one GPU.
- **It is not a drop-in policy:** on one Franka setup, RoboJEPA-8B grasped in 67% of trials and pi0.5 in 5%, but pick-and-place gave 27% against 53%. One gets a goal image and the other text, so the authors offer the numbers as context. In the planning-limits study, a world model that picked among eight VLA proposals, again with expert subgoals, raised success from 65% to 77%.
- **Learning inside the model is the other route:** Dreamer 4 (arXiv, September 2025) trains its policy on imagined rollouts and was the first agent to find Minecraft diamonds from offline data alone, in 0.7% of episodes. Its world model remembers 9.6 seconds. Read "first" as a milestone, not as reliability.

**See:** [V-JEPA and Spatiotemporal Masking in Video](../16_world_models/jepa_predictive.md#v-jepa-and-spatiotemporal-masking-in-video) · [Model-Predictive Planning in Learned World Models](../16_world_models/world_models_for_robotics.md#model-predictive-planning-in-learned-world-models) · [Dreamer Imagination Rollouts and Actor-Critic Learning](../16_world_models/latent_world_models.md#dreamer-imagination-rollouts-and-actor-critic-learning) · [MPC and Cross-Entropy Method Planning](../06_rl/model_based_rl.md#mpc-and-cross-entropy-method-planning) · [Neural Scaling Laws and Chinchilla](../04_llm_training/pretraining_scaling.md#neural-scaling-laws-and-chinchilla) · [Joint-Embedding Predictive Architectures and I-JEPA](../12_computer_vision/self_supervised.md#joint-embedding-predictive-architectures-and-i-jepa) · **Learn more:** [RoboJEPA](https://arxiv.org/abs/2610.10515) · [The Planning Limits of Latent World Models](https://arxiv.org/abs/2609.39235) · [V-JEPA 2 and V-JEPA 2-AC](https://arxiv.org/abs/2506.09985) · [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) · [LeWorldModel](https://arxiv.org/abs/2603.19312) · [Dreamer 4](https://arxiv.org/abs/2509.24527) · [pi0.5](https://arxiv.org/abs/2504.16054)

---

### Closing the Sim-to-Real Verification Gap with Learned Evaluators

**What:** A learned evaluator runs a robot policy inside a video world model, and a judge scores the imagined result. By December 2026 several such systems rank policies much as real robots do. That is weaker than it sounds: one audited that month ranked its policies perfectly and still misjudged almost half of the single trials.

**Why/When:** Screening checkpoints, probing new scenes and looking for unsafe behavior before hardware time. Rank metrics and the paired-trial correction are covered in [Synthetic Policy Evaluation with World Models](../16_world_models/world_models_for_robotics.md#synthetic-policy-evaluation-with-world-models).

**Key eq:** A policy succeeds with probability $p$. The evaluator calls a real success a failure with probability $f_-$ and a real failure a success with probability $f_+$. It then reports the rate $m$, agrees with reality on a share $g$ of trials, and can be corrected if both error rates are known:

$$
m = p (1 - f_-) + (1 - p) f_+, \qquad g = p (1 - f_-) + (1 - p) (1 - f_+)
$$

$$
\hat p = \frac{\hat m - f_+}{1 - f_- - f_+}, \qquad \mathrm{Var}(\hat p) = \frac{\mathrm{Var}(\hat m)}{(1 - f_- - f_+)^2}
$$

**Example:**

```python
import numpy as np
p = np.array([0.80, 0.66, 0.52])                               # real success rates of three invented policies
def reported(miss, false=0.050): return p * (1 - miss) + (1 - p) * false
def agreement(miss, false=0.050): return p * (1 - miss) + (1 - p) * (1 - false)
m = reported(0.669)                                            # error rates of Ego-100k in open-loop replay
print(m.round(3).tolist(), round(float(np.corrcoef(p, m)[0, 1]), 3))    # [0.275, 0.235, 0.196] 1.0
print(round(float((m - p).mean()), 2), round(float(1 - agreement(0.669).mean()), 2))    # -0.42 0.46
gain = 1 - 0.669 - 0.050                                       # what is left of a real difference
print(((m - 0.050) / gain).round(2).tolist(), round(1 / gain**2, 1))    # [0.8, 0.66, 0.52] 12.7
# the best policy is now misjudged most often, the worst one least often
print(reported(np.array([0.80, 0.669, 0.50])).round(3).tolist())    # [0.17, 0.235, 0.284]
```

**Gotchas & Edge Cases:**

- **Perfect ranking, unreliable verdicts:** TwinTrial (arXiv preprint, 16 December 2026) pairs every imagined rollout with a real trial. Its world model Ego-100k ranked three policies exactly (Kendall $\tau = 1$), yet 46% of its verdicts were wrong and its success rates were 43 points too low. The example gets nearly the same result from constant error rates alone.
- **Three policies are easy to rank:** random scores put three policies in the right order one time in six. Over 21 task-policy pairs, Ego-100k's $\tau$ was only 0.61. Report agreement per task and per trial next to the headline.
- **The order holds only if all policies are misjudged alike:** if the evaluator misses 80% of the best policy's successes and 50% of the worst one's, the toy ranking turns upside down. Policies that touch objects differently may well be misjudged differently, so measure error rates per policy.
- **You can correct the level, at a price:** with known error rates the toy recovers 0.80, 0.66 and 0.52. Dividing by 0.281 multiplies the variance by 12.7, so equal precision takes about 13 times the rollouts. The error rates themselves must come from paired real trials.
- **Check the direction of the bias:** earlier work warned of world models that imagine success. In TwinTrial's open-loop replays 55% to 90% of real successes came out as failures, mostly in clean, plausible videos in which the success simply never happens. The Veo evaluator (arXiv, December 2025) and Ctrl-World (ICLR, April 2026) also read too low.
- **The ceiling is not 100%:** repeated real trials from one fixed setup agreed with each other 71.4% of the time in TwinTrial. With the policy acting inside the model, the evaluators reached 47.5% to 52.3%. Measure how well reality agrees with itself first.
- **Rare successes flatter everyone:** in TwinTrial's RoboArena set 107 of 119 real trials failed, so always answering "failure" scores 89.9%. The world models got 90.8% to 94.1% and still missed a third to three quarters of the successes. Report both error rates.
- **A confident judge is no safety net:** the judge was surest about clean false failures, so for Ego-100k, keeping only confident verdicts raised agreement only by throwing out real successes. A filter can catch broken video. It cannot catch a plausible wrong one.
- **Read the scoring rubric:** RoboWorld (arXiv, July 2026) reports a Pearson correlation of 0.989 over eight policies with a 0 to 5 scale that gives 3 or 4 points when the world model itself breaks after contact. Plain success gives 0.901, and a different judge model 0.944. Quote the rubric and the judge with the number.
- **New objects are the weak spot:** the Veo evaluator, scored by people on 8-second rollouts, correlated with real success at 0.91 for new backgrounds and at 0.56 for new objects. Use it to compare policies on familiar objects, and keep hardware trials for new ones.

**See:** [Simulation Benchmarks and SIMPLER Evaluation](../15_robotics_embodied/embodied_reasoning_eval.md#simulation-benchmarks-and-simpler-evaluation) · [Real-World Robot Evaluation Protocols and Statistical Rigor](../15_robotics_embodied/embodied_reasoning_eval.md#real-world-robot-evaluation-protocols-and-statistical-rigor) · [Confusion Matrix and Accuracy](../01_classic_ml/metrics.md#confusion-matrix-and-accuracy) · [Inter-Rater Agreement and Judge Calibration](../09_evaluation/llm_as_judge.md#inter-rater-agreement-and-judge-calibration) · [Robot Data Scaling Laws, Human Video Transfer, and Real-World Bottlenecks](robotics_vla.md#robot-data-scaling-laws-human-video-transfer-and-real-world-bottlenecks) · [Frontier Agent Evaluation, Contamination, and Security Arms Race](reasoning_agents.md#frontier-agent-evaluation-contamination-and-security-arms-race) · **Learn more:** [Correlation Is Not Agreement (TwinTrial)](https://arxiv.org/abs/2612.26425) · [Gemini Robotics policies in a Veo world simulator](https://arxiv.org/abs/2512.10675) · [Ctrl-World](https://arxiv.org/abs/2510.10125) · [RoboWorld](https://arxiv.org/abs/2607.01060) · [RoboArena](https://arxiv.org/abs/2506.18123)
