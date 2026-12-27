# Sim-to-Real Transfer and Robot Data
> Scope: physics engines and soft contact, domain randomization and system identification, real-to-sim digital twins, cross-robot datasets and data collection, action normalization and split leakage · **Related:** [README.md](README.md) · [robotics_basics.md](robotics_basics.md) · [robot_learning.md](robot_learning.md) · [vla_models.md](vla_models.md) · [embodied_reasoning_eval.md](embodied_reasoning_eval.md) · **Source:** the papers linked in each card, the MuJoCo stable docs, and the public OpenVLA and openpi code and configs (read 2026-12)

### Physics Simulation Engines and Contact Fidelity

**What:** A physics engine advances robot and object states step by step, solving rigid-body dynamics together with contact and friction. Exact rigid contact with friction is expensive to solve, so every engine softens or approximates it. Those shortcuts decide whether a simulated grasp holds, creeps or explodes.

**Why/When:** Grasping, insertion, locomotion RL and policy evaluation in MuJoCo, PhysX-based Isaac tools or SAPIEN. Free-space motion transfers more easily; contact is where simulators and reality part ways.

**Key eq:** First line: MuJoCo pulls each constraint toward a spring-damper reference with damping $b$ and stiffness $k$, for residual $r$ and its velocity $v$, and the impedance $d$ sets how strongly. Second line: a toy penalty contact with spring $k_p$, mass $m$, $\omega = \sqrt{k_p / m}$ and semi-implicit Euler step $h$:

$$
a_{\mathrm{ref}} = -b v - k r, \qquad a \approx d a_{\mathrm{ref}} + (1 - d) a_{\mathrm{free}}, \qquad 0 \lt d \lt 1
$$

$$
z_{\mathrm{rest}} = -\frac{m g}{k_p}, \qquad h_{\max} = \frac{2}{\omega} \ \mathrm{(undamped)}, \qquad h_{\max} = \frac{2 \sqrt{2} - 2}{\omega} \ \mathrm{(critically\ damped)}
$$

**Example:**

```python
import math
def rest(k, h, m=1.0, g=9.81):                                 # toy penalty contact with critical damping, 1 s
    c = 2 * math.sqrt(k * m); z = v = peak = 0.0
    for _ in range(round(1 / h)):
        f = max(0.0, -k * z - c * v) if z < 0 else 0.0         # spring and damper push only during penetration
        v += h * (f / m - g); z += h * v; peak = max(peak, z)
    return round(1e3 * z, 2), round(1e3 * peak, 1)             # final height and highest bounce (mm)
print(rest(1e4, 2e-3), rest(1e5, 2e-3))                        # (-0.98, 0.0) (-0.1, 0.0)
print(rest(1e5, 5e-3))                                         # (1998.67, 1998.7)
limits = [2 / math.sqrt(1e5), (2 * math.sqrt(2) - 2) / math.sqrt(1e5)]     # stable step: undamped, damped (m = 1 kg)
print([round(1e3 * h, 1) for h in limits])                     # [6.3, 2.6]
```

**Gotchas & Edge Cases:**

- **Penetration is a setting:** in the toy model a 1 kg block rests 0.98 mm deep at 10,000 N/m and 0.1 mm deep at 100,000 N/m. Stiffer contact looks better but needs a smaller step. Measure the resting depth before tuning grasp rewards.
- **Damping shrinks the stable step:** explicit damping cuts the limit here from 6.3 ms to 2.6 ms, so a 5 ms step launches the block about 2 m into the air. When a grasped object pops out of the fingers, check this before blaming the policy.
- **The step size is the first suspect:** the MuJoCo docs call the timestep perhaps the most important parameter and warn that a large one makes the simulation unstable. The opt-in `discrete` integrator, added in MuJoCo 3.13.0 (September 2026) and still marked subject to change, keeps stiff contacts stable at any step but adds damping. Record engine version, integrator and step with every checkpoint.
- **Held objects creep:** MuJoCo's soft constraints allow slow slip even where friction should hold. Its `noslip` pass suppresses this, but the docs warn that the default version can occasionally destabilize scenes with many contacts. Test by holding an object still for a minute.
- **Contact is not a clean switch:** MuJoCo drops the strict rule that a contact either pushes or separates, so both can happen at once by a small amount. Rewards that fire on a tiny contact force can trigger early. Combine force with distance.
- **Pyramidal cones weaken diagonal grip:** MuJoCo builds the friction pyramid inside the elliptic cone, so with equal coefficients the diagonal friction is 0.707 of the elliptic value. Use elliptic cones when the grasp direction matters.
- **`condim` decides which friction exists:** 1 is frictionless, 3 adds sliding, 4 adds twisting about the contact normal and 6 adds rolling; 2 and 5 are invalid. With 3, an object held by two point contacts can spin about the line between the fingers. Twisting and rolling coefficients are lengths, not ratios.
- **Collision shape is not the visual shape:** MuJoCo replaces each mesh with its convex hull for collision, so a mug becomes a solid plug that nothing fits into. Split the mesh into convex parts, and look at the collision geometry before training.
- **Engines differ by design:** MuJoCo solves a convex soft-contact problem, while Isaac Gym uses PhysX with a temporal Gauss-Seidel solver. Friction and stiffness tuned in one do not carry over. Identify parameters per engine, and try the policy in a second one before hardware.
- **Scale finds every glitch:** Isaac Gym runs tens of thousands of environments on one GPU, and RL will exploit any solver error that pays. Replay the final policy at half the step size; if it collapses, it learned the glitch.

**See:** [State Estimation, Contact Dynamics, and Safety Limits](robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) · [Domain Randomization and System Identification](#domain-randomization-and-system-identification) · [Reward Hacking and Specification Gaming](../06_rl/exploration_rewards.md#reward-hacking-and-specification-gaming) · [Compounding Model Error and Short-Horizon Rollouts](../06_rl/model_based_rl.md#compounding-model-error-and-short-horizon-rollouts) · [Friction, Restitution, and Complementarity Contact Models](../18_physical_foundations/rigid_body_physics.md#friction-restitution-and-complementarity-contact-models) · [ODE Integrators, Symplectic Methods, and Stiff Systems](../18_physical_foundations/rigid_body_physics.md#ode-integrators-symplectic-methods-and-stiff-systems) · **Learn more:** [MuJoCo docs: Computation](https://mujoco.readthedocs.io/en/stable/computation/index.html) · [Isaac Gym](https://arxiv.org/abs/2108.10470)

---

### Domain Randomization and System Identification

**What:** Domain randomization trains one policy across many simulated worlds with random visuals and physics, so that reality looks like one more sample. System identification goes the other way and fits the simulator to recorded robot motion. In practice, measure what you can and randomize around what stays uncertain.

**Why/When:** Zero-shot transfer of locomotion, in-hand manipulation and perception models, or closing a gap found on the first hardware test.

**Key eq:** Simulator parameters $\xi$ are drawn from $p_\phi$, and policy $\pi$ earns return $R$ on trajectory $\tau$. SimOpt moves $\phi$ toward parameters whose simulated rollouts match real ones under a distance $D$, with a bounded change per update:

$$
\pi_\phi = \arg\max_\pi \mathbb{E}_{\xi \sim p_\phi} \mathbb{E}_{\tau \sim p(\tau \mid \pi, \xi)} [R(\tau)], \qquad \hat\xi = \arg\min_\xi \sum_t \Vert x_t^{\mathrm{real}} - x_t^{\mathrm{sim}}(\xi) \Vert^2
$$

$$
\phi_{i+1} = \arg\min_\phi \mathbb{E}_{\xi \sim p_\phi} \left[ D(\tau_\xi^{\mathrm{sim}}, \tau^{\mathrm{real}}) \right] \quad \mathrm{s.t.} \quad D_{\mathrm{KL}}(p_\phi \Vert p_{\phi_i}) \le \epsilon
$$

**Example:**

```python
import numpy as np
g, m, mu = 9.81, 2.0, 0.30                                     # true mass (kg) and friction of a sliding block
def acc(F, m=m, mu=mu): return F / m - mu * g                  # acceleration measured under push force F (N)
def fit(F):                                                    # least squares in (1/m, mu); returns m, mu, rank
    X = np.c_[F, np.full(len(F), -g)]
    (inv_m, mu_hat), _, rank, _ = np.linalg.lstsq(X, acc(np.array(F)), rcond=None)
    return float(1 / inv_m), float(mu_hat), int(rank)
one, two = fit([12, 12, 12]), fit([12, 20])                    # one push force repeated, then two forces
print([round(v, 2) for v in one])                              # [6.55, -0.12, 1]
print([round(v, 2) for v in two])                              # [2.0, 0.3, 2]
# error of the one-force fit (m/s^2) at 12 N and at the unseen 20 N
print([round(acc(F, *one[:2]) - acc(F), 2) for F in (12, 20)]) # [0.0, -2.78]
```

**Gotchas & Edge Cases:**

- **One experiment, two unknowns:** at a single push force, a mass of 6.55 kg with friction -0.12 explains the data as well as the true 2.0 kg and 0.30. The error only shows at 20 N, where the fit is off by 2.78 m/s². Excite the system at several forces and speeds, and check the rank.
- **Too wide makes policies timid:** the SimOpt authors found that very wide ranges include unsolvable scenarios and lead to overly conservative policies. Start near measured values, and widen only while real performance improves.
- **Too narrow hides bias:** if the true value sits outside the range, a high simulated return says nothing about the robot. Plot real trajectories against the spread of simulated ones, and move the range when reality falls outside.
- **Visual randomization does not fix physics:** random, unrealistic textures were enough to localize real objects within 1.5 cm on average, but they do not touch friction or delay. Split the gap: run perception on real images, and replay real actions open loop in simulation.
- **Redrawing every step averages out:** mass and friction should stay fixed within an episode, so that the policy has something constant to adapt to. Sensor noise is the opposite and should change at every step.
- **One frame cannot adapt:** under randomized dynamics the right action depends on hidden parameters, and a memoryless policy settles for a compromise. Give it a history window or an explicit adaptation module.
- **Uniform draws skew multipliers:** a uniform draw from 0.5 to 2 lands above 1 two thirds of the time. Use log-uniform for scale factors, as Isaac Gym's hand task does for joint damping and actuator gains.
- **Delay is a physical parameter:** Isaac Gym's authors note that their hand randomization leaves out action delay and motor backlash. Policies trained without delay tend to oscillate on hardware. Add the measured latency plus jitter.
- **Simulator-only inputs:** contact flags, object velocity and exact mass do not exist on the robot. Keep them in the critic or in a teacher, then distill a student that sees only real sensors.
- **Identified once, wrong later:** parameters drift with payload, temperature and wear, and differ between two robots of the same model. Keep a short identification script, and rerun it per unit and after maintenance.

**See:** [Physics Simulation Engines and Contact Fidelity](#physics-simulation-engines-and-contact-fidelity) · [Observation Conditioning, History Windows, and Real-Time Latency](policy_architectures.md#observation-conditioning-history-windows-and-real-time-latency) · [Offline-to-Online Robot RL and Visual Reward Learning](robot_learning.md#offline-to-online-robot-rl-and-visual-reward-learning) · [TRPO and Proximal Policy Optimization](../06_rl/policy_gradients.md#trpo-and-proximal-policy-optimization) · **Learn more:** [Domain Randomization](https://arxiv.org/abs/1703.06907) · [SimOpt](https://arxiv.org/abs/1810.05687) · [Isaac Gym](https://arxiv.org/abs/2108.10470)

---

### Real-to-Sim Reconstruction and Digital Twins

**What:** Real-to-sim turns a scan of a real scene into a simulator scene for training or testing policies. Photogrammetry, radiance fields or depth scans recover shape and appearance; joints, mass and friction have to be measured, estimated or set by hand. The result must be aligned with the robot's base frame in meters.

**Why/When:** Hardening a policy for one specific kitchen or workcell, or comparing policies offline in a copy of the test scene.

**Key eq:** Matched points $q_i$ in scan units and $p_i$ in the robot frame give scale $s$, rotation $R$ and translation $t$. At fixed density, a scale error carries over into mass $m$ and rotational inertia $I$:

$$
\min_{s, R, t} \sum_i \Vert p_i - (s R q_i + t) \Vert^2, \qquad m \propto s^3, \qquad I \propto s^5
$$

**Example:**

```python
import numpy as np
P = np.random.default_rng(0).uniform(-0.3, 0.3, (6, 3)); c, s = np.cos(0.7), np.sin(0.7)      # tags, robot frame (m)
Q = (P - [0.4, 0.1, 0.0]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) / 1.6                # tags, scan units
def align(Q, P, scale=True):                                   # Umeyama fit of P = s R Q + t: s, worst error (mm)
    q, p = Q - Q.mean(0), P - P.mean(0); U, S, Vt = np.linalg.svd(p.T @ q)
    D = np.array([1, 1, np.sign(np.linalg.det(U @ Vt))]); k = (S * D).sum() / (q**2).sum() if scale else 1.0
    return round(float(k), 3), round(1e3 * float(np.abs(k * q @ (U * D @ Vt).T - p).max()), 1)
print(align(Q, P), align(Q, P, scale=False))                   # (1.6, 0.0) (1.0, 124.6)
growth = [1.08**p for p in (1, 3, 5)]                          # length, mass, inertia after an 8% scale error
print([round(r, 3) for r in growth], round(80 * 1.08, 1))      # [1.08, 1.26, 1.469] 86.4
```

**Gotchas & Edge Cases:**

- **Single-camera scans have no scale:** structure from motion recovers shape only up to an unknown factor. In the example a rigid fit without scale leaves 124.6 mm of error and the similarity fit leaves none. Place tags at a known spacing, or use a depth sensor.
- **Small scale errors become large physics errors:** a scan that is 8% too large gives 1.26 times the mass and 1.469 times the inertia at fixed density. An 80 mm box grows to 86.4 mm and no longer fits a gripper that opens 85 mm.
- **A scan is one fused shell:** RialTo's authors note that the raw mesh has no separate objects, joints, mass or friction. Their users cut it apart and add joints in a graphical tool. A drawer in an unedited scan cannot open.
- **Good looks, wrong contact:** Gaussian splats and radiance fields render well without a closed surface to collide with. Keep two models, one for rendering and a mesh for collision, and overlay them to check that they agree.
- **Hull volume inflates mass:** a mug 80 mm wide and 100 mm tall with 4 mm walls has a convex hull with about 4.5 times the volume of its material. Mass computed from the hull is too high by the same factor. Weigh the object and set the mass directly.
- **Glass, metal and thin parts vanish:** RialTo lists depth sensors that miss thin, transparent and reflective objects as a limitation. Model those from CAD files or simple shapes.
- **Baked-in light:** scanned textures keep the shadows and highlights of the scan, and when an object moves its old shadow moves with it. Relight the scene, or randomize lighting and textures in training.
- **Guessed physics needs an anchor:** RialTo gives every object one default mass and friction, and makes up for it by keeping the policy close to a small set of real demonstrations. Without such an anchor, RL tunes itself to the guess.
- **One twin, one scene:** a policy hardened in one reconstructed kitchen has not seen another. RialTo's non-expert users needed under 15 minutes of active time per scene, so budget for a twin per site or train across many.
- **Twins go stale:** furniture moves, cameras get bumped and lighting changes. Keep reference tags in view, and replay a logged action sequence in the twin before trusting its scores.

**See:** [Epipolar Geometry, Triangulation, and PnP](../12_computer_vision/geometry_3d.md#epipolar-geometry-triangulation-and-pnp) · [Neural Radiance Fields and Volume Rendering](../12_computer_vision/geometry_3d.md#neural-radiance-fields-and-volume-rendering) · [3D Gaussian Splatting and Differentiable Rasterization](../12_computer_vision/geometry_3d.md#3d-gaussian-splatting-and-differentiable-rasterization) · [Simulation Benchmarks and SIMPLER Evaluation](embodied_reasoning_eval.md#simulation-benchmarks-and-simpler-evaluation) · [World Models for Data Augmentation and Counterfactual Rollouts](../16_world_models/world_models_for_robotics.md#world-models-for-data-augmentation-and-counterfactual-rollouts) · [Mass, Center of Mass, and Inertia Tensors in Robot Models](../18_physical_foundations/robot_models_urdf_mjcf.md#mass-center-of-mass-and-inertia-tensors-in-robot-models) · **Learn more:** [RialTo](https://arxiv.org/abs/2403.03949)

---

### Robot Datasets, OXE, and Scaling Data Collection

**What:** Robot datasets hold trajectories of images, states, actions and often language, recorded by teleoperation, scripts or handheld grippers. Open X-Embodiment (OXE) pools more than a million real trajectories from 22 embodiments into one format. Scene, object and robot coverage shape what a policy learns more than the headline count does.

**Why/When:** Choosing pretraining data, setting mixture weights, or planning a collection campaign.

**Key eq:** Dataset $j$ has $N_j$ trajectories, $n_j$ steps and control rate $f_j$. Sampling by trajectory, by step or by hour gives three different mixtures:

$$
w_j^{\mathrm{traj}} = \frac{N_j}{\sum_k N_k}, \qquad w_j^{\mathrm{step}} = \frac{n_j}{\sum_k n_k}, \qquad w_j^{\mathrm{hour}} = \frac{n_j / f_j}{\sum_k n_k / f_k}
$$

**Example:**

```python
import numpy as np
traj = np.array([209_880, 60_064, 1_003])                      # Kuka, BridgeData V2, TOTO (OpenVLA config counts)
steps = np.array([2_455_879, 2_135_463, 325_699])
# steps per trajectory, then the mixture by trajectory and by step
print((steps / traj).round(1).tolist())                        # [11.7, 35.6, 324.7]
print((traj / traj.sum()).round(3).tolist())                   # [0.775, 0.222, 0.004]
print((steps / steps.sum()).round(3).tolist())                 # [0.499, 0.434, 0.066]
sec = 350 * 3600 / 76_000                                      # DROID: hours of data over successful episodes
# seconds and steps per DROID episode at 15 Hz, then steps in 10 s at 5, 15 and 50 Hz
print(round(sec, 1), round(sec * 15), [10 * hz for hz in (5, 15, 50)])     # 16.6 249 [50, 150, 500]
```

**Gotchas & Edge Cases:**

- **Counts rank datasets differently:** with the counts in OpenVLA's config, Kuka holds 77.5% of the three sets' trajectories but 49.9% of their steps, and TOTO goes from 0.4% to 6.6%. Quote trajectories, steps and hours together.
- **Step sampling favors fast robots:** ten seconds of motion is 50 steps at 5 Hz and 500 at 50 Hz, so the faster robot gets ten times the weight for the same behavior. Weight by trajectory or time, or resample first.
- **New scenes beat more repeats:** co-training on 7,362 DROID trajectories drawn across scenes beat the same number from only 20 scenes in out-of-distribution tests. DROID covers 564 scenes because collectors moved on after about 20 minutes or 100 trajectories.
- **A few sources dominate the pool:** in OXE the Franka appears in the most scenes, but xArm and Google Robot supply the most trajectories through a few large datasets. Cap the big ones, or the policy mostly learns two robots.
- **Pooling needs capacity:** on small datasets, the mean success rate of RT-1-X was 1.5 times that of the original methods. It underfit the two large ones, where the 55B RT-2-X did well. Check training loss per dataset before blaming the data.
- **Failures help only with labels:** DROID also ships about 16,000 unsuccessful episodes outside its count of 76,000. Cloned without the success flag they teach failing; with it they can train detectors and critics.
- **Weak shuffling:** neighboring frames are nearly identical. Octo's zero-shot performance suffered with a 20,000-frame shuffle buffer. The authors raised it to as many as 500,000 and took at most 100 steps from each trajectory.
- **Language added afterward:** BridgeData V2 and DROID instructions were crowdsourced after recording. Expect vague verbs and mixed viewpoints for "left" and "right". Read a sample from every dataset before pooling.
- **Handheld data ignores robot limits:** UMI records with a handheld gripper and then removes trajectories a given arm could not follow. The recordings also have no delay, while robot hardware adds up to hundreds of milliseconds, so latency must be matched at deployment.
- **Calibration can be wrong:** DROID's authors found that the camera calibrations made during collection are not always accurate, and published improved sets afterward. Project the gripper into the image on a few episodes before training any 3D policy.

**See:** [VLA Pretraining, Co-Training, and Post-Training Recipes](vla_models.md#vla-pretraining-co-training-and-post-training-recipes) · [Cross-Embodiment Action Spaces and Morphology Alignment](vla_models.md#cross-embodiment-action-spaces-and-morphology-alignment) · [Teleoperation, Demonstrations, and Imitation in Robotics](robot_learning.md#teleoperation-demonstrations-and-imitation-in-robotics) · [Data Mixing, Curricula, and Annealing](../04_llm_training/pretraining_scaling.md#data-mixing-curricula-and-annealing) · **Learn more:** [Open X-Embodiment](https://arxiv.org/abs/2310.08864) · [DROID](https://arxiv.org/abs/2403.12945) · [BridgeData V2](https://arxiv.org/abs/2308.12952) · [UMI](https://arxiv.org/abs/2402.10329) · [OpenVLA](https://arxiv.org/abs/2406.09246) · [Octo](https://arxiv.org/abs/2405.12213)

---

### Data Quality, Action Normalization, and Leakage in Robot Learning

**What:** Raw demonstrations contain pauses, operator habits, sensor lag and rare spikes. Actions are rescaled, often per dataset with 1% and 99% quantiles, and the same statistics must undo the scaling at deployment. Honest validation holds out whole episodes, scenes or objects, never single frames.

**Why/When:** Every imitation or VLA training run, and the first place to look when offline error is low but the robot freezes, overshoots or drifts.

**Key eq:** One action dimension $a$ with quantiles $q_{01}$ and $q_{99}$, mean $\bar a$, standard deviation $\sigma$ and a small $\varepsilon$. Quantile scaling, its inverse, and the z-score:

$$
\tilde a = \mathrm{clip}\left( \frac{2 (a - q_{01})}{q_{99} - q_{01} + \varepsilon} - 1, -1, 1 \right), \qquad a = q_{01} + \frac{\tilde a + 1}{2} (q_{99} - q_{01}), \qquad z = \frac{a - \bar a}{\sigma + \varepsilon}
$$

**Example:**

```python
import numpy as np
def scale(x, lo, hi): return np.clip(2 * (x - lo) / (hi - lo + 1e-8) - 1, -1, 1)     # OpenVLA-style, clipped
mn, mx, q01, q99 = -0.4008, 0.4169, -0.0287, 0.0283            # BridgeData V2 dx (m): min, max, 1% and 99% quantiles
# bin width (mm) with min-max limits, then with quantile limits
print([round(1e3 * (hi - lo) / 255, 2) for lo, hi in ((mn, mx), (q01, q99))])        # [3.21, 0.22]
x = np.array([0.0, 0.01, 0.02, 0.10])
print(scale(x, mn, mx).round(2).tolist())                      # [-0.02, 0.0, 0.03, 0.22]
print(scale(x, q01, q99).round(2).tolist())                    # [0.01, 0.36, 0.71, 1.0]
rot = np.array([0.0, 0.0349, -0.0349])                         # rad; almost always 0, so q01 = q99 = 0
# first with the clip, then without it and with openpi's epsilon of 1e-6
print(scale(rot, 0.0, 0.0).tolist())                           # [-1.0, 1.0, -1.0]
print((2 * rot / 1e-6 - 1).round().tolist())                   # [-1.0, 69799.0, -69801.0]
```

**Gotchas & Edge Cases:**

- **One spike flattens min-max scaling:** BridgeData V2's largest forward step is 416.9 mm, but 98% of steps lie between -28.7 and 28.3 mm. Min-max scaling squeezes those into -0.09 to 0.05 and widens each of the 255 bins from 0.22 mm to 3.21 mm.
- **Clipping cuts real motion:** with quantile limits, the 100 mm step in the example saturates at 1 and decodes to 28.3 mm. If fast moves matter, as in throwing, widen the quantiles or skip the clip, as openpi does.
- **Nearly constant dimensions blow up:** when a rotation is zero in more than 99% of steps, both quantiles are 0. With clipping, tiny values become a switch between -1 and 1; without it, a small $\varepsilon$ turns them into about 70,000. OpenVLA zeroes only dimensions whose min equals max, so test for equal quantiles too.
- **Statistics belong to the checkpoint:** another dataset's quantiles decode into smooth but wrong motion. When fine-tuning on a matching robot, openpi's docs advise trying both the old statistics and fresh ones. Leave a 0 to 1 gripper unscaled, as OpenVLA does.
- **Normalized zero still moves:** zero decodes to the midpoint of the quantiles, not to zero motion. For BridgeData V2's vertical axis (-26.1 to 40.2 mm) that is about 7 mm upward per step, or 35 mm/s at 5 Hz. Send a physical zero to stop the arm.
- **Frame splits leak:** after a random 90/10 split of frames, 99% of validation frames have a direct neighbor in training, and the loss measures memory. Split by episode, and by scene or object if you claim generalization to those.
- **Idle frames teach freezing:** every demonstration in the original BridgeData V2 release starts with an all-zero action, and an early OpenVLA trained on it often froze. Drop idle steps, but keep those where only the gripper moves, because the arm is still while the hand closes.
- **Validation loss picks the wrong checkpoint:** in robomimic, taking the lowest validation loss or the last checkpoint gave 10% to 100% lower performance than the best one. Rank checkpoints with rollouts, then retest the winner on fresh trials.
- **More operators, harder data:** robomimic policies scored lower on 300 demonstrations from six people than on 200 from one expert. Record the operator, look for conflicting strategies, and filter or condition on skill.
- **The same episodes under two names:** BridgeData V2 circulates in its original release and inside the OXE mixture, and OpenVLA's code has a separate transform for each. Training on one and validating on the other leaks, although the names differ. Remove duplicate episodes before splitting.

**See:** [Behavior Cloning and Covariate Shift](../06_rl/imitation_offline.md#behavior-cloning-and-covariate-shift) · [Data Leakage](../01_classic_ml/ml_fundamentals.md#data-leakage) · [Feature Scaling and Encoding](../01_classic_ml/ml_fundamentals.md#feature-scaling-and-encoding) · [Action Spaces, Proprioception, and State Representations](robotics_basics.md#action-spaces-proprioception-and-state-representations) · [Cross-Embodiment Action Spaces and Morphology Alignment](vla_models.md#cross-embodiment-action-spaces-and-morphology-alignment) · **Learn more:** [robomimic](https://arxiv.org/abs/2108.03298) · [BridgeData V2](https://arxiv.org/abs/2308.12952) · [openpi normalization docs](https://github.com/Physical-Intelligence/openpi/blob/main/docs/norm_stats.md) · [OpenVLA](https://arxiv.org/abs/2406.09246)
