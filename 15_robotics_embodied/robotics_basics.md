# Robotics Basics
> Scope: frames, SE(3) transforms and rotation encodings, kinematics and Jacobians, PID, impedance and whole-body control, action spaces and proprioception, state estimation, contact and safety limits · **Related:** [README.md](README.md) · [robot_learning.md](robot_learning.md) · [policy_architectures.md](policy_architectures.md) · [geometry_3d.md](../12_computer_vision/geometry_3d.md) · **Source:** Modern Robotics (Lynch and Park) + original papers

### Coordinate Frames, SE3 Transforms, and Rotations

**What:** A pose places one frame inside another: a rotation $R$ and a translation $p$, packed into a 4×4 matrix. Poses chain by matrix multiplication, so order and frame names carry the meaning. Rotations have three degrees of freedom, yet no encoding with four or fewer numbers is continuous, which is why networks often regress six.

**Why/When:** Camera calibration, end-effector actions, point-cloud policies and dataset merging all depend on it. When a robot moves in a mirrored or rotated direction, look here first.

**Key eq:** $T_{WE}$ is the pose of the end-effector frame $E$ in the world frame $W$, so it maps end-effector coordinates to world coordinates. $C$ is a camera frame, $D$ a small motion, and $R_1, R_2$ any two rotations:

$$
x_W = R_{WE} x_E + p_{WE}, \qquad T_{WC} = T_{WE} T_{EC}, \qquad T_{WE}^{-1} = \left( R_{WE}^\top, \ -R_{WE}^\top p_{WE} \right)
$$

$$
T_{WE} D \ \text{moves along end-effector axes}, \qquad D T_{WE} \ \text{moves along world axes}, \qquad \mathrm{angle}(R_1, R_2) = \arccos \frac{\mathrm{tr}(R_1^\top R_2) - 1}{2}
$$

**Example:**

```python
import numpy as np
def T(deg, p):                                             # rotate about z, then translate by p (meters)
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0, p[0]], [s, c, 0, p[1]], [0, 0, 1, p[2]], [0, 0, 0, 1]])
T_world_ee, D = T(90, [0.5, 0.2, 0.3]), T(0, [0.1, 0, 0])  # D: move 10 cm along +x
print((T_world_ee @ D)[:3, 3].round(3).tolist())           # [0.5, 0.3, 0.3]
print((D @ T_world_ee)[:3, 3].round(3).tolist())           # [0.6, 0.2, 0.3]
def rotate(v, w, x, y, z):                                 # rotate v by the unit quaternion (w, x, y, z)
    u = np.array([x, y, z]); return (v + 2 * np.cross(u, np.cross(u, v) + w * v)).round(3) + 0.0
q, down = [0.5**0.5, 0, 0, 0.5**0.5], np.array([0, 0, -1.0])  # 90 degrees about z, stored as [w, x, y, z]
print(rotate(down, *q).tolist())                           # [0.0, 0.0, -1.0]
print(rotate(down, q[3], q[0], q[1], q[2]).tolist())       # [0.0, 1.0, 0.0]
```

**Gotchas & Edge Cases:**

- **Name both frames:** `T_world_ee` takes end-effector coordinates to world coordinates, and inner names cancel in a chain: `T_world_cam = T_world_ee @ T_ee_cam`. A bare `T_ee` hides the direction. Camera extrinsics are often stored world-to-camera, which is the inverse of the camera pose.
- **Left and right multiplication differ:** the same 10 cm delta lands at `[0.5, 0.3, 0.3]` or `[0.6, 0.2, 0.3]`, 14 cm apart. Left-multiplying a rotation also swings the gripper around the world origin: 10° at a distance of 0.5 m moves it 8.7 cm.
- **Many controllers use a third rule:** they translate along base axes but rotate about the gripper itself, $p' = p + \Delta p$ and $R' = \Delta R R$. That is neither product above, so copy the rule from the controller source instead of guessing.
- **The inverse translation is not $-p$:** it is $-R^\top p$. For `T_world_ee` above the correct value is `[-0.2, 0.5, -0.3]`, while negating gives `[-0.5, -0.2, -0.3]`.
- **Quaternion order:** ROS, PyBullet and SciPy (by default) use `[x, y, z, w]`, while MuJoCo and PyTorch3D use `[w, x, y, z]`. Eigen's constructor takes $w$ first but `coeffs()` returns it last. The norm is 1 either way, so nothing fails loudly: the last line of the example turns a gripper that points down sideways. Test with a known 90° turn.
- **Double cover:** $q$ and $-q$ are the same rotation, so MSE can punish a perfect answer, and the mean of the two is zero. Use $1 - \langle q_1, q_2 \rangle^2$ as the loss, and flip signs so consecutive samples have a positive dot product before you interpolate or smooth.
- **Four numbers are not enough:** every encoding with four or fewer real numbers jumps somewhere, and a network fails near the jump. In the 6D paper's sanity test the worst error after training was 1.98° with 6D and 179.93° with quaternions.
- **6D has two layouts and one hole:** the paper keeps the first two columns, PyTorch3D the first two rows. Decoding one as the other returns the inverse rotation. Gram-Schmidt is undefined when the two vectors are parallel or zero, and an `eps` in the normalization only hides that. Nearly parallel vectors still give a valid-looking rotation with determinant 1, but noise decides its turn about the first axis. Before normalizing, reject outputs where either vector is near zero or where the projection leaves less than about 1% of the second one.
- **Euler angles need a full label:** state the axis order, degrees or radians, and intrinsic or extrinsic axes (`'XYZ'` or `'xyz'` in SciPy). At 90° pitch, yaw 30° with roll 0° is the same rotation as yaw 0° with roll -30° (gimbal lock), so labels can jump while the gripper stands still.
- **Rounding breaks rotations:** long float32 products drift off SO(3), and `arccos` returns NaN once the trace passes 3. Clamp its argument to $[-1, 1]$ and re-project with an SVD that forces $\det R = 1$. The plain average of 0° and 90° about one axis has determinant 0.5, so it is not a rotation.

**See:** [Pinhole Camera Model, Intrinsics, and Extrinsics](../12_computer_vision/geometry_3d.md#pinhole-camera-model-intrinsics-and-extrinsics) · [Special Matrices](../00_math/linear_algebra.md#special-matrices) · [3D Point-Cloud and Equivariant Visuomotor Policies](policy_architectures.md#3d-point-cloud-and-equivariant-visuomotor-policies) · **Learn more:** [Euclidean group](https://en.wikipedia.org/wiki/Euclidean_group) · [Rotation matrix](https://en.wikipedia.org/wiki/Rotation_matrix) · [Quaternions and spatial rotation](https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation) · [On the Continuity of Rotation Representations](https://arxiv.org/abs/1812.07035)

---

### Forward and Inverse Kinematics and Jacobians

**What:** Forward kinematics (FK) chains link transforms to turn joint angles into an end-effector pose, and has exactly one answer. Inverse kinematics (IK) looks for joint angles that reach a pose, and may have none, several or infinitely many. The Jacobian is the local linear map from joint velocity to end-effector velocity.

**Why/When:** An end-effector action reaches the motors either through IK or, under impedance control, through the transposed Jacobian. The same matrix tells how contact forces load the joints.

**Key eq:** $q$ holds $n$ joint angles, $x$ is the end-effector pose, $J(q)$ has shape `[6, n]`, $F$ is the force and torque the hand applies, $\tau$ the joint torques, $\lambda$ a damping constant and $\sigma_i$ the singular values of $J$:

$$
\dot x = J(q) \dot q, \qquad \tau = J^\top F, \qquad \Delta q = J^\top (J J^\top + \lambda^2 I)^{-1} \Delta x
$$

$$
\text{gain along } \sigma_i: \qquad \frac{1}{\sigma_i} \ \text{(pseudoinverse)}, \qquad \frac{\sigma_i}{\sigma_i^2 + \lambda^2} \le \frac{1}{2 \lambda} \ \text{(damped least squares)}
$$

**Example:**

```python
import numpy as np
a, b = 0.4, 0.3                                            # link lengths of a planar two-joint arm, meters
def fk(q): return np.array([a*np.cos(q[0]) + b*np.cos(q.sum()), a*np.sin(q[0]) + b*np.sin(q.sum())])
def ik(p, side):                                           # closed form, side = +1 or -1 picks the elbow
    q2 = side * np.arccos((p @ p - a*a - b*b) / (2*a*b))
    return np.array([np.arctan2(p[1], p[0]) - np.arctan2(b*np.sin(q2), a + b*np.cos(q2)), q2])
qa, qb = ik(np.array([0.5, 0.2]), 1), ik(np.array([0.5, 0.2]), -1)
print(np.degrees([qa, qb]).round(1).tolist(), fk((qa + qb) / 2).round(2).tolist())  # [[-11.5, 80.4], [55.1, -80.4]] [0.65, 0.26]
s, c = np.sin(np.radians(1)), np.cos(np.radians(1)); dx = np.array([-0.01, 0])      # elbow at 1 degree, move 1 cm inward
J = np.array([[-b*s, -b*s], [a + b*c, b*c]])               # shape [2, 2]: rows x, y and columns shoulder, elbow
print(np.degrees(np.linalg.solve(J, dx)).round(1).tolist())                                     # [-82.1, 191.5]
print(np.degrees(J.T @ np.linalg.solve(J @ J.T + 0.02**2 * np.eye(2), dx)).round(1).tolist())  # [-1.5, 3.6]
```

**Gotchas & Edge Cases:**

- **IK has many answers:** a general six-joint arm has up to 16, and the target above has two. Their average reaches `[0.65, 0.26]`, 16 cm away, so MSE training on joint labels from mixed branches learns poses that reach nothing. Solve from the current joints and stay on one branch.
- **Singularities blow up the pseudoinverse:** with the elbow 1° from straight, a 1 cm inward step asks for 191.5° of elbow motion. The exact answer is 18.6°, so the linear model is wrong as well as violent. Limit the joint step in addition to damping.
- **Damping costs tracking:** with $\lambda = 0.02$ the same step turns the elbow 3.6° and covers only 0.5 mm of the 10 mm. Raise $\lambda$ only when the smallest singular value gets small, or the arm lags everywhere.
- **Torque sensing goes blind at the same place:** 100 N along the straight arm appears as 0.52 N·m at each joint, while 100 N sideways gives 70 N·m at the shoulder. Collision detection from joint torque misses the first. $F$ is the force the hand applies, so a sensor that reports the force on the hand needs a sign flip.
- **Twist order and frame:** Modern Robotics stacks $(\omega, v)$ and Pinocchio stacks $(v, \omega)$. The Jacobian may also be expressed in the world frame, the body frame or a mix. Every variant has the same shape, so check one joint by finite differences.
- **Angular velocity is not the rate of Euler angles:** differentiating roll, pitch and yaw gives the analytic Jacobian, which breaks at gimbal lock. With a world-frame geometric Jacobian, use the rotation vector of $R_{\mathrm{target}} R^\top$ as the orientation error.
- **Meters and radians share one norm:** least squares treats 1 m and 1 rad of error as equal, so switching to millimeters changes the damped solution. Weight the rows with a length scale, for example the tool length.
- **Redundant arms drift:** a seven-joint arm can return to the same hand pose with a different elbow after every loop, until it hits a limit. Add a null-space posture term $(I - J^+ J)(q_{\mathrm{rest}} - q)$, where $J^+$ is the pseudoinverse.
- **Limits belong inside the solve:** clamping joints after IK silently changes the hand pose. Use a constrained solver, run FK on the result, and reject targets with a large residual.
- **Joint wrap-around:** a solution at -179° is 2° away from a current 179°, but a naive position command turns the joint by 358°. Add multiples of 360° and pick the nearest value inside the limits.

**See:** [Jacobian and Matrix Calculus](../00_math/calculus_autodiff.md#jacobian-and-matrix-calculus) · [Linear Systems, Least Squares, and Pseudoinverse](../00_math/linear_algebra.md#linear-systems-least-squares-and-pseudoinverse) · [Multimodal Action Distributions and Mode Averaging](robot_learning.md#multimodal-action-distributions-and-mode-averaging) · **Learn more:** [Inverse kinematics](https://en.wikipedia.org/wiki/Inverse_kinematics) · [Modern Robotics textbook and videos](https://hades.mech.northwestern.edu/index.php/Modern_Robotics)

---

### Control Loops, PID, Impedance, and Whole-Body Control

**What:** A slow policy sets targets, and fast loops turn tracking error into motor torque. PID sums the error, its integral and its derivative, while impedance control makes the arm act like a spring and damper around the target. Whole-body control solves for all joints at once under contact and torque limits.

**Why/When:** The controller decides what a policy output physically means. Stiff position control suits free motion, impedance control suits contact, and legged or mobile manipulators need whole-body control.

**Key eq:** Error $e = x_d - x$, stiffness $K$, damping $D$, effective mass $m$, damping ratio $\zeta$ (1 is critical), gravity torque $g(q)$. In the whole-body problem, $w_j$ weights task $j$, $M$ is the mass matrix, $h$ collects Coriolis and gravity terms, $S$ selects actuated joints and $f$ is the contact force:

$$
u = K_p e + K_i \int e \ dt + K_d \dot e, \qquad \tau = J^\top \left( K (x_d - x) - D \dot x \right) + g(q), \qquad D = 2 \zeta \sqrt{K m}
$$

$$
\min_{\ddot q, \tau, f} \ \sum_j w_j \Vert J_j \ddot q + \dot J_j \dot q - \ddot x_j^{\mathrm{des}} \Vert^2 \quad \text{s.t.} \quad M \ddot q + h = S^\top \tau + J_c^\top f, \quad f \in \text{friction cone}, \quad \lvert \tau \rvert \le \tau_{\max}
$$

**Example:**

```python
def run(hz, kp, kd, ki=0.0, limit=1e9, anti=False):        # 1 kg mass, step target of 1 m, 5 s of control
    x = v = integral = peak = 0.0; h = 1 / hz
    for _ in range(5 * hz):
        e = 1.0 - x; u = kp*e + ki*integral - kd*v         # the derivative acts on the measurement
        force = min(max(u, -limit), limit)                 # actuator limit in newtons
        if not anti or u == force: integral += e * h       # anti-windup: freeze while saturated
        x, v = x + v*h + 0.5*force*h*h, v + force*h; peak = max(peak, abs(x))
    return round(peak, 3)
print(run(1000, 100, 20, 100, limit=5), run(1000, 100, 20, 100, limit=5, anti=True))  # 1.698 1.116
print(run(1000, 1000, 63), run(30, 1000, 63) > 1000)       # 1.0 True
```

**Gotchas & Edge Cases:**

- **Integral windup:** while the actuator is saturated the integral keeps growing, and the example overshoots to 1.698 m instead of 1.116 m. Freeze or bleed the integral during saturation, and reset it on contact, pauses, mode switches and emergency stops.
- **Loop rate is part of the gains:** the same stiffness and damping settle at 1000 Hz and diverge at 30 Hz. Let the policy send targets and close the stiff loop below it. HIL-SERL, for example, runs a 10 Hz policy over a 1000 Hz impedance loop.
- **Delay eats phase margin:** 20 ms of delay costs 36° of phase at a 5 Hz crossover. Cameras, networks and filters all add to it, and the only cures are lower gains, less delay or prediction.
- **Derivative kick:** a 0.1 rad jump in the target at 1 kHz looks like 100 rad/s for one tick. Differentiate the measurement, as the example does, and interpolate policy targets instead of stepping them.
- **Impedance is not force control:** the steady contact force is stiffness times how far the target sits inside the surface. At 2 cm that is 100 N with 5000 N/m and 6 N with 300 N/m. Bound the distance between target and measured pose to bound the force.
- **Soft arms sag:** 2 kg of unmodeled payload lowers a 300 N/m arm by 6.5 cm. Fix the payload in gravity compensation rather than raising the stiffness, and expect commanded and reached poses to differ in recorded data.
- **Impedance versus admittance:** impedance control measures motion and commands torque, so it needs joints with little friction and good torque control. Admittance control measures force and commands motion, which suits stiff geared arms but tends to go unstable against stiff surfaces.
- **Rotational gains have other units:** they are in N·m/rad, not N/m. Copying 500 from translation to rotation usually makes the wrist far too stiff, so tune the two separately.
- **Raising stiffness adds energy:** going from 300 to 3000 N/m while the spring is stretched by 2 cm injects 0.54 J. A policy that outputs gains, as VICES does at 20 Hz over a 500 Hz torque loop, needs bounds on the gains and their rate, and damping that grows with $\sqrt{K}$.
- **Whole-body solvers can fail:** conflicting hard limits leave the optimization without a solution, and the old torque keeps running if nobody checks the solver status. Put tasks in the cost, keep only physics and safety limits as constraints, and fall back to a damped hold.

**See:** [MPC and Cross-Entropy Method Planning](../06_rl/model_based_rl.md#mpc-and-cross-entropy-method-planning) · [Lagrange Multipliers and KKT](../00_math/calculus_autodiff.md#lagrange-multipliers-and-kkt) · [Interactive Corrections, HG-DAgger, and Online RL Fine-Tuning](robot_learning.md#interactive-corrections-hg-dagger-and-online-rl-fine-tuning) · [Observation Conditioning, History Windows, and Real-Time Latency](policy_architectures.md#observation-conditioning-history-windows-and-real-time-latency) · [Hierarchical Dual-System Control for Fast and Slow VLAs](vla_models.md#hierarchical-dual-system-control-for-fast-and-slow-vlas) · [Gearboxes, Transmissions, and Reflected Inertia](../18_physical_foundations/actuators_embedded.md#gearboxes-transmissions-and-reflected-inertia) · **Learn more:** [PID controller](https://en.wikipedia.org/wiki/PID_controller) · [Impedance control](https://en.wikipedia.org/wiki/Impedance_control) · [VICES: variable impedance in end-effector space](https://arxiv.org/abs/1906.08880)

---

### Action Spaces, Proprioception, and State Representations

**What:** The action space says what a policy's output numbers mean: joints or end-effector, absolute or delta, position, velocity or torque, plus the gripper. Proprioception is the robot's own measured state, such as joint angles and gripper width. The same numbers cause a different motion under another controller, so the convention is part of the dataset.

**Why/When:** Converting datasets, moving a checkpoint to another robot, and choosing the outputs of a new policy. A mismatch rarely crashes; it moves the arm wrongly.

**Key eq:** $x_t$ is the measured pose at control step $t$, $c_t$ the commanded target, $R_t$ the measured rotation, and $i$ indexes a chunk predicted at step $t$:

$$
a_t^{\mathrm{abs}} = c_{t+1}, \qquad a_t^{\mathrm{step}} = c_{t+1} - c_t \ \ \text{or} \ \ c_{t+1} - x_t, \qquad a_{t,i}^{\mathrm{chunk}} = c_{t+1+i} - x_t
$$

$$
\Delta R = R_t^\top R_{t+1} \ \text{(body frame)}, \qquad \Delta R = R_{t+1} R_t^\top \ \text{(world frame)}
$$

**Example:**

```python
def run(reference, delta, steps=50, sag=0.002, track=0.7):  # height in meters of an arm under a soft controller
    x = cmd = 0.5
    for _ in range(steps):
        cmd = (x if reference == "measured" else cmd) + delta
        x += track * (cmd - sag - x)                        # covers 70% of the gap to a target that sags 2 mm
    return round(x, 3)
print(run("measured", 0.0), run("commanded", 0.0))          # 0.43 0.498
print(run("measured", 0.01), run("commanded", 0.01))        # 0.78 0.994
def wrap(deg): return (deg + 180) % 360 - 180               # shortest signed angle
print(-179 - 179, wrap(-179 - 179))                         # -358 2
offsets = [1 + i for i in range(16)]                        # cm from the chunk start, moving 1 cm per step
print(offsets[-1], sum(offsets))                            # 16 136
```

**Gotchas & Edge Cases:**

- **Delta from which state:** adding deltas to the measured pose feeds tracking error back in. In the example a zero action sinks the arm 7 cm in 50 steps, and a commanded 50 cm lift becomes 28 cm. Use the reference that the dataset used, and prefer the last command under a soft controller. Clamp how far that command may lead the measured pose, because 50 blocked steps of 1 cm press with 150 N at 300 N/m.
- **Two kinds of delta chunk:** step deltas must be summed, offsets from the chunk start must not. Summing 16 offsets that grow by 1 cm gives 136 cm instead of 16 cm.
- **Rotations do not subtract:** going from 179° to -179° is a 2° turn, not -358°. Subtracting Euler angles or quaternions creates rare huge labels that also ruin the normalization statistics. Compose rotation matrices and store whether the delta is in the body or world frame.
- **Absolute versus delta:** absolute targets cancel past error but depend on the base frame and calibration, while deltas move across setups and accumulate drift. ACT found delta joint actions worse than absolute targets, and Diffusion Policy did better with position than with velocity control.
- **The time step hides in every delta:** 1 cm per step is 5 cm/s at 5 Hz and 50 cm/s at 50 Hz. When resampling, compose the deltas inside each window. Dropping every other row halves the distance traveled.
- **Gripper conventions flip:** 0 can mean open or closed, and the value can be a width, a fraction or a binary command. Convert before normalizing and replay one known grasp. Grasp events fill few frames, so the average loss barely notices when they are wrong.
- **Off-by-one labels teach standing still:** if `action[t]` is the pose at step $t$ instead of $t + 1$, copying proprioception gives zero loss and no motion. Replay logged actions open loop on the robot and compare the paths before training.
- **Proprioception can drown the camera:** the joint state predicts the next action so well that a network may ignore the images. Randomize start poses and evaluate with the state input masked. HIL-SERL also expresses the gripper pose relative to its pose at the start of the episode, so absolute position cannot be memorized.
- **Sensors disagree about now:** a frame that is 50 ms old at 0.5 m/s is 2.5 cm off. Align by capture time instead of arrival time, and give training data the same skew that deployment has. Never store Unix time in float32, where it moves in steps of 128 s.
- **Same name, different tool frame:** "end-effector pose" can mean the flange or the fingertip. With a 10 cm tool, a 10° turn of the flange moves the fingertip 1.7 cm. Store the tool transform with the data.

**See:** [Action Chunking and Temporal Ensembling](robot_learning.md#action-chunking-and-temporal-ensembling) · [Interactive Corrections, HG-DAgger, and Online RL Fine-Tuning](robot_learning.md#interactive-corrections-hg-dagger-and-online-rl-fine-tuning) · [Diffusion Policy for Visuomotor Control](policy_architectures.md#diffusion-policy-for-visuomotor-control) · [Behavior Cloning and Covariate Shift](../06_rl/imitation_offline.md#behavior-cloning-and-covariate-shift) · [Cross-Embodiment Action Spaces and Morphology Alignment](vla_models.md#cross-embodiment-action-spaces-and-morphology-alignment) · [Data Quality, Action Normalization, and Leakage in Robot Learning](sim2real_data.md#data-quality-action-normalization-and-leakage-in-robot-learning) · **Learn more:** [VICES: comparing action spaces for contact-rich tasks](https://arxiv.org/abs/1906.08880)

---

### State Estimation, Contact Dynamics, and Safety Limits

**What:** State estimation fuses noisy sensors with a motion model to recover what no sensor reads well, such as velocity. Contact switches the dynamics abruptly: forces appear only on touch, push but never pull, and stay inside a friction cone. Safety limits act below the policy, so a bad output cannot become a dangerous motion.

**Why/When:** Grasping, insertion, walking, and every deployment of a learned policy on real hardware.

**Key eq:** Kalman filter with estimate $\hat x$, covariance $P$, dynamics $F$, sensor matrix $H$, noise covariances $Q$ and $R$, reading $y$ and gain $K$. Contact with gap $\phi$, normal force $f_n$, tangential force $f_t$, friction coefficient $\mu$. The last formula is for two fingers holding a mass $m$ that accelerates upward at $a$:

$$
\hat x^- = F \hat x, \quad P^- = F P F^\top + Q, \quad K = P^- H^\top (H P^- H^\top + R)^{-1}, \quad \hat x = \hat x^- + K (y - H \hat x^-), \quad P = (I - K H) P^-
$$

$$
0 \le \phi \perp f_n \ge 0, \qquad \Vert f_t \Vert \le \mu f_n, \qquad f_{\mathrm{grip}} \ge \frac{m (g + a)}{2 \mu}
$$

**Example:**

```python
import numpy as np
dt, noise, acc = 1e-3, 1e-4, 5.0                           # 1 kHz encoder, 0.1 mrad noise, 5 rad/s^2 unmodeled acceleration
F, H = np.array([[1, dt], [0, 1]]), np.array([[1.0, 0]])   # state is (angle, velocity), only the angle is measured
G = np.array([[dt*dt/2], [dt]]); Q = acc**2 * G @ G.T; P = np.eye(2)
for _ in range(5000):                                      # the covariance does not depend on the readings
    P = F @ P @ F.T + Q
    K = P @ H.T / (H @ P @ H.T + noise**2); P = (np.eye(2) - K @ H) @ P
print(round(2**0.5 * noise / dt, 4), round(float(P[1, 1])**0.5, 4))  # 0.1414 0.0121
def grip(m, a, mu): return round(m * (9.81 + a) / (2 * mu), 2)       # newtons per finger
print(grip(0.5, 0, 0.4), grip(0.5, 5, 0.4))                # 6.13 9.26
a = float("nan")                                           # one bad network output
print(np.clip(a, -1, 1), abs(a) > 1, not abs(a) <= 1)      # nan False True
```

**Gotchas & Edge Cases:**

- **Finite differences amplify noise:** 0.1 mrad of encoder noise at 1 kHz becomes 0.1414 rad/s of velocity noise, against 0.0121 rad/s for the filter. A first-order low-pass at 20 Hz costs about 8 ms of delay instead. Simulators return exact velocities, so a policy trained on them meets this trade-off for the first time on hardware.
- **Overconfident filters stop listening:** if $Q$ is too small, the gain shrinks toward zero and the estimate drifts from reality. Check that the normalized squared innovation averages the measurement dimension. If outlier gating rejects many readings in a row, reset the filter, because the filter may be the outlier.
- **Late measurements:** a pose that is 80 ms old at 0.5 m/s is 4 cm behind. Keep a short state history, apply the measurement at its capture time, and replay the later inputs.
- **Orientation states need care:** a Kalman update that adds to a quaternion breaks its unit norm. Estimate a small rotation error instead and multiply it back, which is the error-state filter.
- **Contact is a switch:** 1 mm of position error separates 0 N from 5 N at 5000 N/m. Smooth learned models blur the switch, and simulators soften it in different ways.
- **Grip force must cover acceleration:** a 0.5 kg object at $\mu = 0.4$ needs 6.13 N per finger at rest and 9.26 N when lifted at 5 m/s². Add margin for dust, moisture and torque about the grasp axis.
- **Friction pyramids only approximate the cone:** a four-sided pyramid inside the cone gives away up to 29% of the friction force between its edges, and one drawn around the cone allows up to 41% too much at its edges. Use the inner one for safety checks, or more sides.
- **NaN walks through clipping:** `np.clip` returns `nan`, and `abs(a) > limit` is `False`, so the stop never fires. Test `not abs(a) <= limit` or `np.isfinite` on the final command.
- **Clamp last, from the right reference:** limits belong after denormalization, ensembling, IK and filtering, in physical units. Start the rate limiter from the measured position, or the first command jumps. Count every clamp, because silent clamping hides a failing policy.
- **Watchdogs sit below the policy:** if inference crashes, a velocity command keeps running, so time out to zero velocity or a damped hold. Know what cutting power does too: arms without brakes drop, and legged robots fall.

**See:** [Physics Simulation Engines and Contact Fidelity](sim2real_data.md#physics-simulation-engines-and-contact-fidelity) · [Closed-Loop Failure Detection and Recovery](embodied_reasoning_eval.md#closed-loop-failure-detection-and-recovery) · [Continuous-Time Linear State Space Models](../13_state_space_models/ssm_foundations.md#continuous-time-linear-state-space-models) · [Bayes Theorem](../00_math/probability_stats.md#bayes-theorem) · **Learn more:** [Kalman filter](https://en.wikipedia.org/wiki/Kalman_filter) · [Contact dynamics](https://en.wikipedia.org/wiki/Contact_dynamics)
