# Rigid-Body and Continuum Physics
> Scope: Newton-Euler and Lagrangian dynamics, friction and contact models, time integration, and soft-body and fluid basics · **Related:** [18_physical_foundations/README.md](README.md) · [robot_models_urdf_mjcf.md](robot_models_urdf_mjcf.md) · [physics_based_ml.md](physics_based_ml.md) · [15_robotics_embodied/sim2real_data.md](../15_robotics_embodied/sim2real_data.md) · **Source:** Modern Robotics, Featherstone's spatial vector notes, MIT Underactuated Robotics, and MuJoCo documentation

### Newton-Euler Equations and Spatial Rigid-Body Dynamics

**What:** The Newton-Euler equations give the force and torque needed to accelerate a rigid body. Spatial notation stacks the angular and linear parts into one 6-D twist (velocity) and one 6-D wrench (torque and force), so a robot's dynamics become a recursion from link to link.

**Why/When:** Torque control, gravity compensation and articulated-body simulators all run on these equations. Use the recursive algorithms in the table for real robots, and keep hand-derived equations for systems with two or three joints.

**Key eq:** Everything is expressed in a frame fixed to the body: $\omega$ (rad/s) and $v$ (m/s) are its angular and linear velocity, $V=(\omega,v)$ is the twist and $F=(\tau,f)$ the wrench. $I_c$ is the inertia about the center of mass (CoM), $m$ the mass, and $c$ the vector from the frame origin to the CoM, with cross-product matrix $[c]$. The first line needs the origin at the CoM; the second, with the $6\times6$ spatial inertia $G$, works for any origin.

```math
\begin{aligned}
\tau &= I_c\dot\omega + \omega\times(I_c\omega), \qquad f = m(\dot v + \omega\times v) \\
F &= G\dot V - \mathrm{ad}_V^\top G V, \qquad
G = \begin{bmatrix} I_c + m[c]^\top[c] & m[c] \\ m[c]^\top & m I_3 \end{bmatrix}, \qquad
\mathrm{ad}_V = \begin{bmatrix} [\omega] & 0 \\ [v] & [\omega] \end{bmatrix}
\end{aligned}
```

| Algorithm | Computes | Cost for a chain of $n$ joints |
|---|---|---|
| RNEA (recursive Newton-Euler): velocities outward, forces inward | Inverse dynamics: torques from $q$, $\dot q$, $\ddot q$ | $O(n)$ |
| CRBA (composite rigid body) | Mass matrix $M(q)$ | $O(n^2)$ to build, $O(n^3)$ to factorize and solve for $\ddot q$ |
| ABA (articulated body) | Forward dynamics: $\ddot q$ from torques | $O(n)$ |

**Example:**

```python
import numpy as np
I, h = np.array([2e-3, 3e-3, 4e-3]), 1e-3              # principal inertias (kg m^2), step (s)
def lowest_spin(gyro):                                 # gyro=1 keeps w x (I w), 0 drops it
    w, low = np.array([0.01, 10.0, 0.0]), 10.0         # rad/s; spin about the middle axis
    acc = lambda w: -gyro * np.cross(w, I * w) / I     # torque-free Euler equation, body frame
    for _ in range(5000):
        k1 = acc(w); k2 = acc(w + h/2*k1); k3 = acc(w + h/2*k2); k4 = acc(w + h*k3)
        w = w + h/6 * (k1 + 2*k2 + 2*k3 + k4)
        low = min(low, w[1])
    return round(float(low), 1)
print(lowest_spin(1), lowest_spin(0))                  # -10.0 10.0
```

**Gotchas & Edge Cases:**

- **Gyroscopic term dropped:** $\omega\times(I_c\omega)$ is zero for a spin exactly about a principal axis, so simple tests miss it. In the example a slightly disturbed spin about the middle axis flips over with the term and never flips without it. It matters for flywheels, propellers and thrown objects.
- **Gyroscopic term integrated explicitly:** Explicit Euler makes this term add energy. Tumbling at about 100 rad/s with 1 ms steps, the example's body roughly doubled its energy in 1 s for most spin directions, while RK4 and implicit midpoint kept it. Use one of those.
- **Twist order mixed up:** Modern Robotics and Featherstone's `spatial_v2` store $(\omega,v)$, while Pinocchio stores $(v,\omega)$. Both have length 6, so nothing fails loudly. Reorder twists, wrenches and both axes of $G$ together, then check that $F^\top V$ still gives the mechanical power in watts.
- **Spatial acceleration taken as point acceleration:** The linear half of $\dot V$ leaves out $\omega\times v$. A 2 kg body circling at 3 m/s and 4 rad/s has $\dot v=0$ in its own frame, yet it needs 24 N. Add the term before comparing with an accelerometer, which also senses gravity.
- **CoM formula used at a joint frame:** The first line is wrong when the frame origin is away from the CoM, because $m[c]$ couples force to rotation. Use the full $G$ for link frames.
- **Gravity counted twice:** RNEA usually includes gravity by accelerating the base upward at 9.81 m/s². The link accelerations it returns contain that offset. Do not also apply a weight at each CoM.
- **Wrench with the wrong sign:** Modern Robotics defines its tip wrench as what the robot applies to the environment, while many simulators expect the wrench applied to the body. The wrong sign doubles a payload error instead of cancelling it.
- **Mass matrix columns polluted:** $M$ can be built from $n$ RNEA calls with one unit acceleration each, but only with $\dot q=0$ and gravity off. Otherwise every column also contains the velocity and gravity torque. One extra call with $\ddot q=0$ returns that torque alone.
- **Choosing by big-O alone:** ABA wins on long chains, but at 6 or 7 joints the constant factors matter. CRBA also hands you $M$, which whole-body controllers need anyway. Time both on your robot.

**See:** [Lagrangian Mechanics and the Manipulator Equation](rigid_body_physics.md#lagrangian-mechanics-and-the-manipulator-equation) · [Mass, Center of Mass, and Inertia Tensors in Robot Models](robot_models_urdf_mjcf.md#mass-center-of-mass-and-inertia-tensors-in-robot-models) · [Coordinate Frames, SE3 Transforms, and Rotations](../15_robotics_embodied/robotics_basics.md#coordinate-frames-se3-transforms-and-rotations) · [Forward and Inverse Kinematics and Jacobians](../15_robotics_embodied/robotics_basics.md#forward-and-inverse-kinematics-and-jacobians) · **Learn more:** [Modern Robotics 8.3 (RNEA)](https://modernrobotics.northwestern.edu/nu-gm-book-resource/8-3-newton-euler-inverse-dynamics/) · [Modern Robotics 8.5 (forward dynamics)](https://modernrobotics.northwestern.edu/nu-gm-book-resource/8-5-forward-dynamics-of-open-chains/) · [Featherstone's spatial_v2](https://royfeatherstone.org/spatial/v2/index.html) · [Pinocchio dynamics algorithms](https://gepettoweb.laas.fr/doc/stack-of-tasks/pinocchio/master/doxygen-html/md_doc_a-features_g-dynamic.html) · [Newton-Euler equations](https://en.wikipedia.org/wiki/Newton%E2%80%93Euler_equations)

---

### Lagrangian Mechanics and the Manipulator Equation

**What:** Lagrangian mechanics derives motion from energy: write $L=T-V$, kinetic minus potential energy, in any independent coordinates $q$ and differentiate. For a robot the result is the manipulator equation, which balances inertia, Coriolis and gravity terms against motor torque and contact force.

**Why/When:** Use it to derive small models by hand, to prove that a controller is stable, and as the structure inside learned dynamics models. For many joints, compute the same terms numerically with RNEA and CRBA from the previous card.

**Key eq:** $q$ holds the joint coordinates (rad or m), $\tau$ the actuator torques or forces, $J$ the contact Jacobian and $f$ the force the environment applies to the robot. The first line is the Euler-Lagrange equation and the manipulator equation that follows from it, where $M(q)$ is symmetric positive definite and $g=\partial V/\partial q$ is gravity. The second line builds $C$ from Christoffel symbols, which makes $\dot M-2C$ skew-symmetric.

```math
\begin{aligned}
&\frac{d}{dt}\frac{\partial L}{\partial \dot q} - \frac{\partial L}{\partial q} = \tau + J^\top f
\quad\Longrightarrow\quad
M(q)\ddot q + C(q,\dot q)\dot q + g(q) = \tau + J^\top f \\
&C_{ij} = \frac{1}{2}\sum_k \left( \frac{\partial M_{ij}}{\partial q_k} + \frac{\partial M_{ik}}{\partial q_j} - \frac{\partial M_{jk}}{\partial q_i} \right)\dot q_k,
\qquad x^\top(\dot M - 2C)x = 0 \text{ for every } x
\end{aligned}
```

**Example:**

```python
import torch
def mass(q):                                           # 2-link planar arm, kg m^2
    c = 0.5 * torch.cos(q[1])
    return torch.stack([1.6 + 2*c, 0.4 + c, 0.4 + c, 0.4 + 0*c]).reshape(2, 2)
q, v = torch.tensor([[0.3, 1.1], [1.0, -2.0]]).double()     # rad, rad/s
D = torch.func.jacfwd(mass)(q)                         # D[i,j,k] = dM_ij / dq_k
Mdot, grad = D @ v, torch.einsum("jki,k->ij", D, v)
C1 = 0.5 * (Mdot + torch.einsum("ikj,k->ij", D, v) - grad)  # Christoffel symbols
C2 = Mdot - 0.5 * grad                                 # another matrix with the same C v
def skew_error(C): return round(float(((Mdot - 2*C) + (Mdot - 2*C).T).abs().max()), 2)
print(torch.allclose(C1 @ v, C2 @ v))                  # True
print(skew_error(C1), skew_error(C2))                  # 0.0 3.56
```

**Gotchas & Edge Cases:**

- **Coriolis matrix treated as unique:** Many matrices give the same $C\dot q$. In the example both match, but only the Christoffel version makes $\dot M-2C$ skew-symmetric. Passivity and adaptive-control proofs need that version; a simulator needs only the product.
- **Building Christoffel symbols to simulate:** There are $n^3$ of them, while one RNEA call with $\ddot q=0$ returns $C\dot q+g$ in $O(n)$. Build $C$ itself only when a control law uses it.
- **Gravity and bias signs differ:** Here $g(q)$ is on the left. Underactuated Robotics puts $\tau_g(q)=-g(q)$ on the right, and MuJoCo's `qfrc_bias` combines Coriolis, centrifugal and gravity forces. Check with the arm at rest: the holding torque must equal $g(q)$.
- **Mass matrix frozen at one pose:** In the example the shoulder inertia falls from 2.6 kg·m² with the arm straight to 0.6 kg·m² when folded. A fixed proportional gain then changes the loop's natural frequency by a factor of 2.1. Recompute $M(q)$ or schedule the gain.
- **Velocity is not always the derivative of $q$:** A floating base with a quaternion has 7 position numbers but 6 velocities, so $\dot q=N(q)v$ and $M$ is sized by $v$. With Euler angles the shapes match and the same mistake is silent.
- **Singular mass matrix:** Positive definiteness needs independent coordinates and some inertia moved by every joint. A joint with only massless links after it, or a duplicated coordinate, makes $M$ singular, and accelerations blow up. Model the real rotor inertia or remove the coordinate.
- **Contact force in the wrong frame:** $J$ and $f$ must refer to the same point and the same axes. With $f$ in world axes and $J$ in body axes the shapes still match, but the torques are wrong.
- **Friction pushed into the energy:** Damping and dry friction have no potential, so they belong on the right as generalized forces. A fitted $L$ that ignores them bends $M$ and $g$ to explain the lost energy.
- **Rolling constraint substituted too early:** Putting $x=r\theta$ into $L$ is safe for a cylinder rolling straight. A no-slip condition that limits only velocities (nonholonomic) can give wrong equations when substituted before differentiating, as for a spinning ball or a wheeled base with its CoM off the axle. Keep the full coordinates and add $J_c^\top\lambda$ on the right, where the multipliers $\lambda$ enforce $J_c\dot q=0$.

**See:** [Newton-Euler Equations and Spatial Rigid-Body Dynamics](rigid_body_physics.md#newton-euler-equations-and-spatial-rigid-body-dynamics) · [Hamiltonian, Lagrangian, and Structure-Preserving Networks](physics_based_ml.md#hamiltonian-lagrangian-and-structure-preserving-networks) · [Control Loops, PID, Impedance, and Whole-Body Control](../15_robotics_embodied/robotics_basics.md#control-loops-pid-impedance-and-whole-body-control) · [Gearboxes, Transmissions, and Reflected Inertia](actuators_embedded.md#gearboxes-transmissions-and-reflected-inertia) · [Lagrange Multipliers and KKT](../00_math/calculus_autodiff.md#lagrange-multipliers-and-kkt) · **Learn more:** [Modern Robotics 8.1 (Lagrangian dynamics)](https://modernrobotics.northwestern.edu/nu-gm-book-resource/8-1-lagrangian-formulation-of-dynamics-part-2-of-2/) · [Underactuated Robotics, multi-body dynamics](https://underactuated.mit.edu/multibody.html) · [Lagrangian mechanics](https://en.wikipedia.org/wiki/Lagrangian_mechanics) · [Euler-Lagrange equation](https://en.wikipedia.org/wiki/Euler%E2%80%93Lagrange_equation)

---

### Friction, Restitution, and Complementarity Contact Models

**What:** Rigid contact follows either-or rules: two bodies touch and push, or they separate and exert no force. Coulomb friction caps the sliding force at $\mu$ times the normal force, and a restitution coefficient sets how much approach speed returns after impact.

**Why/When:** These rules decide whether a grasp holds, a foot slips or a stack stands, and they turn each simulation step into a complementarity or optimization problem. MuJoCo's soft-contact alternative is in [Physics Simulation Engines and Contact Fidelity](../15_robotics_embodied/sim2real_data.md#physics-simulation-engines-and-contact-fidelity).

**Key eq:** $\phi$ is the gap (m), $f_n$ and $f_t$ the normal and friction force (N), $v_n$ and $v_t$ the normal and slip velocity; superscripts minus and plus mean before and after impact. The first line is Signorini's condition, maximum dissipation (friction removes as much energy as the cone allows) and Newton's restitution with coefficient $e$. Stacking contacts with $A=JM^{-1}J^\top$, from the contact Jacobian $J$ and mass matrix $M$, and free velocity $b$ gives a linear complementarity problem (LCP) in the impulses $z$; friction fits it once the cone becomes a pyramid. In the table, $\mu_s$ and $\mu_k$ are the static and kinetic coefficients, $v_s$ and $v_0$ are speed scales, and $k_v$ is the viscous coefficient.

```math
\begin{aligned}
&0 \le \phi \perp f_n \ge 0, \qquad
f_t \in \arg\min_{\lVert f \rVert \le \mu f_n} f^\top v_t, \qquad
v_n^+ = -e v_n^- \\
&0 \le z \perp Az + b \ge 0
\end{aligned}
```

| Friction law | Force at slip speed $s$ | Captures |
|---|---|---|
| Coulomb | $\mu_k f_n$ when sliding; whatever holds, up to $\mu_s f_n$, when stuck | Stick and slide |
| Stribeck | $(\mu_k+(\mu_s-\mu_k)\exp(-(s/v_s)^2))f_n+k_v s$ | The dip between static and viscous friction that causes stick-slip |
| Smoothed | $\mu f_n\tanh(s/v_0)$ | Usable gradients, but no true sticking |

**Example:**

```python
import numpy as np
def floor_share(m_low, m_top, sweeps=10, g=9.81, h=0.002):   # kg, kg, count, m/s^2, s
    a, c = 1/m_low, 1/m_top
    A = np.array([[a, -a], [-a, a + c]])               # contact-space inverse inertia, 1/kg
    b, z = np.array([-g*h, 0.0]), np.zeros(2)          # free velocities (m/s), impulses (N s)
    for _ in range(sweeps):
        for i in range(2):                             # projected Gauss-Seidel on the LCP
            z[i] = max(0.0, z[i] - (A[i] @ z + b[i]) / A[i, i])
    return round(z[0] / ((m_low + m_top) * g * h), 2)  # share of the total weight carried
print(floor_share(1, 1), floor_share(100, 1), floor_share(1, 100)) # 1.0 1.0 0.09
```

**Gotchas & Edge Cases:**

- **Painlevé paradox:** With enough friction, a sliding rigid rod can need a normal force that does not exist or is not unique. A uniform rod needs $\mu\ge4/3$, first reached at about 63° from the floor; other mechanisms reach it at ordinary friction. Solve for impulses over a step, which stay finite, instead of forces.
- **Newton vs Poisson restitution:** Newton's $e$ compares speeds, Poisson's compares the impulses of rebound and compression. They agree without friction, but in an off-center frictional impact Newton's rule can add energy when slip stops or reverses. Either way, $e$ belongs to a pair of objects and an impact speed, not to one material.
- **Infinite bounces in finite time:** With $e=0.8$, a ball dropped from 1 m bounces infinitely often and is at rest after 4.1 s. An event-driven simulator stalls there. Set $e=0$ below a small impact speed.
- **Stribeck dip ignored:** Friction that falls from 20 N to 15 N with $v_s=0.01$ m/s acts like negative damping of up to 430 N·s/m. Position loops then stick, jump and hunt around the target. Measure friction at very low speed and put the dip in the simulator.
- **Smoothed friction creeps:** A 1 kg block on a 10° slope with $\mu=0.5$ should rest: holding it takes 1.7 N and 4.8 N is available. With the smoothed law and $v_0=0.01$ m/s it slides at 3.7 mm/s. Shrink $v_0$ for grasps and long holds.
- **Convex relaxation lifts sliding objects:** Some convex solvers relax maximum dissipation, so a sliding contact hovers with a gap of about $h\mu s$. A 2 ms step, $\mu=0.5$ and 1 m/s give 1 mm. Check sliding height before trusting first-touch timing.
- **Heavy on light stalls the solver:** Each Gauss-Seidel sweep in the example leaves a fraction $m_{\mathrm{top}}/(m_{\mathrm{low}}+m_{\mathrm{top}})$ of the error. After 10 sweeps a 100 kg block on a 1 kg block has only 9% of the floor force it needs, so the stack sinks. Use a direct or Newton solver, or more substeps.
- **Contact forces are not unique:** A rigid table can split its weight over four legs in many ways with the same motion, and the solver picks one. Do not train on per-contact forces before checking that the contact geometry determines them.
- **Joint multipliers clamped like contacts:** Joints add equality rows, which makes the problem a mixed LCP (MLCP). Their multipliers can take either sign. Clamping them at zero, as for contacts, lets joints pull apart.

**See:** [State Estimation, Contact Dynamics, and Safety Limits](../15_robotics_embodied/robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) · [Lagrange Multipliers and KKT](../00_math/calculus_autodiff.md#lagrange-multipliers-and-kkt) · [Visual Meshes, Convex Decomposition, and Collision Primitives](robot_models_urdf_mjcf.md#visual-meshes-convex-decomposition-and-collision-primitives) · [Differentiable Physics Engines and Analytical Gradients](physics_based_ml.md#differentiable-physics-engines-and-analytical-gradients) · **Learn more:** [Underactuated Robotics, multi-body dynamics](https://underactuated.mit.edu/multibody.html) · [MuJoCo computation](https://mujoco.readthedocs.io/en/stable/computation/index.html) · [Modern Robotics 12.2.1 (friction)](https://modernrobotics.northwestern.edu/nu-gm-book-resource/12-2-1-friction/) · [Linear complementarity problem](https://en.wikipedia.org/wiki/Linear_complementarity_problem) · [Painlevé paradox](https://en.wikipedia.org/wiki/Painlev%C3%A9_paradox) · [Coefficient of restitution](https://en.wikipedia.org/wiki/Coefficient_of_restitution) · [Stribeck curve](https://en.wikipedia.org/wiki/Stribeck_curve)

---

### ODE Integrators, Symplectic Methods, and Stiff Systems

**What:** An integrator turns forces into motion by stepping time in increments of $h$. Symplectic methods keep the energy error bounded over long runs, high-order methods such as fourth-order Runge-Kutta (RK4) are more accurate per step, and implicit methods such as backward Euler stay stable on stiff systems, where fast modes force explicit steps to be tiny.

**Why/When:** Use a symplectic method for long conservative rollouts, RK4 for short smooth ones, and an implicit method for stiff springs, strong damping or diffusion. The step also sets simulator speed, so choose it from the fastest mode you must resolve.

**Key eq:** $x$ and $v$ are position and velocity, $a(x)$ the acceleration and $h$ the step (s); explicit Euler would move $x$ with the old $v_n$ instead. On the test equation $\dot y=\lambda y$ a method multiplies $y$ by $R(h\lambda)$ each step, and A-stable means $\lvert R\rvert\le1$ whenever $\mathrm{Re}(\lambda)\le0$. The last is the Courant-Friedrichs-Lewy (CFL) condition: a signal of speed $u$ may cross at most about one cell $\Delta x$ per step.

```math
\begin{aligned}
&\text{symplectic Euler: } v_{n+1} = v_n + h a(x_n), \qquad x_{n+1} = x_n + h v_{n+1} \\
&y_{n+1} = R(h\lambda) y_n, \qquad \lvert R(h\lambda) \rvert \le 1 \text{ to be stable}, \qquad \frac{u h}{\Delta x} \le C_{\max} \approx 1
\end{aligned}
```

| Method | Order, forces per step | $R(z)$ with $z=h\lambda$, or update | Undamped oscillator at $\omega$: stable if | Its energy |
|---|---|---|---|---|
| Explicit Euler | 1, 1 | $1+z$ | Never | Times $1+(h\omega)^2$ per step |
| Symplectic (semi-implicit) Euler | 1, 1 | New $v$ moves $x$ | $h\omega\lt2$ | Bounded error |
| Velocity Verlet | 2, 1 | Half kick, drift, half kick | $h\omega\lt2$ | Bounded, smaller error |
| RK4 | 4, 4 | $1+z+z^2/2+z^3/6+z^4/24$ | $h\omega\le2\sqrt{2}\approx2.83$ | Slowly lost |
| Backward (implicit) Euler | 1, implicit solve | $1/(1-z)$ | Always (A-stable) | Divided by $1+(h\omega)^2$ per step |
| Implicit midpoint | 2, implicit solve | $(1+z/2)/(1-z/2)$ | Always (A-stable) | Kept for linear forces |

**Example:**

```python
import numpy as np
def energy_range(h, method, w=10.0, steps=10_000):     # s, name, rad/s; min and max of E/E0
    Z = h * np.array([[0, 1], [-w*w, 0]])              # state (x, v); one step is y -> S y
    kick, drift = np.array([[1, 0], [-h*w*w/2, 1]]), np.array([[1, h], [0, 1]])
    S = {"verlet": kick @ drift @ kick, "rk4": np.eye(2) + Z + Z@Z/2 + Z@Z@Z/6 + Z@Z@Z@Z/24}[method]
    y, E = np.array([1.0, 0.0]), [1.0]
    for _ in range(steps):
        y = S @ y
        E.append(y[0]**2 + (y[1]/w)**2)
    return f"{min(E):.4f}-{max(E):.4f}"
print(energy_range(0.01, "verlet"), energy_range(0.05, "verlet")) # 0.9975-1.0000 0.9375-1.0000
print(energy_range(0.01, "rk4"), energy_range(0.05, "rk4"))       # 0.9999-1.0000 0.1221-1.0000
```

**Gotchas & Edge Cases:**

- **Explicit Euler gains energy at any step:** An undamped spring's energy grows by $1+(h\omega)^2$ per step, so $h\omega=0.1$ gives 2.7 times the energy after 100 steps. Updating $v$ first and moving $x$ with the new $v$ costs the same and fixes it.
- **High order read as energy-safe:** In the example, RK4 keeps 0.9999 of the energy at $h\omega=0.1$, better than Verlet. At $h\omega=0.5$ it keeps only 0.1221, while Verlet never drops below 0.9375. RK4 wins only while the step resolves the motion, and it needs four force evaluations.
- **Step size chosen from the state:** The bounded energy error assumes a fixed step. On a test orbit, setting $h$ from the current distance turned a constant error into a steady drift. Use fixed steps or a time-reversible step rule.
- **Stable mistaken for accurate:** Backward Euler never blows up on a spring, but at $h\omega=0.5$ it removes half the energy in about 3 steps. Cables and bouncing feet then look well damped when they are not. Shrink $h$ until the damping stops changing.
- **A-stable is not enough for very stiff modes:** The trapezoid rule and implicit midpoint give $R\to-1$ as $h\lambda\to-\infty$, so fast modes flip sign each step instead of dying out. Backward Euler is L-stable, with $R\to0$. Dahlquist's barrier limits A-stable linear multistep methods to order 2.
- **Stiffness ratio taken as the definition:** The ratio of largest to smallest $\lvert\mathrm{Re}(\lambda_i)\rvert$ is only a warning sign. One mode with $\lambda=-1000$ per second limits explicit Euler to 2 ms steps, even after it has decayed. Compare that limit with the step accuracy needs.
- **Grid refined without shrinking the step:** Explicit advection needs $h$ proportional to $\Delta x$, and explicit diffusion needs $h\le\Delta x^2/(2dD)$ in $d$ dimensions with diffusivity $D$. In 3-D, halving $\Delta x$ then costs 16 and 32 times more.
- **Contact starts inside a step:** RK4's four stages straddle the event. In a test it fell from order 4 to about 2 when a spring contact began, and to about 1 when the force jumped. Locate the event, or use a low-order method with a small step.
- **Quaternion leaves the unit sphere:** Adding $h\dot q$ grows the norm by 1.3% in 1 s at 10 rad/s with 1 ms steps, which also distorts the rotation. Use the exponential map, or renormalize every step.

**See:** [Physics Simulation Engines and Contact Fidelity](../15_robotics_embodied/sim2real_data.md#physics-simulation-engines-and-contact-fidelity) · [Discretization with Zero-Order Hold and Bilinear Transform](../13_state_space_models/ssm_foundations.md#discretization-with-zero-order-hold-and-bilinear-transform) · [Compounding Model Error and Short-Horizon Rollouts](../06_rl/model_based_rl.md#compounding-model-error-and-short-horizon-rollouts) · [Continuum, Soft-Body, and Fluid Physics Basics](rigid_body_physics.md#continuum-soft-body-and-fluid-physics-basics) · [Hamiltonian, Lagrangian, and Structure-Preserving Networks](physics_based_ml.md#hamiltonian-lagrangian-and-structure-preserving-networks) · **Learn more:** [Semi-implicit Euler](https://en.wikipedia.org/wiki/Semi-implicit_Euler_method) · [Verlet integration](https://en.wikipedia.org/wiki/Verlet_integration) · [Runge-Kutta methods](https://en.wikipedia.org/wiki/Runge%E2%80%93Kutta_methods) · [Backward Euler](https://en.wikipedia.org/wiki/Backward_Euler_method) · [Stiff equation](https://en.wikipedia.org/wiki/Stiff_equation) · [CFL condition](https://en.wikipedia.org/wiki/Courant%E2%80%93Friedrichs%E2%80%93Lewy_condition) · [MuJoCo integrators](https://mujoco.readthedocs.io/en/stable/computation/index.html)

---

### Continuum, Soft-Body, and Fluid Physics Basics

**What:** Continuum mechanics treats matter as fields instead of rigid parts. A deformation map gives strain, a material law turns strain into stress, and differences in stress drive the motion. Elastic solids resist deformation itself, while viscous fluids resist the rate of deformation.

**Why/When:** Use it for cloth, soft grippers, food, cables, granular media, drag and cooling flow. Check first whether a rigid model with a few springs answers the question, because continuum solvers cost far more per simulated second.

**Key eq:** $F=\partial x/\partial X$ maps the rest shape to the deformed shape, and $J=\det F$ is the volume ratio. Young's modulus $E$ (Pa) and Poisson ratio $\nu$ give the shear modulus $G=E/(2(1+\nu))$ and Lamé constant $\lambda_L=E\nu/((1+\nu)(1-2\nu))$. The first line is the Cauchy stress of a neo-Hookean (hyperelastic) solid and its limit for small strain $\varepsilon$, the symmetric part of $F-I$. The second is incompressible Navier-Stokes for velocity $w$, with pressure $p$, density $\rho$, viscosity $\mu_f$ (Pa·s) and body force $b$ per unit mass. The Reynolds number $\mathrm{Re}$ compares inertia with viscosity at a typical speed $U$ and length $L$.

```math
\begin{aligned}
\sigma &= \frac{G}{J}(FF^\top - I) + \frac{\lambda_L \ln J}{J} I \approx 2G\varepsilon + \lambda_L \mathrm{tr}(\varepsilon) I \\
\rho(\partial_t w + w\cdot\nabla w) &= -\nabla p + \mu_f \nabla^2 w + \rho b, \qquad \nabla\cdot w = 0, \qquad \mathrm{Re} = \frac{\rho U L}{\mu_f}
\end{aligned}
```

| Method | State is stored on | Stiffness comes from | Strong at | Weak at |
|---|---|---|---|---|
| FEM (finite element method) | A mesh that moves with the material | Real moduli | Accurate stress | Tangled elements in flow or fracture |
| MPM (material point method) | Particles, plus a scratch grid every step | Real moduli | Snow, sand, dough, splitting and merging | Contact and fracture at grid scale |
| XPBD (extended position-based dynamics) | Particles joined by constraints | Compliance (inverse stiffness) | Fast, stable cloth, ropes and soft bodies | Accurate stress |

**Example:**

```python
import numpy as np
E, nu = 100e3, 0.45                                    # Pa, Poisson ratio: soft rubber
G, lam, I = E/(2*(1 + nu)), E*nu/((1 + nu)*(1 - 2*nu)), np.eye(3)
def peak_stress(F):                                    # largest component, kPa
    eps, J = (F + F.T)/2 - I, np.linalg.det(F)
    linear = 2*G*eps + lam*np.trace(eps)*I             # small-strain model
    neo = (G*(F @ F.T - I) + lam*np.log(J)*I) / J      # neo-Hookean Cauchy stress
    return [round(float(abs(s).max()) / 1e3, 1) for s in (linear, neo)]
c, s = np.cos(np.pi/6), np.sin(np.pi/6)
stretch_1pct, turn_30deg = np.diag([1.01, 1, 1]), np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
print(peak_stress(stretch_1pct), peak_stress(turn_30deg)) # [3.8, 3.7] [92.4, 0.0]
```

**Gotchas & Edge Cases:**

- **Small strain under large rotation:** In the example a pure 30° turn stretches nothing, yet the linear model reports 92.4 kPa and the neo-Hookean one reports none. A real 1% stretch gives only 3.8 kPa. Use a hyperelastic or corotational model once parts rotate.
- **Stress measures mixed up:** Cauchy stress divides force by the deformed area, nominal (first Piola) stress by the original area. A rubber strip pulled to twice its length at constant volume has half the cross-section, so its Cauchy stress is double the nominal value a test machine reports.
- **Locking near incompressibility:** The ratio $\lambda_L/G$ is 9 at $\nu=0.45$ and 499 at $\nu=0.499$. Linear tetrahedra then become far too stiff in bending. Use mixed or quadratic elements, and never enter exactly 0.5.
- **Inverted elements:** $\ln J$ is undefined once $J\le0$, so one flipped element turns the run into NaN. Limit the step, or use an energy that stays finite under inversion.
- **Stiffness that depends on the solver:** In plain position-based dynamics (PBD), stiffness changes with iteration count and step size. XPBD divides compliance (m/N) by $h^2$ to remove that, but only a converged solve delivers it. In the Newton 1.9 engine, `SolverXPBD` defaults to 2 iterations, so check the stretch under a known load.
- **MPM contact at grid scale:** Bodies interact through the grid, so they collide or stick within a cell or two before they touch. A strip can also break once its particles spread over more than a cell. Refine the grid before believing a fracture.
- **Step limited by the speed of sound:** Explicit solvers obey a CFL limit: $h$ below about $\Delta x/c$ with $c=\sqrt{(\lambda_L+2G)/\rho}$. On 5 mm elements, the example's rubber at 1000 kg/m³ allows 0.26 ms, and aluminum allows 0.8 µs. Use implicit solvers for stiff parts.
- **Numerical viscosity hides the real Reynolds number:** First-order upwinding adds a kinematic viscosity near $U\Delta x/2$. At 1 m/s on a 1 cm grid that is about 330 times the viscosity of air, so the flow looks smooth for the wrong reason. Refine until the drag stops changing.
- **Pressure is a constraint force:** In incompressible flow $p$ has no evolution equation. It is whatever keeps $\nabla\cdot w=0$, found with a Poisson solve. Stopping that solve early makes liquid slowly gain or lose volume, so track the total.

**See:** [ODE Integrators, Symplectic Methods, and Stiff Systems](rigid_body_physics.md#ode-integrators-symplectic-methods-and-stiff-systems) · [Physics-Informed Neural Networks and PDE Residuals](physics_based_ml.md#physics-informed-neural-networks-and-pde-residuals) · [Neural Operators, FNO, and MeshGraphNets](physics_based_ml.md#neural-operators-fno-and-meshgraphnets) · [Structural Sizing, Beams, Buckling, and Fatigue](cad_mechanical_design.md#structural-sizing-beams-buckling-and-fatigue) · [3D-Consistent and Physics-Grounded Generative Simulators](../17_frontier/world_models.md#3d-consistent-and-physics-grounded-generative-simulators) · **Learn more:** [Continuum mechanics](https://en.wikipedia.org/wiki/Continuum_mechanics) · [Neo-Hookean solid](https://en.wikipedia.org/wiki/Neo-Hookean_solid) · [Finite element method](https://en.wikipedia.org/wiki/Finite_element_method) · [Material point method](https://en.wikipedia.org/wiki/Material_point_method) · [XPBD stiffness notes](https://blog.mmacklin.com/2016/10/12/xpbd-slides-and-stiffness/) · [Newton SolverXPBD](https://newton-physics.github.io/newton/stable/api/_generated/newton.solvers.SolverXPBD.html) · [Ten Minute Physics](https://matthias-research.github.io/pages/tenMinutePhysics/index.html) · [Navier-Stokes equations](https://en.wikipedia.org/wiki/Navier%E2%80%93Stokes_equations) · [Reynolds number](https://en.wikipedia.org/wiki/Reynolds_number)
