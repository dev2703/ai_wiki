# Physics-Based Machine Learning
> Scope: differentiable simulators, physics-informed networks, neural operators, energy-preserving models, and equivariant networks · **Related:** [18_physical_foundations/README.md](README.md) · [rigid_body_physics.md](rigid_body_physics.md) · [15_robotics_embodied/policy_architectures.md](../15_robotics_embodied/policy_architectures.md) · [16_world_models/latent_world_models.md](../16_world_models/latent_world_models.md) · **Source:** PINN, FNO, DeepONet, MeshGraphNets, HNN, LNN, DeLaN, EGNN, e3nn, and DiffTaichi papers, plus MJX and Warp documentation

### Differentiable Physics Engines and Analytical Gradients

**What:** A differentiable simulator returns the gradient of a rollout's loss with respect to controls, initial state or physical parameters. It applies the chain rule through every time step, using automatic differentiation or hand-written adjoint code.

**Why/When:** Use it for system identification, trajectory optimization and short-horizon policy learning on smooth dynamics, where one gradient carries as much information as many sampled rollouts. Near contact switches or over long horizons, compare it with a sampled gradient first.

**Key eq:** One simulator step is $x_{k+1}=\Phi(x_k,\theta)$, $\ell_k$ is the loss at step $k$ and $L=\sum_k\ell_k$. The adjoint $a_k=\partial L/\partial x_k$ is computed backward from the last step. The second line is the zeroth-order alternative: it perturbs $\theta$ with noise $w$ and needs only loss values.

```math
\begin{aligned}
a_k &= \Big(\frac{\partial \Phi}{\partial x_k}\Big)^\top a_{k+1} + \frac{\partial \ell_k}{\partial x_k}, \qquad
\frac{dL}{d\theta} = \sum_k \Big(\frac{\partial \Phi}{\partial \theta}\Big)^\top a_{k+1} \\
\nabla_\theta \mathbb{E}_w[L(\theta+w)] &= \frac{1}{\sigma^2}\mathbb{E}_w\big[(L(\theta+w)-L(\theta))w\big], \qquad w\sim\mathcal{N}(0,\sigma^2 I)
\end{aligned}
```

| Engine | Where gradients come from | Limit to know, as of 2026-12 |
|---|---|---|
| DiffTaichi | Reverse-mode code generated for the simulator you write | Impact times and checkpointing are your job |
| Brax | JAX autodiff | No longer maintained. Its README names MuJoCo Warp as successor to both Brax and MJX-JAX, but MuJoCo Warp has no autodiff, so MJX-JAX is still the route to gradients for MuJoCo models |
| MJX (MuJoCo XLA) | JAX autodiff, in MJX-JAX only | Reverse mode through `mjx.step` needs `opt.iterations == 1`; MJX-Warp has no autodiff |
| Warp | `wp.Tape` records kernels for reverse mode | Overwriting an array breaks its gradient |

**Example:**

```python
import torch
def drop(toi, v=-1.0, h=0.01, steps=100):              # flag, m/s, s; 1 s of flight, no gravity
    y = y0 = torch.tensor(0.503, requires_grad=True)   # m; the exact end height is 1 - y0
    for _ in range(steps):
        left = h                                       # time left in this step, s
        if y + h * v < 0:                              # the ball would cross the floor
            hit = -y / v if toi else 0.0               # time of impact, s
            y, v, left = y + hit * v, -v, h - hit      # move to the floor, bounce elastically
        y = y + left * v
    y.backward()
    return round(y.item(), 3), y0.grad.item()
print(drop(toi=False), drop(toi=True))                 # (0.503, 1.0) (0.497, -1.0)
```

**Gotchas & Edge Cases:**

- **Missing time of impact:** Flipping the velocity at a step boundary gives a gradient of $+1$ in the example, where the true value is $-1$. A smaller step does not help. Splitting the step at the impact fixes the sign and moves the end height by only 6 mm.
- **Finite differences confirm the wrong gradient:** On the same naive simulator, perturbing the start by 1 mm or less also returns $+1$, because the bounce stays in the same step. Perturbing by 1 cm, the distance moved per step, returns $-1$. Try several perturbation sizes.
- **Plateaus with zero gradient:** A ball that misses its target, or a hand that never touches, gives exactly zero gradient. Start from rollouts that make contact, use several starts, or add a distance term to the loss.
- **Bias at discontinuities:** Averaging per-sample gradients misses every jump. For a step function the average is always 0 with zero variance, so more samples never reveal the error. The zeroth-order estimate has no such bias, but it is noisier.
- **Contact smoothing trades one error for another:** Soft contact gives usable gradients but adds force at a distance. Stiff contact brings back rare, huge gradients. Start soft, stiffen gradually, and test the result in the unsmoothed simulator.
- **Long horizons explode:** For a frictionless double pendulum with 1 kg masses on 1 m rods, released from rest with both links at 2 rad, the gradient of the upper link's final angle with respect to its starting angle was 0.9 after 2 s and about $-1600$ after 10 s. Use truncated backpropagation through time (BPTT) with a learned value function at the cut.
- **Reverse mode stores every state:** Memory grows with the number of steps $n$. Keeping about $\sqrt{n}$ checkpoints costs roughly one extra forward pass. For a few parameters, forward mode needs no tape at all. Do not rebuild states by running time backward, because friction and damping cannot be undone.
- **Backpropagating through an unconverged solver:** A few unrolled iterations give the gradient of the approximation, not of the physics. Converge the solve, then get the gradient from the implicit function theorem with one linear solve.
- **Silent breaks in the tape:** In Warp 1.20, overwriting an array that an earlier kernel used gives wrong gradients without an error. Set `wp.config.verify_autograd_array_access=True` while developing.

**See:** [Friction, Restitution, and Complementarity Contact Models](rigid_body_physics.md#friction-restitution-and-complementarity-contact-models) · [Forward vs Reverse-Mode Autodiff](../00_math/calculus_autodiff.md#forward-vs-reverse-mode-autodiff) · [Vanilla RNN and BPTT](../02_deep_learning/rnn_lstm.md#vanilla-rnn-and-bptt) · [Policy Gradient Theorem and REINFORCE](../06_rl/policy_gradients.md#policy-gradient-theorem-and-reinforce) · [Domain Randomization and System Identification](../15_robotics_embodied/sim2real_data.md#domain-randomization-and-system-identification) · **Learn more:** [DiffTaichi](https://arxiv.org/abs/1910.00935) · [Do Differentiable Simulators Give Better Policy Gradients?](https://arxiv.org/abs/2202.00817) · [Brax](https://arxiv.org/abs/2106.13281) · [Brax repository status](https://github.com/google/brax) · [MJX documentation](https://mujoco.readthedocs.io/en/stable/mjx.html) · [Warp differentiability](https://nvidia.github.io/warp/stable/user_guide/differentiability.html)

---

### Physics-Informed Neural Networks and PDE Residuals

**What:** A physics-informed neural network (PINN) represents the solution of a differential equation and is trained so that its own derivatives satisfy the equation at sampled collocation points. Boundary, initial and measured data enter as extra loss terms, so no mesh is needed.

**Why/When:** PINNs suit inverse problems, such as recovering an unknown coefficient from sparse sensors. For one ordinary forward problem a classical solver is usually faster and more accurate, and each new coefficient or boundary condition means training again.

**Key eq:** $\mathcal{N}[u]=0$ is the differential equation, $u_\theta$ the network, $x_i$ the collocation points, $x_j$ boundary points with values $g$, and $y_m$ measurements. Each loss term has its own weight $w$ and point count $N$. The second line shows two tools. In a hard boundary condition, $d(x)=0$ on the boundary and $v_\theta$ is an unconstrained network. In the neural tangent kernel (NTK) view, $r_i$ is the error along the kernel eigenvector with eigenvalue $\lambda_i$, and it decays at rate $\eta\lambda_i$ over training steps $s$ with learning rate $\eta$.

```math
\begin{aligned}
L(\theta) &= \frac{w_r}{N_r}\sum_i \lvert \mathcal{N}[u_\theta](x_i) \rvert^2 + \frac{w_b}{N_b}\sum_j \lvert u_\theta(x_j) - g(x_j) \rvert^2 + \frac{w_d}{N_d}\sum_m \lvert u_\theta(x_m) - y_m \rvert^2 \\
u_\theta(x) &= g(x) + d(x) v_\theta(x), \qquad r_i(s) \approx e^{-\eta\lambda_i s} r_i(0)
\end{aligned}
```

**Example:**

```python
import numpy as np
w, x, r = 8*np.pi, np.linspace(0, 1, 200), np.random.default_rng(0)  # u'' + w^2 u = 0, 200 points
a, b = r.normal(0, 10, 30), r.uniform(-10, 10, 30)     # frozen tanh features; fit the last layer
def fit(w_b):                                          # weight on u(0) = 1 and u'(0)/w = 0
    T, T0 = np.tanh(np.outer(x, a) + b), np.tanh(b)
    pde = (w**2 * T - 2*T * (1 - T**2) * a**2) / np.sqrt(len(x))     # residual rows
    A = np.vstack([pde, w_b**0.5 * T0, w_b**0.5 * (1 - T0**2) * a / w])
    c = np.linalg.lstsq(A, np.r_[np.zeros(len(x)), w_b**0.5, 0], rcond=None)[0]
    err = np.linalg.norm(T @ c - np.cos(w*x)) / np.linalg.norm(np.cos(w*x))
    return f"residual {np.linalg.norm(pde @ c):.1f} error {err:.0%}"
print(fit(1))                                          # residual 0.2 error 97%
print(fit(1e4))                                        # residual 5.1 error 1%
```

**Gotchas & Edge Cases:**

- **Low residual, wrong solution:** In the example, the fit with residual 0.2 is wrong and the one with residual 5.1 is right, because $u=0$ satisfies the equation exactly. Over 1000 random seeds the weighted fit always had the larger residual and the smaller error, but its median error was 16%, so the 1% here is a good draw. Judge a PINN by its error at known points or by a conserved quantity, never by the residual alone.
- **Unbalanced loss terms:** The second derivative of a wave with frequency $\omega$ scales with $\omega^2$, which is 632 here, so the residual drowns out the boundary term. Make the problem dimensionless, then balance the weights by gradient size or NTK trace.
- **Spectral bias:** High-frequency parts of the solution sit on small NTK eigenvalues and are learned last, if at all. Use Fourier input features at the right frequencies, or split the domain into smaller pieces.
- **Late times settle first:** Minimizing the residual at all times at once ignores causality, so late times can lock onto a wrong solution before the initial condition reaches them. Train window by window, or weight each time by how well earlier times are solved.
- **Soft boundary conditions stay violated:** A penalty leaves a small boundary error that spreads into the interior. The hard form removes it, but needs a smooth $d(x)$ that vanishes only on the boundary, which is awkward for complex shapes.
- **ReLU hides curvature:** Its second derivative is zero almost everywhere, so a second-order residual sees nothing. Use tanh, sine or another smooth activation.
- **Small residual only at the sampled points:** With a fixed set of collocation points, the network can violate the equation between them. Resample during training, add points where the residual is large, and report the residual on fresh points.
- **Shocks break the residual:** At a discontinuity the derivatives in the residual do not exist. The original paper's Burgers test has a small viscosity that keeps the front smooth. Without one, use a weak-form loss.
- **Blaming the network size:** PINNs that failed on fast convection had enough capacity, and the optimizer was the problem. Before adding layers, start from an easier coefficient and increase it, finish with L-BFGS, and try float64.

**See:** [Continuum, Soft-Body, and Fluid Physics Basics](rigid_body_physics.md#continuum-soft-body-and-fluid-physics-basics) · [Neural Operators, FNO, and MeshGraphNets](physics_based_ml.md#neural-operators-fno-and-meshgraphnets) · [Hessian, Curvature, and Saddle Points](../00_math/calculus_autodiff.md#hessian-curvature-and-saddle-points) · [Activation Functions](../02_deep_learning/nn_basics.md#activation-functions) · **Learn more:** [PINNs Part I](https://arxiv.org/abs/1711.10561) · [PINNs Part II (inverse problems)](https://arxiv.org/abs/1711.10566) · [PINN failure modes](https://arxiv.org/abs/2109.01050) · [When and why PINNs fail to train: NTK view](https://arxiv.org/abs/2007.14527) · [Gradient pathologies](https://arxiv.org/abs/2001.04536) · [Respecting causality](https://arxiv.org/abs/2203.07404) · [Fourier features](https://arxiv.org/abs/2006.10739)

---

### Neural Operators, FNO, and MeshGraphNets

**What:** A neural operator learns a map from one function to another, such as from an initial field to the field at a later time, so each new case costs one forward pass. The Fourier neural operator (FNO) filters Fourier modes on a grid, DeepONet combines two networks, and MeshGraphNets passes messages along a mesh.

**Why/When:** Use one when you need many solutions from the same family: design sweeps, inverse problems, or a fast model inside a planner. Count the training simulations first, because a model that needs 1000 of them cannot pay off over 500 queries.

**Key eq:** FNO: $v_l$ is a field with several channels, $\mathcal{F}$ the Fourier transform, $R_l$ learned weights stored only for modes $\lvert k\rvert\le k_{\max}$, $W$ a pointwise linear map and $\sigma$ an activation. DeepONet: branch outputs $b_k$ read the input function $a$ at $m$ fixed sensors, and trunk outputs $t_k$ read the query point $y$. MeshGraphNets: small networks update edge features $e_{ij}$, then node features $h_i$.

```math
\begin{aligned}
v_{l+1}(x) &= \sigma\big(W v_l(x) + \mathcal{F}^{-1}(R_l \cdot \mathcal{F}v_l)(x)\big), \qquad
G(a)(y) \approx \sum_{k=1}^{p} b_k\big(a(x_1),\dots,a(x_m)\big) t_k(y) \\
e_{ij}' &= f_E(e_{ij}, h_i, h_j), \qquad h_i' = f_V\Big(h_i, \sum_j e_{ij}'\Big)
\end{aligned}
```

| Model | Input | Geometry | Output at |
|---|---|---|---|
| FNO | Fields on a uniform grid | Boxes | Any uniform grid |
| DeepONet | Values at fixed sensor positions | Any | Any query point |
| MeshGraphNets | Node and edge features of a mesh | Irregular, moving or remeshed | The mesh nodes |

**Example:**

```python
import numpy as np
def spectral_layer(n, mode, kmax=5):                   # grid points, input mode, modes kept
    x = np.arange(n) / n
    v = np.cos(2 * np.pi * mode * x) ** 2              # a nonlinearity doubles the frequency
    spec = np.fft.rfft(v)
    spec[kmax + 1:] = 0                                # FNO-style truncation
    return round(float(np.fft.irfft(spec, n)[0]), 3)   # output at x = 0
print(spectral_layer(16, 2), spectral_layer(64, 2))    # 1.0 1.0
print(spectral_layer(16, 6), spectral_layer(64, 6))    # 1.0 0.5
```

**Gotchas & Edge Cases:**

- **Resolution invariance taken as extra detail:** The FNO paper runs a model trained at $64\times64\times20$ on a $256\times256\times80$ grid. The same weights do run on any grid, but a finer grid cannot add physics missing from the training data. Compare with a fine solver before using detail below the training resolution.
- **Aliasing from activations:** In the example, squaring mode 6 creates mode 12. A 16-point grid cannot hold it, so it folds back to mode 4, passes the filter, and the two grids disagree. Pad the spectrum before nonlinearities, or train at several resolutions.
- **More modes than the grid has:** A real 16-point signal has only 9 Fourier coefficients. Asking for the first 12 silently returns 9 on that grid. Keep $k_{\max}$ below half of the smallest grid you will use.
- **Truncation read as a hard frequency limit:** Only the spectral path drops high modes; the $W$ path and the activations can bring them back. The paper kept 12 modes per dimension in 2-D. Compare the energy spectra of prediction and truth before raising $k_{\max}$.
- **Edges of a non-periodic domain:** The Fourier transform wraps the field around, so a jump between opposite edges leaks into every mode. The $W$ path helps, and padding the domain is a common extra step. Report the boundary error separately.
- **DeepONet sensors moved:** The branch network expects the same sensor positions in the same order for every input. A new layout needs interpolation back to the old positions, or retraining.
- **Message passing too short:** With 15 rounds on 5 mm edges, a node sees 7.5 cm of mesh. Halving the edges halves that reach, which hurts pressure and other long-range effects. Add coarse levels or long edges when you refine the mesh.
- **One-step error hides rollout drift:** A model trained only on clean steps drifts once it consumes its own output. MeshGraphNets adds input noise close to the one-step error, and for first-order systems shifts the target so the model learns to cancel it. Report rollout error.
- **Out-of-family queries fail quietly:** New shapes, Reynolds numbers or boundary types return smooth, plausible and wrong fields. Check the mass balance or PDE residual of each prediction, and fall back to a solver when it is large.

**See:** [Physics-Informed Neural Networks and PDE Residuals](physics_based_ml.md#physics-informed-neural-networks-and-pde-residuals) · [Continuum, Soft-Body, and Fluid Physics Basics](rigid_body_physics.md#continuum-soft-body-and-fluid-physics-basics) · [Compounding Model Error and Short-Horizon Rollouts](../06_rl/model_based_rl.md#compounding-model-error-and-short-horizon-rollouts) · [Long-Horizon Drift, Exposure Bias, and Error Accumulation](../16_world_models/video_world_models.md#long-horizon-drift-exposure-bias-and-error-accumulation) · **Learn more:** [Fourier Neural Operator](https://arxiv.org/abs/2010.08895) · [DeepONet](https://arxiv.org/abs/1910.03193) · [MeshGraphNets](https://arxiv.org/abs/2010.03409) · [Learning to Simulate with Graph Networks](https://arxiv.org/abs/2002.09405)

---

### Hamiltonian, Lagrangian, and Structure-Preserving Networks

**What:** These networks learn an energy or a mass matrix instead of free accelerations, then derive the motion from mechanics. A Hamiltonian network (HNN) uses position and momentum, a Lagrangian network (LNN) uses position and velocity, and a deep Lagrangian network (DeLaN) learns the terms of the manipulator equation.

**Why/When:** Use them when data are scarce, rollouts are long, or the robot must move faster than it did in training. Real robots also lose energy and touch things, so plan for friction, input and contact terms.

**Key eq:** $q$ and $p$ are position and canonical momentum, $H_\theta$ and $L_\theta$ are scalar networks and $\tau$ is the applied generalized force. In DeLaN, $A_\theta(q)$ is lower-triangular, with a diagonal of softplus outputs plus a positive offset. The last form, port-Hamiltonian, uses $x=(q,p)$, a skew-symmetric $S$, damping $D\succeq0$ and an input $Bu$.

```math
\begin{aligned}
&\text{HNN: } \dot q = \frac{\partial H_\theta}{\partial p},\quad \dot p = -\frac{\partial H_\theta}{\partial q}
\qquad
\text{LNN: } \ddot q = \Big(\frac{\partial^2 L_\theta}{\partial \dot q^2}\Big)^{-1}\Big(\tau + \frac{\partial L_\theta}{\partial q} - \frac{\partial^2 L_\theta}{\partial \dot q\, \partial q}\dot q\Big) \\
&\text{DeLaN: } \tau = M\ddot q + C\dot q + g,\quad M = A_\theta A_\theta^\top
\qquad
\text{port-Hamiltonian: } \dot x = (S - D)\nabla H_\theta(x) + B u
\end{aligned}
```

**Example:**

```python
import numpy as np
r, S = np.random.default_rng(0), np.array([[0, 1], [-1, 0]])
X = r.uniform(-1, 1, (300, 2)) * [2, 4]                # angle q (rad), momentum p (kg m^2/s)
Y = np.c_[X[:, 1], -9.81*np.sin(X[:, 0])] + r.normal(0, 0.1, X.shape)  # noisy rates; 1 kg, 1 m
W, b = r.normal(0, 0.5, (50, 2)), r.uniform(-2, 2, 50) # frozen tanh features
free = lambda x: np.kron(np.tanh(W @ x + b), np.eye(2))      # any vector field
ham = lambda x: S @ W.T * (1 - np.tanh(W @ x + b)**2)        # S grad H for one scalar H
def energy_ratio(basis, x=np.array([1., 0.]), h=0.01): # start at 1 rad, at rest; step in s
    c = np.linalg.lstsq(np.vstack([basis(p) for p in X]), Y.ravel(), rcond=1e-4)[0]  # fit
    for _ in range(5000): x = x + h * basis(x + h/2 * basis(x) @ c) @ c  # 50 s of midpoint steps
    return round((x[1]**2/2 + 9.81*(1 - np.cos(x[0]))) / (9.81*(1 - np.cos(1.0))), 2)  # E / E0
print(energy_ratio(free), energy_ratio(ham))           # 1.61 0.99
```

**Gotchas & Edge Cases:**

- **Judged by one-step loss:** In the example the free model fits the true rates about three times more closely, yet its energy ends 61% too high. Over 200 seeds, the middle 90% of free models ended between 0.2 and 2.0 times the starting energy, while the middle 90% of Hamiltonian models stayed within about 2% of it. Compare rollouts instead. A Hamiltonian model conserves only its learned energy, so the true energy still wanders by the model error.
- **Velocity used as momentum:** HNNs need canonical momentum, which is $p=M(q)\dot q$ for a robot. Feeding $\dot q$ is safe only when $M$ is a constant multiple of the identity. An LNN or DeLaN takes generalized coordinates and velocities $(q,\dot q)$ directly.
- **Friction and contact have nowhere to go:** A pure HNN keeps its energy even when trained on a pendulum that slows down, and a smooth $H$ cannot produce an impact. Learn a damping term $D$, and model contact separately.
- **The integrator can still leak energy:** The guarantee holds in continuous time only. Explicit Euler at 10 ms on the exact equations multiplies the energy of a small swing of a 1 m pendulum by 134 in 50 s. Use a symplectic or implicit midpoint step.
- **LNN velocity Hessian not invertible:** Every step inverts $\partial^2L_\theta/\partial\dot q^2$ at $O(n^3)$ cost. ReLU makes it zero, and a poor initialization makes it singular. The LNN paper found softplus best and needed its own initialization.
- **Positive definite but badly conditioned:** The diagonal offset guarantees a valid $M$, not a safe one. With 0.1 on the diagonal of $A_\theta$ and 2 below it, the smallest eigenvalue of $M$ is $2.5\times10^{-5}$. Add the known rotor inertia, or penalize a large condition number.
- **Torque data cannot always split the terms:** Sensors measure only the sum of inertia, Coriolis and gravity torque. Slow motions leave $M$ undetermined, and friction leaks into $g$. Excite every joint at varied speeds and accelerations, then test each term alone.
- **Noisy derivatives as targets:** Differencing an encoder with 1 mrad of noise at 1 kHz gives 1.4 rad/s of velocity noise, and acceleration is far worse. Fit short rollouts through an integrator, or use a zero-phase filter offline.
- **Raw angles as inputs:** To the network, $q$ and $q+2\pi$ are different states, so the learned energy jumps when a joint wraps. Feed $\sin q$ and $\cos q$ instead.

**See:** [Lagrangian Mechanics and the Manipulator Equation](rigid_body_physics.md#lagrangian-mechanics-and-the-manipulator-equation) · [ODE Integrators, Symplectic Methods, and Stiff Systems](rigid_body_physics.md#ode-integrators-symplectic-methods-and-stiff-systems) · [Dyna Architecture and Learned Dynamics Models](../06_rl/model_based_rl.md#dyna-architecture-and-learned-dynamics-models) · [Gearboxes, Transmissions, and Reflected Inertia](actuators_embedded.md#gearboxes-transmissions-and-reflected-inertia) · **Learn more:** [Hamiltonian Neural Networks](https://arxiv.org/abs/1906.01563) · [Lagrangian Neural Networks](https://arxiv.org/abs/2003.04630) · [Deep Lagrangian Networks (DeLaN)](https://arxiv.org/abs/1907.04490) · [Hamiltonian mechanics](https://en.wikipedia.org/wiki/Hamiltonian_mechanics) · [Symplectic integrator](https://en.wikipedia.org/wiki/Symplectic_integrator)

---

### Symmetries, Equivariance, and Conservation Inductive Biases

**What:** A network is equivariant when transforming its input transforms its output in the matching way: rotate the scene, and the predicted forces rotate with it. Building this in removes the need to learn the same physics in every orientation. Noether's theorem ties such symmetries to conserved quantities.

**Why/When:** Use it for molecules, particles, point clouds and force prediction, above all when data are scarce. First check that the symmetry is real, because gravity, tables and walls break full rotation symmetry.

**Key eq:** $\rho(g)$ says how a group element $g$ acts on inputs or outputs. SO(3) contains rotations, SE(3) adds translations, and E(n) also adds reflections. Spherical harmonics $Y^l$ have $2l+1$ components that rotate by a matrix $D^l(R)$, and e3nn builds its features from them. The second line gives the messages and position update in one layer of an E(n)-equivariant graph neural network (EGNN) for $N$ points, with positions $x_i$, features $h_i$ and small networks $\phi_e$ and $\phi_x$; a further network updates $h_i$ from its summed messages. The third line is Noether's theorem.

```math
\begin{aligned}
&f(\rho_{\mathrm{in}}(g)x) = \rho_{\mathrm{out}}(g)f(x), \qquad Y^l(Rx) = D^l(R) Y^l(x) \\
&m_{ij} = \phi_e(h_i, h_j, \lVert x_i-x_j\rVert^2), \qquad x_i' = x_i + \frac{1}{N-1}\sum_{j\ne i}(x_i-x_j)\phi_x(m_{ij}) \\
&\text{if } q\to q+\epsilon K(q) \text{ leaves } L \text{ unchanged, then } \frac{\partial L}{\partial\dot q}\cdot K(q) \text{ is constant}
\end{aligned}
```

| Approach | Symmetry | Features | Cost |
|---|---|---|---|
| Distances and angles as inputs | E(3), exact | Scalars; vectors only as gradients of a scalar | Low |
| EGNN | E(n), exact | Scalars plus a position and velocity per node | Low |
| e3nn tensor products | E(3) with parity, exact | Any order up to $l_{\max}$ | Rises quickly with $l_{\max}$ |
| Rotation augmentation | Any, approximate | Any | Longer training |

**Example:**

```python
import numpy as np
r = np.random.default_rng(0)
x, h = r.normal(size=(5, 3)), r.normal(size=5)         # positions (m), one scalar feature per node
Q = np.linalg.qr(r.normal(size=(3, 3)))[0]             # random orthogonal matrix
def push(x, sym):                                      # one EGNN coordinate update
    diff = x[:, None] - x[None]                        # x_i - x_j
    h_j = h if sym else 2 * h                          # sym=True: phi_ij = phi_ji
    phi = np.tanh((diff**2).sum(-1) + h[:, None] + h_j)      # edge weight from invariants only
    return (diff * phi[..., None]).sum(1) / (len(x) - 1)
def checks(sym):                                       # (rotates with input, pushes sum to 0)
    return np.allclose(push(x @ Q.T, sym), push(x, sym) @ Q.T), np.allclose(push(x, sym).sum(0), 0)
print(checks(sym=False), checks(sym=True))             # (True, False) (True, True)
```

**Gotchas & Edge Cases:**

- **Equivariance is not conservation:** Both layers in the example rotate correctly, but only the one with equal and opposite pair pushes keeps total momentum. Noether's theorem needs an invariant energy function, so predict a scalar energy and differentiate it, or make pair forces antisymmetric.
- **Blind to handedness:** EGNN also respects reflections, so a part and its mirror image get mirrored outputs and identical scalars. A left-hand and a right-hand thread look the same to a classifier. Use an SE(3) model, or add a signed volume as a feature.
- **Pseudovectors fed as vectors:** Under inversion, positions, velocities and forces flip, but torques and angular velocities do not. In e3nn these are types `1o` and `1e`. Mixing them passes every rotation test, so test a reflection too.
- **The scene breaks the symmetry:** A fully rotation-invariant model cannot tell a standing cup from one lying on its side. Pass the gravity direction as an input vector, or keep only rotations about the vertical.
- **Nonlinearity applied per component:** ReLU or tanh on the $x$, $y$ and $z$ entries of a vector feature breaks equivariance, and so does ordinary layer normalization. Scale the whole vector by a function of its length.
- **Ties cannot be broken:** A symmetric input forces a symmetric output, so the model cannot choose left or right around a centered obstacle. Add noise, or an input that breaks the symmetry.
- **Canonical frames that jump:** Rotating the input into its principal axes gives invariance cheaply, but the axes swap or flip when two spreads are nearly equal. A tiny input change then causes a large output change. Average over the candidate frames.
- **Raising the order too early:** One channel holding every order up to $l_{\max}$ has $(l_{\max}+1)^2$ numbers: 9 for 2 and 49 for 6, and their products cost more still. Start at 1 or 2 and measure.
- **Hard cutoff radius:** When a neighbor crosses the cutoff its message appears at once, so energy jumps and forces spike. Multiply messages by a smooth function that reaches zero at the cutoff.

**See:** [3D Point-Cloud and Equivariant Visuomotor Policies](../15_robotics_embodied/policy_architectures.md#3d-point-cloud-and-equivariant-visuomotor-policies) · [Coordinate Frames, SE3 Transforms, and Rotations](../15_robotics_embodied/robotics_basics.md#coordinate-frames-se3-transforms-and-rotations) · [Weight Tying and Parameter Sharing](../02_deep_learning/nn_basics.md#weight-tying-and-parameter-sharing) · [Hamiltonian, Lagrangian, and Structure-Preserving Networks](physics_based_ml.md#hamiltonian-lagrangian-and-structure-preserving-networks) · **Learn more:** [E(n) Equivariant Graph Neural Networks](https://arxiv.org/abs/2102.09844) · [e3nn paper](https://arxiv.org/abs/2207.09453) · [e3nn documentation](https://docs.e3nn.org/en/stable/) · [Geometric Deep Learning](https://arxiv.org/abs/2104.13478) · [Noether's theorem](https://en.wikipedia.org/wiki/Noether%27s_theorem)
