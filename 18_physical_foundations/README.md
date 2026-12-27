# Electronics, Robotics CAD, and Physics Foundations (`18_physical_foundations/`)

> Scope: basic electronics and embedded buses, actuators and transmissions, parametric CAD and mechanical design, URDF/SDF/MJCF robot descriptions, classical rigid-body/continuum physics, and physics-based ML (PINNs, neural operators, differentiable physics, and structure-preserving networks). · **Prereqs:** [00_math/README.md](../00_math/README.md) · [02_deep_learning/README.md](../02_deep_learning/README.md) · [12_computer_vision/README.md](../12_computer_vision/README.md) · **Related:** [15_robotics_embodied/README.md](../15_robotics_embodied/README.md) · [16_world_models/README.md](../16_world_models/README.md) · **Style Guide:** [STYLE.md](../STYLE.md)

## How These Topics Connect

```mermaid
flowchart LR
    ELEC["basic_electronics.md<br/>Ohm, RC/RLC, MOSFET, ADC, Power"]
    ACT["actuators_embedded.md<br/>Motors, Gears, PWM, Sensors, Buses"]
    CAD["cad_mechanical_design.md<br/>B-Rep, Mates, GD&T, Beams, DFM"]
    MOD["robot_models_urdf_mjcf.md<br/>URDF, SDF, MJCF, Inertia, Meshes"]
    PHYS["rigid_body_physics.md<br/>Newton-Euler, Lagrange, LCP, ODEs"]
    PIML["physics_based_ml.md<br/>DiffPhys, PINN, FNO, HNN/LNN"]

    ROB["15_robotics_embodied/<br/>SE3, IK, Control, Policies, VLAs"]
    WM["16_world_models/<br/>RSSM, Video, JEPA, Rollouts"]

    ELEC -->|"Power & signal conditioning"| ACT
    CAD -->|"Geometry & mass properties"| MOD
    ACT -->|"Actuator & sensor tags"| MOD
    MOD -->|"Link/joint descriptions"| PHYS
    PHYS -->|"Analytical dynamics & solvers"| PIML
    ACT -->|"Hardware latency & limits"| ROB
    MOD -->|"Simulation assets"| ROB
    PHYS -->|"Contact & integrators"| ROB
    PIML -->|"Learned dynamics & grads"| WM
    PIML -->|"Equivariant & neural surrogates"| ROB
```

## Module Index & Locked Anchors

### [basic_electronics.md](basic_electronics.md)
[Ohms Law, Kirchhoffs Laws, and Resistive Dividers](basic_electronics.md#ohms-law-kirchhoffs-laws-and-resistive-dividers) · [Capacitors, Inductors, and RC RLC Filters](basic_electronics.md#capacitors-inductors-and-rc-rlc-filters) · [Diodes, MOSFETs, and H-Bridge Switching](basic_electronics.md#diodes-mosfets-and-h-bridge-switching) · [Op-Amps, ADCs, and Sensor Signal Conditioning](basic_electronics.md#op-amps-adcs-and-sensor-signal-conditioning) · [Power Rails, Regulators, Batteries, and Grounding](basic_electronics.md#power-rails-regulators-batteries-and-grounding)

### [actuators_embedded.md](actuators_embedded.md)
[Brushed DC, BLDC, and Stepper Motor Physics](actuators_embedded.md#brushed-dc-bldc-and-stepper-motor-physics) · [Gearboxes, Transmissions, and Reflected Inertia](actuators_embedded.md#gearboxes-transmissions-and-reflected-inertia) · [PWM, Motor Drivers, and Current Sensing Loops](actuators_embedded.md#pwm-motor-drivers-and-current-sensing-loops) · [Encoders, IMUs, Load Cells, and Tactile Transducers](actuators_embedded.md#encoders-imus-load-cells-and-tactile-transducers) · [UART, I2C, SPI, CAN, and Real-Time Embedded Buses](actuators_embedded.md#uart-i2c-spi-can-and-real-time-embedded-buses)

### [cad_mechanical_design.md](cad_mechanical_design.md)
[Parametric B-Rep Modeling, Constraints, and Design Intent](cad_mechanical_design.md#parametric-b-rep-modeling-constraints-and-design-intent) · [Assemblies, Kinematic Mates, and Interference Checks](cad_mechanical_design.md#assemblies-kinematic-mates-and-interference-checks) · [Engineering Tolerances, Fits, and Geometric Dimensioning](cad_mechanical_design.md#engineering-tolerances-fits-and-geometric-dimensioning) · [Structural Sizing, Beams, Buckling, and Fatigue](cad_mechanical_design.md#structural-sizing-beams-buckling-and-fatigue) · [DFM for 3D Printing, CNC Machining, and Fasteners](cad_mechanical_design.md#dfm-for-3d-printing-cnc-machining-and-fasteners)

### [robot_models_urdf_mjcf.md](robot_models_urdf_mjcf.md)
[URDF, Xacro, SDF, and MJCF Format Tradeoffs](robot_models_urdf_mjcf.md#urdf-xacro-sdf-and-mjcf-format-tradeoffs) · [Mass, Center of Mass, and Inertia Tensors in Robot Models](robot_models_urdf_mjcf.md#mass-center-of-mass-and-inertia-tensors-in-robot-models) · [Joint Definitions, Limits, Mimic Joints, and Closed Loops](robot_models_urdf_mjcf.md#joint-definitions-limits-mimic-joints-and-closed-loops) · [Visual Meshes, Convex Decomposition, and Collision Primitives](robot_models_urdf_mjcf.md#visual-meshes-convex-decomposition-and-collision-primitives) · [Actuator Models, Transmission Tags, and Calibration Validation](robot_models_urdf_mjcf.md#actuator-models-transmission-tags-and-calibration-validation)

### [rigid_body_physics.md](rigid_body_physics.md)
[Newton-Euler Equations and Spatial Rigid-Body Dynamics](rigid_body_physics.md#newton-euler-equations-and-spatial-rigid-body-dynamics) · [Lagrangian Mechanics and the Manipulator Equation](rigid_body_physics.md#lagrangian-mechanics-and-the-manipulator-equation) · [Friction, Restitution, and Complementarity Contact Models](rigid_body_physics.md#friction-restitution-and-complementarity-contact-models) · [ODE Integrators, Symplectic Methods, and Stiff Systems](rigid_body_physics.md#ode-integrators-symplectic-methods-and-stiff-systems) · [Continuum, Soft-Body, and Fluid Physics Basics](rigid_body_physics.md#continuum-soft-body-and-fluid-physics-basics)

### [physics_based_ml.md](physics_based_ml.md)
[Differentiable Physics Engines and Analytical Gradients](physics_based_ml.md#differentiable-physics-engines-and-analytical-gradients) · [Physics-Informed Neural Networks and PDE Residuals](physics_based_ml.md#physics-informed-neural-networks-and-pde-residuals) · [Neural Operators, FNO, and MeshGraphNets](physics_based_ml.md#neural-operators-fno-and-meshgraphnets) · [Hamiltonian, Lagrangian, and Structure-Preserving Networks](physics_based_ml.md#hamiltonian-lagrangian-and-structure-preserving-networks) · [Symmetries, Equivariance, and Conservation Inductive Biases](physics_based_ml.md#symmetries-equivariance-and-conservation-inductive-biases)

---

## Cross-Cutting Physical-Layer Gotchas

- **Mixed units silently blow up models by orders of magnitude:** Exporting CAD geometry in millimeters into a meter-expecting simulator scales lengths by $10^3$ and, at fixed density, mass by $10^9$ and inertia by $10^{15}$ (inertia by $10^6$ if mass is fixed); motor $K_v$ in RPM/V converts to SI torque constant via $K_t = 30 / (\pi K_v)$ (N·m/A) for DC or six-step current (under FOC, `8.27 / K_v` per peak phase ampere or `11.7 / K_v` per RMS phase ampere).
- **Reflected rotor inertia scales as the gear ratio squared:** A tiny motor rotor with $J_m$ behind an $N:1$ gearbox behaves at the joint like $N^2 J_m$, dominating backdrivability, impact loads, and torque-loop bandwidth far more than link mass alone.
- **Inductive switching kills electronics without protection:** Turning off a motor or relay coil without a flyback path spikes $V = L\ di/dt$ past MOSFET ratings, while missing dead-time in an H-bridge causes shoot-through shorts across the battery rail.
- **Cantilever deflection scales with length cubed:** Doubling arm reach multiplies tip deflection by 8x ($\delta = \frac{F L^3}{3 E I}$); stiffness comes from cross-section height ($I \propto h^3$) and compact reach before stronger motors.
- **CAD inertia exports fail physical validity checks:** Negative, zero, or triangle-inequality-violating principal moments ($I_1 + I_2 \lt I_3$) crash or destabilize dynamics solvers, and a tensor taken about a point other than the CoM can skew joint inertia without any error; always verify symmetry, positive definiteness, reference point, and total mass.
- **Visual meshes are not collision shapes:** Un-decomposed concave STLs collapse to solid convex hulls in MuJoCo/Bullet, sealing cups and slots shut; run convex decomposition (e.g., CoACD/V-HACD) or build primitive colliders and inspect them visually.
- **Explicit Euler injects artificial energy into oscillators:** Standard forward Euler drifts outward on conservative mechanics and blows up stiff springs unless timestep shrinks drastically; use symplectic Euler, velocity Verlet, RK4, or implicit integrators matched to stiffness.
- **Analytical gradients through contact are noisy or discontinuous:** Make/break events and rigid Coulomb friction create spikes, plateaus, or exploding long-horizon Jacobians in differentiable physics; combine smoothing, truncated BPTT, or value-based/zero-order estimators.

**Learn more:** [SimpleFOC FOC theory](https://docs.simplefoc.com/foc_theory) · [Modern Robotics 8.9 (gearing)](https://modernrobotics.northwestern.edu/nu-gm-book-resource/8-9-actuation-gearing-and-friction/) · [CadQuery Assemblies](https://cadquery.readthedocs.io/en/latest/assy.html) · [MuJoCo XML Reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html) · [CoACD (arXiv:2205.02961)](https://arxiv.org/abs/2205.02961) · [Modern Robotics (Lynch and Park)](https://hades.mech.northwestern.edu/index.php/Modern_Robotics) · [Featherstone Spatial_v2](https://royfeatherstone.org/spatial/v2/index.html) · [MIT Underactuated Ch. 23](https://underactuated.mit.edu/multibody.html) · [PINNs Part I (arXiv:1711.10561)](https://arxiv.org/abs/1711.10561) · [FNO (arXiv:2010.08895)](https://arxiv.org/abs/2010.08895) · [MeshGraphNets (arXiv:2010.03409)](https://arxiv.org/abs/2010.03409)
