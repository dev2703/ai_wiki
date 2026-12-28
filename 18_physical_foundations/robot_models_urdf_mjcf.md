# Robot Models: URDF, SDF, and MJCF
> Scope: robot description formats, rigid-body mass properties, joints, collision geometry, and actuator calibration · **Related:** [18_physical_foundations/README.md](README.md) · [cad_mechanical_design.md](cad_mechanical_design.md) · [15_robotics_embodied/robotics_basics.md](../15_robotics_embodied/robotics_basics.md) · **Source:** urdfdom, SDFormat, MuJoCo, and robotics simulator documentation

### URDF, Xacro, SDF, and MJCF Format Tradeoffs

**What:** URDF describes a robot as links and joints in a tree; Xacro expands reusable macros and properties into URDF XML. SDF describes simulation worlds and models, while MuJoCo's MJCF describes bodies, joints, contacts, and actuators for its simulator.

**Why/When:** Choose the source format around the needed world, loop-joint, simulator, and hardware-interface features, then validate the converted model in its target engine. Keep one authored source and treat generated XML or USD as build artifacts.

**Key eq:** URDF is a rooted tree with $\lvert E\rvert=\lvert V\rvert-1$; Xacro is preprocessing, not a runtime physics format. Reading millimeters as meters scales lengths by $10^3$ and, at fixed density, mass by $10^9$ and inertia by $10^{15}$ (inertia by $10^6$ at fixed mass).

**Example:**

```python
is_tree = lambda V, E: E == V - 1                              # URDF allows rooted trees only
print("4-link chain:", is_tree(4, 3), "4-bar loop:", is_tree(4, 4))  # 4-link chain: True 4-bar loop: False
side_mm, rho = 100.0, 2700.0                                   # 100 mm aluminum cube (kg/m^3)
def cube(s):
    m = rho * s**3
    return m, m * s**2 / 6                                     # mass (kg), I_xx about CoM (kg m^2)
m_ok, I_ok = cube(side_mm * 1e-3)
m_bad, I_bad = cube(side_mm)                                   # 100 mm wrongly read as 100 m
print(f"ok: {m_ok:.1f} kg, {I_ok:.5f} | mm-as-m: {m_bad:.1e} kg, {I_bad:.1e}")
# ok: 2.7 kg, 0.00450 | mm-as-m: 2.7e+09 kg, 4.5e+12
print("ratios:", f"{m_bad/m_ok:.0e} {I_bad/I_ok:.0e}")         # ratios: 1e+09 1e+15
```

**Gotchas & Edge Cases:**

- **URDF cannot encode a graph loop:** Standard URDF link-joint structure is tree-only. Cut one physical loop joint for the tree and add a simulator constraint where the target format supports it.
- **MJCF and SDF loop mechanisms differ:** MuJoCo closes loops with `<equality>` constraints. An SDF joint list can describe a loop, but the engine may refuse it: Gazebo's DART backend rejected closed chains as of 2026-12. Load the model in the target engine before relying on the loop.
- **Xacro is not XML understood everywhere:** A simulator or parser given raw Xacro may not expand macros or properties. Run the Xacro processor and inspect the generated URDF before import.
- **Each format has distinct scope:** URDF is common for robot kinematics and ROS tools, SDF adds world and simulation descriptions, and MJCF exposes MuJoCo-specific dynamics and actuators. Conversion can drop unsupported elements.
- **Units are conventions, not XML annotations:** URDF, SDF, and most robot MJCF files use m, kg, s, N, and N·m, and a parser accepts `100` even when the author meant 100 mm. Angles are the trap: URDF and SDF joint limits are in radians, while MJCF reads angles in degrees unless the file sets `<compiler angle="radian"/>`.
- **Mesh scale can hide a unit error:** A millimeter mesh imported with unit scale becomes a thousand times too large in a meter-based model. Set scale intentionally and verify a known link dimension.
- **Origins use different frames:** In URDF, a joint origin is given in the parent link frame and becomes the child link frame, while visual, collision, and inertial origins are in their own link frame. In SDF, a link pose defaults to the model frame and a joint pose to the child link frame. In MJCF, a body `pos` is in the parent body frame. Check the assembled pose after every conversion.
- **Version defaults change:** SDF and simulator schemas evolve, and defaults for frames, joint axes, or collision behavior may change. Pin a schema and simulator version in reproducible assets.

**See:** [Mass, Center of Mass, and Inertia Tensors in Robot Models](robot_models_urdf_mjcf.md#mass-center-of-mass-and-inertia-tensors-in-robot-models) · [Joint Definitions, Limits, Mimic Joints, and Closed Loops](robot_models_urdf_mjcf.md#joint-definitions-limits-mimic-joints-and-closed-loops) · [Physics Simulation Engines and Contact Fidelity](../15_robotics_embodied/sim2real_data.md#physics-simulation-engines-and-contact-fidelity) · **Learn more:** [urdfdom schema](https://github.com/ros/urdfdom/blob/master/xsd/urdf.xsd) · [Xacro wiki](https://github.com/ros/xacro/wiki) · [SDFormat specification](https://sdformat.org/spec/) · [SDFormat model kinematics](https://github.com/gazebosim/sdf_tutorials/blob/master/docs/spec_model_kinematics/tutorial.md) · [Gazebo closed-chain issue](https://github.com/gazebosim/gz-physics/issues/25) · [MuJoCo XML reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html) · [Isaac Sim URDF importer](https://docs.isaacsim.omniverse.nvidia.com/latest/importer_exporter/ext_isaacsim_asset_importer_urdf.html)

---

### Mass, Center of Mass, and Inertia Tensors in Robot Models

**What:** A rigid link's mass, center of mass (CoM), and inertia tensor determine its translational and rotational response. URDF, SDF, and MJCF all store the tensor about the CoM, along axes set by the inertial frame, so a CAD tensor reported about another point or in other axes must be converted first.

**Why/When:** Dynamics, gravity compensation, contact simulation, and policy rollouts all depend on physically valid mass properties. Validate every link after CAD export and compare total mass and CoM with the assembled hardware.

**Key eq:** Shifting inertia from CoM by displacement $d$ gives $I_O=I_C+m((d^\top d)I_3-dd^\top)$. Principal moments require $I_1, I_2, I_3 \gt 0$ and $I_1 + I_2 \ge I_3$ with cyclic permutations.

**Example:**

```python
import numpy as np
m, d = 2.0, np.array([0.10, 0.0, 0.0])                         # link mass (kg) and CoM offset (m)
I_c = np.array([[0.002, -0.001, 0.0], [-0.001, 0.004, 0.0], [0.0, 0.0, 0.005]])
I_o = I_c + m * ((d @ d) * np.eye(3) - np.outer(d, d))         # parallel-axis shift to hinge origin
I_flip = I_c * np.array([[1, -1, 1], [-1, 1, -1], [1, -1, 1]]) # wrong SolidWorks product sign
e_ok, v_ok = np.linalg.eigh(I_c); e_fl, v_fl = np.linalg.eigh(I_flip)
ang = np.degrees(np.arccos(min(1.0, abs(float(v_ok[:, 0] @ v_fl[:, 0])))))
print("hinge Izz:", round(float(I_o[2, 2]), 3), "double-shift:", round(float(I_o[2, 2] + m * 0.1**2), 3))
# hinge Izz: 0.025 double-shift: 0.045
print("tri_ok:", bool(e_fl[0] + e_fl[1] >= e_fl[2]), "spd:", bool((e_fl > 0).all()), "axis_tilt_deg:", round(float(ang), 1))
# tri_ok: True spd: True axis_tilt_deg: 45.0
```

**Gotchas & Edge Cases:**

- **Inertia is about a point:** URDF, SDF, and MJCF expect the tensor about the CoM, and the simulator adds the parallel-axis term itself. Writing the example's shifted 0.025 into the file makes the hinge feel 0.045. If CAD reports the tensor about another point, subtract that term to get back to the CoM; rotating a tensor does not move its reference point.
- **Inertial origin is not the link origin:** Set the inertial origin to the CoM position in link coordinates, and use its rotation to align principal axes. A misplaced origin changes gravity torque and joint dynamics.
- **Millimeter inertia explodes:** Reading a millimeter mesh as meters at fixed density multiplies mass by $10^9$ and inertia by $10^{15}$; with the mass set by hand, inertia grows by $10^6$. A tensor exported in g·mm² and read as kg·m² is $10^9$ too large. Convert units before export and verify magnitude against mass and link size.
- **Tensor must be symmetric positive definite:** A valid nondegenerate body has a symmetric tensor with positive principal moments. Reject negative or zero eigenvalues instead of clamping them silently.
- **Principal moments obey a triangle rule:** No principal moment can exceed the sum of the other two. Values that violate $I_1+I_2\ge I_3$ cannot represent a physical mass distribution.
- **Off-diagonal products carry a minus sign:** URDF, SDF, and MuJoCo use $I_{xy}=-\int xy\ dm$ (and similarly for $xz$ and $yz$). Some CAD tools report the positive product; SolidWorks does so by default. Flip all three signs when importing such a tensor, because a wrong sign passes every SPD and triangle-inequality check yet tilts the principal axes the wrong way (by 45.0° in the example above).
- **Tensor frame rotation matters:** If CAD axes and the model inertial axes differ, transform the full tensor as $I'=R I R^\top$, where $R$ maps CAD-axis components to model-axis components. Rotating only the diagonal terms discards products of inertia.
- **Mass can be double counted:** If a link mass is set from CAD and an attached payload is also included in the same aggregate, total gravity and inertia become too large. Define whether each subassembly is represented as a separate body or lumped once.
- **No check against a simple shape:** At equal mass, a solid box with cross-section $a\times b$ has $m(a^2+b^2)/12$ about the axis normal to it, a solid cylinder $mr^2/2$ about its axis and $m(3r^2+h^2)/12$ across it, and a solid sphere $2mr^2/5$. No part can exceed three times the value of its bounding box, so a larger number means wrong units or a wrong reference point.

**See:** [Structural Sizing, Beams, Buckling, and Fatigue](cad_mechanical_design.md#structural-sizing-beams-buckling-and-fatigue) · [Newton-Euler Equations and Spatial Rigid-Body Dynamics](rigid_body_physics.md#newton-euler-equations-and-spatial-rigid-body-dynamics) · [Coordinate Frames, SE3 Transforms, and Rotations](../15_robotics_embodied/robotics_basics.md#coordinate-frames-se3-transforms-and-rotations) · **Learn more:** [Parallel axis theorem](https://en.wikipedia.org/wiki/Parallel_axis_theorem) · [Moment of inertia](https://en.wikipedia.org/wiki/Moment_of_inertia) · [MuJoCo XML reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html) · [SolidWorks tensor sign option](https://help.solidworks.com/2022/English/SolidWorks/Sldworks/HIDD_MEASURE_OPTIONS.htm) · [Pinocchio model loading](https://gepettoweb.laas.fr/doc/stack-of-tasks/pinocchio/master/doxygen-html/md_doc_b_examples_a_model.html)

---

### Joint Definitions, Limits, Mimic Joints, and Closed Loops

**What:** A joint connects parent and child links with a type, origin, axis, and optional position, speed, and effort limits. A mimic relation ties one joint coordinate to an affine function of another; closed-loop mechanisms need a constraint beyond a tree's independent joint coordinates.

**Why/When:** Hand couplings, parallel grippers, tendon linkages, and simulator import all need consistent joint semantics. Validate coordinates and limits before handing a model to controllers or policy code.

**Key eq:** Mimic coordinate $q_f=m q_s+b$ uses multiplier $m$ and offset $b$; SDF adds a reference $r$, $q_f=m(q_s-r)+b$, which matches URDF only at $r=0$. In URDF and SDF, revolute limits use rad and rad/s and prismatic limits use m and m/s; MJCF hinge ranges are in degrees by default. Effort is N·m or N by joint type.

**Example:**

```python
import math
src_lim, fol_lim = (0.0, 0.04), (0.0, 0.03)                    # prismatic jaw limits (m)
m, b = -1.0, 0.04                                              # mimic: q_f = -q_s + 0.04
mapped = sorted((m * src_lim[0] + b, m * src_lim[1] + b))
lo, hi = max(mapped[0], fol_lim[0]), min(mapped[1], fol_lim[1])
src_eff = sorted((round((lo - b) / m, 3), round((hi - b) / m, 3)))
print("mapped:", mapped, "feasible:", (lo, hi), "src_eff:", src_eff)
# mapped: [0.0, 0.04] feasible: (0.0, 0.03) src_eff: [0.01, 0.04]
print("1.57 deg->rad:", round(math.radians(1.57), 4), "90 rad->turns:", round(90 / (2 * math.pi), 2))
# 1.57 deg->rad: 0.0274 90 rad->turns: 14.32
```

**Gotchas & Edge Cases:**

- **Tree-only topology:** URDF gives each child link one parent joint and cannot directly represent a closed kinematic loop. Use a cut-joint tree plus a simulator-level closure constraint when the engine supports it.
- **Mimic is not a physical loop:** Mimic joints impose a coordinate relation and do not add a rigid body or solve arbitrary loop closure. Use them for coupled coordinates such as simple gripper fingers.
- **Axis frame is local:** URDF and SDF read the axis in the joint frame by default, SDF 1.7 and later can override that with `expressed_in`, and MJCF uses the frame of the body that owns the joint. None of them defaults to world coordinates. Transform and test the axis after applying the joint origin rotation.
- **Zero axis is invalid:** A zero or non-finite axis cannot define a rotation or translation direction, so reject it during model validation. A missing axis is not an error, and the defaults differ: URDF uses $(1,0,0)$, while SDF and MJCF use $(0,0,1)$.
- **Limits depend on joint type:** Revolute limits are radians and N·m in URDF and SDF, while prismatic limits are m and N. MJCF reads hinge ranges in degrees by default, so a copied 1.57 becomes 0.027 rad, while 90 written in a URDF allows 90 rad, about 14 turns.
- **Omitted limits differ by parser:** When `<limit>` leaves out `lower` and `upper`, urdfdom sets both to 0, so a simulator that enforces them locks the joint, while MuJoCo's URDF reader leaves it unlimited. Write both values, or use a `continuous` joint.
- **Continuous joints wrap:** A continuous revolute joint has no finite position bounds but controllers still need a shortest-angle convention. Do not import it as a bounded joint with arbitrary limits.
- **Mimic limits must intersect:** The follower's allowed range may conflict with the source relation. Propagate source limits through $m q_s+b$ and check for a nonempty feasible interval, including negative $m$.
- **Fixed joints can hide mass layout:** Fixed links may be merged by an importer, changing the body's inertial frame or collision grouping. Compare resulting link count, CoM, and inertia in the target engine.

**See:** [Assemblies, Kinematic Mates, and Interference Checks](cad_mechanical_design.md#assemblies-kinematic-mates-and-interference-checks) · [Forward and Inverse Kinematics and Jacobians](../15_robotics_embodied/robotics_basics.md#forward-and-inverse-kinematics-and-jacobians) · [Actuator Models, Transmission Tags, and Calibration Validation](robot_models_urdf_mjcf.md#actuator-models-transmission-tags-and-calibration-validation) · **Learn more:** [urdfdom schema](https://github.com/ros/urdfdom/blob/master/xsd/urdf.xsd) · [SDFormat joint schema](https://github.com/gazebosim/sdformat/blob/sdf14/sdf/1.11/joint.sdf) · [ros2_control joint kinematics](https://control.ros.org/rolling/doc/ros2_control/hardware_interface/doc/joints_userdoc.html) · [MuJoCo XML reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html)

---

### Visual Meshes, Convex Decomposition, and Collision Primitives

**What:** Visual geometry supplies appearance, while collision geometry supplies the shape used by contact and distance queries. Simple primitives are fast and robust; concave meshes often need convex decomposition so cavities and openings remain physically accessible.

**Why/When:** A visual asset can look correct while collisions snag, float, or block a grasp. Inspect collision geometry in the simulator and tune its fidelity to the task rather than equating a render mesh with a physical collider.

**Key eq:** A convex hull $\mathrm{hull}(M)$ contains the mesh $M$ and can fill concave cavities. Decomposition approximates $M$ by convex pieces $C_i$; collision work then grows with piece count and contact pairs.

**Example:**

```python
boxes = [((-0.03, -0.02), (0.03, -0.01)),                       # C-jaw back plate (3 convex boxes, m)
         ((-0.03, -0.01), (-0.01, 0.03)),                      # left finger
         ((0.01, -0.01), (0.03, 0.03))]                        # right finger
def signed_dist(px, py, b):                                    # negative inside, positive outside
    (x0, y0), (x1, y1) = b
    dx, dy = max(x0 - px, 0.0, px - x1), max(y0 - py, 0.0, py - y1)
    return (dx * dx + dy * dy) ** 0.5 if (dx or dy) else -min(px - x0, x1 - px, py - y0, y1 - py)
hull, peg = ((-0.03, -0.02), (0.03, 0.03)), (0.0, 0.01)        # single convex hull seals the pocket
d_ok = round(min(signed_dist(*peg, b) for b in boxes) * 1000, 1)
print("decomp_mm:", d_ok, "hull_mm:", round(signed_dist(*peg, hull) * 1000, 1))  # decomp_mm: 10.0 hull_mm: -20.0
```

**Gotchas & Edge Cases:**

- **One hull seals cavities:** A single convex hull around a cup, ring, or fork fills its concave opening. Use CoACD/V-HACD convex decomposition or hand-authored primitive pieces and check the cavity from inside.
- **Decomposition is approximate:** CoACD and V-HACD trade concavity error against piece count. Inspect narrow gaps, handles, and contact surfaces after decomposition instead of accepting the mesh visually.
- **Visual and collision origins differ:** A collider offset or rotated relative to its visual mesh causes contact before or after the visible surface. Render collision shapes or overlay both frames during validation.
- **High-poly collision is costly:** Triangle meshes can increase contact work and cause unstable or noisy contact. Prefer boxes, capsules, cylinders, or a small set of convex parts when their approximation preserves task geometry.
- **Scale can be nonuniform:** Nonuniform mesh scale changes primitive dimensions and may distort normals or inertia assumptions. Bake scale into geometry where possible and recompute mass properties from the final shape.
- **Concave mesh support varies:** MuJoCo collides every mesh geom as its convex hull, static or moving. PhysX accepts a concave triangle mesh on a dynamic body only with a signed distance field attached. Check the target engine and use convex decomposition for moving objects.
- **Visual detail is not physical detail:** Textures, thin lips, and tiny screws may matter to appearance but add poor collision surfaces. Keep only contact-relevant geometry in the collider.
- **Self-collision can create false contacts:** Adjacent link collision meshes may overlap at their joint by design. Configure allowed collision pairs and inspect actual neighboring geometry before disabling checks broadly.

**See:** [URDF, Xacro, SDF, and MJCF Format Tradeoffs](robot_models_urdf_mjcf.md#urdf-xacro-sdf-and-mjcf-format-tradeoffs) · [Assemblies, Kinematic Mates, and Interference Checks](cad_mechanical_design.md#assemblies-kinematic-mates-and-interference-checks) · [Physics Simulation Engines and Contact Fidelity](../15_robotics_embodied/sim2real_data.md#physics-simulation-engines-and-contact-fidelity) · **Learn more:** [Approximate Convex Decomposition (CoACD)](https://arxiv.org/abs/2205.02961) · [Isaac Sim URDF importer](https://docs.isaacsim.omniverse.nvidia.com/latest/importer_exporter/ext_isaacsim_asset_importer_urdf.html) · [CoACD implementation](https://github.com/SarahWeiii/CoACD) · [V-HACD](https://github.com/kmammou/v-hacd) · [MuJoCo XML reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html) · [PhysX geometry guide](https://nvidia-omniverse.github.io/PhysX/physx/5.6.1/docs/Geometry.html)

---

### Actuator Models, Transmission Tags, and Calibration Validation

**What:** A transmission maps actuator effort and motion to a joint, while an actuator model defines how commands produce force or torque, often with limits and dynamics. Calibration checks the sign, zero, scale, gearbox ratio, and saturation against the physical robot.

**Why/When:** Simulators, ros2_control hardware interfaces, and learned policies must agree on what a command and measured joint value mean. A model that has correct geometry but wrong actuator mapping can move in the opposite direction or deliver unrealistic torque.

**Key eq:** A joint reads $q_j=s\theta_m/N+q_0$ from motor angle $\theta_m$, with sign $s=\pm1$, ratio $N=\omega_m/\omega_j$, and zero offset $q_0$. Torque uses the same $s$ and $N$; its equation and the reflected inertia are in [Gearboxes, Transmissions, and Reflected Inertia](actuators_embedded.md#gearboxes-transmissions-and-reflected-inertia).

**Example:**

```python
motor, joint = (0.0, 78.5), (0.20, -1.37)                      # two poses: encoder & joint (rad)
k = (joint[1] - joint[0]) / (motor[1] - motor[0])              # s / N (joint rad per motor rad)
q0, N = joint[0] - k * motor[0], abs(1 / k)
J_m, J_link = 1e-4, 0.02                                       # rotor & link inertia (kg m^2)
J_ref = N**2 * J_m                                             # reflected inertia at joint
tau_m, tau_max = 0.4, 15.0                                     # motor command & gearbox cap (N m)
tau_joint = max(-tau_max, min(tau_max, N * tau_m))
print("s/N_inv:", round(1 / k, 1), "q0:", round(q0, 2))        # s/N_inv: -50.0 q0: 0.2
print("J_ref:", round(J_ref, 3), "ratio_to_link:", round(J_ref / J_link, 1), "tau_out:", round(tau_joint, 1))
# J_ref: 0.25 ratio_to_link: 12.5 tau_out: 15.0
```

**Gotchas & Edge Cases:**

- **Transmission tags are not a motor model:** URDF `<transmission>` describes actuator-joint mapping for consumers that implement it. MuJoCo ignores it and creates no actuators, and ros2_control reads it only inside `<ros2_control>`. Confirm the hardware interface or simulator reads the tag you authored.
- **MJCF actuator semantics differ:** MuJoCo `<actuator>` elements apply generalized forces through gear and transmission settings. Do not copy a URDF reduction field and assume it produces the same torque-speed behavior.
- **Gear ratio convention flips:** Some interfaces store motor-to-joint speed ratio, others joint-to-motor. Define $N$ explicitly and test one positive command against measured joint direction and torque.
- **Reflected inertia is squared:** Rotor inertia $J_m$ appears at the joint as $N^2J_m$, so a large gearbox can dominate link inertia. In MuJoCo, joint `armature` takes that reflected value, while actuator `armature` (3.7 and later) takes $J_m$ and multiplies by `gear` squared itself. Fill in one, and do not also add it to a link tensor.
- **Torque and speed trade across gears:** Ideal torque rises by $N$ while joint speed falls by $N$; efficiency and torque-speed limits reduce available output. Compare full envelopes, not only stall torque.
- **Effort units follow joint type:** Revolute effort is N·m and prismatic effort is N. A numeric limit without type-aware units can produce a dimensionally wrong actuator cap.
- **Calibration needs sign and offset:** Encoder zero error and reversed motor polarity can make a joint appear to track while the model moves oppositely. URDF `<calibration>` only records where a homing switch changes state (`rising`, `falling`), and MuJoCo ignores it. Test small positive and negative motions near a safe neutral pose.
- **Saturation parity matters:** If the simulator clips torque or velocity differently from hardware, a policy sees a different plant. Match command limits, gear ratio, armature, and calibration before comparing rollouts.

**See:** [Joint Definitions, Limits, Mimic Joints, and Closed Loops](robot_models_urdf_mjcf.md#joint-definitions-limits-mimic-joints-and-closed-loops) · [Gearboxes, Transmissions, and Reflected Inertia](actuators_embedded.md#gearboxes-transmissions-and-reflected-inertia) · [Control Loops, PID, Impedance, and Whole-Body Control](../15_robotics_embodied/robotics_basics.md#control-loops-pid-impedance-and-whole-body-control) · **Learn more:** [urdfdom schema](https://github.com/ros/urdfdom/blob/master/xsd/urdf.xsd) · [ros2_control transmission example](https://control.ros.org/rolling/doc/ros2_control_demos/example_8/doc/userdoc.html) · [MuJoCo modeling](https://mujoco.readthedocs.io/en/stable/modeling.html) · [Actuation and gearing](https://modernrobotics.northwestern.edu/nu-gm-book-resource/8-9-actuation-gearing-and-friction/)
