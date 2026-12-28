# CAD and Mechanical Design
> Scope: parametric solid modeling, assemblies, tolerances, structural sizing, and manufacturing-aware robot hardware · **Related:** [18_physical_foundations/README.md](README.md) · [robot_models_urdf_mjcf.md](robot_models_urdf_mjcf.md) · [15_robotics_embodied/robotics_basics.md](../15_robotics_embodied/robotics_basics.md) · **Source:** Open CASCADE, CadQuery, ISO fit and GD&T references, and mechanical design texts

### Parametric B-Rep Modeling, Constraints, and Design Intent

**What:** Boundary representation (B-Rep) stores a solid as linked faces, edges, and vertices; a feature history records how parameters and operations created it. Sketch constraints and named dimensions encode design intent so edits preserve relationships such as symmetry, wall thickness, and hole spacing.

**Why/When:** Robot brackets, housings, and fixtures need editable geometry that can be regenerated after sensor, payload, or mounting changes. Export a neutral solid such as STEP AP242 (ISO 10303-242) when a receiving tool does not share the native feature tree.

**Key eq:** Sketch constraints are $c(q,p)=0$; local remaining degrees of freedom are approximately $n_q-\mathrm{rank}(J_c)$. A uniform length scale $s$ gives volume scale $s^3$ and, at fixed mass, inertia scale $s^2$.

**Example:**

```python
import numpy as np
J_under = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.]])       # 4 vars, 2 constraints
J_full, J_over = np.eye(4), np.vstack([np.eye(4), [1., 1., 0., 0.]])  # 4th & redundant 5th row
for name, J in [("under", J_under), ("full", J_full), ("over", J_over)]:
    r = int(np.linalg.matrix_rank(J))
    print(name, "dof:", J.shape[1] - r, "redundant:", J.shape[0] - r)
# under dof: 2 redundant: 0 | full dof: 0 redundant: 0 | over dof: 0 redundant: 1
s = 2.0                                                        # uniform 2x length scale
print("vol_x:", s**3, "I_fixed_mass_x:", s**2)                 # vol_x: 8.0 I_fixed_mass_x: 4.0
```

**Gotchas & Edge Cases:**

- **Under-constrained sketches:** A sketch can look fixed while retaining a degree of freedom; dragging it then changes downstream features. Check solver status and constrain the intended dimensions and relationships.
- **Over-constraint conflicts:** Redundant or inconsistent dimensions make the sketch solver fail or suppress a constraint. Prefer one driving dimension per independent degree of freedom and make references explicit.
- **Topology naming changes:** A fillet or Boolean edit can renumber generated faces, so a later feature attached to “Face 7” may jump. Reference datum planes, axes, and stable named geometry where possible.
- **Invalid boundary shells:** Tiny gaps, self-intersections, and zero-thickness contacts can produce a non-manifold solid that exports but fails downstream. Validate closed shells and solid count after Boolean operations.
- **CSG is not a feature tree:** Constructive solid geometry unions and cuts are useful operations, but an opaque sequence of anonymous shapes hides why dimensions were chosen. Name parameters and preserve semantic feature boundaries.
- **STEP loses edit history:** A neutral B-Rep usually preserves shape, not the originating sketch constraints or feature dependencies. Keep the native file as the design source and validate the imported STEP.
- **Millimeters versus meters:** CAD commonly displays mm while robot models use m; interpreting 100 mm as 100 m multiplies length by $10^3$ and, at fixed density, mass by $10^9$ and inertia by $10^{15}$. Convert geometry explicitly before export and inspect a known dimension.
- **Dimensionless-looking decimals:** A value such as `0.1` has no unit in a feature script. Name unit-bearing parameters and keep geometry calculations in m before conversion for drawing annotations.

**See:** [Assemblies, Kinematic Mates, and Interference Checks](cad_mechanical_design.md#assemblies-kinematic-mates-and-interference-checks) · [Visual Meshes, Convex Decomposition, and Collision Primitives](robot_models_urdf_mjcf.md#visual-meshes-convex-decomposition-and-collision-primitives) · [Real-to-Sim Reconstruction and Digital Twins](../15_robotics_embodied/sim2real_data.md#real-to-sim-reconstruction-and-digital-twins) · **Learn more:** [Boundary representation](https://en.wikipedia.org/wiki/Boundary_representation) · [CadQuery design principles](https://cadquery.readthedocs.io/en/latest/designprinciples.html) · [Open CASCADE modeling data](https://occt3d.com/dev/doc/overview/html/occt_user_guides__modeling_data.html)

---

### Assemblies, Kinematic Mates, and Interference Checks

**What:** An assembly places component instances and relates them with mates such as fixed, revolute, and prismatic pairs. A mate removes relative degrees of freedom; interference checks find overlapping material across the allowed assembly motion.

**Why/When:** Robot joint layouts, cable clearances, gripper travel, and tool changes should be checked before fabrication. A lightweight bounding-box pass can reject obvious collisions, followed by exact solid intersection checks for candidate poses.

**Key eq:** For component coordinates $q$, mate constraints $c(q)=0$ leave about $n_q-\mathrm{rank}(J_c)$ local degrees of freedom. Interference volume is $V_{\cap}=\mathrm{Vol}(A\cap B)$; a nonzero value indicates solid overlap.

**Example:**

```python
import math
L, post_x, post_y, post_r, link_r = 0.20, 0.14, 0.14, 0.02, 0.015
def min_dist(deg):                                             # arm segment (0,0)->(L cos, L sin) to post
    th = math.radians(deg)
    u, v = L * math.cos(th), L * math.sin(th)
    t = max(0.0, min(1.0, (post_x * u + post_y * v) / (L * L)))
    return math.hypot(post_x - t * u, post_y - t * v) - (post_r + link_r)
for deg in (0, 30, 45, 90):                                    # negative = solid interference
    print(f"{deg:2d} deg: {min_dist(deg)*1000:+6.1f} mm", "HIT" if min_dist(deg) < 0 else "clear")
#  0 deg: +105.0 mm clear | 30 deg:  +16.2 mm clear | 45 deg:  -35.0 mm HIT | 90 deg: +105.0 mm clear
```

**Gotchas & Edge Cases:**

- **Mate count is not mate rank:** Several mates can constrain the same motion and still leave another free motion. Inspect the solver's remaining degrees of freedom and move the assembly through its intended range.
- **Wrong joint axis:** A revolute mate with a flipped axis may assemble at the right pose but move in the wrong direction. Check the positive coordinate direction against the actuator convention.
- **Fixed parts are not always grounded:** A chain of fixed mates can still float as a group if no component is anchored to the world. Ground one reference component before solving.
- **Pose-only clearance misses motion:** Components that do not intersect at the nominal pose can collide during a full turn or slide. Sweep the joint range and check intermediate configurations.
- **Bounding boxes are only broad phase:** Box overlap can be a false positive for curved or sparse geometry, while coarse boxes can miss a transformed detail if frames are mixed. Confirm candidates with exact solid intersection in a common frame.
- **Coincident faces can be valid contact:** Two touching solids may have zero intersection volume while physically contacting. Use contact/clearance checks as well as overlap tests where fit matters.
- **Flexible hardware is absent:** A rigid assembly ignores cable bend, belt stretch, bearing play, and bracket deflection. Add envelopes or compliant models for parts whose motion affects clearance.
- **BOM identity can drift:** Reused components with different materials or fastener lengths may look identical in the viewport. Give instances stable part numbers and check quantities against the manufacturing bill of materials.

**See:** [Parametric B-Rep Modeling, Constraints, and Design Intent](cad_mechanical_design.md#parametric-b-rep-modeling-constraints-and-design-intent) · [Joint Definitions, Limits, Mimic Joints, and Closed Loops](robot_models_urdf_mjcf.md#joint-definitions-limits-mimic-joints-and-closed-loops) · [Forward and Inverse Kinematics and Jacobians](../15_robotics_embodied/robotics_basics.md#forward-and-inverse-kinematics-and-jacobians) · **Learn more:** [CadQuery assemblies](https://cadquery.readthedocs.io/en/latest/assy.html) · [Kinematic pair](https://en.wikipedia.org/wiki/Kinematic_pair) · [Open CASCADE Boolean operations](https://occt3d.com/dev/doc/overview/html/specification__boolean_operations.html) · [Assembly modelling](https://en.wikipedia.org/wiki/Assembly_modelling)

---

### Engineering Tolerances, Fits, and Geometric Dimensioning

**What:** A tolerance bounds allowable variation from a nominal dimension, while a fit describes the resulting clearance or interference between mating features. Geometric dimensioning and tolerancing (GD&T), standardized in systems such as ASME Y14.5 and ISO 1101, controls form, orientation, location, and runout relative to explicitly chosen datums.

**Why/When:** Bearing seats, shafts, printed holes, and robot calibration fixtures need tolerances that manufacturing can hold and assembly can absorb. Stack-up analysis predicts whether all parts fit at worst case or with a stated statistical assumption.

**Key eq:** Clearance is $C=D_h-d_s$. For independent centered tolerances $t_i$, $T_{\mathrm{wc}}=\sum_i \lvert t_i\rvert$ and $T_{\mathrm{RSS}}=\sqrt{\sum_i t_i^2}$; RSS is statistical, not a guaranteed bound.

**Example:**

```python
import numpy as np
hole = (20.000, 20.021)                                        # ISO 286 20 mm H7 hole (mm)
g6, p6 = (19.980, 19.993), (20.022, 20.035)                    # clearance vs interference shaft
print("H7/g6:", [round((a - b) * 1000) for a, b in [(hole[0], g6[1]), (hole[1], g6[0])]])  # H7/g6: [7, 41]
print("H7/p6:", [round((a - b) * 1000) for a, b in [(hole[0], p6[1]), (hole[1], p6[0])]])  # H7/p6: [-35, -1]
t = np.array([0.05, 0.02, 0.01])                               # bilateral part tolerances (mm)
wc, rss = t.sum(), float(np.sqrt((t**2).sum()))
draws = np.random.default_rng(0).uniform(-t, t, size=(20000, 3)).sum(axis=1)
print("wc/rss:", round(float(wc), 3), round(rss, 3), "exceed_rss_%:", round(float((np.abs(draws) > rss).mean() * 100), 2))
# wc/rss: 0.08 0.055 exceed_rss_%: 6.37
```

**Gotchas & Edge Cases:**

- **Fit code needs nominal size:** For a 20 mm basic size (ISO 286 range over 18 to 30 mm), H7 gives a 20.000–20.021 mm hole; g6 gives a 19.980–19.993 mm shaft (7–41 µm clearance); p6 gives a 20.022–20.035 mm shaft (1–35 µm interference). Check the limits for the actual nominal diameter rather than treating letters as fixed micrometers.
- **Worst case versus RSS:** Worst-case adds absolute limits and guarantees assembly if inputs are bounded; RSS assumes independent statistical variation. Do not report RSS as a guaranteed maximum stack.
- **Datum chain drift:** Locating each feature from the previous one accumulates position error. Reference functionally related features to a shared datum scheme and inspect the same setup used to manufacture them.
- **Size tolerance is not position tolerance:** A hole can meet its diameter tolerance and still miss the mating bolt pattern. Add positional, perpendicularity, or profile controls when the function depends on them.
- **Clearance is not running clearance:** Surface finish, coatings, temperature, lubrication, and deflection consume nominal gap. Budget these effects for moving bearings and sliding joints.
- **Thermal expansion changes fit:** Dissimilar materials can change clearance after temperature rise. Estimate differential growth over the operating range and test at the relevant temperatures.
- **Process capability has limits:** A tolerance tighter than the machine, tool, or inspection process can reliably hold raises cost without improving function. Match each dimension to a process capability and measurement plan.
- **Over-tolerancing constrains assembly:** Treating every dimension as critical creates an unmanufacturable drawing and unnecessary rejection. Apply tight controls only to interfaces and functional datums.

**See:** [Assemblies, Kinematic Mates, and Interference Checks](cad_mechanical_design.md#assemblies-kinematic-mates-and-interference-checks) · [Joint Definitions, Limits, Mimic Joints, and Closed Loops](robot_models_urdf_mjcf.md#joint-definitions-limits-mimic-joints-and-closed-loops) · **Learn more:** [Engineering fit](https://en.wikipedia.org/wiki/Engineering_fit) · [Geometric dimensioning and tolerancing](https://en.wikipedia.org/wiki/Geometric_dimensioning_and_tolerancing) · [Tolerance analysis](https://en.wikipedia.org/wiki/Tolerance_analysis) · [ISO IT grades](https://en.wikipedia.org/wiki/IT_Grade)

---

### Structural Sizing, Beams, Buckling, and Fatigue

**What:** Structural sizing checks stress, deflection, stability, and cyclic life under the forces and constraints a part will actually see. Beam theory gives useful first estimates; local joints, notches, material direction, and load uncertainty often set the real margin.

**Why/When:** A robot arm, end-effector, or sensor mount can lose positioning accuracy or fail even when its motor has adequate torque. Use analytical sizing to choose a section, then validate critical parts with testing or finite-element analysis.

**Key eq:** For a tip-loaded Euler-Bernoulli cantilever, $\delta=F L^3/(3 E I)$ with rectangular-section $I=b h^3/12$. Ideal Euler column load is $P_{\mathrm{cr}}=\pi^2 E I/(K L)^2$. For an elastic notch, $\sigma_{\max}=K_t\sigma_{\mathrm{nom}}$, where $K_t$ is the theoretical stress-concentration factor.

**Example:**

```python
import math
F, L, E, b, h = 5.0, 0.30, 69e9, 0.020, 0.003                  # aluminum 20 mm x 3 mm cantilever
def deflect(width, depth):
    I = width * depth**3 / 12
    return I, F * L**3 / (3 * E * I)
I_flat, d_flat = deflect(b, h)                                 # bending the thin way (h=3 mm)
I_edge, d_edge = deflect(h, b)                                 # rotated 90 deg on edge: (20/3)^2 stiffer
print("flat mm:", round(d_flat * 1000, 2), "edge mm:", round(d_edge * 1000, 2), "ratio:", round(d_flat / d_edge, 1))
# flat mm: 14.49 edge mm: 0.33 ratio: 44.4
pcr = lambda K: math.pi**2 * E * I_flat / (K * L)**2
print("P_cr pinned:", round(pcr(1.0), 1), "cantilever:", round(pcr(2.0), 1))  # P_cr pinned: 340.5 cantilever: 85.1
```

**Gotchas & Edge Cases:**

- **Cantilever length cubes:** Doubling $L$ multiplies tip deflection by eight at fixed load and section. Shorten the load path before increasing motor torque or adding material everywhere.
- **Section height dominates bending:** Since $I=b h^3/12$, changing the section orientation can greatly change stiffness. Check which physical dimension is the bending depth.
- **Euler assumptions are narrow:** The critical-load formula assumes an initially straight, elastic, slender column with ideal end conditions. Imperfections, yielding, eccentric force, and joint compliance lower real buckling capacity.
- **End condition changes $K$:** The effective-length factor depends on rotational and lateral restraint. Choosing an optimistic $K$ can overstate buckling load quadratically.
- **Stress concentration starts cracks:** Sharp notches and holes raise local cyclic stress above nominal beam stress. Use realistic radii, stress concentration factors, and mesh refinement around the feature.
- **Fatigue is cycle dependent:** A static yield check does not establish life under reversing or repeated loads. Use the material's S-N data and include mean stress, surface finish, and reliability assumptions.
- **Printed material is anisotropic:** FDM strength differs along roads, between roads, and across layer planes. Orient the part so peak tensile and peel loads do not pull layers apart, then test representative coupons.
- **Loads are uncertain:** Payload, impact, cable force, and fastener preload can exceed a nominal static case. Analyze load combinations and state a safety factor tied to the uncertainty.

**See:** [DFM for 3D Printing, CNC Machining, and Fasteners](cad_mechanical_design.md#dfm-for-3d-printing-cnc-machining-and-fasteners) · [Mass, Center of Mass, and Inertia Tensors in Robot Models](robot_models_urdf_mjcf.md#mass-center-of-mass-and-inertia-tensors-in-robot-models) · **Learn more:** [Euler-Bernoulli beam theory](https://en.wikipedia.org/wiki/Euler%E2%80%93Bernoulli_beam_theory) · [Euler's critical load](https://en.wikipedia.org/wiki/Euler%27s_critical_load) · [Fatigue](https://en.wikipedia.org/wiki/Fatigue_(material)) · [Second moment of area](https://en.wikipedia.org/wiki/Second_moment_of_area)

---

### DFM for 3D Printing, CNC Machining, and Fasteners

**What:** Design for manufacturing (DFM) shapes a part around the process that will make it, including tool access, layer direction, tolerances, and assembly method. Fasteners need enough engagement and preload to carry the joint load without stripping, loosening, or crushing the clamped parts.

**Why/When:** Robot prototypes often combine printed structures, machined interfaces, and repeatedly serviced joints. Process-aware geometry reduces rework and keeps real stiffness and calibration close to the CAD model.

**Key eq:** Approximate bolt tightening torque is $T=K F_p d$, where $K$ is a nut factor, $F_p$ preload, and $d$ nominal diameter. A round CNC internal corner needs $r$ at least the cutter radius; FDM strength depends on layer orientation as well as material.

**Example:**

```python
torque, d = 5.0, 0.005                                         # M5 bolt tightened to 5.0 N m
preloads = [round(torque / (K * d)) for K in (0.15, 0.20, 0.25)]   # dry/lubed/rough nut factor K
spread = (max(preloads) - min(preloads)) / min(preloads) * 100
print("preloads N:", preloads, "spread%:", round(spread, 1))   # preloads N: [6667, 5000, 4000] spread%: 66.7
tool_r, pocket_r = 5.0, 3.0                                    # 10 mm end mill vs 3 mm CAD fillet (mm)
# Remaining uncut corner depth along the 45-deg diagonal
uncut = (tool_r - pocket_r) * (2**0.5 - 1)
print("tool_r>pocket_r:", tool_r > pocket_r, "uncut_mm:", round(uncut, 2))  # tool_r>pocket_r: True uncut_mm: 0.83
```

**Gotchas & Edge Cases:**

- **FDM anisotropy and overhangs:** Layer interfaces are weaker in peel or tension than in-plane roads, and unsupported-overhang limits depend on printer, material, cooling, and geometry. Orient peak tensile loads in-plane; chamfer or reorient overhangs, or use supports when printer-specific tests require them.
- **Heat-set inserts need bosses:** An insert placed too close to an edge or into a thin wall can split the print during installation or pull out under load. Follow insert-specific hole and boss dimensions and leave adequate wall thickness.
- **Printed hole size varies:** Shrinkage, extrusion width, and orientation change hole dimensions. Print a gauge coupon and specify a reamed or drilled finishing step for precision fits.
- **CNC inside corners need radius:** A rotating cutter cannot make a perfectly sharp internal corner. Use a radius no smaller than the tool radius or add a relief that clears the mating part.
- **Deep narrow pockets cost more:** Long-reach end mills deflect and chatter as pocket depth grows relative to cutter diameter; there is no universal depth-to-diameter cutoff. Use the shortest, largest tool that reaches, open the pocket, or split the design.
- **Preload is not torque itself:** Friction scatter means the same tightening torque can produce different clamp force. Use a controlled tightening method and account for joint stiffness and service loads.
- **Thread engagement depends on material:** A universal engagement length is unsafe across aluminum, steel, and polymer. Check the tapped material's stripping strength and use inserts in soft or repeatedly serviced parts.
- **Fasteners can loosen under motion:** Transverse vibration, joint slip, and thermal cycling reduce clamp load. Keep the joint clamped, use an appropriate locking method, and avoid relying on thread locker to fix poor geometry.

**See:** [Structural Sizing, Beams, Buckling, and Fatigue](cad_mechanical_design.md#structural-sizing-beams-buckling-and-fatigue) · [Assemblies, Kinematic Mates, and Interference Checks](cad_mechanical_design.md#assemblies-kinematic-mates-and-interference-checks) · **Learn more:** [FDM design guidance](https://www.hubs.com/knowledge-base/how-design-parts-fdm-3d-printing/) · [CNC machining design guidance](https://www.hubs.com/knowledge-base/how-design-parts-cnc-machining/) · [Bolted joint](https://en.wikipedia.org/wiki/Bolted_joint) · [Screw thread](https://en.wikipedia.org/wiki/Screw_thread)
