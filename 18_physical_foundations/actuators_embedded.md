# Actuators and Embedded Systems
> Scope: motor constants and heat, gearboxes and reflected inertia, PWM drivers and current loops, encoders, IMUs, load cells and touch sensors, and the buses that connect them · **Related:** [README.md](README.md) · [basic_electronics.md](basic_electronics.md) · [robot_models_urdf_mjcf.md](robot_models_urdf_mjcf.md) · [robotics_basics.md](../15_robotics_embodied/robotics_basics.md) · **Source:** ODrive, SimpleFOC, MuJoCo, Linux kernel and Texas Instruments documentation + Modern Robotics (Lynch and Park)

### Brushed DC, BLDC, and Stepper Motor Physics

**What:** Motor torque is proportional to current, and a spinning motor generates a voltage (back-EMF) proportional to its speed. Brushed motors switch their windings mechanically, brushless ones (BLDC) need electronics to do it, and steppers move in fixed steps, usually without any position feedback.

**Why/When:** These relations set how strong, how fast and how hot a joint can get. Use them for simulator limits, for motor selection, and to explain why a motor overheats while the robot stands still.

**Key eq:** $K_v$ is the speed constant in RPM/V, $K_t$ the torque constant in N·m/A for DC or six-step current, $\tau$ the torque (not a time constant), $\omega$ the speed in rad/s, $V$, $I$ and $R$ the voltage, current and resistance between two terminals. $K_m$ in N·m/√W compares motors independently of their winding:

$$
K_t = \frac{30}{\pi K_v}, \qquad \tau = K_t I, \qquad V = I R + K_t \omega
$$

$$
P_{\mathrm{heat}} = I^2 R, \qquad P_{\mathrm{shaft}} = \tau \omega, \qquad K_m = \frac{K_t}{\sqrt{R}}
$$

| Motor | What turns the field | Strength | Main trap |
| --- | --- | --- | --- |
| Brushed DC | Brushes and a commutator | Two wires, easy to drive | Brushes wear out and spark |
| Brushless (BLDC, PMSM) | Electronics that follow the rotor angle | High torque for its weight, no brushes | A wrong angle costs torque |
| Stepper | A driver that steps the phases in order | Holds a position without a sensor | Loses steps silently, and torque falls with speed |

**Example:**

```python
import math
kv, r, v = 100.0, 0.1, 24.0                                # RPM/V, ohms, volts
kt = 30 / (math.pi * kv)                                   # N*m per ampere
print(round(kt, 4), round(kv * v), round(kv * v * math.pi / 30, 1))  # 0.0955 2400 251.3
def full_voltage(rpm):                                     # amperes, N*m, watts of heat, watts at the shaft
    w = rpm * math.pi / 30                                 # rad/s
    i = (v - kt * w) / r
    return [round(x, 1) for x in (i, kt * i, i**2 * r, kt * i * w)]
print(full_voltage(0), full_voltage(1200))                 # [240.0, 22.9, 5760.0, 0.0] [120.0, 11.5, 1440.0, 1440.0]
print(full_voltage(2280))                                  # [12.0, 1.1, 14.4, 273.6]
foc_peak, foc_rms = kt * math.sqrt(3) / 2, kt * math.sqrt(3 / 2)  # same motor, N*m per peak or RMS phase ampere
print(round(foc_peak, 4), round(foc_rms, 4))               # 0.0827 0.117
```

**Gotchas & Edge Cases:**

- **$K_v$ is not an SI unit:** it is RPM per volt. Treating $1 / K_v$ as the torque constant gives 0.01 instead of 0.0955 N·m/A, a torque 9.5 times too small. Convert RPM to rad/s ($\times \pi / 30$) before any power or energy formula.
- **$K_t$ depends on how amperes are counted:** $9.55 / K_v$ fits brushed motors and six-step drives. Field-oriented control (FOC) that counts peak phase amperes gets $8.27 / K_v$, the value ODrive's manual gives, and RMS phase amperes give $11.7 / K_v$. Confusing peak with RMS changes the torque by a factor of 1.41, so check which one your driver reports.
- **Holding still makes heat:** at zero speed all electrical power becomes $I^2 R$, and double torque means four times the heat. Rate a motor by RMS torque: 20 N·m for 10% of the time and 2 N·m otherwise averages 3.8 N·m, but heats like a steady 6.6 N·m.
- **Stall is close to a short circuit:** the example motor draws 240 A and turns 5760 W into heat when it is blocked at full voltage. Set the driver's current limit before the first power-up.
- **Hot copper makes even more heat:** its resistance rises about 0.39% per °C, so a winding 80 °C warmer has 31% more, and the magnets weaken as well. Limit current by measured or modeled winding temperature.
- **Back-EMF eats the voltage:** at 95% of its no-load speed the example motor has 1.1 N·m left out of 22.9, and a sagging battery lowers that further. Check the torque at the speed you need, not the stall torque on the product page.
- **A lower $K_v$ is not a stronger motor:** twice the turns of wire with half the cross section doubles $K_t$ but quadruples $R$, so the heat for a given torque stays the same. Compare $K_m$ and weight instead.
- **Steppers lose steps silently:** if the load exceeds the torque at that speed, the position stays wrong until the next homing. Microstepping does not help: at 1/16 steps, being one microstep off produces only 9.8% of the holding torque, so friction swallows small moves. Keep a wide margin or add an encoder.
- **Rotor angle errors multiply:** the electrical angle is the mechanical angle times the number of pole pairs. An encoder offset of 2° on a motor with 21 pole pairs is 42° electrical and costs 26% of the torque. Recalibrate whenever the encoder or magnet has been moved.

**See:** [PWM, Motor Drivers, and Current Sensing Loops](#pwm-motor-drivers-and-current-sensing-loops) · [Gearboxes, Transmissions, and Reflected Inertia](#gearboxes-transmissions-and-reflected-inertia) · [Power Rails, Regulators, Batteries, and Grounding](basic_electronics.md#power-rails-regulators-batteries-and-grounding) · [Actuator Models, Transmission Tags, and Calibration Validation](robot_models_urdf_mjcf.md#actuator-models-transmission-tags-and-calibration-validation) · [State Estimation, Contact Dynamics, and Safety Limits](../15_robotics_embodied/robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) · **Learn more:** [Controller and torque constant (ODrive)](https://docs.odriverobotics.com/v/latest/manual/control.html) · [FOC theory (SimpleFOC)](https://docs.simplefoc.com/foc_theory) · [Motor constants](https://en.wikipedia.org/wiki/Motor_constants) · [Stepper motor](https://en.wikipedia.org/wiki/Stepper_motor)

---

### Gearboxes, Transmissions, and Reflected Inertia

**What:** A gearbox with ratio $N$ trades speed for torque: the joint turns $N$ times slower than the motor, with up to $N$ times the torque. The rotor's inertia, felt at the joint, grows with $N^2$. High ratios therefore make small motors strong, but also hard to push back and rough on impact.

**Why/When:** The ratio decides whether a joint can feel contact or only track positions. It also sets the `armature` value a simulator needs, so look here when a policy moves well in simulation and sluggishly on hardware.

**Key eq:** $N$ is motor speed over joint speed (not ADC bits), $\eta$ the efficiency, $J_m$ the inertia of the rotor and $J_L$ that of the load about the joint, both in kg·m². $N_{\mathrm{best}}$ gives the highest acceleration for a fixed motor torque, $k$ is the torsional stiffness of the gearbox in N·m/rad, and $f_{\mathrm{res}}$ the resonance of the load on that spring in Hz with the motor held still. Subscripts $m$ and $j$ mean motor and joint:

$$
\tau_j = \eta N \tau_m, \qquad \omega_j = \frac{\omega_m}{N}, \qquad J_j = J_L + N^2 J_m
$$

$$
N_{\mathrm{best}} = \sqrt{\frac{J_L}{J_m}}, \qquad f_{\mathrm{res}} = \frac{1}{2 \pi} \sqrt{\frac{k}{J_L}}
$$

| Transmission | Ratio per stage | Strength | Main trap |
| --- | --- | --- | --- |
| Planetary | Up to about 10:1 | About 3% loss per stage, easy to push back at low ratios | Backlash |
| Strain wave (harmonic) | 30:1 to 320:1 | Almost no backlash in a small package | Twists like a spring, high friction |
| Cycloidal | Up to 119:1 | Very low backlash, high torque for its size | Vibration if the disc is not balanced |
| Belt or cable | Low | Smooth, no backlash, motor can sit away from the joint | Stretches and loses tension |
| Worm or lead screw | High | Often holds a load without power | Wastes power, hard or impossible to push back |

**Example:**

```python
import math
def joint(n, j_motor, t_motor, t_friction, eta, j_load=2.0 * 0.35**2):  # SI units; load is 2 kg at 0.35 m
    reflected, torque = n**2 * j_motor, eta * n * t_motor
    return [float(f"{x:.3g}") for x in (reflected, torque, torque / (j_load + reflected), n * t_friction)]
# reflected inertia in kg*m^2, joint torque in N*m, acceleration in rad/s^2, friction felt at the joint in N*m
print(joint(6, 8e-5, 3.0, 0.02, 0.95))                     # [0.00288, 17.1, 69.0, 0.12]
print(joint(100, 2e-5, 0.3, 0.01, 0.75))                   # [0.2, 22.5, 50.6, 1.0]
best = math.sqrt(2.0 * 0.35**2 / 2e-5)                     # ratio with the highest acceleration for the small motor
print(round(best, 1), round(best * 3.0 * 30 / math.pi))    # 110.7 3171
```

**Gotchas & Edge Cases:**

- **Reflected inertia grows with the square of the ratio:** a tiny rotor of 2e-5 kg·m² behind 100:1 acts like 0.2 kg·m² at the joint, as if the 0.35 m link carried another 1.6 kg at its end. Using $N$ instead of $N^2$ gives a value 100 times too small.
- **Simulators leave it out unless told:** MuJoCo's `armature` is this reflected inertia, and it is zero by default. Without it the simulated joint is far too light, and policies learn motions the real one cannot follow. Setting it also makes the simulation more stable.
- **Friction hides contact:** 0.01 N·m of friction at the 100:1 rotor becomes 1 N·m at the joint, so a push below about 2.9 N at the end of the link moves nothing and never shows in the motor current. Use a joint torque sensor or a lower ratio for force control.
- **Backlash is a dead zone:** 10 arcminutes of play is 1.45 mm at 0.5 m, and an encoder on the motor side cannot see it. Preload the joint, or put a second encoder on the output.
- **Stiff gears still twist:** at 10,000 N·m/rad, a torque of 50 N·m bends the joint by 5 mrad, or 2.5 mm at 0.5 m. With the load in the example that spring resonates at 32 Hz while the motor is held still, and at 48 Hz with a free 100:1 rotor. Keep the bandwidth of the position loop well below both.
- **Efficiency differs by direction:** if friction takes the same share of torque both ways, a gearbox that is 75% efficient forward returns only 67% when pushed back ($2 - 1 / \eta$). At 50% or less it locks itself. Do not use that as a safety brake, because vibration can release it.
- **Impacts hit the gear teeth:** at 3 rad/s the 100:1 rotor stores 0.9 J, almost as much as the link with 1.1 J, and the motor cannot react in time. Legged robots often use low ratios for this reason. Otherwise limit speed near contact.
- **The best ratio may be too fast for the motor:** 110.7:1 asks for 3,171 RPM at only 3 rad/s of joint speed. Check that speed against $K_v$ and the voltage of a sagging battery.
- **Ratio and sign are easy to get wrong:** a planetary stage with a fixed ring has a ratio of 1 plus ring teeth over sun teeth, so 72 and 24 teeth give 4:1, not 3:1. Strain wave and cycloidal outputs usually turn opposite to their input. Command one small positive move and watch the joint.

**See:** [Brushed DC, BLDC, and Stepper Motor Physics](#brushed-dc-bldc-and-stepper-motor-physics) · [Actuator Models, Transmission Tags, and Calibration Validation](robot_models_urdf_mjcf.md#actuator-models-transmission-tags-and-calibration-validation) · [Lagrangian Mechanics and the Manipulator Equation](rigid_body_physics.md#lagrangian-mechanics-and-the-manipulator-equation) · [Control Loops, PID, Impedance, and Whole-Body Control](../15_robotics_embodied/robotics_basics.md#control-loops-pid-impedance-and-whole-body-control) · [Domain Randomization and System Identification](../15_robotics_embodied/sim2real_data.md#domain-randomization-and-system-identification) · **Learn more:** [Actuation, Gearing, and Friction (Modern Robotics 8.9)](https://modernrobotics.northwestern.edu/nu-gm-book-resource/8-9-actuation-gearing-and-friction/) · [Joint armature (MuJoCo XML reference)](https://mujoco.readthedocs.io/en/stable/XMLreference.html) · [Strain wave gearing](https://en.wikipedia.org/wiki/Strain_wave_gearing) · [Cycloidal drive](https://en.wikipedia.org/wiki/Cycloidal_drive) · [Epicyclic gearing](https://en.wikipedia.org/wiki/Epicyclic_gearing)

---

### PWM, Motor Drivers, and Current Sensing Loops

**What:** A motor driver switches the supply on and off thousands of times per second, and the winding inductance smooths the result into a nearly steady current. A fast control loop measures that current and corrects the duty cycle. Since torque follows current, this loop is what makes a motor obey torque commands.

**Why/When:** It runs underneath every torque, impedance and position controller. If a joint whines, jitters or is inaccurate at low torque, check the current measurement and this loop before tuning the outer ones.

**Key eq:** $D$ is the duty cycle of a driver that switches between 0 V and the supply $V_s$, $f$ its PWM frequency and $\Delta I$ the peak-to-peak current ripple. $L$ and $R$ are the winding inductance and resistance, $t_d$ the dead time, and $K_p$ and $K_i$ the gains of a PI current controller with bandwidth $\omega_c$ in rad/s:

$$
V_{\mathrm{avg}} = D V_s, \qquad \Delta I = \frac{V_s D (1 - D)}{L f}, \qquad \Delta V_{\mathrm{dead}} = V_s t_d f
$$

$$
K_p = \omega_c L, \qquad K_i = \omega_c R
$$

**Example:**

```python
import math
V, R, L, fs = 24.0, 0.1, 100e-6, 20e3                      # volts, ohms, henries, PWM and control rate in hertz
print([round(V * 0.5 * (1 - 0.5) / (L * f), 2) for f in (5e3, 20e3, 80e3)])  # [12.0, 3.0, 0.75]
def step_to_10_amps(bandwidth_hz):                         # PI current loop whose voltage arrives one sample late
    wc, decay = 2 * math.pi * bandwidth_hz, math.exp(-R / (L * fs))
    i, integral, u, trace = 0.0, 0.0, 0.0, []
    for _ in range(400):
        integral += wc * R * (10 - i) / fs                 # Ki = wc * R, Kp = wc * L
        i, u = decay * i + (1 - decay) / R * u, max(-V, min(V, wc * L * (10 - i) + integral))
        trace.append(i)
    return round(max(trace), 1), round(max(trace[-20:]) - min(trace[-20:]), 1)  # peak, swing left at the end
print(step_to_10_amps(1000), step_to_10_amps(2000), step_to_10_amps(5000))  # (10.3, 0.0) (15.1, 0.0) (22.8, 24.9)
```

**Gotchas & Edge Cases:**

- **Duty cycle is not torque:** it sets a voltage. At 50% duty a 24 V, 0.1 Ω motor with a $K_v$ of 100 RPM/V draws 120 A when blocked and nothing at 1200 RPM. Close a current loop if you need torque. Some drivers also define 50% duty as zero volts, so read the manual first.
- **PWM frequency is a compromise:** 5 kHz leaves 12 A of ripple and an audible whine, while 80 kHz cuts it to 0.75 A with 16 times the switching loss. Ripple also heats: 12 A peak to peak on top of 10 A adds 12% copper loss and no average torque. Switching between plus and minus the supply doubles the ripple.
- **Shunt placement trades observability for common-mode range:** a low-side shunt sees phase current only while its low FET is on, which is 2.5 µs at 95% duty and 20 kHz, so trigger mid-window. Inline phase shunts can measure through more switching states but need an amplifier with the full switching common-mode range and fast recovery; a single bus-side high-side shunt measures supply current rather than each phase current.
- **Shunts trade range for resolution:** 1 mΩ with a gain of 20 reads 40 mA per code on a 12-bit, 3.3 V ADC and saturates at 82.5 A when zero sits at mid-scale. A saturated reading hides an overcurrent. Measure the zero offset with the bridge off at every start.
- **Dead time bends low voltages:** 500 ns at 20 kHz removes 0.24 V from a 24 V bridge. That is worth 2.4 A in a 0.1 Ω winding, and its sign flips with the current, so torque stutters around zero. Use dead-time compensation.
- **Gains need rad/s and matching units:** putting a bandwidth in Hz into $K_p = \omega_c L$ makes the loop 6.3 times too slow. Datasheets often list $R$ and $L$ between two terminals, which is twice the phase value of a star-wound motor. Use the pair your controller expects.
- **Delay caps the bandwidth:** with one sample of delay at 20 kHz, a 1 kHz loop overshoots by 3%, a 2 kHz loop by 51%, and above about 3.1 kHz it never settles. Aim for 1/20 of the control rate, and keep each outer loop several times slower than the one inside it.
- **Servo pulses are not a duty cycle:** hobby servos and speed controllers read the width of a pulse, commonly 1 to 2 ms repeated every 20 ms. Sending them a motor PWM signal does nothing useful and can jam a servo against its stop.
- **Battery current is not motor current:** at 10% duty, 50 A in the winding takes only about 5 A from the battery. A battery-side fuse or limit therefore does not protect the winding. Limit both.

**See:** [Brushed DC, BLDC, and Stepper Motor Physics](#brushed-dc-bldc-and-stepper-motor-physics) · [Diodes, MOSFETs, and H-Bridge Switching](basic_electronics.md#diodes-mosfets-and-h-bridge-switching) · [Op-Amps, ADCs, and Sensor Signal Conditioning](basic_electronics.md#op-amps-adcs-and-sensor-signal-conditioning) · [Control Loops, PID, Impedance, and Whole-Body Control](../15_robotics_embodied/robotics_basics.md#control-loops-pid-impedance-and-whole-body-control) · [Discretization with Zero-Order Hold and Bilinear Transform](../13_state_space_models/ssm_foundations.md#discretization-with-zero-order-hold-and-bilinear-transform) · **Learn more:** [Low-side current sensing (SimpleFOC)](https://docs.simplefoc.com/low_side_current_sense) · [Inline current sensing (SimpleFOC)](https://docs.simplefoc.com/inline_current_sense) · [Controller structure and gains (ODrive)](https://docs.odriverobotics.com/v/latest/manual/control.html) · [Field-oriented control](https://en.wikipedia.org/wiki/Field-oriented_control)

---

### Encoders, IMUs, Load Cells, and Tactile Transducers

**What:** These sensors turn angle, motion, force and touch into small electrical signals. Each has a typical error: encoders round, gyroscopes drift, load cells react to temperature and side loads, and soft tactile skins creep. The type of error decides how to calibrate, filter and combine them.

**Why/When:** Proprioception, state estimation and contact detection all start here. If a policy works in simulation but not on the robot, compare these errors with the perfect readings it was trained on.

**Key eq:** $n$ is the number of lines on an incremental encoder, $\Delta \theta$ the angle of one count and $T$ the sample time, so $\delta \omega$ is the velocity of one count per sample. $S$ is the Wheatstone bridge's rated differential full-scale sensitivity in V/V at its rated load $F_{\mathrm{max}}$, with supply $V_{\mathrm{ex}}$ and actual load $F$. $b_a$ in m/s² and $b_g$ in rad/s are constant accelerometer and gyro biases, $g$ is gravity and $t$ the time without correction:

$$
\Delta \theta = \frac{2 \pi}{4 n}, \qquad \delta \omega = \frac{\Delta \theta}{T}, \qquad V_{\mathrm{cell}} = S V_{\mathrm{ex}} \frac{F}{F_{\mathrm{max}}}
$$

$$
\mathrm{tilt \ error} = b_g t, \qquad \mathrm{position \ error} \approx \frac{1}{2} b_a t^2 + \frac{1}{6} g b_g t^3
$$

| Sensor | What it measures | Typical error | First fix |
| --- | --- | --- | --- |
| Incremental encoder | Change of angle | Rounds to one count, forgets its zero without power | Home on the index pulse |
| Absolute encoder | Angle within one turn | An off-center magnet adds an error that repeats every turn | Calibrate against a reference over one turn |
| IMU | Turn rate and specific force | Bias that drifts with time and temperature | Average at rest, then fuse with other sensors |
| Load cell, force-torque sensor | Strain in a metal part | Temperature, creep, side loads | Tare often, load it along its axis |
| Tactile skin or gel | Pressure or deformation | Hysteresis and wear | Use changes, recalibrate often |

**Example:**

```python
import math
count = 2 * math.pi / (4 * 1024)                           # 1024 lines with four edges each, in rad
# milliradians per count, then rad/s if one count arrives within a 1 ms sample
print(round(1e3 * count, 3), round(count / 1e-3, 2))       # 1.534 1.53
g, gyro, acc = 9.81, math.radians(0.01), 0.005 * 9.81      # biases of 0.01 degrees/s and 5 mg
drift = lambda t: [round(acc * t**2 / 2, 2), round(g * gyro * t**3 / 6, 2)]  # meters from each bias
print(drift(10), drift(60))                                # [2.45, 0.29] [88.29, 61.64]
lsb, full_scale = 3.3 / 2**12, 0.002 * 5.0                 # ADC step; 2 mV/V load cell on 5 V, rated for 98.1 N
print([round(98.1 * lsb / (full_scale * gain), 2) for gain in (1, 200)])  # [7.9, 0.04]
```

**Gotchas & Edge Cases:**

- **Lines and counts differ by 4:** 1024 lines, often sold as 1024 PPR, give 4096 counts per turn because each line has four edges. CPR can mean either number. Turn the shaft once by hand and read the counter.
- **Velocity from counts is coarse:** at 1 kHz one count reads as 1.53 rad/s, so slow motion jumps between 0 and 1.53. Measure the time between edges, or estimate velocity with a filter.
- **Fast shafts lose counts:** 4096 counts per turn at 6000 RPM is 409,600 edges per second. Software interrupts miss some, and the error stays for good. Use the timer's hardware quadrature mode, and compare with the index pulse once per turn.
- **An absolute encoder on the motor does not know the joint:** behind a 100:1 gearbox, one reading fits 100 different joint angles after power-up. Add an encoder on the output, or home the joint at start.
- **Accelerometers measure specific force, not acceleration:** at rest they read 9.81 m/s² upward, and in free fall zero. A 1° tilt error leaks 0.17 m/s² into the horizontal axes. Mounted 0.1 m off the rotation axis, one also reads 10 m/s² at 10 rad/s.
- **Small biases become large errors:** a gyro bias of 0.01 °/s is only 0.6° of tilt after 60 s, but it misdirects gravity and puts the position off by 62 m. Never integrate an IMU alone for more than a few seconds.
- **IMU noise changes with averaging time:** 0.005 °/s/√Hz and 0.3 °/√h are the same gyro noise density under the usual convention. Use Allan variance, usually plotted as Allan deviation, on long stationary logs to distinguish angle random walk, bias instability, and rate random walk before filling in a filter's noise matrix.
- **Load cells give millivolts:** wired straight to the ADC, the 10 kg cell in the example resolves 7.9 N per code, and 0.04 N with a gain of 200. Tare before each run and keep cables from pulling on it, because they read as force.
- **Tactile signals are not calibrated forces:** soft skins read differently while pressed and released, and drift under constant load. Piezoelectric elements cannot hold a static force at all. A 60 fps camera inside a gel fingertip sees contact only every 17 ms, which can miss the start of a slip.

**See:** [Op-Amps, ADCs, and Sensor Signal Conditioning](basic_electronics.md#op-amps-adcs-and-sensor-signal-conditioning) · [State Estimation, Contact Dynamics, and Safety Limits](../15_robotics_embodied/robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) · [Action Spaces, Proprioception, and State Representations](../15_robotics_embodied/robotics_basics.md#action-spaces-proprioception-and-state-representations) · [Tactile, Force, and Audio Multimodal Embodied Foundation Models](../17_frontier/robotics_vla.md#tactile-force-and-audio-multimodal-embodied-foundation-models) · **Learn more:** [DIGIT tactile sensor](https://arxiv.org/abs/2005.14679) · [Incremental encoder](https://en.wikipedia.org/wiki/Incremental_encoder) · [Inertial measurement unit](https://en.wikipedia.org/wiki/Inertial_measurement_unit) · [Allan variance](https://en.wikipedia.org/wiki/Allan_variance) · [Load cell](https://en.wikipedia.org/wiki/Load_cell)

---

### UART, I2C, SPI, CAN, and Real-Time Embedded Buses

**What:** Embedded buses carry commands and measurements between the computer, microcontrollers, motor drivers and sensors. The advertised bit rate is only part of the story: framing, addresses, checksums and waiting take their share. A control loop depends on the worst-case arrival time, not on the average.

**Why/When:** The bus often limits how fast joints can be controlled. Do this calculation before you decide how many motors share a bus or what rate the loop runs at.

**Key eq:** For a CAN frame with an 11-bit ID and $n$ data bytes (0 to 8), the floor term counts the worst case of stuff bits, and 47 includes the 3 bits between frames. A control cycle sends $m$ frames at bit rate $r$:

$$
\mathrm{bits} \le 8 n + 47 + \left\lfloor \frac{34 + 8 n - 1}{4} \right\rfloor, \qquad t_{\mathrm{cycle}} = \frac{m \cdot \mathrm{bits}}{r}, \qquad \mathrm{efficiency} = \frac{8 n}{\mathrm{bits}}
$$

| Bus | Speed | Use it for | Main trap |
| --- | --- | --- | --- |
| UART | Agreed by both sides, often 115.2 kbit/s | Debug ports, GPS, simple servos | No clock line and no checksum |
| I2C | 100 or 400 kbit/s, up to 1 Mbit/s in fast-mode plus | Slow sensors on the same board | One stuck device blocks everyone |
| SPI | Set by the chip, often 10 Mbit/s or more | Fast IMUs, ADCs and encoders | One select wire per device, short cables |
| CAN 2.0 | Up to 1 Mbit/s below 40 m | Motor drivers along a limb | 8 data bytes per frame |
| CAN FD | Up to 1 Mbit/s for the ID, 5 Mbit/s for data (8 with SIC transceivers) | Many joints, 64-byte frames | Every node must support it |
| EtherCAT | 100 Mbit/s, cycles of 100 µs or less | Many axes in tight sync | Needs special chips in the devices |

**Example:**

```python
def can_bits(n, stuffed=True):                             # 11-bit ID, n data bytes, 3 bits between frames
    return 8 * n + 47 + ((34 + 8 * n - 1) // 4 if stuffed else 0)
print(can_bits(8, stuffed=False), can_bits(8), round(64 / can_bits(8), 2))  # 111 135 0.47
def cycle_ms(joints, bit_rate=1e6):                        # one command and one reply per joint
    return 2 * joints * can_bits(8) / bit_rate * 1e3
print(round(cycle_ms(3), 2), round(cycle_ms(7), 2), round(1e3 / cycle_ms(7)))  # 0.81 1.89 529
uart = 64 * 10 / 115200                                    # 64 bytes, each with a start and a stop bit
i2c = (9 * (3 + 14) + 3) / 400e3                           # read 14 bytes after 3 bytes of address and register
spi = 8 * (1 + 14) / 10e6                                  # the same read over SPI at 10 MHz
print([round(1e3 * t, 3) for t in (uart, i2c, spi)])       # [5.556, 0.39, 0.012]
```

**Gotchas & Edge Cases:**

- **Bit rate is not data rate:** in the worst case, CAN at 1 Mbit/s carries 59 kB/s of data, or 47%. A UART at 115,200 baud carries 11.5 kB/s, because every byte takes ten bits.
- **Count both directions:** with one full 8-byte command and reply per joint, seven joints occupy up to 14 × 135 = 1,890 bit-times, or 1.89 ms at 1 Mbit/s. This gives a 529 Hz no-other-traffic, no-error serialization ceiling; leave margin for arbitration from other frames, retransmissions, status traffic, and processing.
- **Termination is easy to measure:** CAN needs 120 Ω at both ends. With the power off, the two wires should read 60 Ω; 120 Ω means one resistor is missing, and 40 Ω means one too many. Bad termination often shows up only at high speed.
- **The lowest ID always wins:** a node that floods the bus with a low ID can block all others. Give emergency stops the lowest IDs, cap each node's send rate, and never let two nodes share an ID.
- **A dead node can go unnoticed:** the acknowledge bit only proves that some node heard the frame, and a node with too many errors drops off the bus. On Linux, setting `restart-ms` brings the adapter back. In the motor drivers, stop the motor when commands stop arriving.
- **I2C locks up:** a reset in the middle of a read can leave a sensor holding the data line low. If SDA is stuck low and SCL can be toggled, send up to nine clock pulses and then attempt a STOP; if SDA remains low or SCL is stuck low, reset or power-cycle the device according to its recovery procedure. Pull-ups matter too: 4.7 kΩ on 200 pF rises in 0.8 µs, but 400 kHz allows 0.3 µs, so use 1.7 kΩ or less.
- **SPI has four clock modes:** the wrong one can shift data by a bit and still look plausible. Read the chip's ID register at every start and refuse to run if it is wrong.
- **UART trusts two separate clocks:** the last bit is sampled 9.5 bit times after the start edge, so a total clock error of about 5% already breaks it. Lost bytes go unnoticed as well. Add a length, a sequence number and a CRC to every message.
- **Fast on average is not deterministic:** USB adapters and the operating system add delays that come and go, and FTDI serial chips hold short replies for up to 16 ms by default. Log the worst case over minutes, timestamp data at the source, and run the fastest loop on a microcontroller.

**See:** [PWM, Motor Drivers, and Current Sensing Loops](#pwm-motor-drivers-and-current-sensing-loops) · [Power Rails, Regulators, Batteries, and Grounding](basic_electronics.md#power-rails-regulators-batteries-and-grounding) · [Observation Conditioning, History Windows, and Real-Time Latency](../15_robotics_embodied/policy_architectures.md#observation-conditioning-history-windows-and-real-time-latency) · [Hierarchical Dual-System Control for Fast and Slow VLAs](../15_robotics_embodied/vla_models.md#hierarchical-dual-system-control-for-fast-and-slow-vlas) · **Learn more:** [SocketCAN (Linux kernel)](https://docs.kernel.org/networking/can.html) · [Introduction to CAN (TI)](https://www.ti.com/lit/an/sloa101b/sloa101b.pdf) · [I2C pull-up calculation (TI)](https://www.ti.com/lit/an/slva689/slva689.pdf) · [SPI in the Linux kernel](https://docs.kernel.org/spi/spi-summary.html) · [CAN bus](https://en.wikipedia.org/wiki/CAN_bus) · [EtherCAT](https://en.wikipedia.org/wiki/EtherCAT)
