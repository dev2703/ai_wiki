# Basic Electronics
> Scope: Ohm's and Kirchhoff's laws, dividers, RC and RLC filters, diodes, MOSFETs and H-bridges, op-amps and ADCs, regulators, batteries, decoupling and grounding for robot hardware · **Related:** [README.md](README.md) · [actuators_embedded.md](actuators_embedded.md) · [robot_models_urdf_mjcf.md](robot_models_urdf_mjcf.md) · [robotics_basics.md](../15_robotics_embodied/robotics_basics.md) · **Source:** SparkFun, Texas Instruments and Battery University guides + linked references

### Ohms Law, Kirchhoffs Laws, and Resistive Dividers

**What:** Ohm's law says that the voltage across a resistor is its current times its resistance. Kirchhoff's laws say that the currents into a node sum to zero, and so do the voltages around a loop. Two resistors in series split a voltage, but the split moves as soon as something draws current from the middle.

**Why/When:** Battery monitors, sensor bridges, pull-up resistors and current shunts all rely on it. If a reading is off by a few percent, check loading and resistor tolerance before the code.

**Key eq:** $V$, $I$ and $P$ are the voltage, current and power of a resistor $R$. $v$ holds the node voltages of a circuit, $G$ the conductances between nodes in 1/Ω and $i$ the currents fed in. $R_1$ is the top resistor of a divider, $R_2$ the bottom one, $R_L$ the load across $R_2$ and $R_{\mathrm{th}}$ the resistance seen looking back into the tap:

$$
V = I R, \qquad P = V I = I^2 R = \frac{V^2}{R}, \qquad G v = i
$$

$$
V_{\mathrm{out}} = V_{\mathrm{in}} \frac{R_2}{R_1 + R_2} \cdot \frac{R_L}{R_L + R_{\mathrm{th}}}, \qquad R_{\mathrm{th}} = \frac{R_1 R_2}{R_1 + R_2}
$$

**Example:**

```python
import numpy as np
def divider(v_in, r1, r2, r_load):                         # volts and ohms; r1 on top, r2 to ground
    v_open, r_th = v_in * r2 / (r1 + r2), r1 * r2 / (r1 + r2)
    v_tap = v_open * r_load / (r_th + r_load)
    return round(v_open, 3), round(v_tap, 3), round(100 * (1 - v_tap / v_open), 1), round(1e3 * v_in**2 / (r1 + r2), 1)
# open-circuit volts, loaded volts, error in percent, milliwatts burned; a full 6S pack read by a 100 kilohm input
print(divider(25.2, 100e3, 15e3, 100e3))                   # (3.287, 2.908, 11.5, 5.5)
print(divider(25.2, 10e3, 1.5e3, 100e3))                   # (3.287, 3.245, 1.3, 55.2)
G = np.array([[3, -1], [-1, 2]]) / 10e3                    # siemens: two 10k/10k dividers in a row, fed from 10 V
print(np.linalg.solve(G, [10 / 10e3, 0]).round(3).tolist())  # [4.0, 2.0]
```

**Gotchas & Edge Cases:**

- **Loading pulls the tap down:** seen from the tap, the 100k/15k divider looks like a 13 kΩ source, so a 100 kΩ input reads 11.5% low. Make the load at least 100 times larger than that source resistance to stay within 1%, or add an op-amp buffer.
- **Small resistors waste power all day:** 10k/1.5k cuts the error to 1.3% but burns 55 mW instead of 5.5 mW, even while the robot is off if it sits directly on the battery. Power also grows with the square of voltage: 100 Ω across 12 V makes 1.44 W, far too much for a quarter-watt part.
- **Dividers in a row do not multiply:** two equal 10k/10k stages from 10 V give 4 V and 2 V, not 5 V and 2.5 V, because the second stage loads the first. Solve the node equations, or make the second stage 100 times larger.
- **A divider is not a power supply:** every milliampere drawn from the 10k/1.5k tap lowers it by 1.3 V. Use a regulator for anything that consumes current.
- **Tolerance hits every reading:** 1% resistors can shift this ratio by 1.75%. On a full 6S pack that is 0.44 V, or 74 mV per cell, enough to misjudge how much charge is left. Calibrate the gain of each board against a meter, or buy 0.1% parts.
- **Not everything follows Ohm's law:** an LED drops a nearly fixed voltage, so its resistor sees only the rest: (5 V - 2 V) / 10 mA = 300 Ω. A spinning motor makes its own voltage, which must be subtracted before dividing by its resistance.
- **Milliohms count at motor currents:** 1 mΩ in a connector at 50 A drops 50 mV and makes 2.5 W of heat. Measure such parts with separate sense wires (a four-wire or Kelvin connection), or the resistance of leads and contacts gets added.
- **A 10x probe is a divider too:** with the probe at 10x and the scope set to 1x, a 24 V rail reads 2.4 V. The opposite mistake shows 240 V, and with a 100x probe the reading is off by a factor of 100. Check both settings against a known voltage first.
- **Dividers feed unpowered chips:** with the microcontroller off, the 100k/15k divider still pushes about 0.2 mA through the protection diode of its input pin, which can half-power the board. Switch the divider off together with the supply.

**See:** [Op-Amps, ADCs, and Sensor Signal Conditioning](#op-amps-adcs-and-sensor-signal-conditioning) · [Power Rails, Regulators, Batteries, and Grounding](#power-rails-regulators-batteries-and-grounding) · [Brushed DC, BLDC, and Stepper Motor Physics](actuators_embedded.md#brushed-dc-bldc-and-stepper-motor-physics) · [Linear Systems, Least Squares, and Pseudoinverse](../00_math/linear_algebra.md#linear-systems-least-squares-and-pseudoinverse) · **Learn more:** [Voltage Dividers (SparkFun)](https://learn.sparkfun.com/tutorials/voltage-dividers/all) · [Circuits and Electronics (MIT 6.002)](https://ocw.mit.edu/courses/6-002-circuits-and-electronics-spring-2007/) · [Kirchhoff's circuit laws](https://en.wikipedia.org/wiki/Kirchhoff%27s_circuit_laws) · [Thévenin's theorem](https://en.wikipedia.org/wiki/Th%C3%A9venin%27s_theorem)

---

### Capacitors, Inductors, and RC RLC Filters

**What:** A capacitor opposes changes in voltage, and an inductor opposes changes in current. With resistors they become filters: an RC low-pass passes slow signals and weakens fast ones. An inductor together with a capacitor can also ring, overshooting its final voltage before it settles.

**Why/When:** RC filters sit in front of most ADC inputs, and inductance shapes the current in motor windings and switching regulators. Suspect ringing when a board dies the moment its battery is plugged in.

**Key eq:** $\tau$ is a time constant in seconds (not a torque), $f_c$ the cutoff frequency in Hz, $\lvert H \rvert$ the gain of the RC low-pass at frequency $f$, $\omega_0$ the resonance of a series RLC circuit in rad/s, $Z(\omega)$ its series impedance, $\zeta$ its damping ratio and $Q$ its quality factor. $V_{\mathrm{peak}}$ is the highest capacitor voltage after a step from 0 to $V_{\mathrm{in}}$:

$$
i_C = C \frac{dv}{dt}, \qquad v_L = L \frac{di}{dt}, \qquad \tau = R C \ \mathrm{or} \ \frac{L}{R}, \qquad f_c = \frac{1}{2 \pi R C}
$$

$$
\lvert H(f) \rvert = \frac{1}{\sqrt{1 + (f / f_c)^2}}, \qquad Z(\omega) = R + j\left(\omega L - \frac{1}{\omega C}\right), \qquad \omega_0 = \frac{1}{\sqrt{L C}}, \qquad \zeta = \frac{R}{2} \sqrt{\frac{C}{L}}, \qquad Q = \frac{1}{2 \zeta} = \frac{\omega_0 L}{R}
$$

$$
\frac{V_{\mathrm{peak}}}{V_{\mathrm{in}}} = 1 + e^{-\pi \zeta / \sqrt{1 - \zeta^2}} \qquad (\zeta \lt 1)
$$

**Example:**

```python
import math
R, C = 1e3, 1e-6                                           # 1 kilohm, 1 microfarad
fc = 1 / (2 * math.pi * R * C)                             # cutoff in hertz
gain = lambda f: 1 / math.hypot(1, f / fc)
print(round(fc, 1), round(gain(50), 3), round(math.degrees(math.atan(50 / fc)), 1))  # 159.2 0.954 17.4
print(round(20 * math.log10(gain(20e3)), 1))               # -42.0
def plug_in_peak(v_in, r, l, c):                           # highest capacitor voltage, series R-L-C, SI units
    zeta = r / 2 * math.sqrt(c / l)
    return round(v_in * (1 + math.exp(-math.pi * zeta / math.sqrt(1 - zeta**2))), 1)
print(plug_in_peak(25.2, r=0.05, l=1e-6, c=22e-6))         # 42.6
print(plug_in_peak(25.2, r=0.35, l=1e-6, c=22e-6))         # 25.5
```

**Gotchas & Edge Cases:**

- **The cutoff is already 29% low:** at $f_c$ the signal arrives at 0.707 of its size. To stay within about 1%, put the cutoff 7 times above the fastest signal you care about.
- **Filters add delay:** well below the cutoff an RC filter delays everything by about $RC$, here 1 ms. That costs 17.4° of phase at 50 Hz, which a control loop loses from its stability margin. Use the highest cutoff that still removes the noise.
- **One RC is a gentle filter:** it drops only 20 dB per factor of ten in frequency. 1 V of switching noise at 20 kHz leaves 8 mV behind the 159 Hz filter, about 10 codes of a 12-bit, 3.3 V ADC. Use a second-order filter, or sample at a quiet moment of the PWM cycle.
- **Hot-plugging can nearly double the voltage:** in the example, 1 µH of battery lead and 22 µF of ceramic capacitors ring a 25.2 V pack up to 42.6 V. Add an electrolytic capacitor whose own resistance damps the ringing, a TVS clamp diode or a precharge resistor.
- **Real capacitors have ESR and ESL:** series resistance (ESR) turns ripple current into heat, and series inductance (ESL) takes over at high frequency. 100 nF with 1 nH of leads and traces stops acting like a capacitor above about 16 MHz. Combine small ceramics at the pins with a larger bulk part.
- **Ceramic capacitors shrink under voltage:** X5R and X7R types lose capacitance as DC voltage rises, so a part marked 22 µF can deliver far less on a 24 V rail. Read the DC-bias curve, not the label.
- **Inductors saturate:** above the rated current the core stops helping, the inductance collapses and current shoots up. Choose by peak current, not by average.
- **Peak, RMS and peak-to-peak differ:** a 1 V RMS sine peaks at 1.41 V and spans 2.83 V. The factor of √2 holds for sines only: 1 A that flows 25% of the time has a mean of 0.25 A but an RMS of 0.5 A, and RMS is what heats a wire.
- **Hz and rad/s differ by 2π:** $1 / (RC)$ is 1000 rad/s here, while the cutoff is 159.2 Hz. Digital versions have the same trap: with sample time $\Delta t$ use a smoothing factor of $1 - e^{-\Delta t / (RC)}$, where $RC = 1 / (2 \pi f_c)$.

**See:** [Op-Amps, ADCs, and Sensor Signal Conditioning](#op-amps-adcs-and-sensor-signal-conditioning) · [PWM, Motor Drivers, and Current Sensing Loops](actuators_embedded.md#pwm-motor-drivers-and-current-sensing-loops) · [Continuous-Time Linear State Space Models](../13_state_space_models/ssm_foundations.md#continuous-time-linear-state-space-models) · [Discretization with Zero-Order Hold and Bilinear Transform](../13_state_space_models/ssm_foundations.md#discretization-with-zero-order-hold-and-bilinear-transform) · [ODE Integrators, Symplectic Methods, and Stiff Systems](rigid_body_physics.md#ode-integrators-symplectic-methods-and-stiff-systems) · **Learn more:** [Circuits and Electronics (MIT 6.002)](https://ocw.mit.edu/courses/6-002-circuits-and-electronics-spring-2007/) · [RC circuit](https://en.wikipedia.org/wiki/RC_circuit) · [RLC circuit](https://en.wikipedia.org/wiki/RLC_circuit) · [Electrical impedance](https://en.wikipedia.org/wiki/Electrical_impedance)

---

### Diodes, MOSFETs, and H-Bridge Switching

**What:** A diode conducts in one direction, and a MOSFET is a switch controlled by its gate voltage. Four MOSFETs around a motor form an H-bridge, which drives it either way, brakes it or lets it coast. Most failures happen at the moment of switching, because a coil keeps its current flowing.

**Why/When:** Motor drivers (two half-bridges for a brushed motor, three for a brushless one), solenoid valves, relays and switching regulators are built from these parts. If a driver dies under load or during fast reversals, check the path for the coil current, the dead time and the gate drive.

**Key eq:** $L$ and $I$ are the inductance and current of a coil, and $E$ its stored energy. For one half-bridge on a supply $V$, $R_{\mathrm{on}}$ is the on-resistance, $t_{\mathrm{sw}}$ the time of one switching edge, $Q_{\mathrm{sw}}$ the gate charge moved during it, $I_g$ the gate current, $t_d$ the dead time, $V_f$ the drop of the body diode and $f$ the PWM frequency:

$$
V_{\mathrm{spike}} = L \frac{\Delta I}{\Delta t}, \qquad E = \frac{1}{2} L I^2, \qquad t_{\mathrm{sw}} \approx \frac{Q_{\mathrm{sw}}}{I_g}
$$

$$
P \approx I^2 R_{\mathrm{on}} + V I t_{\mathrm{sw}} f + 2 V_f I t_d f
$$

| Bridge state | FETs switched on | What happens |
| --- | --- | --- |
| Forward | Left high, right low | The supply drives the motor one way |
| Reverse | Right high, left low | The supply drives it the other way |
| Brake | Both low (or both high) | The motor is shorted through its own winding and slows down fast |
| Coast | None | Winding current returns to the supply through the body diodes, then the motor spins freely |
| Shoot-through | High and low on the same side | The supply is shorted through two FETs, which destroys them |

**Example:**

```python
L, I = 1e-3, 2.0                                           # a coil of 1 mH that carries 2 A
# volts if the current stops in 1 microsecond, and millijoules that have to go somewhere
print(round(L * I / 1e-6), round(1e3 * 0.5 * L * I**2, 1))  # 2000 2.0
def half_bridge_watts(i_gate, i=20.0, v=24.0, r_on=5e-3, q_sw=40e-9, f=20e3, t_dead=500e-9, v_f=0.8):
    t_sw = q_sw / i_gate                                   # seconds per edge
    return [round(p, 2) for p in (i**2 * r_on, v * i * t_sw * f, 2 * v_f * i * t_dead * f)]
print(half_bridge_watts(i_gate=1.0))                       # [2.0, 0.38, 0.32]
print(half_bridge_watts(i_gate=0.02))                      # [2.0, 19.2, 0.32]
print(round(24.0 / (2 * 5e-3)))                            # 2400
```

**Gotchas & Edge Cases:**

- **A coil makes its own voltage when switched off:** stopping 2 A in 1 mH within 1 µs would take 2000 V, so the FET breaks down first. In one published test a 24 V solenoid spiked to about -300 V without a diode. Put a diode across the coil, with its striped end (cathode) on the positive side.
- **The diode slows the release:** it keeps the coil current circulating. In a 0.1 H, 24 Ω coil the current takes 8.5 ms to fall to 10%, but 1.9 ms if a Zener diode lets the voltage rise to 36 V. Use the faster clamp for brakes and valves, and a FET rated for supply plus clamp voltage.
- **Shoot-through is a dead short:** if both FETs of one side overlap, only their on-resistance limits the current: 24 V across 10 mΩ is 2400 A on paper. Let a timer peripheral or the driver chip insert the dead time; a software delay is not enough.
- **Dead time has a price:** meanwhile the current runs through a body diode at about 0.8 V instead of a FET at 0.1 V. That costs 0.32 W in the example and shifts the output voltage, which disturbs current control at low speed.
- **Microcontroller pins are weak gate drivers:** at 20 mA each edge takes 2 µs, and switching loss in the example climbs from 0.38 W to 19.2 W. Use a gate driver chip that delivers amperes.
- **Threshold voltage is not fully on:** datasheets define it at a tiny current, typically 250 µA. Read the on-resistance at your real gate voltage, and pick a logic-level part for 3.3 V. Then allow for heat: TI's gate-drive guide gives growth of about 0.7% to 1% per °C, so 75 °C of warming adds half or more.
- **High-side N-channel FETs need a gate above the supply:** a bootstrap driver makes that voltage with a capacitor that recharges only while the low side is on, so it cannot hold 100% duty. Cap the duty or use a driver with a charge pump.
- **Gates float during reset:** pins are inputs while the chip boots or is being flashed, and a floating gate can switch on by itself. Fit a pull-down resistor at every gate or driver input, and test what the robot does during a reset.
- **MOSFETs block in one direction only:** the body diode conducts backward even when the gate is off, so one FET cannot isolate a battery from a charger or a braking motor. Use two back to back.

**See:** [Power Rails, Regulators, Batteries, and Grounding](#power-rails-regulators-batteries-and-grounding) · [PWM, Motor Drivers, and Current Sensing Loops](actuators_embedded.md#pwm-motor-drivers-and-current-sensing-loops) · [Brushed DC, BLDC, and Stepper Motor Physics](actuators_embedded.md#brushed-dc-bldc-and-stepper-motor-physics) · [State Estimation, Contact Dynamics, and Safety Limits](../15_robotics_embodied/robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) · **Learn more:** [Fundamentals of MOSFET and IGBT Gate Driver Circuits (TI)](https://www.ti.com/lit/ug/slua618a/slua618a.pdf) · [BLDC driver setup (SimpleFOC)](https://docs.simplefoc.com/bldcdriver) · [Flyback diode](https://en.wikipedia.org/wiki/Flyback_diode) · [H-bridge](https://en.wikipedia.org/wiki/H-bridge)

---

### Op-Amps, ADCs, and Sensor Signal Conditioning

**What:** An op-amp with feedback scales a weak sensor signal to fill the range of an analog-to-digital converter (ADC). The ADC then samples it at fixed times and rounds each sample to one of $2^N$ codes. Filtering has to come before sampling, because aliasing cannot be undone later.

**Why/When:** Load cells, current shunts, thermistors and microphones all pass through this chain. When a reading is noisy, convert the signal into ADC codes first; often most of the range is simply unused.

**Key eq:** $N$ is the number of ADC bits (not a gear ratio), $V_{\mathrm{ref}}$ the full-scale voltage and LSB the size of one code. SNR and SINAD (noise plus distortion) are in dB, and the SNR formula assumes a full-scale sine and a perfect ADC. $R_f$ and $R_g$ set the gain $G$ of a non-inverting amplifier, $A_d$ and $A_{\mathrm{cm}}$ are differential and common-mode gains, $\mathrm{SR}$ is slew rate, GBW is gain-bandwidth product, $f_s$ the sample rate and $k$ the integer nearest to $f / f_s$:

$$
\mathrm{LSB} = \frac{V_{\mathrm{ref}}}{2^N}, \qquad \mathrm{SNR} = 6.02 N + 1.76, \qquad \mathrm{ENOB} = \frac{\mathrm{SINAD} - 1.76}{6.02}
$$

$$
G = 1 + \frac{R_f}{R_g}, \qquad \mathrm{CMRR} = 20 \log_{10}\left(\frac{A_d}{A_{\mathrm{cm}}}\right), \qquad \mathrm{SR} = \max_t \left\lvert \frac{dV_{\mathrm{out}}}{dt} \right\rvert, \qquad \mathrm{bandwidth} \approx \frac{\mathrm{GBW}}{G}, \qquad f_{\mathrm{alias}} = \lvert f - k f_s \rvert
$$

**Example:**

```python
import numpy as np
rng, n, bits = np.random.default_rng(0), 100_000, 12
phase = 2 * np.pi * (np.sqrt(2) / 100) * np.arange(n)      # irrational frequency, so samples never repeat
def snr_db(fraction, noise_lsb=0.0):                       # fraction of the ADC range used, RMS noise in LSB
    x = fraction * 2**(bits - 1) * np.sin(phase)           # true input in LSB
    code = np.round(x + rng.normal(0, noise_lsb, n))
    return 10 * np.log10(np.mean(x**2) / np.mean((code - x)**2))
enob = lambda db: round((db - 1.76) / 6.02, 1)
print(round(6.02 * bits + 1.76, 1), round(snr_db(1.0), 1))  # 74.0 74.0
print(enob(snr_db(1.0)), enob(snr_db(1.0, 1.0)), enob(snr_db(0.1)))  # 12.0 10.1 8.7
k = np.arange(1000)                                        # 1 kHz sampling: 950 Hz looks like 50 Hz, inverted
print(np.allclose(np.sin(2 * np.pi * 950 * k / 1e3), -np.sin(2 * np.pi * 50 * k / 1e3)))  # True
```

**Gotchas & Edge Cases:**

- **Aliasing happens before your code runs:** 950 Hz noise sampled at 1 kHz looks exactly like 50 Hz, as the last line shows, and no digital filter can separate them. Put an analog low-pass below half the sample rate, or sample much faster and filter before reducing the rate.
- **Bits on the label are not bits you get:** 1 LSB of RMS noise turns 12 bits into 10.1. Compare ENOB or SINAD in datasheets. When testing, avoid tones that divide the sample rate evenly: at exactly 1/8 of it, this simulation claims 13.4 bits.
- **Unused range wastes bits:** a signal that fills 10% of the range loses 20 dB, or 3.3 bits. A 2 mV/V load cell on 5 V gives 10 mV at full load, only 12 codes of a 12-bit, 3.3 V ADC. A gain of 200 turns that into about 2,480 codes.
- **10x and 100x gain settings must match the code:** a wrong setting scales every reading by 10 or 100 and can still look plausible. The range shrinks as well: at 100x, the same ADC clips above 33 mV. Log the gain with each recording and test with a known input.
- **Weak sources settle slowly:** the ADC charges a small capacitor through your source resistance. Settling to half an LSB at 12 bits takes 9 time constants, about 1.2 µs for 13 kΩ and 10 pF. Sample too early and the previous channel leaks in. Lengthen the sampling time or add a buffer.
- **Gain costs bandwidth and amplifies offset:** a 1 MHz op-amp at a gain of 100 rolls off at 10 kHz. At a gain of 200, a 2 mV input offset becomes 0.4 V. Split the gain over two stages, and use a zero-drift amplifier for bridge sensors.
- **Op-amps stop short of their rails:** many cannot reach 0 V or the supply voltage, so small signals near ground disappear. Use a rail-to-rail part, and shift signals that can go negative to mid-supply.
- **The reference is part of every reading:** a reference that is 1% off makes every result 1% off. Power a bridge sensor and the ADC reference from the same voltage, so that its drift cancels (a ratiometric measurement).
- **Averaging needs noise:** a steady, noise-free input at 100.3 codes reads 100 no matter how often you average. With half an LSB of RMS noise the average approaches 100.3, and its spread shrinks with the square root of the number of samples. It never fixes offset or nonlinearity.

**See:** [Ohms Law, Kirchhoffs Laws, and Resistive Dividers](#ohms-law-kirchhoffs-laws-and-resistive-dividers) · [Capacitors, Inductors, and RC RLC Filters](#capacitors-inductors-and-rc-rlc-filters) · [Encoders, IMUs, Load Cells, and Tactile Transducers](actuators_embedded.md#encoders-imus-load-cells-and-tactile-transducers) · [Quantization Fundamentals](../04_llm_training/compression.md#quantization-fundamentals) · [Expectation, Variance, and Covariance](../00_math/probability_stats.md#expectation-variance-and-covariance) · **Learn more:** [Analog to Digital Conversion (SparkFun)](https://learn.sparkfun.com/tutorials/analog-to-digital-conversion/all) · [Analog-to-digital converter](https://en.wikipedia.org/wiki/Analog-to-digital_converter) · [Nyquist-Shannon sampling theorem](https://en.wikipedia.org/wiki/Nyquist%E2%80%93Shannon_sampling_theorem) · [Operational amplifier applications](https://en.wikipedia.org/wiki/Operational_amplifier_applications)

---

### Power Rails, Regulators, Batteries, and Grounding

**What:** A battery behaves like a voltage source behind a small resistance, so its voltage sags under load. Regulators turn that moving voltage into steady rails: linear ones burn the difference as heat, switching ones convert it. Ground is a real conductor as well, and every return current shifts it a little.

**Why/When:** Robots run motors that can draw 100 A and sensors that read millivolts from the same battery. If a computer reboots during fast moves, or a sensor shifts whenever a motor runs, start here.

**Key eq:** $V_{\mathrm{oc}}$ is the battery voltage without load, $R_{\mathrm{int}}$ its internal resistance (ESR) plus wiring, $I_q$ the current a regulator needs for itself, $D$ the duty cycle of a converter in continuous conduction, and $C$ the capacitance that holds a rail within $\Delta V$ for a time $\Delta t$. For a pack of capacity $Q_{\mathrm{Ah}}$ (in Ah), $c_{\mathrm{rate}}$ is its discharge rate:

$$
V_{\mathrm{load}} = V_{\mathrm{oc}} - I R_{\mathrm{int}}, \qquad c_{\mathrm{rate}} = \frac{I_{\mathrm{discharge}}}{Q_{\mathrm{Ah}}}, \qquad P_{\mathrm{linear}} = (V_{\mathrm{in}} - V_{\mathrm{out}}) I + V_{\mathrm{in}} I_q, \qquad C \ge \frac{I \Delta t}{\Delta V}
$$

$$
\mathrm{buck}: \ V_{\mathrm{out}} = D V_{\mathrm{in}}, \qquad \mathrm{boost}: \ V_{\mathrm{out}} = \frac{V_{\mathrm{in}}}{1 - D}
$$

| Regulator | Output compared with input | Use it for | Main trap |
| --- | --- | --- | --- |
| Linear (LDO) | Lower, by at least the dropout voltage | Quiet, low-current sensor rails | Efficiency is at best output over input voltage: 14% from 24 V to 3.3 V |
| Buck | Lower | Logic and computer rails from the pack, often above 90% efficient | Switching noise on the output |
| Boost | Higher | 5 V from a single cell | Simple designs still connect input to output when switched off |
| Buck-boost | Higher or lower | A fixed 24 V from a 6S pack that falls from 25.2 V to 18 V | The simplest type inverts the voltage |

**Example:**

```python
def pack(i, v_cell, r_cell, cells=6, r_wire=5e-3):         # amperes, volts, ohms; cells in series
    r = cells * r_cell + r_wire
    return round(cells * v_cell - i * r, 2), round(i**2 * r, 1)  # volts at the load, watts of heat
print(pack(80, v_cell=4.2, r_cell=3e-3))                   # (23.36, 147.2)
print(pack(80, v_cell=3.5, r_cell=10e-3))                  # (15.8, 416.0)
v_in, v_out, i = 24.0, 3.3, 0.2                            # a 3.3 V rail that draws 0.2 A from 24 V
print(round((v_in - v_out) * i, 2), round(v_out * i * (1 / 0.9 - 1), 2))  # 4.14 0.07
shift = 10e-3 * 10.0                                       # 10 A of motor current in 10 milliohms of shared ground
print(round(1e3 * shift), round(shift / (3.3 / 2**12)))    # 100 124
```

**Gotchas & Edge Cases:**

- **Sag reboots computers:** with worn or cold cells at 3.5 V, the pack in the example falls to 15.8 V at 80 A. Give logic its own regulator with a wide input range, and enough capacitance to ride through the dip.
- **Internal resistance depends on the test:** Battery University reports about 36 mΩ for an 18650 cell with a 1 kHz AC signal, but about 110 mΩ with a DC load. Use the DC value to predict sag, and expect more in the cold.
- **Linear regulators burn the difference:** 24 V to 3.3 V at 0.2 A makes 4.14 W of heat for 0.66 W of output, while a 90% efficient buck wastes 0.07 W. Step down with a buck first, then use an LDO for the quiet last volt.
- **Decoupling belongs at the pin:** the regulator is too far away for fast current steps, because 1 A in 10 ns through 10 nH of trace drops 1 V. Put 100 nF of ceramic next to every supply pin, and size the larger capacitor on each board with the formula above: 1 A for 1 µs within 0.1 V takes 10 µF.
- **Shared ground moves the sensor:** 10 A of motor current in 10 mΩ of common return shifts a sensor by 100 mV, or 124 codes of a 12-bit, 3.3 V ADC. Join power and signal returns at one point (star ground), or use a solid ground plane and keep motor current out of the sensor's part of it.
- **USB closes ground loops:** a mains-powered laptop plugged into the robot adds a second ground path, and motor current may return through the cable shield. Use a USB isolator, and never cut the safety earth.
- **Braking pumps the rail:** a motor that slows down returns energy. 10 J into 2200 µF lifts a 24 V bus to 98 V if nothing absorbs it, and many bench supplies cannot. Add a brake resistor, or run from a battery that is not full.
- **Count cells and honor the C-rate:** a 6S LiPo is 22.2 V nominal, 25.2 V full, and about 18 V at the usual low-voltage cutoff; pack current is $c_{\mathrm{rate}} Q_{\mathrm{Ah}}$ only within the manufacturer's rating and thermal limits. Monitor each cell because an average 3.4 V can hide one at 2.4 V. Standard consumer LiPo cells must not be charged below 0 °C because lithium plating can occur; follow the manufacturer's stated cold-charge limits for any specialty cell.
- **Fuse the wire, not the motor:** a short across the first pack in the example draws about 1,100 A. Put a fuse rated below the wire's limit right at the battery.

**See:** [Capacitors, Inductors, and RC RLC Filters](#capacitors-inductors-and-rc-rlc-filters) · [Diodes, MOSFETs, and H-Bridge Switching](#diodes-mosfets-and-h-bridge-switching) · [Brushed DC, BLDC, and Stepper Motor Physics](actuators_embedded.md#brushed-dc-bldc-and-stepper-motor-physics) · [UART, I2C, SPI, CAN, and Real-Time Embedded Buses](actuators_embedded.md#uart-i2c-spi-can-and-real-time-embedded-buses) · [Closed-Loop Failure Detection and Recovery](../15_robotics_embodied/embodied_reasoning_eval.md#closed-loop-failure-detection-and-recovery) · **Learn more:** [BU-902: How to Measure Internal Resistance](https://www.batteryuniversity.com/article/bu-902-how-to-measure-internal-resistance) · [Li-Ion and LiPoly voltages (Adafruit)](https://learn.adafruit.com/li-ion-and-lipoly-batteries/voltages) · [BU-410: Charging at High and Low Temperatures](https://www.batteryuniversity.com/article/bu-410-charging-at-high-and-low-temperatures) · [Buck converter](https://en.wikipedia.org/wiki/Buck_converter) · [Decoupling capacitor](https://en.wikipedia.org/wiki/Decoupling_capacitor) · [Ground loop](https://en.wikipedia.org/wiki/Ground_loop_(electricity))
