# Vision-Language-Action Models
> Scope: the VLA paradigm, discrete action tokens and flow-matching action experts, cross-embodiment action spaces, co-training and fine-tuning recipes, dual-system control, generalization limits and deployment latency; flow time runs from noise at $\tau = 0$ to actions at $\tau = 1$ · **Related:** [README.md](README.md) · [policy_architectures.md](policy_architectures.md) · [robot_learning.md](robot_learning.md) · [sim2real_data.md](sim2real_data.md) · [embodied_reasoning_eval.md](embodied_reasoning_eval.md) · **Source:** the papers linked in each card, plus the public OpenVLA and openpi code and configs (read 2026-12)

### Vision-Language-Action Model Paradigm

**What:** A vision-language-action (VLA) model is a pretrained vision-language model trained further to output robot actions from camera images and an instruction. Actions leave as ordinary tokens or through an added action head. Web pretraining supplies objects and language, while robot demonstrations supply the motor skills.

**Why/When:** RT-2, OpenVLA, pi0 and GR00T N1 follow this pattern. Use it when one policy must handle open-ended instructions across many objects; a small task-specific policy is cheaper for one fixed task.

**Key eq:** Image $o$, instruction $\ell$, action $a$ with $D$ dimensions, vocabulary size $V$. OpenVLA scales each dimension by its 1% and 99% quantiles, finds its bin among 256 edges, and trains with cross-entropy on the action tokens only:

$$
\tilde a_i = \mathrm{clip}\left( 2 \frac{a_i - q_{01,i}}{q_{99,i} - q_{01,i}} - 1, -1, 1 \right), \qquad k_i = 1 + \left\lfloor \frac{255 (\tilde a_i + 1)}{2} \right\rfloor, \qquad \mathrm{id}_i = V - k_i
$$

$$
\mathcal{L} = -\mathbb{E} \sum_{i=1}^{D} \log p_\theta(\mathrm{id}_i \mid o, \ell, \mathrm{id}_{\lt i})
$$

**Example:**

```python
import numpy as np
V, edges = 32000, np.linspace(-1, 1, 256); ctr = (edges[:-1] + edges[1:]) / 2         # Llama 2 vocabulary, 255 centers
bridge = np.array([-0.0287, -0.0417, -0.0261]), np.array([0.0283, 0.0409, 0.0402])    # q01, q99 of dx, dy, dz (m)
rt1 = np.array([-0.2245, -0.1482, -0.2316]), np.array([0.1782, 0.1494, 0.2184])       # the same for RT-1 data
def encode(a, lo, hi): return V - np.digitize(np.clip(2 * (a - lo) / (hi - lo) - 1, -1, 1), edges)
def decode(ids, lo, hi, V=V): return (ctr[np.clip(V - ids - 1, 0, 254)] + 1) / 2 * (hi - lo) + lo
ids = encode(np.array([0.0120, -0.0300, 0.0900]), *bridge)     # dz lies beyond its 99% quantile
print(ids.tolist())                                            # [31817, 31963, 31744]
print(decode(ids, *bridge).round(4).tolist())                  # [0.0121, -0.0299, 0.0401]
wrong_stats, wrong_vocab = decode(ids, *rt1), decode(ids, *bridge, V=32064)
print(wrong_stats.round(4).tolist())                           # [0.0637, -0.1056, 0.2175]
print(wrong_vocab.round(4).tolist())                           # [0.0264, -0.0091, 0.0401]
```

**Gotchas & Edge Cases:**

- **Knowledge transfers, motions do not:** RT-2 acts on new objects and instructions, but its authors report that web data taught it no new physical skills. A model that can name a screwdriver still needs demonstrations of turning one.
- **Free-form decoding can emit words:** an unconstrained language head may produce text or ids outside the action range. RT-2 samples only valid action tokens for robot prompts. Fix the number of tokens to the action dimension and reject anything out of range.
- **Wrong statistics key:** action tokens carry no units. The released OpenVLA checkpoint stores 25 sets of dataset statistics and asks for an `unnorm_key`. Decoding the BridgeData V2 tokens above with RT-1 statistics turns a 12 mm move into 63.7 mm.
- **256 edges make 255 bins:** OpenVLA's `np.linspace(-1, 1, 256)` returns edges, so there are 255 centers and the top index needs a clip. A decoder that assumes 256 centers reads out of range or lands half a bin off.
- **Padded vocabulary shifts actions:** OpenVLA's embedding table is padded from 32,000 to 32,064 rows, while action ids count down from 32,000. Decoding from the padded size moves each value 64 bins, about a quarter of the full range.
- **Overwriting live tokens:** the Llama tokenizer reserves only 100 special tokens, so OpenVLA overwrites the last 256 entries of the vocabulary. With another tokenizer, first check what those ids decode to; they may be control tokens or common words.
- **Ignored instructions:** if each training scene has one plausible task, the policy can read the task from the image and skip the words. Test one scene with several instructions. OpenVLA-OFT without its language-conditioning layers (FiLM) dropped to 33%, chance level, on such a test.
- **One frame hides state:** OpenVLA takes a single image per step, so it cannot tell whether a button was already pressed or an object sits behind the gripper. Add history or another camera when the task needs memory.
- **Size sets the control rate:** RT-2's 55B model ran at 1 to 3 Hz from a multi-TPU cloud service and its 5B model at about 5 Hz. OpenVLA's 7B runs at about 6 Hz on an RTX 4090. Faster control needs action chunks or a separate action expert.
- **Not every generalist policy is a VLA:** Octo trains a 27M or 93M transformer on robot data and reads text through a pretrained T5 encoder, with no vision-language backbone. Expect less web knowledge about objects from it.

**See:** [Discrete Action Tokens vs Continuous Action Experts](#discrete-action-tokens-vs-continuous-action-experts) · [Autoregressive Action Tokenization and FAST](policy_architectures.md#autoregressive-action-tokenization-and-fast) · [Teleoperation, Demonstrations, and Imitation in Robotics](robot_learning.md#teleoperation-demonstrations-and-imitation-in-robotics) · [Constrained and Grammar-Guided Decoding](../04_llm_training/decoding.md#constrained-and-grammar-guided-decoding) · [Patch Embeddings and Standard ViT Architecture](../12_computer_vision/vision_transformers.md#patch-embeddings-and-standard-vit-architecture) · [Vision-Language Connectors and Projector Designs](../14_multimodal_vlm/vlm_architectures.md#vision-language-connectors-and-projector-designs) · [Generalist VLA Scaling and Open-World Zero-Shot Control](../17_frontier/robotics_vla.md#generalist-vla-scaling-and-open-world-zero-shot-control) · **Learn more:** [RT-2](https://arxiv.org/abs/2307.15818) · [OpenVLA](https://arxiv.org/abs/2406.09246) · [Octo](https://arxiv.org/abs/2405.12213) · [OpenVLA-OFT](https://arxiv.org/abs/2502.19645)

---

### Discrete Action Tokens vs Continuous Action Experts

**What:** Discrete VLAs write every action dimension as a token and train with cross-entropy. Continuous ones add a smaller transformer, the action expert, that turns noise into a whole action chunk by flow matching. Tokens reuse the language head but decode one after another; an expert produces every dimension together in a few denoising steps.

**Why/When:** The choice sets precision, control rate and training speed. RT-2 and OpenVLA use tokens; pi0 and GR00T N1 use flow-matching experts for high-rate and bimanual control.

**Key eq:** Convention of the pi0 paper (arXiv version 4): noise at $\tau = 0$, actions at $\tau = 1$. The chunk $A$ has $H$ steps of $D$ dimensions, and $N$ Euler steps follow a single observation pass. The pass counts use $H = 50$, $D = 14$, $N = 10$:

$$
A^\tau = \tau A + (1 - \tau) \epsilon, \qquad \mathcal{L} = \mathbb{E}_{\tau, \epsilon} \Vert v_\theta(A^\tau, \tau, o, \ell) - (A - \epsilon) \Vert^2, \qquad A^{\tau + 1/N} = A^\tau + \frac{1}{N} v_\theta(A^\tau, \tau, o, \ell)
$$

$$
n_{\mathrm{tokens}} = H D = 700 \ \mathrm{sequential\ passes}, \qquad n_{\mathrm{expert}} = N = 10 \ \mathrm{passes}
$$

**Example:**

```python
import torch
torch.manual_seed(0); torch.set_default_dtype(torch.float64); H, d = 4, 16
block = torch.tensor([0] * 6 + [1] + [2] * H)                  # image and text tokens, robot state, noisy actions
mask = block[:, None] >= block[None]                           # a row reads its own block and earlier blocks
Wq, Wk, Wv = torch.randn(3, d, d); x = torch.randn(7 + H, d); y = x.clone()
y[-H:] = torch.randn(H, d)                                     # next Euler step: only the action tokens change
def attn(q, k, v, m): return torch.softmax((q @ Wq @ k.T / d**0.5).masked_fill(~m, -torch.inf), -1) @ v
def prefix_fixed(m): return torch.allclose(*(attn(z, z @ Wk, z @ Wv, m)[:-H] for z in (x, y)))
print(prefix_fixed(mask), prefix_fixed(torch.ones_like(mask)))                             # True False
kv = [torch.cat([(x @ W)[:-H], y[-H:] @ W]) for W in (Wk, Wv)]     # prefix keys and values cached at the first step
print(torch.allclose(attn(y[-H:], *kv, mask[-H:]), attn(y, y @ Wk, y @ Wv, mask)[-H:]))    # True
```

**Gotchas & Edge Cases:**

- **Bin width is the precision floor:** no output can be finer than the range divided by the number of bins (255 in OpenVLA), so one outlier in a min-max range coarsens every action. Fix the range before the bin count ([BridgeData V2 numbers](sim2real_data.md#data-quality-action-normalization-and-leakage-in-robot-learning)).
- **Cross-entropy ignores distance:** missing by one bin costs the same as missing by a hundred. Track L1 error in meters and radians next to token accuracy.
- **Long chunks starve token decoders:** a 50-step chunk with 14 dimensions takes 700 sequential token steps. OpenVLA-OFT predicts an 8-step chunk in one parallel pass, which raised throughput from 4.2 to 109.7 actions per second on an A100.
- **Flow time runs both ways:** the pi0 paper and the openpi code use opposite time directions, signs and time samplers ([details](policy_architectures.md#flow-matching-and-consistency-action-policies)). Mixing them trains without errors and samples garbage, so integrate one known noise-action pair as a unit test.
- **Printed signs can clash:** the GR00T N1 paper, and versions 1 to 3 of the pi0 paper, give the target as $\epsilon - A$ next to an update that adds the prediction. Copied literally, a perfect model ends at $2 \epsilon - A$ instead of $A$. Derive the sign from your own interpolation.
- **Prefix caching needs the block mask:** pi0 lets image and text tokens attend only to each other, so their keys and values are reused at every denoising step. Under full attention the prefix changes with the noisy actions (the `False` above) and a cache would be stale.
- **More denoising steps buy little:** OpenVLA-OFT's diffusion head took 1.907 s at 50 steps and 0.228 s at 5, with 91.1% and 90.0% success on LIBERO-Long. One step scored 0.0%. Sweep the step count on task success, not on loss.
- **Regression can keep up:** with chunking, OpenVLA-OFT's plain L1 head performed about as well as its diffusion head and needed one pass. It still returns a single answer, so demonstrations with several valid paths call for a multimodal head.
- **Flow times need not be uniform:** pi0 draws them from a Beta distribution that favors noisy steps. Its authors hypothesize that predicting the average action from an image is the hard part. Logit-normal image recipes favor the middle instead.
- **Half-open grippers:** a continuous head returns values such as 0.5 for a binary gripper, and the fingers stall or chatter. Threshold with hysteresis, or predict the gripper with its own binary output.

**See:** [Conditional Flow Matching Objective](../11_generative_models/flow_matching.md#conditional-flow-matching-objective) · [Optimal Transport Paths and Rectified Flow](../11_generative_models/flow_matching.md#optimal-transport-paths-and-rectified-flow) · [Time Sampling, Logit-Normal Weighting, and Shifting](../11_generative_models/flow_matching.md#time-sampling-logit-normal-weighting-and-shifting) · [Flow-Matching and Consistency Action Policies](policy_architectures.md#flow-matching-and-consistency-action-policies) · [Multimodal Action Distributions and Mode Averaging](robot_learning.md#multimodal-action-distributions-and-mode-averaging) · [KV Cache Mechanics and Memory Sizing](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing) · **Learn more:** [pi0](https://arxiv.org/abs/2410.24164) · [OpenVLA-OFT](https://arxiv.org/abs/2502.19645) · [GR00T N1](https://arxiv.org/abs/2503.14734)

---

### Cross-Embodiment Action Spaces and Morphology Alignment

**What:** A cross-embodiment policy trains one network on robots with different arms, grippers, cameras and control rates. All states and actions share one fixed layout, with unused slots padded. That aligns tensor shapes, not meaning: frames, units, gripper sign and control mode still have to be converted or labeled.

**Why/When:** Pooling robots as in Open X-Embodiment, Octo, pi0 and GR00T N1, or adding a new robot to a pretrained VLA.

**Key eq:** Robot $e$ fills $D_e$ of $D_{\max}$ slots, marked by $m_{e,i} = 1$. If the padded slots are already predicted correctly, a plain mean shrinks the loss by the filled fraction:

$$
\mathcal{L}_e^{\mathrm{masked}} = \frac{\sum_i m_{e,i} (\hat a_i - a_i)^2}{\sum_i m_{e,i}}, \qquad \mathcal{L}_e^{\mathrm{mean}} = \frac{1}{D_{\max}} \sum_i (\hat a_i - a_i)^2 = \frac{D_e}{D_{\max}} \mathcal{L}_e^{\mathrm{masked}}
$$

**Example:**

```python
import numpy as np
def slots(n, D=18): return np.arange(D) < n                    # validity mask in an 18-slot action layout
arm, bimanual = slots(7), slots(14)
sq = [np.where(m, 0.5, 0.0) ** 2 for m in (arm, bimanual)]     # error 0.5 on real slots, 0 on padded slots
print([round(float(s.mean()), 4) for s in sq])                 # [0.0972, 0.1944]
print([float(s[m].mean()) for s, m in zip(sq, (arm, bimanual))])   # [0.25, 0.25]
to_open = {"openvla": lambda g: g, "openpi": lambda g: 1 - g, "pm1_env": lambda g: (1 - g) / 2}
print({k: f(1.0) for k, f in to_open.items()})                 # {'openvla': 1.0, 'openpi': 0.0, 'pm1_env': 0.0}
layout = {"ur5e": ["j1", "j2", "j3", "j4", "j5", "j6", "grip"], "franka": [f"j{i}" for i in range(1, 8)] + ["grip"]}
print({k: v[6] for k, v in layout.items()})                    # {'ur5e': 'grip', 'franka': 'j7'}
```

**Gotchas & Edge Cases:**

- **Same numbers, different motion:** Open X-Embodiment does not align coordinate frames across end-effector datasets, and it mixes absolute, relative and velocity commands. Its authors warn that one action vector may move different robots very differently. Convert to one frame or condition on the robot.
- **Gripper sign flips:** OpenVLA and Octo align data to 1 = open, openpi uses 1 = closed, and some simulators expect -1 for open and +1 for closed (the three converters above). A flipped sign looks like a policy that reaches well and never grasps. Convert once at the data boundary and test one close command.
- **Same slot, different joint:** in openpi's layout, slot 6 (counting from 0) is the gripper of a 6-joint arm but the seventh joint of a Franka. Statistics pooled across robots then mix gripper fractions with radians. Keep statistics per robot.
- **Padding changes the loss weight:** a plain mean over 18 slots keeps 38.9% of a 7-dimension robot's loss and 77.8% of a 14-dimension robot's. The public openpi loss averages over every action slot, padding included. Mask or reweight on purpose.
- **Zeros are still inputs:** a black image or a zero state is a normal-looking observation. pi0 masks empty camera slots, and Octo zero-pads missing cameras and masks their tokens too. openpi's pi0-FAST models do see the black padding image, so keep that setting when you fine-tune them. Without a mask, a black wrist view becomes a label for which dataset a sample came from.
- **Delta commands depend on the rate:** the same displacement per action means ten times the speed on a robot that runs ten times faster. Store the control rate with every dataset, and resample or convert to velocity before pooling.
- **Control modes look alike:** an image cannot show whether the numbers are joint targets or end-effector poses. pi0.5 names the control mode in the text prompt. Unlabeled mixtures push the policy toward an average of two command types.
- **Units and zero positions:** openpi expects joint angles in radians and gripper positions from 0 to 1. Degrees are 57.3 times too large. Compare the range of every slot with the pretraining statistics before fine-tuning.
- **Rotation encodings share sizes:** Euler angles and axis-angle vectors both have three numbers, so swapping them raises no error. A quaternion filled with zeros is not a rotation at all. Convert to one encoding before computing statistics.
- **New robots start with untrained adapters:** GR00T N1 gives each embodiment its own state encoder, action encoder and action decoder around a shared transformer. A new robot needs demonstrations to train those layers, however strong the shared part is.

**See:** [Coordinate Frames, SE3 Transforms, and Rotations](robotics_basics.md#coordinate-frames-se3-transforms-and-rotations) · [Action Spaces, Proprioception, and State Representations](robotics_basics.md#action-spaces-proprioception-and-state-representations) · [Data Quality, Action Normalization, and Leakage in Robot Learning](sim2real_data.md#data-quality-action-normalization-and-leakage-in-robot-learning) · [Causal and Padding Masks](../03_transformers/attention.md#causal-and-padding-masks) · **Learn more:** [Open X-Embodiment](https://arxiv.org/abs/2310.08864) · [Octo](https://arxiv.org/abs/2405.12213) · [pi0](https://arxiv.org/abs/2410.24164) · [GR00T N1](https://arxiv.org/abs/2503.14734) · [openpi normalization docs](https://github.com/Physical-Intelligence/openpi/blob/main/docs/norm_stats.md) · [OpenVLA](https://arxiv.org/abs/2406.09246) · [pi0.5](https://arxiv.org/abs/2504.16054)

---

### VLA Pretraining, Co-Training, and Post-Training Recipes

**What:** VLA training usually runs in three stages: pretrain a vision-language model on web data, train on pooled robot demonstrations, then fine-tune on the target robot and task. Co-training keeps web or other robot data in the batches so that grounding survives. Mixture weights decide how often each robot and task is seen.

**Why/When:** Deciding how to spend a data and GPU budget: what to pool, what to freeze, and whether a new robot needs full fine-tuning.

**Key eq:** Task-robot group $j$ has $n_j$ samples, and pi0 weights it with exponent $\rho = 0.43$. After $N$ draws the group has been seen $E_j$ times. pi0.5 trains text and action tokens with cross-entropy and adds the flow loss with weight $\alpha$:

$$
w_j = \frac{n_j^{\rho}}{\sum_k n_k^{\rho}}, \qquad E_j = \frac{N w_j}{n_j} \propto n_j^{\rho - 1}
$$

$$
\mathcal{L} = \mathcal{L}_{\mathrm{CE}} + \alpha \mathcal{L}_{\mathrm{flow}}, \qquad \alpha = 0 \ \mathrm{in\ pretraining}, \quad \alpha = 10 \ \mathrm{in\ post\text{-}training}
$$

**Example:**

```python
import numpy as np
n = np.array([3_786_400, 2_135_463, 3_970])                    # RT-1, BridgeData V2 and UCSD Kitchen transitions
def share(power): return n**power / (n**power).sum()           # 1 samples in proportion to size, 0 equally
def epochs(power, draws=10_000_000): return (draws * share(power) / n).round(1).tolist()
print(share(1.0).round(3).tolist(), epochs(1.0))               # [0.639, 0.36, 0.001] [1.7, 1.7, 1.7]
print(share(0.43).round(3).tolist(), epochs(0.43))             # [0.545, 0.426, 0.029] [1.4, 2.0, 71.9]
print(share(0.0).round(3).tolist(), epochs(0.0))               # [0.333, 0.333, 0.333] [0.9, 1.6, 839.6]
```

**Gotchas & Edge Cases:**

- **Balancing repeats small datasets:** with exponent 0.43 the 3,970-step set above is seen 71.9 times while RT-1 is seen 1.4 times. Equal shares would repeat it 839.6 times. Cap the repeats, or stop sampling a set once its held-out error turns up.
- **Robot-only fine-tuning forgets the web:** RT-2 generalized better when web data stayed in the mix, at about half of the PaLI-X version's batches. Training from scratch did very poorly. Keep some vision-language data through the robot stage.
- **One hard dataset can drag the run:** OpenVLA mixed in DROID at 10%, saw its action-token accuracy stay low, and removed it for the final third of training. Plot loss per dataset, because the average hides this.
- **Frozen vision encoders:** prior VLM work found freezing helpful, but in two early prototypes OpenVLA's authors measured 80.0% success with a fine-tuned encoder and 46.7% with a frozen one. When they fine-tuned a smaller SigLIP-only OpenVLA variant on Franka tabletop tasks, freezing its encoder cut success from 69.7% to 47.0%. They suspect that web pretraining misses fine spatial detail.
- **Tuning only the last layer:** this scored 30.3% in tests of a smaller SigLIP-only OpenVLA variant. LoRA at rank 32 reached 68.2% against 69.7% for full fine-tuning, inside the reported error bars, while training 1.4% of the weights.
- **Stopping after one epoch:** language models rarely see their data more than once or twice. OpenVLA trained for 27 epochs, and real-robot results kept improving until action-token accuracy passed 95%.
- **Extra pixels can be wasted:** OpenVLA saw no gain from 384 px inputs over 224 px, and training took three times longer. Try a wrist camera view before raising the resolution everywhere.
- **Two action formats can leak:** pi0.5 trains FAST tokens and a flow expert on the same chunk and masks each from the other. Otherwise the expert could copy the answer from the tokens in training and have nothing to copy at test time.
- **Pseudo-actions are not robot actions:** GR00T N1 labels human video with learned latent actions and treats that data as a separate embodiment. Sending such labels through a real robot's action head corrupts its scale.
- **The base model does not remove the data bill:** pi0's task fine-tuning sets ranged from 5 hours for the simplest tasks to 100 hours or more for the most complex. Plan collection before choosing an architecture.

**See:** [Robot Datasets, OXE, and Scaling Data Collection](sim2real_data.md#robot-datasets-oxe-and-scaling-data-collection) · [Data Mixing, Curricula, and Annealing](../04_llm_training/pretraining_scaling.md#data-mixing-curricula-and-annealing) · [LoRA Formulation and Scaling](../04_llm_training/peft.md#lora-formulation-and-scaling) · [Catastrophic Forgetting and Alignment Tax](../04_llm_training/sft.md#catastrophic-forgetting-and-alignment-tax) · [Interactive Corrections, HG-DAgger, and Online RL Fine-Tuning](robot_learning.md#interactive-corrections-hg-dagger-and-online-rl-fine-tuning) · **Learn more:** [OpenVLA](https://arxiv.org/abs/2406.09246) · [pi0](https://arxiv.org/abs/2410.24164) · [pi0.5](https://arxiv.org/abs/2504.16054) · [RT-2](https://arxiv.org/abs/2307.15818) · [GR00T N1](https://arxiv.org/abs/2503.14734)

---

### Hierarchical Dual-System Control for Fast and Slow VLAs

**What:** A dual-system VLA splits control by time scale. A slow vision-language model, System 2, reads the scene and instruction about 1 to 10 times per second and emits a subtask, a short command or latent features. A fast policy, System 1, combines that guidance with fresh images and robot state to produce motor commands.

**Why/When:** Long instructions, live user corrections and large backbones on robots that need commands at 50 Hz or faster, as in GR00T N1, Hi Robot and pi0.5.

**Key eq:** Each level starts a pass every $T$ seconds and returns after latency $L$. At command rate $f$, a chunk of $H$ actions arrives with $k_{\mathrm{late}}$ of them already outdated, and it must last until the next chunk arrives:

$$
\mathrm{age\ of\ the\ image\ in\ use} \in [L, L + T), \qquad k_{\mathrm{late}} = \lceil f L \rceil, \qquad k_{\mathrm{late}} + f T \le H
$$

**Example:**

```python
import numpy as np
tick, k = 1000 / 120, np.arange(240, 1440)                     # ms per 120 Hz motor command, command index
def age(period, latency): return k - (k - latency) // period * period   # ticks since the newest usable image
s2, s1 = age(12, 12), age(8, 8)                                # 100 ms VLM pass; 63.9 ms chunk rounds up to 8 ticks
print([round(float(v) * tick, 1) for v in (s2.min(), s2.mean(), s2.max())])    # [100.0, 145.8, 191.7]
print([round(float(v) * tick, 1) for v in (s1.min(), s1.mean(), s1.max())])    # [66.7, 95.8, 125.0]
def drift(a, speed=0.2): return round(float(speed * a.max() * tick), 1)        # mm an object moves meanwhile
print(drift(s2), drift(s1))                                    # 38.3 25.0
late = int(s1.min())                                           # actions of a 16-step chunk already outdated on arrival
print(late, 16 - late)                                         # 8 8
```

**Gotchas & Edge Cases:**

- **Slow features are older than their rate suggests:** a 10 Hz System 2 with 100 ms latency serves features from images 100 to 191.7 ms old. An object moving at 0.2 m/s has shifted up to 38.3 mm by then. Give System 1 its own current images.
- **Blocking calls freeze the arm:** waiting 100 ms for System 2 skips 12 commands at 120 Hz. Run the two in separate processes, and let System 1 read the newest finished result.
- **Chunks arrive partly expired:** at 63.9 ms per chunk and 120 Hz, the first 8 of 16 actions are outdated on arrival. Pick actions by timestamp instead of starting from the first element, or the arm jumps backward.
- **Training without lag:** if features and images always come from the same instant in training, the deployed lag is out of distribution. Sample the feature age from the range measured on the robot.
- **Text is a narrow channel:** "pick up the cup" drops which handle, how fast and how hard. Hi Robot trains its two levels separately, and its authors note that neither knows the other's abilities except through the training examples. Limit commands to phrases the low level has been tested on.
- **Fixed timers miss events:** Hi Robot reruns its high level after one second or as soon as the user speaks. Add triggers for finished and failed subtasks, so the robot does not repeat a completed step.
- **New command, old chunk:** after a subtask change, queued actions still follow the previous plan. Flush or blend the queue at a safe point, and carry the gripper state through the switch.
- **The final layer may not be the best interface:** GR00T N1 feeds System 1 from the 12th layer of its language model, which ran faster and gave higher success than the final layer. Treat the layer index as a hyperparameter.
- **Latent interfaces break on upgrades:** System 1 learns one version of System 2's feature space. Retraining or swapping the VLM shifts those features, so release the two as a pair. Text commands survive upgrades better.
- **Quoted rates assume a data-center GPU:** GR00T N1 reports 10 Hz for System 2 and 63.9 ms per 16-action chunk on an L40. Measure again on the robot's own computer, under load, with every camera attached.

**See:** [Embodied Chain-of-Thought and Subtask Decomposition](embodied_reasoning_eval.md#embodied-chain-of-thought-and-subtask-decomposition) · [Action Chunking and Temporal Ensembling](robot_learning.md#action-chunking-and-temporal-ensembling) · [Observation Conditioning, History Windows, and Real-Time Latency](policy_architectures.md#observation-conditioning-history-windows-and-real-time-latency) · [Control Loops, PID, Impedance, and Whole-Body Control](robotics_basics.md#control-loops-pid-impedance-and-whole-body-control) · [Humanoid Whole-Body Locomotion and Dexterous Manipulation](../17_frontier/robotics_vla.md#humanoid-whole-body-locomotion-and-dexterous-manipulation) · **Learn more:** [GR00T N1](https://arxiv.org/abs/2503.14734) · [Hi Robot](https://arxiv.org/abs/2502.19417) · [pi0.5](https://arxiv.org/abs/2504.16054)

---

### VLA Generalization, OOD Failure Modes, and Inference Deployment

**What:** A VLA may handle new objects and wording yet fail when the camera, lighting, robot or required motion differs from its demonstrations. Deployment adds a shift of its own: latency, quantization and a different control rate change the closed loop even when the weights are identical.

**Why/When:** Moving a checkpoint from the lab to a new room or computer, and finding out whether a drop in success comes from the model, the images or the timing.

**Key eq:** Command rate $f$, inference latency $L$, chunk length $H$, and displacement $\Delta a$ per action learned at rate $f_{\mathrm{train}}$:

$$
k_{\mathrm{late}} = \lceil f L \rceil, \qquad H_{\mathrm{usable}} = H - k_{\mathrm{late}}, \qquad v_{\mathrm{deploy}} = \Delta a \cdot f_{\mathrm{deploy}} = v_{\mathrm{train}} \frac{f_{\mathrm{deploy}}}{f_{\mathrm{train}}}
$$

**Example:**

```python
import math
def arrival(latency_ms, hz, H):                                # actions outdated on arrival, actions still usable
    late = math.ceil(latency_ms * hz / 1000); return late, H - late
pi0 = [arrival(ms, 50, 50) for ms in (73, 86)]                 # pi0 on an RTX 4090: on-board, then over a network
print(pi0)                                                     # [(4, 46), (5, 45)]
oft = arrival(321, 25, 25)                                     # OpenVLA-OFT+ on an A100, bimanual ALOHA robot at 25 Hz
print(oft)                                                     # (9, 16)
delta = 0.020                                                  # meters per action, learned from 5 Hz delta-pose data
print([round(delta * hz, 3) for hz in (5, 1.2, 50)])           # [0.1, 0.024, 1.0]
```

**Gotchas & Edge Cases:**

- **Delta actions encode speed:** 20 mm per action at 5 Hz is 0.1 m/s. Run at 50 Hz it becomes 1 m/s, and at 1.2 Hz the arm crawls at 0.024 m/s. Resample the deltas or command velocities, and cap speed in the controller.
- **Quantization can fail through timing:** a smaller SigLIP-only OpenVLA variant scored 71.3% in bfloat16, 58.1% in int8 and 71.9% in int4. On the A5000 used, int8 ran at 1.2 Hz and int4 at 3 Hz for data recorded at 5 Hz. With blocking control, which removes the timing effect, int8 was comparable. Measure the rate before blaming precision.
- **Camera pose is the fragile input:** in the real-robot results that SIMPLER uses for comparison, a new camera pose cost an RT-1 policy trained without image augmentation 46 points of success, and new lighting cost 8. Fix the mount, save a reference image and compare it before every session.
- **Preprocessing must match exactly:** crop, resize filter, channel order and rotation all shift the input. OpenVLA's authors rotate LIBERO images by 180 degrees in training and testing because the simulator returned them upside down. Ship the transform with the checkpoint.
- **New dynamics defeat good semantics:** RT-2 reached for the right object but could not control a rolling pen, or a banana pushed far from its center of mass. Right target and wrong physics points to missing motion data, not to language.
- **Open-loop chunks react late:** pi0 replans every 0.5 s on its 50 Hz robots, so a dropped object can go unnoticed for that long plus the inference time. Shorten the executed part for moving or contact-rich scenes.
- **Averaging plans can hurt:** pi0 got worse with temporal ensembling and Octo saw no benefit. Overlapping chunks may hold two different valid paths, and their average can be neither.
- **Benchmark scores are in-distribution:** OpenVLA-OFT's 97.1% average on LIBERO follows fine-tuning on demonstrations of the same tasks. Report held-out objects, scenes and instructions separately.
- **Mean latency hides stalls:** pi0 measured 73 ms on board and 86 ms over a network. Size the chunk overlap for the 99th percentile, and define what the arm does when a chunk is late.
- **No warning when lost:** a VLA returns a smooth action for any image, even from a covered lens. Keep workspace, speed and force limits outside the model, with a stop that does not depend on it.

**See:** [State Estimation, Contact Dynamics, and Safety Limits](robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) · [Observation Conditioning, History Windows, and Real-Time Latency](policy_architectures.md#observation-conditioning-history-windows-and-real-time-latency) · [Simulation Benchmarks and SIMPLER Evaluation](embodied_reasoning_eval.md#simulation-benchmarks-and-simpler-evaluation) · [Real-World Robot Evaluation Protocols and Statistical Rigor](embodied_reasoning_eval.md#real-world-robot-evaluation-protocols-and-statistical-rigor) · [LLM Weight and Activation Quantization](../04_llm_training/compression.md#llm-weight-and-activation-quantization) · **Learn more:** [OpenVLA](https://arxiv.org/abs/2406.09246) · [OpenVLA-OFT](https://arxiv.org/abs/2502.19645) · [pi0](https://arxiv.org/abs/2410.24164) · [SIMPLER](https://arxiv.org/abs/2405.05941) · [RT-2](https://arxiv.org/abs/2307.15818) · [Octo](https://arxiv.org/abs/2405.12213)
