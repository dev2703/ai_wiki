# Decision Trees Cheatsheet
> Scope: flowcharts, criteria tables and break-even calculators for choosing model families, adaptation methods, agent designs, generative and world models, and robot policies with their serving and tests · **Related:** [README.md](README.md) · [failure_modes_fixes.md](failure_modes_fixes.md) · [equations.md](equations.md) · [decoding_table.md](decoding_table.md) · [memory_parallelism_formulas.md](memory_parallelism_formulas.md) · [notation_glossary.md](notation_glossary.md) · **Source:** compiled from the canonical cards linked in each row, with frontier entries as of 2026-12

### Choosing Model Families Across Tabular, Vision, and Sequences

**What:** Pick the family by the shape of one example and by what the model must keep. Tables go to linear models or boosted trees, images to a pretrained backbone, and long sequences to attention unless its cache no longer fits or nothing old has to be recalled exactly.

**Why/When:** Use it at the start of a project, before any tuning. A tree gives a first candidate, and a simple baseline on the same split has to confirm it.

**Decision Tree:** Start from one training example.

```mermaid
flowchart TD
    START["What does one example look like?"]
    START -->|"mixed columns"| TAB{"Is the signal mostly additive, or<br/>are there more columns than rows?"}
    START -->|"images"| VIS{"Does a pretrained backbone<br/>cover the domain?"}
    START -->|"long sequences"| SEQ{"Must old tokens be<br/>recalled exactly?"}
    TAB -->|"yes"| LIN["Regularized linear<br/>or logistic model"]
    TAB -->|"no"| GBDT["Gradient-boosted trees"]
    VIS -->|"yes"| PRE["Frozen ViT or ConvNeXt:<br/>probe, then fine-tune"]
    VIS -->|"no"| CNN["CNN, or self-supervised<br/>pretraining first"]
    SEQ -->|"no, a summary is enough"| SSM["SSM or gated RNN"]
    SEQ -->|"yes"| LEN{"Does the KV cache fit at<br/>full context and load?"}
    LEN -->|"yes"| ATT["Transformer with GQA or MLA"]
    LEN -->|"no"| HYB["Hybrid: about 1 attention<br/>layer in 8"]
```

**Criteria Table:** Cache and state sizes come from the example below, for 32 layers in 16-bit.

| Choice | Pick it when | Check first | Main cost or limit | Canonical Home |
| --- | --- | --- | --- | --- |
| Regularized linear or logistic model | Additive signal, sparse text features, or more columns than rows | Gain of boosted trees over it on the same folds | Misses interactions unless you build them, and needs scaled columns | [Logistic Regression](../01_classic_ml/linear_models.md#logistic-regression) |
| Gradient-boosted trees | Mixed columns with thresholds, interactions and missing values | Rounds chosen by early stopping on an inner split | Cannot extrapolate, and needs tuning | [XGBoost, LightGBM, and CatBoost](../01_classic_ml/trees_ensembles.md#xgboost-lightgbm-and-catboost) |
| Kernel SVM or kernel ridge (not in the tree) | Smooth boundary and few rows | Kernel matrix: 0.8 GB at 10,000 rows, 80 GB at 100,000 | Training time grows at least with the square of the rows | [The Kernel Trick and Mercer Condition](../01_classic_ml/svm_kernels.md#the-kernel-trick-and-mercer-condition), [Common Kernels and RBF](../01_classic_ml/svm_kernels.md#common-kernels-and-rbf) |
| Frozen ViT or ConvNeXt | Images resemble the pretraining data, labels are few | Linear-probe and kNN accuracy before any fine-tuning | Tied to the preprocessing of its checkpoint | [Patch Embeddings and Standard ViT Architecture](../12_computer_vision/vision_transformers.md#patch-embeddings-and-standard-vit-architecture), [Modern ConvNets and ConvNeXt Design](../12_computer_vision/cnns.md#modern-convnets-and-convnext-design) |
| CNN, or self-supervised pretraining first | Small data from an unusual sensor, or many unlabeled images of your own | Number of labeled and of unlabeled images | Locality helps with little data, large pretrained ViTs can overtake it | [ResNet, Bottlenecks, and Inductive Biases](../12_computer_vision/cnns.md#resnet-bottlenecks-and-inductive-biases), [Masked Image Modeling and MAE](../12_computer_vision/self_supervised.md#masked-image-modeling-and-mae) |
| Transformer with GQA or MLA | Copying, lookup or quoting matters and the cache fits | Cache per sequence: 128 MiB at 1,024 tokens, 16 GiB at 131,072 | Attention work grows with the square of the length | [MQA and GQA](../03_transformers/attention.md#mqa-and-gqa) |
| Hybrid of SSM and attention | Long context with some exact recall, and the full cache does not fit | Attention in 1 layer of 8 cuts the cache to about one eighth | The cache still grows with the context | [Hybrid Transformer-SSM Architectures](../13_state_space_models/linear_rnns_hybrids.md#hybrid-transformer-ssm-architectures) |
| SSM or gated RNN | Endless streams where a summary of the past is enough | State per sequence: 10 MiB at any length | Exact recall breaks down once the facts outgrow the state | [Choosing Between Full Attention, SSMs, and Hybrids](../13_state_space_models/linear_rnns_hybrids.md#choosing-between-full-attention-ssms-and-hybrids) |

**Example:** `mib` lists the MiB per sequence for 32 attention layers, for 4 attention and 28 Mamba layers, and for 32 Mamba layers.

```python
kv, D = 2 * 8 * 128, 4096                                  # numbers cached per token and layer (8 KV heads), model width
ssm = 2 * D * (16 + 4)                                     # one Mamba layer: state 16 plus convolution window 4
print(ssm / kv)  # 80.0
def mib(T): return [round(n * 2 / 2**20, 1) for n in (32 * kv * T, 4 * kv * T + 28 * ssm, 32 * ssm)]
print(mib(1024))  # [128.0, 24.8, 10.0]
print(mib(131072))  # [16384.0, 2056.8, 10.0]
def gram_gb(n): return 8 * n**2 / 1e9                      # float64 kernel matrix
print(gram_gb(10_000), gram_gb(100_000))  # 0.8 80.0
def vit(side, patch=16): return (side // patch)**2
print(vit(224), vit(448), (vit(448) / vit(224))**2)  # 196 784 16.0
```

**Gotchas & Edge Cases:**

- **Equal perplexity hides a recall gap:** in one study, Mamba models had slightly lower perplexity than Pythia Transformers that beat them at copying. In a phone-book test a 410M Pythia beat a 2.8B Mamba from 70 entries on. Test recall at your own context length ([State Capacity, Recall Limits, and Associative Memory](../13_state_space_models/mamba.md#state-capacity-recall-limits-and-associative-memory)).
- **Memory break-even is not quality break-even:** the first line of the example says that a Mamba layer needs less memory than 8 KV heads after 80 tokens. It says nothing about whether the smaller state keeps what you need. Against 32 KV heads the figure would be 20, so name the baseline ([Choosing Between Full Attention, SSMs, and Hybrids](../13_state_space_models/linear_rnns_hybrids.md#choosing-between-full-attention-ssms-and-hybrids)).
- **A faster layer is not a faster model:** the Mamba papers report kernels that pass FlashAttention-2 near 2,000 tokens. At that length a whole Transformer may still train faster, because half of its layers are cheap MLPs ([Choosing Between Full Attention, SSMs, and Hybrids](../13_state_space_models/linear_rnns_hybrids.md#choosing-between-full-attention-ssms-and-hybrids)).
- **Doubling the resolution costs 16 times the attention:** going from 224 to 448 pixels turns 196 patches into 784. Settle the input size before you compare backbones ([Patch Embeddings and Standard ViT Architecture](../12_computer_vision/vision_transformers.md#patch-embeddings-and-standard-vit-architecture)).
- **The recipe can beat the architecture:** much of ConvNeXt's gain over old ResNets came from AdamW, 300 epochs and stronger augmentation. Train all candidates with one recipe ([Modern ConvNets and ConvNeXt Design](../12_computer_vision/cnns.md#modern-convnets-and-convnext-design)).
- **Random splits hide what each family cannot do:** trees go flat outside the training range and linear models miss interactions. Test on the latest period, and combine a linear trend with trees on the rest if you need both ([Decision Trees and CART](../01_classic_ml/trees_ensembles.md#decision-trees-and-cart)).
- **Try a random forest before you tune boosting:** it needs little tuning and gives an out-of-bag score, so it shows early whether a nonlinear model helps at all. That score is too optimistic for grouped or time-ordered rows ([Random Forest and Extra-Trees](../01_classic_ml/trees_ensembles.md#random-forest-and-extra-trees)).
- **A context that fits may still not be used (as of 2026-12):** DeepSeek-V4-Pro (vendor preview report, April 2026) scores 0.92 on a recall test at 128K tokens and 0.59 at 1M. Sparse attention pays off late as well: NSA (preprint, February 2025) ran its forward pass 9.0 times faster at 64K, but only 2.1 times at 8K ([Native Sparse Attention and Sub-Quadratic Long-Context Backbones](../17_frontier/architectures_efficiency.md#native-sparse-attention-and-sub-quadratic-long-context-backbones)).

**See:** [Ridge Regression](../01_classic_ml/linear_models.md#ridge-regression) · [Gradient Boosting](../01_classic_ml/trees_ensembles.md#gradient-boosting) · [Hierarchical Vision Transformers and Window Attention](../12_computer_vision/vision_transformers.md#hierarchical-vision-transformers-and-window-attention) · [Multi-Head Latent Attention](../03_transformers/attention.md#multi-head-latent-attention) · [Classic ML, Optimization, and Generalization Failures](failure_modes_fixes.md#classic-ml-optimization-and-generalization-failures) · [KV Cache Sizing, Roofline Intensity, and Serving Throughput](memory_parallelism_formulas.md#kv-cache-sizing-roofline-intensity-and-serving-throughput) · **Learn more:** [scikit-learn: ensembles](https://scikit-learn.org/stable/modules/ensemble.html) · [ViT](https://arxiv.org/abs/2010.11929) · [ConvNeXt](https://arxiv.org/abs/2201.03545) · [Mamba](https://arxiv.org/abs/2312.00752) · [Jamba](https://arxiv.org/abs/2403.19887)

---

### Choosing Adaptation Strategy Across Prompting, RAG, SFT, and RL

**What:** Choose by the kind of error. Missing or changing facts call for retrieval, wrong format or tone for supervised fine-tuning (SFT), and a weak skill for reinforcement learning (RL), provided a program can grade the answer and some samples already pass.

**Why/When:** Use it after a prompt has been tested on a fixed eval set. Sort the failures by type first, because one project often needs two of these methods.

**Decision Tree:** Every new method goes back to the same eval set.

```mermaid
flowchart TD
    START["Write the eval set,<br/>then test the best prompt"]
    START --> OK{"Does prompting pass?"}
    OK -->|"yes"| SHIP["Keep the prompt and<br/>validate its output"]
    OK -->|"no"| FACT{"Are the errors missing<br/>or outdated facts?"}
    FACT -->|"yes"| RAG["RAG with citations"]
    FACT -->|"no"| FORM{"Is it format, tone<br/>or tool-call style?"}
    FORM -->|"yes"| SFT["SFT with LoRA"]
    FORM -->|"no, a skill"| CHECK{"Can a program<br/>check the answer?"}
    CHECK -->|"no, people compare"| PREF["DPO, or a reward<br/>model with PPO"]
    CHECK -->|"yes"| PASS{"Do some samples<br/>already pass?"}
    PASS -->|"yes"| RLVR["RL with verifiable rewards,<br/>such as GRPO"]
    PASS -->|"no"| DIST["SFT on worked solutions or<br/>distillation, then test again"]
```

**Criteria Table:** Look at the third column before you invest in a method.

| Choice | Pick it when | Check first | Main cost or limit | Canonical Home |
| --- | --- | --- | --- | --- |
| Better prompt | The model already has the skill | Accuracy at 0, 4, 8 and 20 examples, since gains level off after about 20 | Examples are paid for in every call | [In-Context Learning and Few-Shot Prompting](../04_llm_training/prompting.md#in-context-learning-and-few-shot-prompting) |
| RAG | Facts change, differ by user, or need a source | Accuracy with the correct passage inserted by hand | Does not teach a format or a skill | [Efficient RAG Decoding and RAG vs Fine-Tuning](../10_agentic_ai/rag.md#efficient-rag-decoding-and-rag-vs-fine-tuning) |
| SFT with LoRA | Stable format, tone or tool calls | About 1,000 varied and clean examples can be enough | A poor store for facts, which cannot be updated or cited | [Data Quality and the LIMA Principle](../04_llm_training/sft.md#data-quality-and-the-lima-principle), [LoRA Formulation and Scaling](../04_llm_training/peft.md#lora-formulation-and-scaling) |
| Full fine-tuning (not in the tree) | A language or domain that an adapter cannot hold | Perplexity on old data, with 5–10% of it mixed in | Forgetting, and one full checkpoint per variant | [Catastrophic Forgetting and Alignment Tax](../04_llm_training/sft.md#catastrophic-forgetting-and-alignment-tax) |
| DPO, or a reward model with PPO | People can rank answers, but nobody can write a check | Number of comparisons: below about 2,000, reward models stayed close to chance | Length bias and overoptimization | [Direct Preference Optimization](../07_rl_for_llms/preference_optimization.md#direct-preference-optimization), [Reward Overoptimization and Goodhart Dynamics](../07_rl_for_llms/reward_models.md#reward-overoptimization-and-goodhart-dynamics) |
| RL with verifiable rewards | A program grades the answer and some samples pass | Share of mixed groups of 8: 0.077 at a 1% pass rate, 0.337 at 5% | Needs many samples, and the grader will be gamed | [RLHF vs RLVR Paradigms](../07_rl_for_llms/rlhf_pipeline.md#rlhf-vs-rlvr-paradigms), [Group Relative Policy Optimization](../07_rl_for_llms/policy_optimization.md#group-relative-policy-optimization) |
| SFT on worked solutions, or distillation | Almost no sample passes, but an expert or a stronger model can show the way | Pass rate afterwards, to decide whether RL can start | Copies the mistakes and the style of the teacher | [Reasoning-Trace Distillation and On-Policy Self-Distillation](../08_reasoning/reasoning_models.md#reasoning-trace-distillation-and-on-policy-self-distillation) |

**Example:** Requests until a training run pays for itself, group sizes for RL, and the price of a cached long context against a short RAG prompt.

```python
import math
def payback(train_usd, saved_tokens, usd_per_m): return math.ceil(train_usd / (saved_tokens * usd_per_m / 1e6))
print(payback(500, 3000, 3.0))  # 55556
def mixed(p, G): return 1 - p**G - (1 - p)**G              # share of groups with both passing and failing answers
print([round(mixed(p, 8), 3) for p in (0.01, 0.05, 0.5)])  # [0.077, 0.337, 0.992]
def group_size(p, share=0.5): return next(G for G in range(2, 10**4) if mixed(p, G) >= share)
print([group_size(p) for p in (0.01, 0.05, 0.5)])  # [69, 14, 2]
def input_cost(tokens, cached=0.0): return tokens * (1 - 0.9 * cached)   # cache reads at a tenth of the price
print(round(input_cost(200_000, cached=1.0) / input_cost(4_000), 1))  # 5.0
```

**Gotchas & Edge Cases:**

- **Prompt caching moves the payback point:** in the example a `$500` training run pays off after 55,556 requests that each save 3,000 tokens. If those tokens are a cached prefix at a tenth of the price (Anthropic cache reads, as of 2026-12), it takes ten times as many ([Agent FinOps, Caching, SLOs, and Observability](../10_agentic_ai/production_agentops.md#agent-finops-caching-slos-and-observability)).
- **A low pass rate calls for demonstrations, not for bigger groups:** at a 1% pass rate, half of the groups are mixed only with 69 samples each, at 5% with 14. The bill grows with every sample, while a few worked solutions can lift the pass rate itself ([DAPO and Dr GRPO Fixes](../07_rl_for_llms/policy_optimization.md#dapo-and-dr-grpo-fixes)).
- **RAG and fine-tuning combine well:** train on prompts that contain distractors and sometimes lack the right document, as RAFT does. The model then learns what to do after a miss, and the index still supplies the facts ([Efficient RAG Decoding and RAG vs Fine-Tuning](../10_agentic_ai/rag.md#efficient-rag-decoding-and-rag-vs-fine-tuning)).
- **A lost skill may only be suppressed:** if perplexity on old data is stable and a few examples bring the skill back, a prompt or data change is enough. If perplexity has jumped and examples do not help, the skill was overwritten and needs replay ([Catastrophic Forgetting and Alignment Tax](../04_llm_training/sft.md#catastrophic-forgetting-and-alignment-tax)).
- **An adapter belongs to one base and one chat template:** a LoRA trained on the base model still loads into the instruct model, and quality drops without an error. Store the base hash and the tokenizer revision with it ([Adapter Serving and Merging](../04_llm_training/peft.md#adapter-serving-and-merging)).
- **SFT can use up the room that RL needs:** long training on a small set narrows the samples, and groups that all agree teach nothing. Stop SFT once the format is right ([SFT as RL Ceiling and Format Priming](../04_llm_training/sft.md#sft-as-rl-ceiling-and-format-priming)).
- **With a teacher, distill before you try RL:** Qwen3 reports 74.4% on AIME 2024 for its 8B model after 1,800 GPU hours of on-policy distillation, and 67.6% after 17,920 GPU hours of RL. The training of the teachers is not in that count ([Reasoning-Trace Distillation and On-Policy Self-Distillation](../08_reasoning/reasoning_models.md#reasoning-trace-distillation-and-on-policy-self-distillation)).
- **A long context is not free retrieval:** 200,000 fully cached tokens still cost 5 times as much as a fresh RAG prompt of 4,000 in the example, and facts in the middle can be overlooked ([Context Rot, Lost-in-the-Middle, and Token Budgets](../10_agentic_ai/context_engineering.md#context-rot-lost-in-the-middle-and-token-budgets)).
- **A playbook can stand in for training (as of 2026-12):** ACE (ICLR 2026) adds lessons to the prompt entry by entry while the model stays frozen. Without labels it can backfire: on one finance task accuracy fell from 70.7% to 67.3% ([Continual Learning, Persistent Memory, and Test-Time Adaptation](../17_frontier/reasoning_agents.md#continual-learning-persistent-memory-and-test-time-adaptation)).

**See:** [RL, Alignment, and Reasoning Failure Modes](failure_modes_fixes.md#rl-alignment-and-reasoning-failure-modes) · [KTO and Unpaired Preference Learning](../07_rl_for_llms/preference_optimization.md#kto-and-unpaired-preference-learning) · [Cold-Start SFT vs Pure RL Emergence](../08_reasoning/rl_for_reasoning.md#cold-start-sft-vs-pure-rl-emergence) · [Mid-Training and Long-Context Adaptation](../04_llm_training/pretraining_scaling.md#mid-training-and-long-context-adaptation) · [Knowledge Distillation](../04_llm_training/compression.md#knowledge-distillation) · [Test-Time Search, Voting, and Diversity Budgets](decoding_table.md#test-time-search-voting-and-diversity-budgets) · **Learn more:** [RAG](https://arxiv.org/abs/2005.11401) · [LoRA](https://arxiv.org/abs/2106.09685) · [DPO](https://arxiv.org/abs/2305.18290) · [DeepSeek-R1](https://arxiv.org/abs/2501.12948)

---

### Choosing Agentic Architecture Across Workflows, Loops, and Graphs

**What:** Add autonomy only when a simpler design fails the eval. Known steps belong in a workflow, unknown steps in one agent loop with a check. A graph adds saved state and branches, and several agents add parallel search or separate permissions.

**Why/When:** Use it before you pick a framework, because this choice sets cost, latency, testability and the attack surface.

**Decision Tree:** Stop at the first design that passes. Whatever you reach, an action that cannot be undone also needs human approval.

```mermaid
flowchart TD
    START{"Can one model call with<br/>retrieval pass the eval?"}
    START -->|"yes"| ONE["Single call plus validation"]
    START -->|"no"| KNOWN{"Are the steps known<br/>before the run?"}
    KNOWN -->|"yes"| SHAPE{"Do the steps depend<br/>on each other?"}
    SHAPE -->|"yes"| CHAIN["Prompt chain with gates,<br/>router in front"]
    SHAPE -->|"no"| PAR["Parallel calls,<br/>then a merge step"]
    KNOWN -->|"no"| TEST{"Can code check<br/>each result?"}
    TEST -->|"no"| HUMAN["Human approval step,<br/>build the check first"]
    TEST -->|"yes"| LOOP["One agent loop with<br/>budget and stop rules"]
    LOOP --> GROW{"More than 3 or 4 phases,<br/>fan-out or long pauses?"}
    GROW -->|"yes"| GRAPH["Graph with checkpoints"]
    GROW -->|"no"| SPLIT{"Separate context, permissions<br/>or parallel search?"}
    GRAPH --> SPLIT
    SPLIT -->|"yes"| MULTI["Orchestrator with sub-agents"]
    SPLIT -->|"no"| KEEP["Keep the loop or graph<br/>you already have"]
```

**Criteria Table:** Success rates assume independent steps and a perfect check, so measure your own chain.

| Choice | Pick it when | Check first | Main cost or limit | Canonical Home |
| --- | --- | --- | --- | --- |
| Single call plus validation | One prompt with the right passages covers the task | Pass rate on the eval set, counting invalid output as a failure | No recovery inside the call | [Core RAG Architecture and Failure Points](../10_agentic_ai/rag.md#core-rag-architecture-and-failure-points) |
| Prompt chain with gates | The steps are known and build on each other | 10 steps at 95% succeed in 0.599 of runs, or 0.975 with a perfect check and one retry (10.5 calls) | Nothing downstream repairs a wrong route | [Deterministic Workflows vs Autonomous Agent Patterns](../10_agentic_ai/patterns_security.md#deterministic-workflows-vs-autonomous-agent-patterns) |
| Parallel calls | The steps do not depend on each other | With 10 branches and a 1% slow tail, 9.6% of runs wait for a straggler | The merge step must handle missing and conflicting results | [Core Graph Topologies and Fan-Out Fan-In](../10_agentic_ai/graph_orchestration.md#core-graph-topologies-and-fan-out-fan-in) |
| Human approval step | No code can check the result, or the action cannot be undone | Approvals bound to exact arguments, used once | Slow, and useless if people approve a tool instead of a call | [Least-Privilege Tool Sandboxing and Human Approvals](../10_agentic_ai/patterns_security.md#least-privilege-tool-sandboxing-and-human-approvals) |
| One agent loop | The next step depends on what the agent finds | A check with 5% false passes accepts a wrong result with probability 0.401 within 10 tries | Input tokens grow with the square of the steps | [Production Agent Loops and Verification Engineering](../10_agentic_ai/harness_loops.md#production-agent-loops-and-verification-engineering) |
| Graph with checkpoints | Phases have their own tools, permissions or retry budgets | More than 3–4 phases in one loop body | Many tiny nodes lose context at each border | [Graph Engineering vs Loop Engineering](../10_agentic_ai/graph_orchestration.md#graph-engineering-vs-loop-engineering) |
| Orchestrator with sub-agents | Parallel search, separate context or separate permissions | About 15 times the tokens of a chat, against 4 times for one agent | Lost details at handoffs, conflicting writes | [Role Specialization and Context Isolation](../10_agentic_ai/multi_agent.md#role-specialization-and-context-isolation), [Multi-Agent Failure Modes and Coordination Tax](../10_agentic_ai/multi_agent.md#multi-agent-failure-modes-and-coordination-tax) |

**Example:** `break_even` returns what one success must be worth, in units of one chat's tokens, before a 15x team at 90% beats a 4x agent at 60%.

```python
def chain(p, n, retries=0): return round((1 - (1 - p)**(1 + retries))**n, 3)   # perfect gate, independent retries
print(chain(0.95, 10), chain(0.95, 10, retries=1))  # 0.599 0.975
def calls(p, n, retries): return round(n * sum((1 - p)**r for r in range(retries + 1)), 2)
print(calls(0.95, 10, 1))  # 10.5
def step_rate(target, n): return round(target**(1 / n), 4)
print([step_rate(0.9, n) for n in (3, 10, 50)])  # [0.9655, 0.9895, 0.9979]
def break_even(cost_a, ok_a, cost_b, ok_b): return round((cost_b - cost_a) / (ok_b - ok_a), 1)
print(break_even(4, 0.6, 15, 0.9))  # 36.7
```

**Gotchas & Edge Cases:**

- **A fixed flow does not fix the output:** a workflow pins the order of the calls, while every model step still varies and can fail. Test each step on its own as well as the whole chain ([Deterministic Workflows vs Autonomous Agent Patterns](../10_agentic_ai/patterns_security.md#deterministic-workflows-vs-autonomous-agent-patterns)).
- **Retries help only against random errors:** the 0.975 assumes a perfect check and independent attempts. The same model with the same prompt tends to repeat its mistake, so change the input or the instructions between tries ([Deterministic Workflows vs Autonomous Agent Patterns](../10_agentic_ai/patterns_security.md#deterministic-workflows-vs-autonomous-agent-patterns)).
- **Late steps cost more than early ones:** the whole history is sent again each time, so 10 steps cost `$0.37` and 40 steps `$4.17` in the card. Compact the history before you raise the step limit ([Cost, Latency, and Token-Budget Metrics](../09_evaluation/agentic_metrics.md#cost-latency-and-token-budget-metrics)).
- **A framework limit is not a stop rule:** LangGraph allows 10,007 supersteps by default since version 1.1.4 (as of 2026-12), which ends a runaway graph long after the budget is gone. Set your own limit and an exit to a person ([Graph Failure Modes and Anti-Patterns](../10_agentic_ai/graph_orchestration.md#graph-failure-modes-and-anti-patterns)).
- **A loop hidden in one node is one checkpoint:** a crash in iteration 19 starts again at iteration 1. Make expensive iterations steps of the graph ([Graph Engineering vs Loop Engineering](../10_agentic_ai/graph_orchestration.md#graph-engineering-vs-loop-engineering)).
- **Compare designs at equal tokens:** token use alone explained 80% of the variance on BrowseComp in Anthropic's report. A team that wins with almost four times the tokens may only prove that more tokens help ([Multi-Agent Failure Modes and Coordination Tax](../10_agentic_ai/multi_agent.md#multi-agent-failure-modes-and-coordination-tax)).
- **Autonomy widens the damage of an injection:** when the model picks the actions, planted text can change the plan itself. Keep payments, deletions and messages on fixed paths behind policy checks ([Prompt Injection and Indirect Data-Instruction Mixing](../10_agentic_ai/patterns_security.md#prompt-injection-and-indirect-data-instruction-mixing)).
- **Long tasks need very rare errors (as of 2026-12):** one OSWorld 2.0 setup (preprint, June 2026) averages 318 calls per task. At 99.9% per call, 0.73 of such runs stay clean, at 99% only 0.04. Checkpoints that catch errors early are what breaks this arithmetic ([Long-Horizon Autonomous Software and Computer-Use Agents](../17_frontier/reasoning_agents.md#long-horizon-autonomous-software-and-computer-use-agents)).

**See:** [RAG, Agentic Systems, and Evaluation Failures](failure_modes_fixes.md#rag-agentic-systems-and-evaluation-failures) · [Agent Harness Architecture and Minimalism](../10_agentic_ai/harness_loops.md#agent-harness-architecture-and-minimalism) · [Termination Engineering, Escalation, and Loop Economics](../10_agentic_ai/harness_loops.md#termination-engineering-escalation-and-loop-economics) · [Durable Execution and Replay-Safe Checkpointing](../10_agentic_ai/production_agentops.md#durable-execution-and-replay-safe-checkpointing) · [Coordination Mechanisms and Handoff Protocols](../10_agentic_ai/multi_agent.md#coordination-mechanisms-and-handoff-protocols) · [Agentic RAG vs Static Retrieval Pipelines](../10_agentic_ai/agentic_rag.md#agentic-rag-vs-static-retrieval-pipelines) · **Learn more:** [Building effective agents](https://www.anthropic.com/research/building-effective-agents) · [Multi-agent research system](https://www.anthropic.com/research/multi-agent-research-system) · [LangGraph graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)

---

### Choosing Generative, Vision, and World-Model Paradigms

**What:** Choose by what has to come out. Labels, boxes and masks need a perception model, pictures and clips a generator, novel views a 3D scene, and the next state after an action a world model. Then the number of network calls you can afford decides between the candidates.

**Why/When:** Use it before you train anything large. In images, detection and world models, a pretrained model or a planner on frozen features often covers the task.

**Decision Tree:** Follow the required output.

```mermaid
flowchart TD
    START["What must come out?"]
    START -->|"labels, boxes, masks"| FIX{"Is the class list fixed?"}
    START -->|"images or video"| FAST{"Only 1 to 4 network<br/>calls per sample?"}
    START -->|"a 3D scene from photos"| THREED["3D Gaussian splatting<br/>or NeRF"]
    START -->|"next state after an action"| SEE{"Must a person or a policy<br/>see the frames?"}
    FIX -->|"yes"| DET["Fine-tuned detector<br/>or segmenter"]
    FIX -->|"no"| OPEN["Open-vocabulary detector,<br/>SAM or a VLM"]
    FAST -->|"no"| DIFF["Latent diffusion<br/>or flow matching"]
    FAST -->|"yes"| DISTL["Distilled flow, consistency<br/>model or GAN"]
    SEE -->|"yes"| VID["Action-conditioned<br/>video model"]
    SEE -->|"no"| REW{"Is there a reward?"}
    REW -->|"yes"| LATENT["Dreamer or TD-MPC2"]
    REW -->|"no, a goal image"| JEPA["Action-conditioned JEPA<br/>with planning"]
```

**Criteria Table:** Calls are network evaluations per sample or per action.

| Choice | Pick it when | Check first | Main cost or limit | Canonical Home |
| --- | --- | --- | --- | --- |
| Fine-tuned detector or segmenter | The classes are fixed and labeled | COCO AP over all IoU thresholds, not only AP50 | New classes need new labels | [Two-Stage vs One-Stage Detectors](../12_computer_vision/detection.md#two-stage-vs-one-stage-detectors), [Mask R-CNN, Mask2Former, and Query-Based Masks](../12_computer_vision/segmentation.md#mask-r-cnn-mask2former-and-query-based-masks) |
| Open-vocabulary detector, SAM or a VLM | Classes change, or labels are missing | Score threshold per vocabulary, on your own images | The wording of the prompt changes results | [Open-Vocabulary Detection and Detection Metrics](../12_computer_vision/detection.md#open-vocabulary-detection-and-detection-metrics), [Promptable Segmentation and SAM Architecture](../12_computer_vision/segmentation.md#promptable-segmentation-and-sam-architecture) |
| Latent diffusion or flow matching | Quality and variety matter more than speed | Calls: 50 guided steps need 100, 18 Heun steps without guidance 35 | The autoencoder limits fine detail | [Latent Diffusion, DiT, and Noise Schedules](../11_generative_models/diffusion.md#latent-diffusion-dit-and-noise-schedules), [Conditional Flow Matching Objective](../11_generative_models/flow_matching.md#conditional-flow-matching-objective) |
| Distilled flow, consistency model or GAN | Only 1 to 4 calls fit the budget | Samples until the distillation run pays off: 750,000 in the example | The teacher's guidance scale is baked in, a GAN may drop modes | [Distillation, Consistency Models, and Reflow](../11_generative_models/flow_matching.md#distillation-consistency-models-and-reflow), [Non-Saturating Loss and Mode Collapse](../11_generative_models/gans.md#non-saturating-loss-and-mode-collapse) |
| 3D Gaussian splatting or NeRF | New views of one scene from photos with known cameras | NeRF needs over 100 million network queries for one 800×800 image | One optimization per scene | [3D Gaussian Splatting and Differentiable Rasterization](../12_computer_vision/geometry_3d.md#3d-gaussian-splatting-and-differentiable-rasterization), [Neural Radiance Fields and Volume Rendering](../12_computer_vision/geometry_3d.md#neural-radiance-fields-and-volume-rendering) |
| Action-conditioned video model | People watch the result, or a policy needs pixels | PSNR lost when actions are shuffled, and the delay until a frame reacts | Drift in long rollouts | [Action-Conditioned and Interactive Video World Models](../16_world_models/video_world_models.md#action-conditioned-and-interactive-video-world-models) |
| Dreamer or TD-MPC2 | There is a reward and a control loop | Per action: one policy pass, or 9,216 latent steps with planning | A biased reward head teaches the wrong behavior | [Dreamer Imagination Rollouts and Actor-Critic Learning](../16_world_models/latent_world_models.md#dreamer-imagination-rollouts-and-actor-critic-learning), [TD-MPC and Implicit Latent Dynamics Planning](../16_world_models/latent_world_models.md#td-mpc-and-implicit-latent-dynamics-planning) |
| Action-conditioned JEPA with planning | Robot data without rewards, and a goal image | 8,000 predictor calls and 16 s per action on one RTX 4090 | Far from real time, and no decoder to look at | [Action-Conditioned JEPA and Latent Planning](../16_world_models/jepa_predictive.md#action-conditioned-jepa-and-latent-planning) |

**Example:** `plan` counts latent steps per action for PlaNet, TD-MPC2 and V-JEPA 2-AC. The GPU hours, seconds and milliseconds are assumptions, so insert your own.

```python
def net_calls(steps, heun=False, cfg=True): return (2 * steps - 1 if heun else steps) * (2 if cfg else 1)
print(net_calls(18, heun=True, cfg=False), net_calls(50), net_calls(4, cfg=False))  # 35 100 4
def distill_pays(train_gpu_h, calls_before, calls_after, sec_per_call):   # samples needed to repay the distillation run
    return round(train_gpu_h * 3600 / ((calls_before - calls_after) * sec_per_call))
print(distill_pays(1000, 100, 4, 0.05))  # 750000
def plan(samples, rounds, horizon): return samples * rounds * horizon
print(plan(1000, 10, 12), plan(512, 6, 3), plan(800, 10, 1))  # 120000 9216 8000
def max_hz(model_calls, batch, ms): return round(1000 / (model_calls / batch * ms), 1)
print(max_hz(9216, 512, 5), max_hz(120_000, 1000, 5))  # 11.1 1.7
```

**Gotchas & Edge Cases:**

- **Count network calls, not steps:** Heun calls the network twice per step except on the last one, and guidance doubles everything. "20 steps" can therefore mean 20 calls or 78 ([DDIM and High-Order Diffusion Samplers](../11_generative_models/diffusion.md#ddim-and-high-order-diffusion-samplers)).
- **The autoencoder sets the ceiling:** small text and faces that are lost in the latent never come back. Measure reconstruction on your own images before you train the generator ([Latent Spaces for Modern Generative Pipelines](../11_generative_models/autoencoders_vae.md#latent-spaces-for-modern-generative-pipelines)).
- **Distill last:** the student copies the guidance scale and the errors of its teacher, so every change to the teacher means another distillation run. Adding ordinary guidance on top guides twice ([Distillation, Consistency Models, and Reflow](../11_generative_models/flow_matching.md#distillation-consistency-models-and-reflow)).
- **The best guidance scale depends on the metric:** DiT-XL/2 reports its FID of 2.27 at scale 1.5, while text alignment keeps rising at larger scales. State the scale next to every number ([Classifier-Free Guidance and Guidance Schedules](../11_generative_models/diffusion.md#classifier-free-guidance-and-guidance-schedules)).
- **Frames per second is not reaction time:** Self Forcing generates 17 frames per second, but its first frames take 0.69 s on an H100. Measure the time from an action to the first visible change ([Action-Conditioned and Interactive Video World Models](../16_world_models/video_world_models.md#action-conditioned-and-interactive-video-world-models)).
- **JEPA ignores noise, not every distractor:** a slowly moving shadow is easier to predict than the task state, so it can crowd out the object. Try a larger latent before you change the training objective ([JEPA vs Generative Reconstruction World Models](../16_world_models/jepa_predictive.md#jepa-vs-generative-reconstruction-world-models)).
- **Diffusion for text wins with few users (as of 2026-12):** DiffusionGemma (vendor report, July 2026) is 4.11 times as fast as its autoregressive twin with multi-token prediction for one user, and 1.35 times for 16. On AIME 2026 it scores 69.1% in diffusion mode and 84.2% when it writes one token at a time ([Diffusion Language Models and Non-Autoregressive Parallel Decoding](../17_frontier/architectures_efficiency.md#diffusion-language-models-and-non-autoregressive-parallel-decoding)).
- **Interactive worlds forget what they do not show (as of 2026-12):** the docs of Genie 4 (vendor statement, November 2026) say that landmarks can shift or reset after you look away for 8 seconds or more. Keep important state outside the model ([Real-Time Interactive Video World Models and Autoregressive Diffusion](../17_frontier/world_models.md#real-time-interactive-video-world-models-and-autoregressive-diffusion)).

**See:** [Generative, Vision, Robotics, and World-Model Failures](failure_modes_fixes.md#generative-vision-robotics-and-world-model-failures) · [Physical Plausibility vs Visual Fidelity in Video Models](../16_world_models/video_world_models.md#physical-plausibility-vs-visual-fidelity-in-video-models) · [MPC and Cross-Entropy Method Planning](../06_rl/model_based_rl.md#mpc-and-cross-entropy-method-planning) · [Semantic, Instance, and Panoptic Segmentation](../12_computer_vision/segmentation.md#semantic-instance-and-panoptic-segmentation) · [GAN Minimax Objective and JS Divergence](../11_generative_models/gans.md#gan-minimax-objective-and-js-divergence) · [Generative Modeling, Vision, and World Model Equations](equations.md#generative-modeling-vision-and-world-model-equations) · **Learn more:** [Elucidating diffusion models](https://arxiv.org/abs/2206.00364) · [Flow matching](https://arxiv.org/abs/2210.02747) · [TD-MPC2](https://arxiv.org/abs/2310.16828) · [V-JEPA 2](https://arxiv.org/abs/2506.09985)

---

### Choosing Robotics Policy, Serving, and Evaluation Pipelines

**What:** Three choices follow each other. Known geometry favors classical control, demonstrations favor imitation, and a matching simulator allows RL. Inference time against the control period then decides how actions are executed, and the difference you want to prove decides how many trials you need.

**Why/When:** Use it before you collect data, because the control rate, the action format and the test plan all shape the recordings.

**Decision Tree:** The policy comes first, then its timing. Every path ends in the same test.

```mermaid
flowchart TD
    START{"Are objects and<br/>geometry known?"}
    START -->|"yes"| CLASSIC["Motion planning with<br/>impedance control"]
    START -->|"no"| DEMO{"Do you have demonstrations?"}
    DEMO -->|"no"| SIM{"Does a simulator match<br/>the real contacts?"}
    SIM -->|"yes"| SIMRL["RL in simulation with<br/>domain randomization"]
    CLASSIC --> EVAL
    SIMRL --> FIT
    SIM -->|"no"| TELE["Teleoperate: about 50 demos<br/>per environment and object"]
    DEMO -->|"yes"| LANG{"Many tasks chosen<br/>by language?"}
    TELE --> LANG
    LANG -->|"yes"| VLA["Fine-tune a VLA with<br/>an action expert"]
    LANG -->|"no"| SMALL["ACT, Diffusion Policy<br/>or flow policy"]
    VLA --> FIT{"Inference shorter than<br/>one control step?"}
    SMALL --> FIT
    FIT -->|"yes"| SYNC["Query every step"]
    FIT -->|"no"| ASYNC["Asynchronous chunks,<br/>delay at most half a chunk"]
    SYNC --> EVAL["Rank in a matching simulator<br/>or a learned evaluator, then<br/>blind paired real trials"]
    ASYNC --> EVAL
```

**Criteria Table:** The three serving rows are not in the tree. They apply when a large model runs on a shared server.

| Choice | Pick it when | Check first | Main cost or limit | Canonical Home |
| --- | --- | --- | --- | --- |
| Motion planning with impedance control | Objects and geometry are known | Contact force: a target 2 cm inside the surface gives 6 N at 300 N/m | Fails when the scene differs from the model | [Control Loops, PID, Impedance, and Whole-Body Control](../15_robotics_embodied/robotics_basics.md#control-loops-pid-impedance-and-whole-body-control) |
| RL in simulation | The simulator matches the real contacts | Replay real actions open loop in the simulator | The policy learns simulator errors, and delay is easily left out | [Domain Randomization and System Identification](../15_robotics_embodied/sim2real_data.md#domain-randomization-and-system-identification) |
| Teleoperated demonstrations | Contacts are hard to simulate | About 50 demonstrations per environment-object pair, then a new place (Data Scaling Laws, ICLR, April 2025, as of 2026-12) | Variety counts for more than repeats | [Robot Data Scaling Laws, Human Video Transfer, and Real-World Bottlenecks](../17_frontier/robotics_vla.md#robot-data-scaling-laws-human-video-transfer-and-real-world-bottlenecks) |
| ACT, Diffusion Policy or flow policy | One task family and tens of demonstrations | 10 DDIM steps took about 0.1 s on an RTX 3080 | Covers only what the demonstrations covered | [Diffusion Policy for Visuomotor Control](../15_robotics_embodied/policy_architectures.md#diffusion-policy-for-visuomotor-control), [Flow-Matching and Consistency Action Policies](../15_robotics_embodied/policy_architectures.md#flow-matching-and-consistency-action-policies) |
| VLA with an action expert | Many tasks chosen by language | A chunk of 50 steps and 14 dimensions: 700 token passes, or 10 passes of an action expert | Large model, slow calls | [Discrete Action Tokens vs Continuous Action Experts](../15_robotics_embodied/vla_models.md#discrete-action-tokens-vs-continuous-action-experts) |
| Query every step | Inference fits inside one control step | ACT needs about 10 ms in a period of 20 ms | Averaged chunks can mix two valid paths | [Action Chunking and Temporal Ensembling](../15_robotics_embodied/robot_learning.md#action-chunking-and-temporal-ensembling) |
| Asynchronous chunks | Inference takes longer than one control step | Delay up to half a chunk: 500 ms for 50 steps at 50 Hz | Reacts late, and needs a rule for late chunks | [Observation Conditioning, History Windows, and Real-Time Latency](../15_robotics_embodied/policy_architectures.md#observation-conditioning-history-windows-and-real-time-latency) |
| Serving: chunked prefill | One node or light traffic | A prompt of 8,000 tokens otherwise stalls running decodes for about 290 ms | Prefill and decode still share the same GPUs | [Prefill vs Decode Compute Characteristics](../05_llm_systems/inference_serving.md#prefill-vs-decode-compute-characteristics), [Continuous Batching and Chunked Prefill](../05_llm_systems/inference_serving.md#continuous-batching-and-chunked-prefill) |
| Serving: separate prefill and decode GPUs | Many replicas with strict latency targets | Moving 1.34 GB of cache takes 107.37 ms at 100 Gb/s | Idle GPUs under light traffic | [Disaggregated Serving and Latency SLAs](../05_llm_systems/inference_serving.md#disaggregated-serving-and-latency-slas) |
| Serving: speculative decoding | Small batches | Modeled speedup 2.801 up to batch 32, but 0.742 at 256 | The check becomes compute-bound near batch 59 | [Speculative Decoding in Production Serving](../05_llm_systems/speculative_decoding.md#speculative-decoding-in-production-serving) |
| Test: ranking in simulation | You compare checkpoints | Correlation with real results: 0.924 for SIMPLER, 0.308 for offline action error | Says little about absolute success rates | [Simulation Benchmarks and SIMPLER Evaluation](../15_robotics_embodied/embodied_reasoning_eval.md#simulation-benchmarks-and-simpler-evaluation) |
| Test: learned evaluator (as of 2026-12) | No simulator matches the scene | 46% of single verdicts were wrong in TwinTrial (preprint, December 2026) | Orders policies, does not certify them | [Closing the Sim-to-Real Verification Gap with Learned Evaluators](../17_frontier/world_models.md#closing-the-sim-to-real-verification-gap-with-learned-evaluators) |
| Test: blind paired real trials | The final decision between two policies | Without pairing, 82 trials per policy for 60% against 80%, and 285 for 95% against 99% | Hours of robot time and resets | [Real-World Robot Evaluation Protocols and Statistical Rigor](../15_robotics_embodied/embodied_reasoning_eval.md#real-world-robot-evaluation-protocols-and-statistical-rigor) |

**Example:** `late` counts the control steps that pass during one inference, and the last line is the batch size at which a check of 5 tokens per sequence turns compute-bound.

```python
import math
from statistics import NormalDist
z = NormalDist().inv_cdf
def trials(p1, p2, power=0.8):                             # per policy, two-sided 5% test of two success rates
    m, sd = (p1 + p2) / 2, (p1 * (1 - p1) + p2 * (1 - p2))**0.5
    return math.ceil(((z(0.975) * (2 * m * (1 - m))**0.5 + z(power) * sd) / (p1 - p2))**2)
print(trials(0.6, 0.8), trials(0.95, 0.99), trials(0.99, 0.999))  # 82 285 1059
print(math.ceil(math.log(0.05) / math.log(0.99)))  # 299
def late(ms, hz): return math.ceil(ms * hz / 1000)         # control steps that pass during one inference
print(late(10, 50), late(100, 50), late(600, 50))  # 1 5 30
print(int(295.5 / 5))  # 59
```

**Gotchas & Edge Cases:**

- **Delta actions encode speed:** 20 mm per action means 0.1 m/s at 5 Hz and 1 m/s at 50 Hz. Resample the actions or command velocities when the control rate changes ([VLA Generalization, OOD Failure Modes, and Inference Deployment](../15_robotics_embodied/vla_models.md#vla-generalization-ood-failure-modes-and-inference-deployment)).
- **Validation loss picks the wrong checkpoint:** in robomimic, taking the lowest validation loss or the last checkpoint gave 10% to 100% lower performance than the best one. Rank by rollouts, then retest the winner on fresh trials ([Data Quality, Action Normalization, and Leakage in Robot Learning](../15_robotics_embodied/sim2real_data.md#data-quality-action-normalization-and-leakage-in-robot-learning)).
- **Faster inference is not faster reaction:** with eight executed steps at 10 Hz, going from 100 to 20 ms per call cuts the worst case only from 1,000 to 840 ms. Replanning after two steps cuts it to 240 ms ([Flow-Matching and Consistency Action Policies](../15_robotics_embodied/policy_architectures.md#flow-matching-and-consistency-action-policies)).
- **Mean latency hides stalls:** pi0 measured 73 ms on board and 86 ms over a network, both longer than a 20 ms step at 50 Hz. Size the overlap of the chunks for the 99th percentile, and define what the arm does when a chunk is late ([VLA Generalization, OOD Failure Modes, and Inference Deployment](../15_robotics_embodied/vla_models.md#vla-generalization-ood-failure-modes-and-inference-deployment)).
- **Slow and fast layers see different moments:** a planner at 10 Hz with 100 ms latency hands over features from images that are 100 to 191.7 ms old. Give the fast layer its own current camera images ([Hierarchical Dual-System Control for Fast and Slow VLAs](../15_robotics_embodied/vla_models.md#hierarchical-dual-system-control-for-fast-and-slow-vlas)).
- **Delay eats into the control gain:** the largest stable gain falls from 2.0 to 0.445 after 3 steps of delay. A controller tuned without the network can become unstable with it ([Deployment Limits, Latency, and Safety of Embodied World Models](../16_world_models/world_models_for_robotics.md#deployment-limits-latency-and-safety-of-embodied-world-models)).
- **A perfect score proves little:** 10 of 10 still allows a true failure rate of up to 27.8% (two-sided 95% Wilson interval), or 25.9% with the one-sided exact bound. By that exact bound, claiming less than 1% at 95% confidence takes 299 clean runs, as the example shows ([Real-World Robot Evaluation Protocols and Statistical Rigor](../15_robotics_embodied/embodied_reasoning_eval.md#real-world-robot-evaluation-protocols-and-statistical-rigor)).
- **Separate sessions measure the day, not the policy:** one policy scored 13 of 20 and then 0 of 8 from the same starting scenes after the lab was rearranged. Run both policies in one session, in shuffled order ([Real-World Robot Evaluation Protocols and Statistical Rigor](../15_robotics_embodied/embodied_reasoning_eval.md#real-world-robot-evaluation-protocols-and-statistical-rigor)).
- **Coverage is not success (as of 2026-12):** NVIDIA's page on GR00T 2 (vendor report, November 2026) headlines 40 of 50 unseen tasks, while its mean over trials is 40%. Ask for the mean and for the number of tries per task ([Generalist VLA Scaling and Open-World Zero-Shot Control](../17_frontier/robotics_vla.md#generalist-vla-scaling-and-open-world-zero-shot-control)).

**See:** [Generative, Vision, Robotics, and World-Model Failures](failure_modes_fixes.md#generative-vision-robotics-and-world-model-failures) · [Teleoperation, Demonstrations, and Imitation in Robotics](../15_robotics_embodied/robot_learning.md#teleoperation-demonstrations-and-imitation-in-robotics) · [Closed-Loop Failure Detection and Recovery](../15_robotics_embodied/embodied_reasoning_eval.md#closed-loop-failure-detection-and-recovery) · [State Estimation, Contact Dynamics, and Safety Limits](../15_robotics_embodied/robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) · [Robotics Kinematics, Control, and Evaluation Statistics Equations](equations.md#robotics-kinematics-control-and-evaluation-statistics-equations) · [KV Cache Sizing, Roofline Intensity, and Serving Throughput](memory_parallelism_formulas.md#kv-cache-sizing-roofline-intensity-and-serving-throughput) · **Learn more:** [Robot Learning as an Empirical Science](https://arxiv.org/abs/2409.09491) · [SIMPLER](https://arxiv.org/abs/2405.05941) · [Real-time chunking](https://arxiv.org/abs/2506.07339) · [vLLM: optimization](https://docs.vllm.ai/en/latest/configuration/optimization/)
