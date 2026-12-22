# Evaluation Design and Statistical Rigor
> Scope: eval schemes and capability slices, contamination and leakage tests, error bars and power, synthetic and rolling benchmarks, Goodhart failure modes · **Related:** [gen_retrieval_metrics.md](gen_retrieval_metrics.md) · [agentic_metrics.md](agentic_metrics.md) · [llm_as_judge.md](llm_as_judge.md) · **Source:** HG Ch. 16 + evaluation literature

### Evaluation Scheme Design and Capability Taxonomies

**What:** An evaluation scheme fixes, before any run, the decision being made, the capability slices that matter, how each item is scored, and how slices combine. A capability taxonomy tags every item (skill, domain, difficulty, risk) so one headline number can be broken down to the slice that moved.

**Why/When:** Choosing between checkpoints, gating a release, or comparing vendors. Use exact or execution scoring when a right answer exists, a calibrated judge or humans when quality is subjective, and an online test when the claim is about users.

**Key eq:** Slices $c = 1, \dots, C$ with $n_c$ items, slice score $\hat s_c$, and deployment traffic share $w_c$ (so $\sum_c w_c = 1$):

$$
S_{\mathrm{micro}} = \frac{\sum_c n_c \hat s_c}{\sum_c n_c}, \qquad S_{\mathrm{macro}} = \frac{1}{C} \sum_c \hat s_c, \qquad S_{\mathrm{deploy}} = \sum_c w_c \hat s_c, \qquad S_{\mathrm{worst}} = \min_c \hat s_c
$$

**Example:**

```python
import numpy as np
n = np.array([900, 80, 20])            # items per slice: general QA, math, safety
A = np.array([0.92, 0.60, 0.50])       # model A accuracy per slice
B = np.array([0.90, 0.70, 0.80])       # model B accuracy per slice
def report(s):                         # micro, macro, worst slice
    return [round(float(v), 3) for v in ((n * s).sum() / n.sum(), s.mean(), s.min())]
print(report(A))  # [0.886, 0.673, 0.5]
print(report(B))  # [0.882, 0.8, 0.7]
```

**Gotchas & Edge Cases:**

- **The average picks the winner:** model A leads on micro (`0.886` vs `0.882`) and loses badly on macro (`0.673` vs `0.8`), because 900 of the 1,000 items are general QA. Choose the weighting from deployment traffic and risk before seeing any scores.
- **Small slices carry huge error bars:** the 20-item safety slice at 50% accuracy has a 95% half-width of about 22 points. Size each slice for the decision it supports, or report it as a smoke test instead of a score.
- **Many slices guarantee a false alarm:** checking 40 independent slices at the 5% level gives an 87% chance that at least one looks significant by luck. Pre-register the few gating slices and correct for multiplicity on the rest.
- **Proxy metrics are not the product goal:** an offline score is cheap and repeatable but may not track ticket resolution or retention. Iterate on intrinsic metrics, then confirm with an extrinsic one such as an A/B test before claiming user value.
- **Raw accuracy has a chance floor:** 40% on 4-option questions is only 20% after chance correction, while 40% on 10-option questions is 33%. MMLU uses 4 options and MMLU-Pro up to 10, so their raw scores are not comparable.
- **Averaging incompatible units:** mixing pass rates, 1–5 rubric means and negative losses into one number lets the metric with the largest spread dominate. Report a scorecard, or normalize against fixed reference models and state the formula.
- **The model is not the only thing under test:** system prompt, chat template, few-shot examples, decoding settings, tool access and answer parser all move the score. Version the whole configuration and change one part at a time.
- **Taxonomy tags drift:** labels such as "reasoning" or "hard" assigned by one person rarely reproduce. Define tags operationally, double-label a sample, and allow multiple tags because real prompts mix skills.
- **Failures must stay in the denominator:** timeouts, refusals and unparseable outputs dropped as "invalid" make a fragile model look better. Score them as failures and report their rate separately.

**See:** [Precision, Recall, and F1](../01_classic_ml/metrics.md#precision-recall-and-f1) · [Pointwise, Pairwise, and Reference-Guided Judging](llm_as_judge.md#pointwise-pairwise-and-reference-guided-judging) · [Task Completion and Outcome Verification](agentic_metrics.md#task-completion-and-outcome-verification) · [Helpfulness-Safety Tradeoff and Over-Refusal](../04_llm_training/hallucination_safety.md#helpfulness-safety-tradeoff-and-over-refusal) · **Learn more:** [MMLU (arXiv:2009.03300)](https://arxiv.org/abs/2009.03300) · [MMLU-Pro (arXiv:2406.01574)](https://arxiv.org/abs/2406.01574)

---

### Benchmark Contamination and Data Leakage

**What:** Contamination means test items, or close variants of them, reached the model through pretraining, fine-tuning, retrieval or development decisions. The score then mixes generalization with recall. Detection compares item text with training data, or tests whether the model finds the published form of the benchmark suspiciously likely.

**Why/When:** Any public benchmark older than the training cutoff, any model trained on web or synthetic data, and any agent with internet access during the test.

**Key eq:** Contaminated fraction $\rho$, clean accuracy $a$, accuracy on leaked items $a_{\mathrm{leak}}$, n-gram set $G_n(\cdot)$, and log-likelihood $\ell$ of the test set in its published order versus $B$ random orders $\pi_b$:

$$
a_{\mathrm{obs}} = (1-\rho) a + \rho a_{\mathrm{leak}}, \qquad \mathrm{overlap}_n(x, d) = \frac{\lvert G_n(x) \cap G_n(d) \rvert}{\lvert G_n(x) \rvert}, \qquad p_{\mathrm{perm}} = \frac{1 + \sum_{b=1}^{B} \mathbf{1}[\ell(\pi_b) \ge \ell_{\mathrm{published}}]}{1 + B}
$$

**Example:**

```python
def grams(s, n=3):
    w = s.lower().split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
def overlap(item, doc, n=3):
    return round(len(grams(item, n) & grams(doc, n)) / len(grams(item, n)), 3)
item = "a train leaves at noon and travels 60 miles in 2 hours what is its speed"
leak = "practice set a train leaves at noon and travels 60 miles in 2 hours what is its speed"
para = "departing at midday a locomotive covers 60 miles over 2 hours so find how fast it goes"
print(overlap(item, leak), overlap(item, para))  # 1.0 0.0
print(round(0.8 * 0.60 + 0.2 * 0.95, 2))  # 0.67
```

**Gotchas & Edge Cases:**

- **Paraphrases pass n-gram filters:** the reworded question has trigram overlap `0.0` while leaking the whole problem. Add embedding search, and check translations and synthetic rewrites, because models that generated training data may have seen the test set.
- **A little leakage looks like progress:** with 20% of items leaked and answered at 95%, a true 60% model reports `0.67`. That 7-point jump comes from recall, not ability.
- **Long n-gram windows skip short items:** a 13-gram filter finds nothing to match in a 10-word question, so short items are never flagged. Scale the window to item length.
- **The order test is one-sided evidence:** comparing the published order with shuffles controls false positives without seeing the training data, but it needs token log-probabilities and only catches models that memorized the order. A clean result is not proof of a clean model.
- **Resolution is limited by the number of shuffles:** with $B = 99$ permutations the smallest possible p-value is 0.01. Increase $B$ before auditing many models with a multiplicity correction.
- **Canary strings only help honest crawlers:** a published GUID, such as the one on the Terminal-Bench site (as of 2026-12), lets data teams filter pages. Mirrors, quotes and forks often drop it, so a missing canary shows nothing.
- **Agents can leak at test time:** a browsing agent may find the benchmark repository, the fixing commit or a discussion of the answer. Block those hosts, pin repository history, and read the traces of surprising wins.
- **Splitting by row leaks groups:** questions that share a passage, repository, author or template land on both sides of a random split. Split by group and by time.
- **Development leakage needs no training data:** choosing prompts, checkpoints and parsers on the test set adapts to it. Tune on a dev split and open the test split rarely.
- **A temporal holdout needs the real cutoff:** later fine-tuning, RL data and retrieval indexes can be newer than the advertised pretraining cutoff. Use the latest date of any data the full system touched.

**See:** [Next-Token Pretraining and Data Pipelines](../04_llm_training/pretraining_scaling.md#next-token-pretraining-and-data-pipelines) · [Perplexity](../00_math/information_theory.md#perplexity) · [Evaluation Harnesses and Contamination Controls](../10_agentic_ai/environments_benchmarks.md#evaluation-harnesses-and-contamination-controls) · [Synthetic Evaluation Data and Dynamic Benchmarks](#synthetic-evaluation-data-and-dynamic-benchmarks) · **Learn more:** [Proving Test Set Contamination (arXiv:2310.17623)](https://arxiv.org/abs/2310.17623) · [Benchmark Cheater (arXiv:2311.01964)](https://arxiv.org/abs/2311.01964)

---

### Statistical Power, Sample Sizing, and Confidence Intervals

**What:** A benchmark score is a sample mean over questions, so it needs a standard error. Power analysis asks, before spending compute, how many questions are needed to detect a difference of a given size. Comparing two models on the same questions with paired differences usually needs far fewer.

**Why/When:** Every model comparison, regression gate and leaderboard claim, and especially benchmarks with a few hundred items.

**Key eq:** Scores $s_i$, clusters $k$ (questions sharing a passage or repository), paired difference $d_i = s_{B,i} - s_{A,i}$, minimum detectable effect $\delta$, significance level $\alpha$, power $1 - \beta$:

$$
\mathrm{SE}_{\mathrm{paired}} = \sqrt{\frac{\mathrm{Var}(d)}{n}}, \qquad \mathrm{SE}_{\mathrm{clust}} = \frac{1}{n} \sqrt{\sum_k \Big( \sum_{i \in k} (s_i - \bar s) \Big)^2}, \qquad n \ge \frac{(z_{\alpha/2} + z_{\beta})^2 \mathrm{Var}(d)}{\delta^2}
$$

**Example:**

```python
import math
from statistics import NormalDist
z = NormalDist().inv_cdf
def wilson(k, n, c=1.96):                      # 95% interval for k successes out of n
    p, d = k / n, 1 + c * c / n
    mid, half = p + c * c / (2 * n), c * math.sqrt(p * (1 - p) / n + (c / (2 * n)) ** 2)
    return round((mid - half) / d, 3), round((mid + half) / d, 3)
print(wilson(98, 100), wilson(20, 20))  # (0.93, 0.994) (0.839, 1.0)
n, gain, loss = 1000, 60, 30                   # A: 70%, B: 73%; items only B / only A solves
print(round(math.sqrt(((gain + loss) / n - ((gain - loss) / n) ** 2) / n), 4))  # 0.0094
print(round(math.sqrt((0.70 * 0.30 + 0.73 * 0.27) / n), 4))  # 0.0202
print(math.ceil((z(0.975) + z(0.80)) ** 2 * (1 / 9) / 0.03 ** 2))  # 969
```

**Gotchas & Edge Cases:**

- **Unpaired tests waste the shared questions:** a 3-point gain on 1,000 items has standard error `0.0202` unpaired ($z = 1.49$, not significant) but `0.0094` paired ($z = 3.18$). Store per-item scores, because summary accuracies cannot be paired afterwards.
- **Halving the effect quadruples the cost:** the example needs 969 questions to detect 3 points when $\mathrm{Var}(d) = 1/9$, and 3,876 to detect 1.5 points. Compute the minimum detectable effect first, and skip evals that cannot answer the question.
- **Clusters shrink the real sample size:** 10 questions per passage with within-cluster correlation 0.3 inflate variance by 3.7, so 1,000 items act like 270. Miller reports a clustered error about 3 times the naive one on DROP.
- **The Wald interval breaks near 0 and 1:** 98 out of 100 gives an upper bound of 1.007, and 20 out of 20 gives zero width. Use Wilson, which returns `(0.839, 1.0)` for the perfect run.
- **Overlapping intervals do not mean "no difference":** two independent equal-width 95% intervals that just touch correspond to $z = 2.77$, well past 1.96. Test the difference directly.
- **Resampling answers has a ceiling:** asking each question $K$ times removes only sampling noise, not question noise. In Miller's uniform-difficulty example, $K = 2$ cuts variance by a third and no $K$ can cut more than two thirds.
- **Repeated samples are not new questions:** 100 questions times 10 samples is not $n = 1000$. Average within each question first, then compute the error across questions.
- **Peeking inflates false positives:** testing at 5 equally spaced looks and stopping at the first $\lvert z \rvert \gt 1.96$ raises the error rate from 5% to about 14%. Fix $n$ in advance or use a sequential test.
- **A sampling interval ignores systematic error:** the error bar covers the draw of questions, not wrong labels, judge bias or contamination. A tight interval around a biased score is still biased.

**See:** [LLN, CLT, and Confidence Intervals](../00_math/probability_stats.md#lln-clt-and-confidence-intervals) · [Jensens Inequality and Concentration Bounds](../00_math/probability_stats.md#jensens-inequality-and-concentration-bounds) · [Evaluating Non-Deterministic Agents at Scale](agentic_metrics.md#evaluating-non-deterministic-agents-at-scale) · **Learn more:** [Adding Error Bars to Evals (arXiv:2411.00640)](https://arxiv.org/abs/2411.00640) · [Statistical power](https://en.wikipedia.org/wiki/Power_(statistics))

---

### Synthetic Evaluation Data and Dynamic Benchmarks

**What:** Synthetic evals generate items with templates, programs or an LLM, ideally with a checkable answer built in. Dynamic benchmarks replace items on a schedule or draw them from recent sources, so memorizing one release stops paying off. Both trade perfect comparability over time for freshness and coverage.

**Why/When:** Covering rare slices cheaply, stress-testing robustness to rewording, and staying ahead of contamination. LiveBench is the standard rolling example, with recent sources and objective scoring instead of an LLM judge.

**Key eq:** Seed item $i$ with $M$ equivalent variants scored $s_{ij} \in \lbrace 0, 1 \rbrace$; the last expression is the bias from keeping only items that model A failed:

$$
\mathrm{Acc}_{\mathrm{avg}} = \frac{1}{NM} \sum_{i,j} s_{ij}, \qquad \mathrm{Acc}_{\mathrm{worst}} = \frac{1}{N} \sum_i \min_j s_{ij}, \qquad \Delta_{\mathrm{filter}} = \mathbb{E}[s_B - s_A \mid A \ \mathrm{failed}]
$$

**Example:**

```python
import numpy as np
r = np.random.default_rng(0); N = 200_000
hard = r.normal(0, 1, N)                             # item difficulty shared by both models
pA, pB = (1 / (1 + np.exp(hard + r.normal(0, 1, N))) for _ in range(2))
first_A = r.random(N) < pA                           # model A answers the candidate pool once
keep = ~first_A                                      # "adversarial" filter: keep what A missed
print([round(float(p.mean()), 3) for p in (pA, pB)])  # [0.5, 0.499]
print([round(float(p[keep].mean()), 3) for p in (first_A, pA, pB)])  # [0.0, 0.364, 0.433]
```

**Gotchas & Edge Cases:**

- **Filtering against one model rigs the comparison:** the two models are equally able (`0.5` vs `0.499`), yet on items A missed, a fresh run gives A `0.364` and B `0.433`. Filter with a panel, or with models that will not be ranked.
- **Never reuse the filtering run as the score:** A gets exactly `0.0` on the answers used for selection and `0.364` when resampled. The gap is regression to the mean, not learning.
- **Generator errors become answer-key errors:** an LLM-written question with an LLM-written answer carries the generator's mistakes, and a stronger model is then marked wrong. Derive answers by program, or verify them independently.
- **The generator grades its own family:** items written by a model reflect what it finds natural and can favour related models. Mix generators and include a human-written slice.
- **Volume is not diversity:** 10,000 fills of 5 templates behave like 5 clusters, so a naive error bar is far too small. Deduplicate semantically and cluster standard errors by template.
- **Rolling releases are different tests:** a drop from one release to the next may mean harder questions rather than a worse model. Re-run old models on the new release, and always quote the release date with the score.
- **Worst-case accuracy falls with the number of variants:** a model that solves each of 5 independent variants with probability 0.95 solves all 5 only 77% of the time. Fix $M$ before comparing worst-case numbers.
- **"Equivalent" variants may not be:** rewording can change the answer, the ambiguity or the difficulty. Validate a sample by hand, and re-solve the item after substituting numbers, because some values make it degenerate.
- **Synthetic prompts are too clean:** generated queries lack the typos, missing context and mixed intents of production traffic. Calibrate the mix against logged prompts, with consent and scrubbing of personal data.
- **Fresh items go stale on release:** once published, a dynamic item can enter the next crawl. Keep a delayed or private split, and retire items on a schedule.

**See:** [Synthetic Task and Environment Generation](../07_rl_for_llms/synthetic_data.md#synthetic-task-and-environment-generation) · [Programmatic Verifier Co-Generation](../07_rl_for_llms/synthetic_data.md#programmatic-verifier-co-generation) · [Difficulty Calibration and Failure-Driven Curricula](../07_rl_for_llms/synthetic_data.md#difficulty-calibration-and-failure-driven-curricula) · [Benchmark Contamination and Data Leakage](#benchmark-contamination-and-data-leakage) · **Learn more:** [LiveBench (arXiv:2406.19314)](https://arxiv.org/abs/2406.19314) · [MMLU-Pro (arXiv:2406.01574)](https://arxiv.org/abs/2406.01574)

---

### Evaluation Pitfalls and Goodhart Failure Modes

**What:** Goodhart's law says a measure stops being a good measure once it becomes the target. In LLM work the pressure comes from training on a metric, from picking the best of many runs, and from tuning prompts to a public benchmark. Each raises the score without raising the ability it stood for.

**Why/When:** Model selection, leaderboard submissions, RL with learned rewards, and any metric tied to a launch decision or bonus.

**Key eq:** Measured score $m = g + \varepsilon$ with true quality $g$ (mean $\mu_g$, standard deviation $\sigma_g$ across candidates) and independent noise $\varepsilon$, both roughly Gaussian; selecting the best of $k$ equal candidates with per-score noise $\sigma_{\varepsilon}$:

$$
\mathbb{E}[g \mid m] = \mu_g + \frac{\sigma_g^2}{\sigma_g^2 + \sigma_{\varepsilon}^2} (m - \mu_g), \qquad \mathbb{E}\left[\max_{j \le k} m_j\right] - g \le \sigma_{\varepsilon} \sqrt{2 \ln k}
$$

**Example:**

```python
import numpy as np
r = np.random.default_rng(0)                           # 20 checkpoints, all truly 70% accurate
dev = r.binomial(200, 0.70, size=(5000, 20)) / 200     # scores on a 200-item dev set
test = r.binomial(200, 0.70, size=(5000, 20)) / 200    # scores on a fresh 200-item test set
win = dev.argmax(1)[:, None]                           # ship the checkpoint with the best dev score
pick = lambda s: round(float(np.take_along_axis(s, win, 1).mean()), 3)
print(pick(dev), pick(test))  # 0.76 0.7
print(round(float((dev.max(1) >= 0.75).mean()), 3))  # 0.763
```

**Gotchas & Edge Cases:**

- **The winner's score is inflated by selection:** the best of 20 identical checkpoints reports `0.76` on dev and `0.7` on fresh data. Re-score the selected model on data that played no part in the choice, and publish that number.
- **A "5-point gain" can be pure search:** in the example, 76% of 20-checkpoint sweeps contain at least one score of 75% or more, though nothing improved. State how many variants were tried.
- **Optimizing a judge teaches its biases:** models trained or prompted against an LLM judge learn length, confident tone and formatting first. Hold out a different judge family and human checks that training never sees.
- **Correlated metrics are not independent checks:** BLEU, ROUGE and token F1 all reward the same surface overlap, so gaming one games all. Combine families, such as execution, human preference and outcome data.
- **Prompt format can exceed the model gap:** MMLU-Pro's authors measured score swings of 4 to 5 points on MMLU across 24 prompt styles, against about 2 points on MMLU-Pro. Report the exact prompt, and use several when models are close.
- **Reworded problems expose pattern matching:** a model can solve one phrasing and fail an equivalent one with reordered premises or new names. Score several variants per item and report the spread as well as the mean.
- **Saturation hides differences:** once top models sit near the label-error ceiling, the remaining gaps mostly measure bad labels. Audit items that every strong model fails, then retire or replace the benchmark.
- **Aggregates can reverse:** a model can win within every difficulty slice and still lose overall if the two models were run on different item mixes. Compare on the same items, and show slices.
- **Raters are not your users:** crowdworkers, employees and arena voters differ from customers in language, expertise and patience. Reweight, or recruit from the target population, before generalizing.
- **A gate invites its own gaming:** when a fixed threshold decides launches, teams tune to just above it. Rotate hidden items and track one guardrail metric that nobody optimizes.

**See:** [Reward Overoptimization and Goodhart Dynamics](../07_rl_for_llms/reward_models.md#reward-overoptimization-and-goodhart-dynamics) · [Agentic RL Failure Modes and Reward Gaming](../07_rl_for_llms/agentic_rl.md#agentic-rl-failure-modes-and-reward-gaming) · [Prompt Sensitivity and Injection Risks](../04_llm_training/prompting.md#prompt-sensitivity-and-injection-risks) · [Judge Biases and Debiasing Protocols](llm_as_judge.md#judge-biases-and-debiasing-protocols) · **Learn more:** [Goodhart's law](https://en.wikipedia.org/wiki/Goodhart%27s_law) · [Benchmark Cheater (arXiv:2311.01964)](https://arxiv.org/abs/2311.01964)
