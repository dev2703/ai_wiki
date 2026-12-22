# Generation and Retrieval Metrics
> Scope: exact match and n-gram overlap, embedding similarity, ranking metrics, RAG faithfulness, calibration and distribution-level text metrics · **Related:** [eval_design.md](eval_design.md) · [agentic_metrics.md](agentic_metrics.md) · [llm_as_judge.md](llm_as_judge.md) · **Source:** HG Ch. 16 + IR and NLG evaluation literature

### Exact Match, Normalization, and N-Gram Metrics

**What:** Exact match checks whether the answer equals a reference after normalization such as lowercasing. Token F1, BLEU and ROUGE give partial credit for shared words: BLEU leans on n-gram precision, ROUGE on recall. All of them see strings, not meaning.

**Why/When:** Short-answer QA, math answers, extraction, translation and summarization regressions. They are cheap and deterministic, which suits nightly checks more than final quality claims.

**Key eq:** Clipped n-gram precision $p_n$, candidate length $c$, closest reference length $r$, longest common subsequence $\mathrm{LCS}$, and bag intersection $\cap$ with counts:

$$
F_1 = \frac{2 \lvert \mathrm{pred} \cap \mathrm{gold} \rvert}{\lvert \mathrm{pred} \rvert + \lvert \mathrm{gold} \rvert}, \qquad \mathrm{BLEU} = \min(1, e^{1 - r/c}) \exp\Big( \sum_{n=1}^{4} \tfrac{1}{4} \ln p_n \Big), \qquad \mathrm{ROUGE\text{-}L}_{\mathrm{recall}} = \frac{\mathrm{LCS}}{r}
$$

**Example:**

```python
import re, string
from collections import Counter
def norm(s):                                   # SQuAD style: case, punctuation, articles
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b", " ", s).split()
def f1(pred, gold):
    p, g = norm(pred), norm(gold)
    return round(2 * sum((Counter(p) & Counter(g)).values()) / (len(p) + len(g)), 3)
print(norm("The Eiffel Tower!") == norm("eiffel tower"), norm("3.14") == norm("314"))  # True True
print(f1("the loan was approved", "the loan was not approved"))  # 0.857
print(f1("It is in Paris, France", "Paris"))  # 0.333
```

**Gotchas & Edge Cases:**

- **One dropped "not" barely moves the score:** the reversed loan decision still gets F1 `0.857`, while the correct but wordy Paris answer gets `0.333`. Never gate factual quality on overlap alone.
- **Normalization can create false matches:** stripping punctuation makes `3.14` equal `314`, and also merges `-5` with `5`. Parse numbers, units, dates and code with typed comparators.
- **Normalization can also hide correct answers:** `1/2` against `0.5`, or `USA` against `United States`, fails exact match. Use symbolic or numeric equivalence and alias lists, then hand-check a sample of the failures.
- **The answer extractor is part of the metric:** a regex that takes the last number marks "42 (not 41)" as wrong. Report the parse-failure rate and test the extractor against hand-labelled outputs.
- **BLEU on one sentence is unstable:** a sentence with no matching 4-gram has $p_4 = 0$, so the whole score is 0 without smoothing. BLEU was designed for a corpus, where counts are pooled over sentences before dividing.
- **BLEU numbers need their recipe:** tokenization, casing, smoothing, number of references and a 0–1 or 0–100 scale all change the value. Compare only scores produced by the same tool and settings.
- **The brevity penalty is one-sided:** a candidate of 8 tokens against a 10-token reference is multiplied by 0.779, but a long candidate gets no such factor and is punished only through precision.
- **ROUGE recall rewards copying everything:** a summary that repeats the whole source has near-perfect recall. Report the F-measure and output length, and say which ROUGE variant and stemming setting you used.
- **One reference punishes valid alternatives:** open-ended tasks have many right wordings, so good answers can score near zero. With several references take the maximum per item, and expect scores to rise as references are added.
- **Empty strings divide by zero:** for unanswerable questions, define "both empty" as 1 and "one empty" as 0 explicitly instead of letting NaN reach the average.

**See:** [Precision, Recall, and F1](../01_classic_ml/metrics.md#precision-recall-and-f1) · [Rule-Based Verifiers for RLVR](../07_rl_for_llms/reward_models.md#rule-based-verifiers-for-rlvr) · [Semantic Similarity and Embedding Metrics](#semantic-similarity-and-embedding-metrics) · **Learn more:** [BLEU](https://en.wikipedia.org/wiki/BLEU) · [ROUGE](https://en.wikipedia.org/wiki/ROUGE_(metric))

---

### Semantic Similarity and Embedding Metrics

**What:** Embedding metrics compare meaning through vectors instead of shared words. BERTScore matches every token to its most similar token on the other side and averages the cosines into precision, recall and F1. Sentence-embedding similarity compresses each text into a single vector first.

**Why/When:** Paraphrase-tolerant scoring for summarization, translation and captioning, near-duplicate detection, and a cheap first pass before a judge model.

**Key eq:** Unit token embeddings $\hat e_i$ (candidate, $m$ tokens) and $e_j$ (reference, $n$ tokens), with an empirical baseline $b$ from random sentence pairs:

$$
P = \frac{1}{m} \sum_{i} \max_{j} \hat e_i^\top e_j, \qquad R = \frac{1}{n} \sum_{j} \max_{i} \hat e_i^\top e_j, \qquad F = \frac{2PR}{P + R}, \qquad F_{\mathrm{rescaled}} = \frac{F - b}{1 - b}
$$

**Example:**

```python
import numpy as np
# toy cosines: rows = candidate "loan approved", columns = reference "loan not approved"
S = np.array([[0.98, 0.35, 0.40],
              [0.38, 0.45, 0.97]])
P, R = S.max(axis=1).mean(), S.max(axis=0).mean()
F = 2 * P * R / (P + R)
print([round(float(v), 3) for v in (P, R, F)])  # [0.975, 0.8, 0.879]
print(round(float((F - 0.30) / (1 - 0.30)), 3))  # 0.827
idf = np.array([2.0, 0.5, 2.0])                        # "not" is common, so its idf is small
print(round(float((S.max(axis=0) * idf).sum() / idf.sum()), 3))  # 0.917
```

**Gotchas & Edge Cases:**

- **Negation is nearly invisible:** in the toy matrix the opposite statement still scores F1 `0.879`, because only one reference token lacks a good match. Pair similarity with an entailment or claim check.
- **IDF weighting can make negation worse:** down-weighting the common word "not" lifts recall from `0.8` to `0.917`. IDF helps content words, so test it on contradictions before switching it on.
- **Raw scores bunch near the top:** cosines from contextual models sit in a narrow band, so 0.88 may be poor. Rescaling with $b$ spreads values for reading but does not change how systems rank.
- **Scores depend on model and layer:** changing the encoder, its version or the chosen layer moves every value. Record all three and never compare against numbers from another setup.
- **Greedy matching is not one-to-one:** several candidate tokens can match the same reference token, so repeated words keep precision high. Check length and repetition separately.
- **Truncation is silent:** encoders have a maximum length, and text beyond it is dropped without an error. Split long documents and aggregate explicitly.
- **Entity and number swaps look similar:** "Paris" and "London", or 15 mg and 50 mg, sit close in embedding space. Compare extracted entities and quantities exactly.
- **Thresholds do not transfer:** a cutoff of 0.8 tuned on one encoder or domain means something else on another. Refit it on labelled pairs from your own data.
- **Un-normalized vectors change the metric:** the dot product equals cosine only for unit vectors, and mean pooling must exclude padding tokens. Normalize once, in shared code.
- **Similarity is symmetric, support is not:** a summary may be similar to its source and still add a false claim. Faithfulness needs a directional test from source to claim.

**See:** [Dot Product and Cosine Similarity](../00_math/linear_algebra.md#dot-product-and-cosine-similarity) · [RAG Evaluation and Faithfulness Metrics](#rag-evaluation-and-faithfulness-metrics) · [Dense, Sparse, and Hybrid Retrieval](../10_agentic_ai/rag.md#dense-sparse-and-hybrid-retrieval) · **Learn more:** [BERTScore (arXiv:1904.09675)](https://arxiv.org/abs/1904.09675)

---

### Ranking and Retrieval Metrics

**What:** Retrieval metrics score an ordered list against relevance labels. Recall@k asks how much relevant material reached the top $k$, MRR asks how early the first hit came, and nDCG gives graded credit that shrinks with rank and divides by the best possible ordering.

**Why/When:** Tuning embedders, hybrid search and rerankers, and setting the ceiling for RAG, because a generator cannot cite a passage that was never retrieved.

**Key eq:** Relevant set $\mathcal{R}_q$, top-$k$ list $D_k$, rank of the first relevant result $\mathrm{rank}_q$ (reciprocal is 0 if none), relevance grade $g_i$ at rank $i$:

$$
\mathrm{Recall@}k = \frac{\lvert D_k \cap \mathcal{R}_q \rvert}{\lvert \mathcal{R}_q \rvert}, \quad \mathrm{MRR} = \frac{1}{\lvert \mathcal{Q} \rvert} \sum_{q \in \mathcal{Q}} \frac{1}{\mathrm{rank}_q}, \quad \mathrm{DCG@}k = \sum_{i=1}^{k} \frac{2^{g_i} - 1}{\log_2(i+1)}, \quad \mathrm{nDCG@}k = \frac{\mathrm{DCG@}k}{\mathrm{IDCG@}k}
$$

**Example:**

```python
import numpy as np
def dcg(grades, k, exp=True):
    g = np.asarray(grades[:k], dtype=float)
    return ((2 ** g - 1 if exp else g) / np.log2(np.arange(2, len(g) + 2))).sum()
ranked = [0, 3, 0, 1, 0]                 # grades of the 5 returned documents, in order
judged = [3, 3, 2, 1, 0, 0]              # grades of every judged document for the query
def ndcg(pool, exp=True):
    return round(float(dcg(ranked, 5, exp) / dcg(sorted(pool, reverse=True), 5, exp)), 3)
print(ndcg(judged), ndcg(judged, exp=False))  # 0.363 0.367
print(ndcg(ranked))  # 0.635
print("recall@5 =", 2 / 4, " RR =", 1 / 2)  # recall@5 = 0.5  RR = 0.5
```

**Gotchas & Edge Cases:**

- **The ideal ranking must use all judged documents:** sorting only the returned list gives `0.635` instead of `0.363` and hides two relevant documents that were never retrieved. A perfect sort of bad results would then score 1.
- **Two gain formulas are in use:** exponential gain $2^{g} - 1$ and linear gain $g$ give `0.363` and `0.367` here, and diverge more with other grades. State which one you use.
- **The discount is per rank, starting at 2:** $\log_2(i+1)$ gives rank 1 a weight of 1 and rank 2 a weight of 0.631. Using $\log_2(i)$ divides by zero at rank 1.
- **Queries without relevant documents are undefined:** recall and nDCG become 0/0. Report such queries separately, as an abstention test, instead of silently scoring them 0 or 1.
- **MRR sees only the first hit:** ranks 1 and 10 average to 0.55, ahead of 0.5 for ranks 2 and 2, although the second system never buries the answer. MRR suits single-answer lookup, not questions that need several passages.
- **Precision@k has a data-dependent ceiling:** a query with one relevant document cannot exceed precision@10 of 0.1. Compare it only across systems on the same queries.
- **Unjudged is not irrelevant:** labels pooled from old systems count new, relevant finds as wrong. Judge the top results of every system you compare, or report the unjudged rate.
- **Chunks inflate counts:** five chunks of one document can fill the top 5 and look like five hits. Decide whether relevance is per chunk, document or fact, and deduplicate before scoring.
- **Index recall is a different number:** approximate-nearest-neighbour recall measures agreement with exact search, not relevance. An index can be 99% exact on a poor embedding.
- **Choose $k$ from the token budget:** recall@100 says little if only 5 chunks reach the prompt. Measure at the depth the generator sees, before and after reranking.

**See:** [PR-AUC and Average Precision](../01_classic_ml/metrics.md#pr-auc-and-average-precision) · [Cross-Encoder Reranking and Query Rewriting](../10_agentic_ai/rag.md#cross-encoder-reranking-and-query-rewriting) · [Dense, Sparse, and Hybrid Retrieval](../10_agentic_ai/rag.md#dense-sparse-and-hybrid-retrieval) · **Learn more:** [Discounted cumulative gain](https://en.wikipedia.org/wiki/Discounted_cumulative_gain) · [Mean reciprocal rank](https://en.wikipedia.org/wiki/Mean_reciprocal_rank)

---

### RAG Evaluation and Faithfulness Metrics

**What:** RAG evaluation separates two failures: the retriever missed the evidence, or the generator misused it. Faithfulness splits the answer into claims and counts those supported by the retrieved text. Correctness compares the answer with the truth, and the two can disagree.

**Why/When:** Debugging and gating retrieval-backed assistants, where one end-to-end score cannot say which component to fix.

**Key eq:** RAGAS paper definitions, with claim set $S$, supported claims $V$, question $q$, and $n$ questions $q_i$ that an LLM generates back from the answer; context recall is a common reference-based addition:

$$
\mathrm{Faithfulness} = \frac{\lvert V \rvert}{\lvert S \rvert}, \qquad \mathrm{AnswerRel} = \frac{1}{n} \sum_{i=1}^{n} \mathrm{sim}(q, q_i), \qquad \mathrm{ContextRel} = \frac{\mathrm{needed\ sentences}}{\mathrm{all\ context\ sentences}}
$$

$$
\mathrm{ContextRecall} = \frac{\mathrm{reference\ claims\ found\ in\ the\ context}}{\mathrm{all\ reference\ claims}}
$$

**Example:**

```python
import numpy as np
hit      = np.array([1, 1, 1, 1, 1, 0, 0, 0], bool)  # gold passage was retrieved
grounded = np.array([1, 1, 1, 0, 1, 1, 1, 0], bool)  # every claim supported by the context
correct  = np.array([1, 1, 1, 1, 0, 0, 0, 1], bool)  # answer matches the gold answer
rate = lambda m: round(float(m.mean()), 3)
print(rate(hit), rate(grounded), rate(correct))  # 0.625 0.75 0.625
print(rate(correct[hit]), rate(correct[~hit]))  # 0.8 0.333
print(rate(~correct[grounded]))  # 0.5
```

**Gotchas & Edge Cases:**

- **Faithful is not correct:** half of the grounded answers in the example are wrong (`0.5`), for example because the context was off-topic or outdated, or the wrong passage was used. Report faithfulness and correctness side by side.
- **Correct is not faithful:** a third of the retrieval misses are still answered correctly (`0.333`) from the model's own memory. That looks like RAG quality but disappears on private or recent facts.
- **Condition on retrieval to find the culprit:** accuracy is `0.8` with the gold passage and `0.333` without it, so better retrieval is worth more here than prompt work. An oracle-context run gives the generator's ceiling.
- **Claim-level averages flatter long answers:** at 95% support per claim, an answer with 10 independent claims is fully supported only 60% of the time. Also report the share of answers with no unsupported claim.
- **Refusals break the ratio:** "I don't know" contains no claims, so $\lvert S \rvert = 0$. Score abstention separately, against whether the context held the answer; otherwise a bot that always refuses looks perfect.
- **Answer relevance ignores truth:** the paper defines it as similarity between the question and questions regenerated from the answer, so a confident false answer can score high.
- **The metric is itself an LLM pipeline:** claim splitting and support checks both make errors, and the split changes the denominator. Fix the judge model and prompts, and validate on human-labelled claims.
- **Metric names are not standardized:** "context relevance" is a sentence ratio in the RAGAS paper and something else in other tools. Log the exact formula and version with every score.
- **A citation is not support:** models attach real links to claims the page does not make. Check that each cited passage entails its sentence, and measure both missing and wrong citations.
- **Synthetic questions favour the retriever:** questions generated from a chunk reuse its wording, which makes lexical and dense search look strong. Mix in real queries, multi-hop questions and unanswerable ones.

**See:** [Core RAG Architecture and Failure Points](../10_agentic_ai/rag.md#core-rag-architecture-and-failure-points) · [Self-RAG, CRAG, and Corrective Verification](../10_agentic_ai/agentic_rag.md#self-rag-crag-and-corrective-verification) · [Hallucination Taxonomy and Causes](../04_llm_training/hallucination_safety.md#hallucination-taxonomy-and-causes) · [Pointwise, Pairwise, and Reference-Guided Judging](llm_as_judge.md#pointwise-pairwise-and-reference-guided-judging) · **Learn more:** [RAGAS (arXiv:2309.15217)](https://arxiv.org/abs/2309.15217)

---

### Calibration, Perplexity, and Distribution Metrics

**What:** These metrics judge probabilities or whole collections of text instead of single answers. Calibration asks whether stated confidence matches accuracy, and perplexity asks how likely the model finds real text. Distribution metrics such as MAUVE compare a set of generations with a set of human texts.

**Why/When:** Abstention and routing on confidence, pretraining checks, and detecting mode collapse or repetitive sampling that per-item scores miss.

**Key eq:** Histograms $P$ (human) and $Q$ (model) over shared embedding clusters, mixture $R_\lambda = \lambda P + (1 - \lambda) Q$ with $\lambda \in (0, 1)$, and scaling constant $c$ (5 in the paper):

$$
\mathrm{MAUVE}(P, Q) = \mathrm{area\ under}\ \left\lbrace \left( e^{-c D_{\mathrm{KL}}(P \Vert R_\lambda)}, \ e^{-c D_{\mathrm{KL}}(Q \Vert R_\lambda)} \right) \right\rbrace \in (0, 1]
$$

**Example:**

```python
import numpy as np
def mauve(p, q, c=5.0):                            # p, q: histograms over the same clusters
    lam = np.linspace(0, 1, 2001)[1:-1, None]
    mix = lam * p + (1 - lam) * q
    kl = lambda a: (a * np.log((a + 1e-12) / (mix + 1e-12))).sum(axis=1)
    x = np.r_[0, np.exp(-c * kl(p)), 1]
    y = np.r_[1, np.exp(-c * kl(q)), 0]
    return round(float(((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2).sum()), 3)
human = np.array([0.4, 0.3, 0.2, 0.1])
print(mauve(human, human), mauve(human, np.array([0.35, 0.30, 0.20, 0.15])))  # 1.0 0.999
print(mauve(human, np.array([0.7, 0.3, 0.0, 0.0])))  # 0.549
```

**Gotchas & Edge Cases:**

- **Mode collapse is invisible per item:** a model that covers only two of four human modes can write fluent samples, yet its distribution score drops to `0.549`. Inspect sets of outputs as well as single ones.
- **Small samples fake a gap:** two sets of 100 texts from the same distribution over 500 clusters score about 0.01 in simulation, against 0.96 with 5,000 texts each. Use thousands of samples and the same count for every model.
- **MAUVE values are only relative:** the encoder, cluster count, scaling constant and text length all shift the number. Compare models within one configuration and never quote a value alone.
- **Low perplexity is not good text:** repetitive output is easy to predict, and the MAUVE authors built unintelligible text whose perplexity nearly equals that of human text. Compare with the perplexity of human text, not with the minimum.
- **Perplexity needs one tokenizer and one test set:** per-token values from different vocabularies are not comparable. Definitions, bits-per-byte and masking traps live in the [Perplexity](../00_math/information_theory.md#perplexity) card.
- **Calibrated can still be useless:** always saying 70% on a 70%-accurate task gives zero calibration error and a Brier score of 0.21, but no way to tell right from wrong. Report a discrimination measure such as AUROC as well.
- **Define what the confidence refers to:** an option-letter probability, a whole-sequence probability, a verbalized "90%" and agreement across samples are different signals. Calibrate the one your product will act on.
- **Sequence probability falls with length:** a long correct answer can have lower likelihood than a short wrong one, and paraphrases split the mass. Aggregate over answers with the same meaning before calibrating.
- **Post-training shifts calibration:** RLHF, a new system prompt or a changed temperature can break a threshold fitted earlier. Refit on held-out data from the deployed configuration.
- **Self-BLEU runs the other way:** higher self-BLEU means less diversity, and distinct-n ratios fall as text gets longer. Fix the length and state the direction in the table header.

**See:** [Perplexity](../00_math/information_theory.md#perplexity) · [Calibration, Brier Score, and ECE](../01_classic_ml/metrics.md#calibration-brier-score-and-ece) · [KL Divergence](../00_math/information_theory.md#kl-divergence) · [Sampling Diversity and Best-of-N Link](../04_llm_training/decoding.md#sampling-diversity-and-best-of-n-link) · [Model-Level Hallucination Detection](../04_llm_training/hallucination_safety.md#model-level-hallucination-detection) · **Learn more:** [MAUVE (arXiv:2102.01454)](https://arxiv.org/abs/2102.01454) · [Brier score](https://en.wikipedia.org/wiki/Brier_score) · [Perplexity](https://en.wikipedia.org/wiki/Perplexity)
