# Retrieval-Augmented Generation
> Scope: the static RAG pipeline, parsing and chunking, sparse, dense and hybrid retrieval, reranking, query rewriting, efficient decoding, RAG vs fine-tuning · **Related:** [agentic_rag.md](agentic_rag.md) · [memory.md](memory.md) · [context_engineering.md](context_engineering.md) · **Source:** HG Ch. 18 + IR literature

### Core RAG Architecture and Failure Points

**What:** RAG fetches documents at query time and puts them into the prompt, so answers can use knowledge the weights never held. An offline pipeline parses, chunks, embeds and indexes; an online pipeline retrieves, assembles and generates. Errors at any stage pass downstream.

**Why/When:** Private or fast-changing corpora, answers that need citations, support and documentation assistants, and code search.

**Key eq:** The original RAG-Sequence model marginalizes over documents $d$. Production pipelines usually put the top-$k$ into one prompt instead:

$$
p(a \mid q) = \sum_{d \in \mathrm{top}\text{-}k} p_{\mathrm{ret}}(d \mid q)\ p_\theta(a \mid q, d) \qquad \text{vs} \qquad a \sim p_\theta(\cdot \mid q, d_1, \dots, d_k)
$$

**Example:**

```python
def acc(recall, hit, miss):     # P(correct), split on "was the gold chunk retrieved?"
    return round(recall * hit + (1 - recall) * miss, 3)
base = dict(recall=0.70, hit=0.90, miss=0.15)
print(acc(**base))                              # 0.675
print(acc(**{**base, "recall": 0.90}))          # 0.825
print(acc(**{**base, "hit": 0.95}))             # 0.71
print(round(0.30 * 0.85, 3), round(0.70 * 0.10, 3))  # 0.255 0.07
```

**Gotchas & Edge Cases:**

- **Fixing the wrong stage:** in the toy split, retrieval misses cause `0.255` of the error and generation on hits only `0.07`. Log retrieved IDs per query and measure retrieval recall before tuning prompts or models.
- **Top-k always returns something:** nearest neighbours exist even when the corpus has no answer. Add a score threshold or a sufficiency check, and an explicit "not found" path.
- **Grounding is not guaranteed:** the model can ignore the context and answer from its weights, especially when the two disagree. Score faithfulness claim by claim.
- **Citations can be fabricated:** a `[Doc 3]` marker is generated text. Verify that the cited passage exists and supports the claim.
- **Contradictory or stale passages:** two policy versions in one prompt give an arbitrary pick. Store version and effective date as metadata and filter before ranking.
- **Deletes and updates:** re-indexing a changed document without removing its old chunks leaves both searchable. Delete by document ID, then insert, and allow for indexing lag.
- **Access control after generation is too late:** filter by the user's permissions inside retrieval. Anything placed in the prompt can be repeated back.
- **Retrieved text is untrusted input:** instructions hidden in a page or email reach the model with everything else, so enforce permissions outside the prompt.
- **One end-to-end score hides the cause:** evaluate retrieval (recall, rank), generation (faithfulness, correctness) and the full system separately.
- **More chunks can hurt:** raising $k$ lifts recall but adds distractors, cost and latency. Tune $k$ against answer quality, not recall alone.

**See:** [RAG Evaluation and Faithfulness Metrics](../09_evaluation/gen_retrieval_metrics.md#rag-evaluation-and-faithfulness-metrics) · [Prompt Injection and Indirect Data-Instruction Mixing](patterns_security.md#prompt-injection-and-indirect-data-instruction-mixing) · [Hallucination Taxonomy and Causes](../04_llm_training/hallucination_safety.md#hallucination-taxonomy-and-causes) · **Learn more:** [RAG (arXiv:2005.11401)](https://arxiv.org/abs/2005.11401)

---

### Chunking Strategies and Document Parsing

**What:** Parsing turns PDFs, HTML and code into clean text with metadata; chunking cuts that text into retrievable units. A chunk should be small enough to match precisely and large enough to make sense on its own.

**Why/When:** Every RAG index build. Choose between fixed windows, structure-aware splits, semantic splits and parent-child retrieval, where small chunks are searched and larger parents are returned.

**Key eq:** Sliding window of $W$ tokens with overlap $O \lt W$ over $L \ge 1$ tokens (0 chunks when $L = 0$):

$$
N_{\mathrm{chunks}} = \max\Big(1, \Big\lceil \frac{L - O}{W - O} \Big\rceil\Big), \qquad \mathrm{stride} = W - O
$$

**Example:**

```python
import math
def chunks(L, W, O):
    assert 0 <= O < W
    return [] if L == 0 else [(s, min(s + W, L)) for s in range(0, max(L - O, 1), W - O)]
spans = chunks(1200, 512, 64)
print(spans)  # [(0, 512), (448, 960), (896, 1200)]
print(len(spans), math.ceil((1200 - 64) / (512 - 64)))  # 3 3
print(sum(e - s for s, e in spans))  # 1328
print(len(chunks(50, 512, 64)), math.ceil((50 - 64) / (512 - 64)))  # 1 0
```

**Gotchas & Edge Cases:**

- **Short documents break the bare formula:** for $1 \le L \le O$ the plain ceiling gives 0 chunks or fewer, so the document silently vanishes; clamp to at least one chunk for non-empty documents while returning `[]` when $L = 0$.
- **Characters are not tokens:** splitters that count with `len` treat `chunk_size=512` as 512 characters. Pass a tokenizer-based length function that matches the embedding model.
- **Silent truncation:** many embedding models cap input (often 512 tokens) and drop the rest without an error. Assert token length before embedding.
- **Parsing fails first:** multi-column PDFs interleave lines, headers and footers repeat in every chunk, and scanned pages yield empty text without OCR. Read samples of the parsed output.
- **Tables and code split mid-unit:** rows lose their column names and functions lose their signature. Keep tables and functions whole, or repeat the header in each piece.
- **Chunks lose their referents:** "it rose 3%" is useless alone. Prepend document title and section path; the DPR paper splits Wikipedia into 100-word passages and prepends the article title.
- **Overlap costs storage and result slots:** the example embeds 1328 tokens for 1200, and neighbouring chunks can fill the top-k with near-duplicates. Deduplicate or merge adjacent hits.
- **Parent-child duplicates:** several matching children map to the same parent. Return each parent once, and budget the context by parent size.
- **No universal best size:** HG suggests 128–256 tokens for factoid QA and 512–1024 for synthesis (as of 2026-12). Treat these as starting points and sweep on your own queries.
- **Semantic splitting is not free:** it embeds every sentence, and a percentile breakpoint splits even a single-topic document. Compare it with a header-aware baseline.
- **Changing the chunker invalidates the index:** IDs, offsets and cached citations all move. Version the chunking config next to the embedding model.

**See:** [Context Assembly as an Engineered Pipeline](context_engineering.md#context-assembly-as-an-engineered-pipeline) · [Subword Tokenization Tradeoffs](../03_transformers/tokenization.md#subword-tokenization-tradeoffs) · **Learn more:** [DPR (arXiv:2004.04906)](https://arxiv.org/abs/2004.04906)

---

### Dense, Sparse, and Hybrid Retrieval

**What:** Sparse retrieval (BM25) matches exact words through an inverted index. Dense retrieval embeds query and passage with a bi-encoder and matches by vector similarity, so paraphrases can match. Hybrid runs both and fuses the results, commonly by Reciprocal Rank Fusion.

**Why/When:** First-stage candidate generation in search and RAG. Hybrid is a strong default when queries mix natural language with error codes, SKUs or names.

**Key eq:** Term frequency $f$, document length $\lvert d \rvert$, mean length $\mathrm{avgdl}$, saturation $k_1$, length scaling $b$, corpus size $N$, $n_t$ documents containing $t$, ranker set $R$:

$$
\mathrm{BM25}(q,d) = \sum_{t \in q} \ln\Big(\frac{N - n_t + 0.5}{n_t + 0.5} + 1\Big) \frac{f_{t,d}\ (k_1 + 1)}{f_{t,d} + k_1 (1 - b + b\ \lvert d \rvert / \mathrm{avgdl})}, \qquad \mathrm{RRF}(d) = \sum_{r \in R} \frac{1}{60 + \mathrm{rank}_r(d)}
$$

**Example:**

```python
def rrf(rankings, k=60):
    s = {}
    for r in rankings:
        for rank, d in enumerate(r, 1):
            s[d] = s.get(d, 0.0) + 1 / (k + rank)
    return [(d, round(v, 4)) for d, v in sorted(s.items(), key=lambda kv: -kv[1])]
bm25 = ["E1234", "a", "d", "b"]                  # exact error code ranks first lexically
dense = ["a", "b", "c", "e", "f", "g", "d"]      # E1234 is missed entirely
print(rrf([bm25, dense])[:3])  # [('a', 0.0325), ('b', 0.0318), ('d', 0.0308)]
print(round(dict(rrf([bm25, dense]))["E1234"], 4))  # 0.0164
```

**Gotchas & Edge Cases:**

- **RRF rewards agreement, not brilliance:** `E1234`, first in one list and absent from the other, scores `0.0164` and falls below `d`, ranked 3rd and 7th. For exact IDs add a lexical boost or a direct lookup.
- **Raw score mixing:** BM25 is unbounded and cosine lies in $[-1, 1]$, so a fusion weight $\alpha \in [0, 1]$ in $\alpha\ s_{\mathrm{dense}} + (1-\alpha)\ s_{\mathrm{sparse}}$ needs per-query normalization. RRF uses ranks and avoids this.
- **k is a knob:** 60 was fixed in a pilot study and reported as near-optimal but not critical. Smaller $k$ sharpens the weight on top ranks.
- **Classic IDF can go negative:** without the `+1`, a term in more than half the documents gets negative weight. Libraries differ here and in $k_1$ and $b$, so scores are not portable.
- **Analyzer mismatch:** stemming, casing and punctuation splitting decide whether `ERR_42` survives as one token. Index and query must share the analyzer.
- **Wrong similarity function:** DPR was trained with the dot product, many models with cosine. Follow the model card, and normalize vectors if you substitute one for the other.
- **Asymmetric encoders:** some models need different query and passage encoders, prefixes or input types. Swapping them lowers recall without an error.
- **Mixed embedding versions:** vectors from two models are not comparable unless the vendor documents a shared space. Rebuild or keep separate indexes.
- **ANN is approximate:** HNSW and IVF can miss true neighbours. Measure recall against exact search on a sample.
- **Filtering after search:** a post-filter on the top-k can return few or no results. Pre-filter, or use an index with filtered search.
- **Domain shift:** a dense retriever trained on web QA can lose to BM25 on jargon-heavy corpora. SPLADE (learned sparse) and ColBERT (late interaction) are further options.

**See:** [Ranking and Retrieval Metrics](../09_evaluation/gen_retrieval_metrics.md#ranking-and-retrieval-metrics) · [Dot Product and Cosine Similarity](../00_math/linear_algebra.md#dot-product-and-cosine-similarity) · **Learn more:** [Okapi BM25](https://en.wikipedia.org/wiki/Okapi_BM25) · [DPR (arXiv:2004.04906)](https://arxiv.org/abs/2004.04906) · [RRF (Cormack et al.)](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)

---

### Cross-Encoder Reranking and Query Rewriting

**What:** A cross-encoder reads query and passage together and scores their relevance, far more precisely than comparing two separate vectors but too slowly for a whole corpus. Query rewriting changes what is searched: history condensation, multi-query, step-back, or HyDE, which embeds a hypothetical answer.

**Why/When:** Second stage after hybrid retrieval, typically over 20–100 candidates. Rewriting helps short, conversational or vocabulary-mismatched queries.

**Key eq:** Retrieve $N \gg k$, rerank, keep $k$. HyDE averages the embeddings of $M$ generated documents $\hat d_j$ with the query's:

$$
s_{\mathrm{cross}}(q,d) = f_\theta([q; d]), \qquad v_q = \frac{1}{M+1} \Big( \phi(q) + \sum_{j=1}^{M} \phi(\hat d_j) \Big)
$$

**Example:**

```python
stage1 = ["d7", "d2", "d9", "d4", "d1", "d3"]        # bi-encoder order, best first
ce = {"d7": .20, "d2": .35, "d9": .10, "d4": .92, "d1": .55, "d3": .97}
def pipeline(n, k=2):
    return sorted(stage1[:n], key=ce.get, reverse=True)[:k]
print(pipeline(3))  # ['d2', 'd7']
print(pipeline(5))  # ['d4', 'd1']
print(pipeline(6))  # ['d3', 'd4']
print(10_000 * 9_999 // 2)  # 49995000
```

**Gotchas & Edge Cases:**

- **Reranking cannot recover a miss:** the best passage `d3` appears only when stage one returns six candidates. Set $N$ from measured recall at $N$, then rerank.
- **Pairwise cost does not scale:** nothing per pair can be precomputed. The last line is the pair count for all-pairs search over 10,000 sentences, the case Sentence-BERT cuts from about 65 hours to about 5 seconds.
- **Scores are not probabilities:** many rerankers emit raw logits, so a threshold tuned on one model or domain does not transfer.
- **Truncation hides the answer:** query plus passage must fit the reranker's limit, and the relevant tail may be cut. Rerank at chunk level.
- **LLM judges are not automatically better:** HG reports that rerankers trained on relevance labels outrank yes/no decision models up to 9B (as of 2026-12). Compare on your data.
- **HyDE can drift:** for unknown or private entities the hypothetical text is invented and may steer retrieval to the wrong topic. Keep the original query as one of the retrievers.
- **Rewrites drop constraints:** negations, dates, version numbers and IDs get paraphrased away. Search the original query too and fuse with RRF.
- **Unresolved references:** "what about the second one?" retrieves noise. Condense the chat history into a standalone query first.
- **Multi-query multiplies load:** $M$ variants mean $M$ searches plus an LLM call, often returning overlapping hits. Run them in parallel and deduplicate before reranking.
- **Step-back can over-generalize:** the broader question finds background and loses the specific fact. Combine both result sets instead of replacing.

**See:** [Semantic Similarity and Embedding Metrics](../09_evaluation/gen_retrieval_metrics.md#semantic-similarity-and-embedding-metrics) · [Agentic RAG vs Static Retrieval Pipelines](agentic_rag.md#agentic-rag-vs-static-retrieval-pipelines) · **Learn more:** [Sentence-BERT (arXiv:1908.10084)](https://arxiv.org/abs/1908.10084) · [HyDE (arXiv:2212.10496)](https://arxiv.org/abs/2212.10496)

---

### Efficient RAG Decoding and RAG vs Fine-Tuning

**What:** Long retrieved context inflates time-to-first-token and KV-cache memory. REFRAG feeds the decoder one embedding per compressed chunk and expands only important chunks to raw tokens. Separately, RAG supplies changeable facts while fine-tuning shapes behaviour, so they combine well.

**Why/When:** Latency-bound or multi-round RAG serving, and the recurring choice between indexing documents, training on them, or stuffing a long context.

**Key eq:** $L$ context tokens, $c$ tokens per chunk embedding, expanded fraction $p$. RAFT trains on the gold document $d^{\ast}$ (kept in a fraction of examples) mixed with distractors, inside context $C$:

$$
L_{\mathrm{dec}} = pL + \frac{(1-p)L}{c}, \qquad \mathcal{L}_{\mathrm{RAFT}} = -\mathbb{E}\big[ \ln p_\theta(\mathrm{CoT} \oplus a \mid q, C) \big]
$$

**Example:**

```python
def decoder_tokens(L, c, p):   # L context tokens, c per embedding, share p kept raw
    return round(L * p + L * (1 - p) / c)
L = 8192
print(decoder_tokens(L, 16, 0.0), decoder_tokens(L, 16, 0.25))  # 512 2432
print(round(L / decoder_tokens(L, 16, 0.25), 2))  # 3.37
```

**Gotchas & Edge Cases:**

- **Expansion erodes the gain:** keeping a quarter of the chunks raw turns a 16x input reduction into 3.37x. Report the expanded fraction with any speedup.
- **Headline numbers are setup-specific:** the REFRAG paper reports up to 30.85x faster time-to-first-token (3.75x over CEPE) with no perplexity loss vs CEPE (2025 paper). HG notes this used LLaMA-2-7B at compression rate 32.
- **Perplexity is not task accuracy:** compressed chunks can lose exact strings, numbers and IDs. Test extraction and citation tasks before adopting.
- **Not a prompt trick:** REFRAG needs a chunk encoder, a projection and a trained selection policy inside the serving stack, so a text-only hosted API cannot use it.
- **Cached chunk embeddings go stale:** they depend on the encoder, projection and chunk boundaries. Version the cache with all of them.
- **Fine-tuning is a poor fact store:** new facts are hard to update or delete and carry no source. Use it for format, tone, tool use and how to treat evidence.
- **RAG does not teach skills:** retrieved examples help, but a model that reasons badly over evidence still does so. Fix that with prompting or training.
- **Train for retrieval failures:** RAFT keeps the gold document in only a fraction of examples so the model also learns to cope with a miss. Include unanswerable cases in evaluation.
- **Long context is not a free substitute:** stuffing the corpus works only when it fits, is paid for on every call, and suffers from position effects.
- **Retrieval order affects prefix caching:** KV reuse needs an identical prefix. Put stable instructions first and per-query passages after them.

**See:** [Prefix Caching and RadixAttention](../05_llm_systems/inference_serving.md#prefix-caching-and-radixattention) · [KV Cache Mechanics and Memory Sizing](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing) · [Context Rot, Lost-in-the-Middle, and Token Budgets](context_engineering.md#context-rot-lost-in-the-middle-and-token-budgets) · **Learn more:** [REFRAG (arXiv:2509.01092)](https://arxiv.org/abs/2509.01092) · [RAG (arXiv:2005.11401)](https://arxiv.org/abs/2005.11401) · [RAFT (arXiv:2403.10131)](https://arxiv.org/abs/2403.10131)
