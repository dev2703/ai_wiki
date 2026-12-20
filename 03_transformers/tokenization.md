# Tokenization
> Scope: subword tradeoffs, BPE/byte-level BPE, WordPiece, Unigram/SentencePiece, special tokens/chat templates, and tokenization failure modes · **Related:** [README.md](README.md) · [embeddings_positional.md](embeddings_positional.md) · [prediction_heads.md](prediction_heads.md) · **Source:** HG Part I + broader DL

### Subword Tokenization Tradeoffs

**What:** Tokenization maps raw text strings to integer IDs from a vocabulary of size $V$. Subword tokenizers sit between characters ($V \approx 256$, long sequences, quadratic attention blowup) and words ($V > 500\text{k}$, severe out-of-vocabulary failures), encoding common words as single tokens and splitting rare words into reusable morphemes.

**Why/When:** Vocabulary size $V$ directly sets embedding/LM-head parameter count ($V \cdot d$), context efficiency (tokens per word, or *fertility*), and multilingual/code throughput across every LLM.

**Key eq:**

$$\mathrm{fertility} = \frac{N_{\mathrm{tokens}}}{N_{\mathrm{words}}}, \qquad P_{\mathrm{emb+head}} = V \cdot d \text{ (tied) or } 2 V d \text{ (untied)}, \qquad \mathrm{attn\ cost} \propto N_{\mathrm{tokens}}^2$$

**Example:**

```python
text = "unhappiness cryptography"
words = text.split()
chars = list(text)
subwords = ["un", "happi", "ness", " crypt", "ography"]
b_utf8 = list(text.encode("utf-8"))
print(len(words), len(subwords), len(chars), len(b_utf8))                          # 2 5 24 24
# Quadratic attention ratio (seq_len^2) normalized to subword
print(round((len(chars) / len(subwords)) ** 2, 2), round((len(words) / len(subwords)) ** 2, 2)) # 23.04 0.16
# Fertility (tokens per word)
print(round(len(subwords) / len(words), 2), round(len(chars) / len(words), 2))      # 2.5 12.0
```

**Gotchas & Edge Cases:**

- **Multilingual fertility tax:** An English-skewed tokenizer (`V=32k`) achieves ~`1.3` tokens/word on English but `4–10+` tokens/word on Indic, Arabic, Thai, or CJK scripts — cutting effective context window and multiplying inference cost by `3–8x` for non-English users!
- **Enlarging $V$ hurts small models:** For $d=1024$ and untied head, expanding $V$ from `32k` to `256k` adds `458M` parameters just in embeddings/logits, leaving rare tokens severely undertrained and making softmax/cross-entropy dominate training FLOPs.
- **Perplexity is NOT comparable across different tokenizers:** A larger vocabulary gets lower tokens/document and *higher* loss per token (each token carries more bits of information). Always compare **bits per byte (BPB)** or total negative log-likelihood per character/byte, not raw token perplexity!
- **Word-level `<unk>` destroys rare strings:** Any typo, URL, identifier, or foreign name collapses to the same `<unk>` ID, making lossless round-trip decoding impossible.
- **Fixed tokenizer frozen at pretraining:** Changing the tokenizer after pretraining invalidates the entire embedding matrix and LM head; adapting to a new language requires either continual pretraining with initialized subword embeddings or tokenizer surgery.
- **Leading-space vs bare-word duplication:** Most LLM vocabularies store `" the"` (with leading space) and `"the"` as distinct IDs, slightly doubling entries for common words to preserve whitespace losslessly.

**See:** [BPE and Byte-Level BPE](#bpe-and-byte-level-bpe) · [Perplexity](../00_math/information_theory.md#perplexity) · [Token Embeddings and Weight Tying](embeddings_positional.md#token-embeddings-and-weight-tying) · [Parameter and FLOP Accounting](transformer_block.md#parameter-and-flop-accounting) · **Learn more:** [HuggingFace Tokenizer Summary](https://huggingface.co/docs/transformers/tokenizer_summary)

---

### BPE and Byte-Level BPE

**What:** Byte-Pair Encoding (BPE) builds a subword vocabulary bottom-up: start with base symbols, count all adjacent pairs across the training corpus, merge the single most frequent pair, and repeat for $k$ merges. Byte-level BPE runs BPE over the 256 raw UTF-8 bytes so **any** Unicode string encodes with zero `<unk>` tokens.

**Why/When:** Dominant algorithm in GPT-2/3/4, Llama-3 (`V=128k`), Mistral, Qwen, and DeepSeek — deterministic, fast to run in Rust (`tokenizers`/`tiktoken`), and lossless over arbitrary bytes.

**Key eq:**

$$(\hat{a}, \hat{b}) = \arg\max_{(a, b)} \mathrm{count}_{\mathcal{C}}(a, b), \qquad \lvert V \rvert = \lvert V_0 \rvert + k_{\mathrm{merges}} + \lvert V_{\mathrm{special}} \rvert$$

**Example:**

```python
import re; from collections import Counter
vocab = {"l o w </w>": 5, "l o w e s t </w>": 2, "n e w </w>": 6}
merges = []
for _ in range(3):
    pairs = Counter(p for w, f in vocab.items() for s in [w.split()] for p in zip(s, s[1:]) for _ in range(f))
    best, freq = pairs.most_common(1)[0]; merges.append((best, freq))
    pat = re.escape(" ".join(best))
    vocab = {re.sub(rf"(?<!\S){pat}(?!\S)", "".join(best), w): f for w, f in vocab.items()}
print(merges)                          # [(('w', '</w>'), 11), (('l', 'o'), 7), (('n', 'e'), 6)]
print(list("café".encode("utf-8")))    # [99, 97, 102, 195, 169]
```

**Gotchas & Edge Cases:**

- **GPT-2 `Ġ` byte-to-Unicode remapping:** Byte-level BPE maps non-printable/whitespace bytes (`0x00..0x20`, etc.) to printable Unicode codepoints (space `0x20` becomes `Ġ`, newline `0x0A` becomes `Ċ`) purely so string-based regex/merge tables stay printable. Inspecting raw vocab entries without decoding confuses people.
- **Regex pre-tokenization dictates boundaries:** BPE rarely runs across raw whole documents; a pre-tokenizer regex (`cl100k_base` / Llama-3) forbids merging across punctuation, whitespace, or digit runs (e.g., splitting digits into 1–3 char chunks). A sloppy regex allows `"dog."` and `"dog,"` to consume separate vocab slots.
- **Inference applies merges by *rank order*, NOT greedy longest-match:** Encoding applies the *earliest-learned* merge pair repeatedly until no pair in the merge table remains. Using greedy longest-match produces different token IDs from BPE training!
- **Partial UTF-8 multi-byte tokens break streaming decode:** A single non-ASCII character like `"é"` (`[195, 169]`) or an emoji (4 bytes) can split across two consecutive tokens. Decoding one token ID at a time yields replacement characters `�` (`U+FFFD`); buffer bytes/tokens until valid UTF-8 forms.
- **Whitespace runs in code:** Early BPE split 8 spaces into 8 tokens, crippling Python indentation efficiency. Modern tokenizers (GPT-4, Llama-3) add explicit regex rules or merges for runs of spaces/tabs.
- **Zero-merge-count / unseen-order sensitivity:** Tie-breaking between equal-frequency pairs depends on implementation insertion order, and removing a merge from the middle of a merge list silently breaks all downstream merges built on top of it.
- **No probabilistic subword regularization:** Standard BPE is strictly deterministic (unlike Unigram sampling or BPE-dropout), which can make models brittle to minor typos or uncommon hyphenations.

**See:** [Subword Tokenization Tradeoffs](#subword-tokenization-tradeoffs) · [WordPiece](#wordpiece) · [Unigram and SentencePiece](#unigram-and-sentencepiece) · [Tokenization Failure Modes](#tokenization-failure-modes) · **Learn more:** [HuggingFace BPE Course](https://huggingface.co/learn/llm-course/chapter6/5)

---

### WordPiece

**What:** WordPiece builds a subword vocabulary bottom-up like BPE, yet instead of merging the most *frequent* pair, it merges the pair maximizing the corpus likelihood gain — equivalent to pointwise mutual information (frequency of `ab` divided by `freq(a) * freq(b)`). At inference, it encodes each pre-tokenized word via greedy longest-match-first.

**Why/When:** Canonical tokenizer behind BERT, DistilBERT, Electra, and MobileBERT encoder models; distinguishes word-initial tokens from continuations using the `##` prefix.

**Key eq:**

$$\mathrm{score}(a, b) = \frac{\mathrm{count}(ab)}{\mathrm{count}(a)\,\mathrm{count}(b)} \quad (\text{merge pair maximizing } \log \mathrm{score})$$

**Example:**

```python
# WordPiece score(a, b) = freq(ab) / (freq(a) * freq(b)) vs BPE freq(ab)
counts = {"t": 100, "h": 80, "x": 5, "z": 4, ("t", "h"): 40, ("x", "z"): 3}
wp_score = lambda a, b: counts[(a, b)] / (counts[a] * counts[b])
print(round(wp_score("t", "h"), 4), round(wp_score("x", "z"), 4))  # 0.005 0.15
# Greedy longest-match-first encoding with ## continuation prefix
vocab = {"un", "##happi", "##ness", "##s", "happy"}
word, i, out = "unhappiness", 0, []
while i < len(word):
    cand = [j for j in range(len(word), i, -1) if (("" if i == 0 else "##") + word[i:j]) in vocab]
    j = cand[0]; out.append(("" if i == 0 else "##") + word[i:j]); i = j
print(out)                                                          # ['un', '##happi', '##ness']
```

**Gotchas & Edge Cases:**

- **Whole-word `[UNK]` collapse!** Unlike BPE, if *even one character* inside a pre-tokenized word is missing from the WordPiece vocabulary (e.g., an emoji or rare Unicode symbol), the **entire word** collapses to a single `[UNK]` token!
- **Frequency vs PMI bias:** As shown above, rare pair `("x", "z")` scores `0.15` vs common `("t", "h")` at `0.005` — WordPiece favors pairs whose pieces strongly co-occur relative to chance, which can allocate vocab slots to rare proper nouns or typos unless filtered by minimum frequency.
- **Greedy longest-match ≠ BPE merge-rank order:** WordPiece does *not* store merge rules at inference; only the vocabulary set matters. That simplifies lookup (trie-based $O(n)$ MaxMatch) yet cannot backtrack if a shorter prefix yields fewer total pieces.
- **BERT `uncased` strips accents and lowercases silently:** `bert-base-uncased` turns `"café"` into `"cafe"` and `"New York"` into `"new york"`, destroying proper-noun, case-sensitive code, and diacritic distinctions irreversible on decode!
- **`##` continuation prefix mismatch:** Re-joining tokens with `" ".join(toks)` produces garbage; you must strip `" ##"` (`s.replace(" ##", "")`). Also note BERT's `do_basic_tokenize=True` inserts spaces around CJK characters, splitting every Hanzi/Kanji into its own token.
- **Fixed `max_input_chars_per_word=100` default:** HuggingFace's BERT WordPiece turns any whitespace-delimited token longer than 100 chars (long URLs, base64 strings, minified JS) straight into `[UNK]`, even if every character is ASCII!

**See:** [BPE and Byte-Level BPE](#bpe-and-byte-level-bpe) · [Mutual Information and PMI](../00_math/information_theory.md#mutual-information-and-pmi) · [Subword Tokenization Tradeoffs](#subword-tokenization-tradeoffs) · **Learn more:** [HuggingFace WordPiece Course](https://huggingface.co/learn/llm-course/chapter6/6)

---

### Unigram and SentencePiece

**What:** Unigram LM builds a vocabulary *top-down*: initialize with a massive candidate set, fit unigram piece probabilities via EM over corpus segmentations, and iteratively prune pieces whose removal raises corpus negative log-likelihood the least. SentencePiece wraps Unigram or BPE directly over raw Unicode streams, replacing spaces with `▁` (`U+2581`) without language-specific pre-tokenization.

**Why/When:** Unigram powers T5, mT5, ALBERT, and XLNet; SentencePiece-BPE (with byte fallback) powers Llama-1/2 and Gemma (`V=256k`). Excels on languages without whitespace word boundaries (Japanese, Chinese, Thai).

**Key eq:**

$$P(\mathbf{x}) = \prod_{i=1}^M P(x_i), \qquad \mathbf{x}^{\ast} = \arg\max_{\mathbf{x} \in S(X)} \sum_{i=1}^M \log P(x_i) \quad (\text{Viterbi DP})$$

**Example:**

```python
# Unigram Viterbi: maximize sum log P(piece)
logp = {"h": -3.0, "e": -3.0, "l": -3.0, "o": -3.0, "he": -2.0, "ll": -2.2, "hell": -2.5, "lo": -2.4, "hel": -2.1}
s = "hello"; n = len(s); dp = [(-1e9, -1)] * (n + 1); dp[0] = (0.0, 0)
for i in range(1, n + 1):
    for j in range(i):
        if s[j:i] in logp:
            sc = dp[j][0] + logp[s[j:i]]
            if sc > dp[i][0]: dp[i] = (sc, j)
toks, k = [], n
while k > 0: j = dp[k][1]; toks.append(s[j:k]); k = j
print(toks[::-1], round(dp[n][0], 2))  # ['hel', 'lo'] -4.5
print("▁hello".replace("▁", " "))      #  hello
```

**Gotchas & Edge Cases:**

- **SentencePiece is a *library*, NOT an algorithm:** People often say "SentencePiece tokenizer" when they mean either SentencePiece **Unigram** (T5, mT5) or SentencePiece **BPE** (Llama-1/2, Mistral, Gemma with byte fallback). Check `tokenizer_model` / `model_type`!
- **`byte_fallback=True` vs `<unk>`:** Without `byte_fallback=True`, SentencePiece collapses unseen Unicode characters to `<unk>`. Enabling byte fallback inserts `<0x00>..<0xFF>` tokens (256 slots) so arbitrary UTF-8 round-trips losslessly.
- **Dummy prefix space (`add_dummy_prefix=True`):** SentencePiece prepends a synthetic `▁` to the start of every string so `"hello"` at sentence start matches `" hello"` mid-sentence. Watch out when concatenating tokenized fragments — decoding pieces separately vs together yields mismatched leading spaces!
- **Metaspace `▁` is `U+2581`, NOT ASCII underscore `_`:** Normalizing or regex-stripping `_` corrupts code identifiers while leaving `▁` untouched. Note also SentencePiece NFKC normalization by default can mutate `ﬁ` -> `fi`, superscripts `²` -> `2`, or full-width digits silently!
- **Subword regularization changes determinism:** Unigram supports sampling alternative segmentations (`alpha`, `nbest_size`) during training for robustness against typos; leave sampling **off** at eval/inference unless specifically intended.
- **Fast vs slow tokenizer parity:** HuggingFace's Python (`SentencePiece` protobuf) vs Rust (`tokenizers`) wrappers occasionally differ on whitespace stripping, added-token splitting, or NFKC rules. Verify round-trip IDs when switching `use_fast=True/False`.
- **Single-char pieces cannot be pruned:** To avoid unencodable inputs, Unigram always retains base characters/bytes in the final vocabulary regardless of loss delta.

**See:** [BPE and Byte-Level BPE](#bpe-and-byte-level-bpe) · [Subword Tokenization Tradeoffs](#subword-tokenization-tradeoffs) · [Tokenization Failure Modes](#tokenization-failure-modes) · **Learn more:** [HuggingFace Unigram Course](https://huggingface.co/learn/llm-course/chapter6/7) · [SentencePiece (Google)](https://github.com/google/sentencepiece)

---

### Special Tokens and Chat Templates

**What:** Special tokens are reserved vocabulary IDs (`<bos>`, `<eos>`, `<pad>`, `<unk>`, role/tool markers like `<|im_start|>`, `<|eot_id|>`) that mark sequence boundaries, turn structure, and padding without splitting into subwords. Chat templates (Jinja2 strings in `tokenizer_config.json`) serialize structured `role/content` messages into the exact token stream expected by an instruction-tuned model.

**Why/When:** Every SFT, RLHF/DPO, tool-calling, and serving pipeline depends on exact special-token and template parity; even one extra space or duplicate `<bos>` drops eval accuracy drastically.

**Key eq:**

$$\text{SFT mask: } \ell_t = x_t \text{ for } t \in \text{assistant turn (incl. EOS/EOT)}, \qquad \ell_t = -100 \text{ for system/user/pad tokens}$$

**Example:**

```python
# Simulated chat template + label masking (-100 ignores prompt tokens)
prompt = "<|begin_of_text|><|user|>Hi<|end|><|assistant|>"
answer = "Hello!<|end|>"
vocab = {"<|begin_of_text|>": 1, "<|user|>": 2, "<|end|>": 3, "<|assistant|>": 4, "Hi": 5, "Hello!": 6}
p_ids = [1, 2, 5, 3, 4]; a_ids = [6, 3]
input_ids = p_ids + a_ids
labels = [-100] * len(p_ids) + a_ids
# Double-BOS trap if add_special_tokens=True after apply_chat_template
print(input_ids, labels)                   # [1, 2, 5, 3, 4, 6, 3] [-100, -100, -100, -100, -100, 6, 3]
print([1] + input_ids)                     # [1, 1, 2, 5, 3, 4, 6, 3]
print(sum(x != -100 for x in labels), "/", len(labels)) # 2 / 7
```

**Gotchas & Edge Cases:**

- **Double-BOS bug (classic silent killer):** Calling `text = tok.apply_chat_template(msgs, tokenize=False)` (which already includes `<bos>`) and then `tok(text)` (which defaults to `add_special_tokens=True`!) silently prepends a **second** `<bos>`. Always pass `add_special_tokens=False` or set `tokenize=True`.
- **Setting `pad_token = eos_token` masks out EOS in loss!** Base models (Llama-2/3, GPT-2) often lack a dedicated `<pad>` token. If you alias `pad_token = eos_token` and pass `ignore_index=pad_token_id` during SFT, the model never trains to emit `<eos>` and rambles forever at inference! Use a distinct unused reserved token or mask strictly by position/`attention_mask`.
- **`skip_special_tokens=True` hides turn stops:** Decoding with `skip_special_tokens=True` removes `<|eot_id|>` / `<|im_end|>`, hiding whether a rollout stopped naturally or truncated at `max_new_tokens`.
- **Added token embedding resize trap:** Adding new chat/tool tokens via `tok.add_special_tokens(...)` requires `model.resize_token_embeddings(len(tok))` (and tying/initializing the new rows cleanly — random huge rows spike loss immediately; pad to multiple of 64/128 for Tensor Cores!).
- **Missing `add_generation_prompt=True` at inference:** Calling `apply_chat_template(msgs)` without `add_generation_prompt=True` leaves off the trailing `<|assistant|>\n` header, causing the model to complete the user turn or hallucinate a role header.
- **Stop-token mismatch (`eos_token_id` is often a *list*):** Llama-3 uses both `<|end_of_text|>` and `<|eot_id|>`; passing only one stops generation late or lets the model fabricate another user turn.
- **Left vs right padding:** Training uses **right**-padding; batched autoregressive **generation** requires **left**-padding so the newest token always sits at column `-1` (and pass explicit `position_ids` derived from `attention_mask`).

**See:** [Conditional and Classification Heads](prediction_heads.md#conditional-and-classification-heads) · [Causal and Padding Masks](attention.md#causal-and-padding-masks) · [Subword Tokenization Tradeoffs](#subword-tokenization-tradeoffs) · **Learn more:** [HuggingFace Chat Templating](https://huggingface.co/docs/transformers/chat_templating)

---

### Tokenization Failure Modes

**What:** Because LLMs never see raw characters directly, tokenization boundaries create systematic blind spots: inconsistent digit grouping breaks arithmetic, greedy subword merges hide spelling/character counts (`"strawberry"`), rare/undertrained *glitch tokens* trigger erratic outputs, and Unicode/whitespace variants split identical visual strings into completely different IDs.

**Why/When:** Explains seemingly baffling LLM errors in math, string reversal, JSON/code formatting, safety jailbreaks, and prompt caching — always inspect exact token IDs first when debugging weird model behavior.

**Key eq:**

$$\text{visually equal } s_1 \equiv_{\mathrm{glyph}} s_2 \;\not\Rightarrow\; \mathrm{encode}(s_1) = \mathrm{encode}(s_2) \quad (\text{e.g., NFC vs NFD, trailing space})$$

**Example:**

```python
# Unicode NFC vs NFD: visually identical 'é' has different UTF-8 bytes
import unicodedata
nfc = unicodedata.normalize("NFC", "café")
nfd = unicodedata.normalize("NFD", "café")
print(nfc == nfd, len(nfc.encode("utf-8")), len(nfd.encode("utf-8")))  # False 5 6
# Trailing-space sensitivity & whitespace merging
s1, s2 = "hello world", "hello "
print(repr(s1.split(" ")), repr(" ".join(["a", "  ", "b"])))          # ['hello', 'world'] 'a    b'
# Digit-by-digit vs 3-digit chunks: arithmetic token count mismatch
print(list("1234"), ["123", "4"], ["1", "234"])                        # ['1', '2', '3', '4'] ['123', '4'] ['1', '234']
```

**Gotchas & Edge Cases:**

- **Arithmetic & inconsistent digit chunking:** Grouping digits left-to-right into 3-digit tokens splits `1234` as `["123", "4"]` and `12345` as `["123", "45"]`, misaligning place values (ones/tens/hundreds) during addition. Single-digit tokenization (`Llama-2`, `Gemma`) improves arithmetic alignment at the cost of `2–3x` more tokens for numbers.
- **Trailing-space prompt boundary bug:** Ending a prompt with `"The answer is "` makes the tokenizer emit a standalone `" "` token instead of merging the space into the next word (`" cat"`), pulling next-token logits off-distribution (`"The answer is"` without trailing space is usually much better!).
- **Character counting & reversal blindness:** Counting `"r"`s in `"strawberry"` fails when `"straw"` and `"berry"` are opaque single tokens whose internal spelling must be memorized from training exposure rather than read off directly.
- **Glitch / undertrained tokens (`SolidGoldMagikarp`):** Tokens appearing heavily in the tokenizer training corpus (Reddit usernames, raw log strings) but virtually never in model pretraining retain near-random/stale embeddings, triggering hallucination, refusal, or repetition loops if echoed in prompts.
- **Prompt-injection / special-token smuggling:** Passing untrusted user text directly into `encode()` with special-token parsing enabled lets attackers inject literal `<|eot_id|>` or `<|system|>` markers to hijack chat roles. Strip or neutralize special token strings before templating user content (`split_special_tokens=True` when reading untrusted text).
- **Retokenization breaks KV-prefix caching & speculative decoding:** Appending text can retroactively merge across the previous boundary (e.g., `"a"` + `"pple"` -> `"apple"`), invalidating the last cached token ID in serving engines or causing subtle log-prob errors in RL rollout-vs-trainer re-tokenization (always store **token IDs**, never decode-then-re-encode!).
- **Non-normalized Unicode homoglyphs & NFC/NFD:** Visually identical Cyrillic `а` (`U+0430`) vs Latin `a` (`U+0061`), or NFC vs NFD accented characters, tokenize completely differently — breaking regex guardrails, exact-match evals, and deduplication.

**See:** [BPE and Byte-Level BPE](#bpe-and-byte-level-bpe) · [Special Tokens and Chat Templates](#special-tokens-and-chat-templates) · [Unigram and SentencePiece](#unigram-and-sentencepiece) · **Learn more:** [HuggingFace Tokenizer Summary](https://huggingface.co/docs/transformers/tokenizer_summary)
