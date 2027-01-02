# Task 01 — Independent DESCAPE decoder

This CPU reference implementation isolates the search algorithm from model
inference. It uses the Python standard library and can run without PyTorch,
Transformers, a checkpoint, or a GPU. The original repository is a reference.

## Files and equation mapping

Source: [DESCAPE paper](https://aclanthology.org/2026.findings-emnlp.323.pdf),
Section 4.2 and Appendix E, and the local official `descape/decoder.py`.

| Function | Role |
| --- | --- |
| `scoring.risk_penalty` | Eq. (5), `alpha * max(0, signal - tau)` |
| `scoring.factual_bonus` | Eq. (6), reward when `tau_fact <= signal < tau` |
| `scoring.token_score` | Eq. (7), `log_p - penalty + bonus` |
| `beam_search.select_candidates` | Take K highest-probability eligible tokens per prefix |
| `beam_search.expand_beam` | Add each token's incremental score to its parent's cumulative score |
| `beam_search.select_beams` | Global top B by cumulative score, dropping repeated token tuples |
| `beam_search.beam_step` | Combine active expansions with unchanged completed beams |
| `scoring.normalized_score` | Eq. (10) with the official code's denominator convention |
| `beam_search.best_beam` | Compare final sequences using normalized scores |
| `beam_search.decode` | Iterate steps and keep selected EOS sequences for final comparison |

`DecoderConfig` holds B=5, K=12, alpha=0.5, gamma=0.3, tau=3.0,
tau_fact=0.5, and length penalty=0.6. The defaults are immutable so they can
safely be reused across calls. A `Beam` contains generated token IDs, a raw
cumulative score and an EOS flag. It uses a tuple so the sequence can be a
dictionary or set key for exact deduplication.

## Worked example

With a vocabulary containing tokens 1 and 2, suppose their probabilities
are 0.6 and 0.4 and their attribution estimates are 5 and 1.

| Token | Natural log probability | Penalty | Bonus | Increment |
| --- | ---: | ---: | ---: | ---: |
| 1 | -0.510826 | 1.0 | 0.0 | -1.510826 |
| 2 | -0.916291 | 0.0 | 0.3 | -0.616291 |

Token 2 wins after signal integration. At the next step the child's score is
the parent's accumulated score plus the next token's increment. The adjusted
scores are search scores; they do not form a normalized probability distribution.

Try the following from the repository root in a Python interpreter:

```python
import math
from reimplementation.beam_search import decode

def provider(prefix):
    if not prefix:
        return {1: math.log(0.6), 2: math.log(0.4)}, {1: 5.0, 2: 1.0}
    return {0: 0.0}, {0: 0.0}

result = decode(provider, eos_id=0, max_length=2)
print(result)
# Beam(tokens=(2, 0), score=-0.616290731874155, finished=True)
```

The provider is a regular Python function. Its argument is the generated
prefix (excluding the prompt), and its two dictionaries map token IDs to
natural log probabilities and estimated attribution signals. It provides a
simple interface for future model integration. The probabilities in a real
provider would come from log-softmax of the model logits, and the signals
would come from the Probe. Only selected top-K tokens need signal entries.

## Implementation choices and limitations

- Eq. (6) includes the lower endpoint and excludes the upper endpoint.
  At exactly tau, Eq. (5) evaluates to zero and Eq. (6) yields zero.
- Candidate selection happens before probe rescoring. EOS and tokens with
  log probability negative infinity are excluded when ineligible. The provider
  supplies log probabilities directly; filtering does not renormalize them.
  The official decoder masks logits before log-softmax for its minimum-length
  constraint, so results can differ when EOS is blocked. Here minimum length
  counts generated tokens including EOS, and defaults to 1 (EOS allowed
  immediately). The official code suppresses EOS on the first step and uses
  benchmark-specific minimum lengths.
- Deduplication considers the full candidate list. When fewer than B unique
  candidates exist, the search keeps fewer beams. The official implementation
  examines a limited pool and may pad with duplicates. Ties in this version
  are resolved by ascending token IDs or lexicographic token sequence order.
- Appendix E Eq. (10) divides by `((beta_n + T) / beta_n) ** lambda`.
  The repository instead divides by `((5 + T) / 6) ** lambda`; this version
  follows the latter with configurable offset 5. For fixed beta_n=5,
  the two formulas differ by a positive constant for every sequence, so the
  final ordering is identical. Length excludes the prompt and includes EOS.
- Completed beams are retained unchanged and recorded once per distinct
  sequence for final selection, even when they later leave the active pool.
  At the generation limit, surviving unfinished beams are also eligible.
- The paper's score-based early stopping is a heuristic: a positive factual
  bonus can increase a cumulative score, and normalization can change an
  active beam's ranking. This reference stops at all EOS or max length
  instead. It also omits repetition penalties, batched GPU inference, KV
  cache management and the model/Probe forward pass. These are future stages.

## Run CPU tests

From the repository root:

```bash
python3 -B -m unittest reimplementation.test_decoder -v
```

`unittest` is Python's built-in testing library. `-m` runs it as a module,
`-v` displays test names, and `-B` avoids writing bytecode cache files.
Tests use hand-computable synthetic log probabilities and attribution scores.
They cover threshold boundaries, top-K/top-B ordering, accumulated scores,
deduplication, EOS handling, final normalization, and full toy decoding.

## Task 02 — Model inference and MLP ablation

References: [paper §3.2–3.3, §4.2 and Appendices A and C](https://arxiv.org/pdf/2609.15745),
[official repository README](../README.md), local
`find_layer_span.py` (52–68, 118–184, 197–220), `collect_labels.py`
(83–110, 138–174) and `descape/probe.py` (14). This implementation imports
no official modules. Task 01 still operates on supplied scores.

### Reading order and shapes

1. `inference.py` loads a local or already cached Hugging Face causal LM and
   tokenizer with downloads disabled. Use a single device and explicit dtype.
   `eval()` disables training behavior such as dropout. `torch.inference_mode()`
   skips gradient tracking. `tokenize` optionally formats each question with
   the tokenizer's chat template, then left-pads so the last position is real.
2. `ablation.py` defines the layer span, temporary hooks, paired inference,
   attribution and window search. It assumes Qwen-style `model.model.layers[i].mlp`.
3. `test_ablation.py` uses tiny random Qwen2 models and a synthetic tokenizer.
   The temporary checkpoint round trip exercises the actual HF loading path.

Here B is batch size, T prefix length, D hidden size, V vocabulary size and
K number of candidates. Task 01 uses B for beam width.

| Operation | Shape | Meaning |
| --- | --- | --- |
| `tokenize` | two `[B,T]` tensors | Token IDs and mask (0 padding, 1 visible) |
| MLP output in each selected block | `[B,T,D] → [B,T,D]` | Replace every position by zeros, retaining dtype and device |
| Causal LM logits | `[B,T,V] → [B,V]` | Keep the last position, predicting the next token |
| `torch.log_softmax(..., dim=-1)` | `[B,V] → [B,V]` | Convert logits to float32 natural log probabilities over vocabulary |
| `compare` | two `[B,V]` distributions → `[B,V]` | Strong minus weak log probabilities |
| `top_candidates` | two `[B,K]` tensors | Strong top-K IDs and measured signals at those same IDs |
| `answer_score` | two 1-D sequences → scalar | Mean over the answer's prediction positions |

### One prediction and two views

Example for a machine where the Qwen checkpoint already exists. The 7B
checkpoint was not used in the CPU tests. The loader defaults to CPU float32.

```python
from reimplementation.inference import load_model, tokenize
from reimplementation.ablation import LayerSpan, compare

model, tokenizer = load_model("Qwen/Qwen2.5-7B-Instruct")
batch = tokenize(tokenizer, ["What is the capital of France?"], chat=True)
pair = compare(model, **batch, span=LayerSpan(12, 18))
ids, measured = pair.top_candidates(k=10)
print(ids.shape, measured.shape)  # [1, 10], [1, 10]
```

`compare` runs the original model, then runs the same weights on the same
prefix with the selected MLP outputs zeroed. A forward hook is a function
PyTorch calls after a module computes its output. Returning zeros replaces
the MLP contribution before residual addition. Attention and residual paths
stay in place. `with ablate_mlp(...)` scopes the hooks to one block of code.
`ExitStack` records each handle's removal immediately, so a failed registration
or forward also releases earlier hooks. Use exclusive access to this model
during the comparison because hooks are attached to the shared modules.

**Measured attribution**, Eq. (2), is
`delta_real(v) = log p_strong(v | prefix) - log p_weak(v | prefix)`.
Positive means removing the MLPs reduced that token's probability. Negative
means the ablation increased it. Zero indicates unchanged probability. These
values measure model sensitivity and carry no ground-truth correctness label.
`top_candidates` uses `gather` to look up the same vocabulary IDs in each
batch row. Its default K=10 follows Appendix C label collection. Task 01
uses K=12 for decoding.

**Predicted attribution**, Eq. (4), is a future Probe's estimate
`delta_hat(v) = f_phi(concat(h_t, e(v)))` from the strong view. Task 02
computes only measured values. The model-free Task 01 provider remains
separate. No Probe is loaded or trained here.

### Choosing a span and differences from the released implementation

- Appendix A.1 filters TriviaQA to questions whose greedy responses partially
  match a gold answer or alias. `select_span` takes already filtered, unpadded
  (prompt IDs, answer IDs) pairs. The caller supplies this filtering and
  tokenizes answers without extra special tokens. No dataset is fetched.
- Appendix A.2 uses zero-based inclusive windows 8–14, 12–18, 16–22, 20–26,
  24–30 (width 7, stride 4). `candidate_spans` keeps only complete windows.
  For depth 28 this drops 24–30. The official search silently skips missing
  layers in that window, effectively evaluating 24–27. Here an explicit
  out-of-range span raises an error. Qwen2.5-7B's published 12–18 span comes
  from §3.3 and the official model table; the tests do not rediscover it.
- Eq. (1) scores the gold token at its own time step. For answer [a,b],
  `answer_score` scores a after the prompt, then b after the prompt plus a
  (teacher forcing), and averages the two log-probability drops. The local
  official `LayerSpanAnalyzer.compute_delta` indexes all answer IDs into one
  prompt-final distribution and uses softmax with an epsilon before logging.
  This version uses log-softmax directly. `select_span` averages per-sample
  scores equally, selecting the largest mean (earliest window on a tie).
- `collect_labels.py` maintains two KV caches and persistent toggleable hooks.
  This reference recomputes the entire prefix with `use_cache=False` for
  each view and installs hooks temporarily. This costs more computation but
  isolates the views. Batched inputs work for `compare`; the window search
  intentionally processes one example and one answer position at a time.

### Offline CPU verification

From the repository root, in an environment with torch, transformers and
tokenizers already available:

```bash
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false python -B -m unittest discover -s reimplementation -t . -v
```

Local run: **32 passed** (14 Task 02 + 18 Task 01), Python 3.10.12,
PyTorch 2.11.0, Transformers 5.20.2. The target Python 3.12 / PyTorch 2.9 /
Transformers 4.57 environment and pretrained Qwen2.5-7B remain unverified.
Checks include left-padding, chat formatting, logits, log probabilities,
inclusive bounds, hook removal after normal and exceptional exits, signed log
ratios, top-K alignment, causal answer positions and multi-window selection.
Random weights exercise the computation only; the tests do not measure factuality.

## Task 03 — Probe Implementation

### Building training examples from a single prediction step

Start with `collect_step` in `probe_data.py`, then read `candidate_features`,
`Probe.forward`, `spike_huber_loss`, and `train_step` in `probe.py`. See
[Sections 4.1–4.2](https://arxiv.org/pdf/2609.15745#page=5) and
[Appendices C, D, and E](https://arxiv.org/pdf/2609.15745#page=15) of the paper.

Each prefix yields K training examples. For Qwen’s inclusive span of layers 12–18,
a temporary forward hook on Transformer block 18 (zero-based) captures the
original model’s full block output at the last input position. This hidden state
provides the context for predicting the next token. The hook is removed as soon
as the state is saved, so the MLP-ablated forward pass cannot overwrite it.

B is the number of prefixes, T the prefix length, D the model’s hidden size,
V the vocabulary size, and K the number of candidates. The CPU test below
uses B=2, T=3, D=16, V=32, and K=10.

| Operation | Shape | Test example |
| --- | --- | --- |
| Input IDs and attention mask | [B,T] each | [2,3] |
| Take the last position of the original model’s final block output in the span | [B,T,D] → [B,D] | [2,3,16] → [2,16] |
| Next-token log probabilities from the original and ablated models | [B,V] each | [2,32] |
| Measured signal from Eq. (2), original minus ablated | [B,V] | [2,32] |
| Select the original model’s top-K token IDs and look up their labels using the same IDs | [B,K] each | [2,10] |
| Look up candidates in the frozen input embedding table | [V,D] → [B,K,D] | [32,16] → [2,10,16] |
| Add a candidate dimension with unsqueeze, then share the prefix state across candidates with expand | [B,D] → [B,1,D] → [B,K,D] | [2,16] → [2,1,16] → [2,10,16] |
| Concatenate hidden states and candidate embeddings along the last dimension with cat | [B,K,2D] | [2,10,32] |
| First two linear layers, each followed by GELU and Dropout(0.1) | [B,K,256] → [B,K,128] | [2,10,256] → [2,10,128] |
| Scalar output layer, with squeeze(-1) removing only the last dimension | [B,K,1] → [B,K] | [2,10,1] → [2,10] |
| Flatten predictions and labels in the same order and compute the loss | Two [B*K] tensors → scalar | Two [20] tensors → [] |

At each position (b,j), let v = token_ids[b,j]. The first half of the feature
vector is h[b], and the second half is row v of the input embedding table.
For the same prefix, the training target is
`targets[b,j] = log p_strong(v) - log p_weak(v)`. Candidates are ranked once
using the original model’s distribution. The default Top-K is 10 for training
(Appendix C) and 12 for Task 01 beam search.

### Probe and loss function

In Eqs. (4) and (8), the Probe maps the concatenated vector to a signed scalar
`delta_hat = Probe([h_t, e(v)])`. The final layer outputs the prediction
directly, allowing negative values. Task 02 supplies the measured label
`delta_real` through MLP ablation. At inference time, `candidate_features`
needs only the hidden state and candidate IDs from the original forward pass.
Call `probe.eval()` to disable Dropout. Both predictions and labels represent
differences in natural log probabilities.

In Eq. (3), each training example represents one candidate token. The weights
are normalized across all N candidates in the mini-batch.

1. The error is r = delta_hat − delta_real. The Huber loss is 0.5 r² when
   |r| ≤ 1 and |r| − 0.5 otherwise.
2. Compute the weights from the measured labels using `w = N * softmax(2 * max(0, delta_real))`.
   Only the weight calculation clips negative labels to zero. The Huber loss
   uses the signed labels. The mean weight is 1.
3. Compute `mean(w * Huber)`. For measured signals [-2, 0, 0.5, 2], the
   unnormalized weights are proportional to [1, 1, exp(1), exp(4)].
   With beta=0, all examples have equal weight.
4. `train_step` clears the previous batch’s gradients, computes the loss in
   a forward pass, and calls `backward()` to compute gradients. It clips the
   global gradient norm across all Probe parameters to 1.0 before AdamW
   updates them. Data collection runs with the LLM in evaluation mode.
   Both features and labels are detached from the computation graph.

### Minimal offline example

Run this Python snippet from the repository root to perform one update with
the small, randomly initialized model used in the tests. Layers 0–1 form the
test window in this three-layer model.

```python
import torch
from reimplementation.test_ablation import tiny_model
from reimplementation.ablation import LayerSpan
from reimplementation.probe_data import collect_step
from reimplementation.probe import Probe, train_step

model = tiny_model()
ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
mask = torch.ones_like(ids)
batch = collect_step(model, ids, mask, LayerSpan(0, 1))
probe = Probe(model.config.hidden_size)
optimizer = torch.optim.AdamW(probe.parameters(), lr=3e-4)
loss = train_step(probe, optimizer, batch.features, batch.targets)
print(batch.token_ids.shape, batch.features.shape, batch.targets.shape, loss)

probe.eval()
with torch.no_grad():
    predictions = probe(batch.features)
print(predictions[0, 0].item(), batch.targets[0, 0].item())
```

### Comparison with the official implementation and scope

- [collect_labels.py](../collect_labels.py), lines 31–44, 89–110, and 138–198.
  `collect_step` reuses Task 02’s `next_token`, `ablate_mlp`, `real_attribution`,
  and `Comparison.top_candidates`. It captures the hidden state during the
  original forward pass. `collect_greedy` processes one prompt at a time,
  appending the original model’s highest-probability token ID until it reaches
  EOS or the step limit. This implementation recomputes the full prefix at
  each step, following Task 02’s cache-free approach. The official implementation
  uses two KV caches and saves hidden states, candidate IDs, and labels.
  This version keeps concatenated float32 features in memory for easy inspection.
  Memory use grows with the number of examples, so the interface is intended
  for small samples.
- [descape/probe.py](../descape/probe.py), lines 18–40, and
  [train_probe.py](../train_probe.py), lines 27–54 and 95–126.
  The constructor takes the hidden size D and computes the input width 2D
  internally. The three linear layers have separate names, so loading an
  official checkpoint requires mapping its parameter names. The Probe accepts
  [B,K,2D] or [N,2D] inputs directly. Each call to train_step defines the
  batch over which loss weights are normalized. Changing the batch composition
  changes the weight assigned to each example.
- [Appendix G](https://arxiv.org/pdf/2609.15745#page=16) specifies AdamW,
  a learning rate of 3e-4, 512 pairs per batch, 30 epochs, and an 80/20
  training/validation split. The best checkpoint is selected by Spearman
  correlation on the validation set. This stage covers mini-batch updates
  and small-scale data collection. Dataset preparation, full training runs,
  validation-based checkpoint selection, saving weights, and integration
  with the Task 01 decoder are deferred to later experiments.

### CPU verification results

In Part 1, comments and docstrings were checked file by file. All 32 existing
tests passed after refactoring. In Part 2, **all 45 tests passed** (32 existing
and 13 new) using the same offline test command and local environment described
in Task 02. To run only the Task 03 tests, use the following command.

```bash
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false python -B -m unittest reimplementation.test_probe -v
```

`test_probe.py` independently checks the selected block’s output by reading
the next layer’s input. For each of 20 candidates across two prefixes, it
verifies the token ID, input embedding, and ratio of original to ablated
probabilities. Other tests cover hook cleanup on failure, greedy prefix
extension, EOS handling, single-candidate dimensions, prediction from original
model features alone, hand-calculated forward outputs, weighted Huber loss
and its analytical gradient, gradient clipping, updates confined to the Probe,
and loss reduction on a tiny sample. The random-weight tests verify the
computation. Prediction quality on pretrained Qwen2.5-7B remains untested.

## Task 04 — Dataset preparation and supervised Probe training

### Files and data flow

1. `probe_dataset.py` reads a local Dolly training export, prepares prompts,
   calls Task 03's `collect_step`, and stores each prompt's candidates on disk.
   `CandidateDataset` reads the resulting files without loading the LLM.
2. `train_probe.py` splits source groups, trains the Probe, validates each
   epoch, and saves logs and checkpoints. Training can run in a separate job
   with only the cached data and the Python environment.
3. `test_pipeline.py` uses synthetic Dolly rows and the tiny random Qwen2
   from Task 02. The end-to-end test creates a temporary local checkpoint
   and tokenizer, runs collection, then trains from the saved files.

### Source checks and sampling

[Appendix C](https://arxiv.org/pdf/2609.15745#page=15) describes the QA subset,
answer length hints and K=10. [Appendix G](https://arxiv.org/pdf/2609.15745#page=16)
gives the training defaults. The local [collection script](../collect_labels.py)
defines the exact prompt, filters, and sampling seed. The local
[training script](../train_probe.py) defines the candidate-level split and
unweighted validation loss. The [official README](../README.md) reports
3,000 labeling prompts for Qwen2.5 and Mistral and 1,000 for Llama-3.1.

Use a local JSON Lines file or a JSON array with the train rows from
[Databricks Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k).
TriviaQA was used for layer selection in Task 02. Task 04 uses a supplied
inclusive span, defaulting to 12–18 for Qwen2.5-7B-Instruct.

- Keep `closed_qa`, `open_qa`, and `general_qa`. Trim whitespace, append a
  nonempty context after two newlines with the prefix `Context: `, and require
  a nonempty combined question and response. Sample without replacement
  using seed 42. Keep the file order when all eligible rows fit the limit.
- Use the system message “You are a helpful and knowledgeable assistant.”
  The user message contains the question and a new line with the answer
  length instruction. At most 15 reference words request one concise sentence,
  16–50 request 2-3 sentences, and longer answers request a short paragraph.
  Only the word count enters the prompt construction. The tokenizer applies
  its chat template with a generation prompt.
- At each step, record the original top K before greedily appending the first
  ID. Keep the EOS step. As in the official collector, an EOS before step 5
  does not stop generation. The default cap is 128 steps. Set
  `--min-steps 1` for immediate stopping as in Task 03's `collect_greedy`.
  Task 04 reuses `collect_step` so it can implement the minimum step rule
  and move each step's data to CPU immediately.

### Candidate rows and disk format

For prefix t and candidate v, the feature is x = [h_t, e(v)] and the label
is y = log p_strong(v | prefix) − log p_weak(v | prefix), Eq. (2). Both
probabilities use the same token ID. Task 02 measures the log-probability
difference. Task 03 captures h_t from the original view and looks up the
frozen input embedding. Only the Probe learns from these pairs.

| Stage | Tensor shape | Meaning |
| --- | --- | --- |
| Single prompt | [1,T] | Token IDs and mask for a prefix of length T |
| One step | [1,K,2D], [1,K], [1,K] | Features, candidate IDs, measured signals |
| S steps of one prompt | [S*K,2D], [S*K], [S*K] | Step-major rows, ordered by strong rank within each step |
| Whole cache | [N,2D], [N], [N] | N = K times the total number of collected steps |
| One training batch | [M,2D], [M] | M candidate pairs, including a possible shorter final batch |
| Probe forward | [M,256] → [M,128] → [M,1] → [M] | One signed prediction for each candidate |

Each output directory must start empty. The three native-endian files
`features.bin` (float32), `token_ids.bin` (int64), and `targets.bin` (float32)
share row indices. `manifest.json` records the collection settings, span,
hidden size D, total rows, and each prompt's group and row count. The manifest
is published only after all three files close. Keep all four files together.
The reader checks file sizes and complete top-K groups. Interrupted collection
requires a fresh directory and a new run. A valid cache can be reused across
training runs without repeating LLM inference.

`torch.from_file` maps the files on CPU. The OS reads pages as needed.
Only the current training batch moves to the selected device. Collection
keeps one prompt's features on CPU at a time. Unlike the official compact
hidden-state records, this version stores the full concatenation for each
candidate, avoiding a second LLM load for training. It inherits the paired
full-prefix forwards from Task 02, so it recomputes more than the official
dual-KV collector. It omits optional entropy-trigger diagnostics.

### Preventing validation leakage

The official trainer flattens the examples and randomly splits candidate
pairs. Two candidates from one prefix can therefore share the same hidden
state across the split. Here all steps and all candidates from a prompt
stay together. Matching instructions or matching nonempty contexts also
link prompts, including transitive matches. Comparisons ignore case and
normalize whitespace. The grouping does not detect semantic paraphrases.

Shuffle groups with the supplied seed. Reserve at least one group and
otherwise floor(0.2 × group count) for validation. The 80/20 target applies
to groups, so actual pair counts vary with answer lengths and duplicates.
One group suffices for inspecting collection. Training requires at least two.
The log configuration records validation group IDs and both candidate counts.

### Optimization, logs, and selection

The defaults are AdamW, learning rate 3e-4, batch size 512 candidate pairs,
30 epochs, dropout 0.1, Huber threshold 1.0, spike scale 2.0, and gradient
norm cap 1.0. The training loader shuffles individual pairs within the
training split. Task 03's `train_step` evaluates Eq. (3) on each batch of M
candidates. With error r = prediction − target:

- Huber(r) = r²/2 for |r| ≤ delta and delta × (|r| − delta/2) otherwise.
- w = M × softmax(beta × max(0, target)) across the M candidates.
- Training loss = mean(w × Huber(r)). The epoch log averages batch losses
  weighted by batch size. The official script averages batch means equally.

Validation disables dropout and gradients. Setting beta=0 in
`spike_huber_loss` gives ordinary Huber loss, as in the official validation
loop. Spearman rho is the Pearson correlation of the two rank vectors over
the entire validation split. Ties receive average ranks. Constant predictions
or labels give an undefined correlation, logged as JSON null.

Each run writes a fresh directory with `config.json`, one record per epoch
in `epochs.jsonl`, the highest validation Spearman checkpoint in `best.pt`,
and the latest epoch in `last.pt`. Equal correlations keep the earlier epoch.
If every correlation is undefined, the lowest validation loss wins. A defined
correlation takes precedence over this fallback. Checkpoints store Probe
weights, settings, split information, span, hidden size, and epoch metrics.
They support evaluation and omit optimizer and RNG state for exact resumption.
The seed controls sampling, grouped splitting, initialization, shuffling and
dropout. Different hardware and library versions can affect numerical results.

### Offline commands

From the repository root, run the CPU tests with the packages already present
in the environment (PyTorch, Transformers, tokenizers, NumPy and SciPy).
The tests create their own tiny checkpoint and synthetic data in temporary
directories. No external model or dataset is required.

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false python -B -m unittest reimplementation.test_pipeline -v
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false python -B -m unittest discover -s reimplementation -t .
```

For a small collection with an **existing local** chat checkpoint and local
Dolly export, substitute the actual paths and inclusive layer range. This
example assumes a three-layer model with at least three vocabulary entries.
Use several distinct instructions and a small input file. The two commands
are independent processes. The second command takes the collection directory
as its dataset path.

```bash
python -B -m reimplementation.probe_dataset \
  --model-path /path/to/local-tiny-chat-model --dataset-path /path/to/train.jsonl \
  --output-dir cache/debug --layer-span 0-1 --device cpu \
  --num-samples 8 --top-k 3 --min-steps 1 --max-steps 2 --seed 42

python -B -m reimplementation.train_probe \
  --dataset-path cache/debug --checkpoint-dir runs/debug --device cpu \
  --batch-size 8 --epochs 3 --lr 3e-4 --val-ratio 0.2 --seed 42
```

To reload the selected model on CPU:

```python
from reimplementation.train_probe import load_checkpoint

probe, checkpoint = load_checkpoint("runs/debug/best.pt")
print(checkpoint["metrics"])
```

### CHTC planning and verification limits

Use the execution node's local working directory for the model, input and
memory-mapped cache. Transfer inputs and completed outputs through HTCondor
according to the [CHTC transfer guide](https://chtc.cs.wisc.edu/uw-research-computing/htc-job-file-transfer/).
Package the four cache files together for transfer and unpack before training.
Request scratch space for both the archive and the expanded files when needed.
For future authorized CUDA runs, both commands accept `--device cuda`.
Collection selects float16 model weights on CUDA and float32 on CPU.
The Probe trains in float32. The model loader requires a local checkpoint
or an existing cache entry.

Budget N × (8D + 12) bytes for the three arrays, plus the manifest.
At D=3584, 3,000 prompts × 128 steps × 10 candidates could use about
110.15 GB (102.58 GiB). This exceeds the 100 GB staging allocation. Measure
actual step counts on a small sample first and adjust sample or step limits
to fit storage. Random access to the cache also depends on local disk speed.

**Offline CPU verification:** 61 tests passed (45 existing and 16 Task 04).
Python 3.10.12, PyTorch 2.11.0, Transformers 5.20.2, SciPy 1.15.3.
The new tests cover prompt boundaries and sampling, group isolation, greedy
extension and EOS, cache alignment and interruptions, batching, multi-epoch
training, validation ties, checkpoint selection and reload, and seeded replay.
These results use random weights and synthetic data. No pretrained Qwen
accuracy, real Dolly statistics, CUDA performance or CHTC compatibility
has been measured.

## Task 05 — End-to-end DESCAPE decoding

### Files and recommended reading order

1. [inference.py](inference.py) loads a local or cached causal LM and tokenizer,
   formats a prompt and computes next-token log probabilities.
2. [probe_data.py](probe_data.py) shares `forward_with_hidden` with Task 03.
   This helper runs only the original model. Label collection separately runs
   the MLP-ablated view after the helper returns.
3. [generation.py](generation.py) connects a real LM to Task 01's provider
   interface. Read `Decoder.generate` first, then `Decoder.candidates`,
   `top_candidates` and `load_trained_probe`. [train_probe.py](train_probe.py)
   shares the existing checkpoint restoration logic via `restore_probe`.
4. [probe.py](probe.py), [scoring.py](scoring.py) and [beam_search.py](beam_search.py)
   build features, predict the signal, score children and select the result.
   The search accepts a single EOS ID or a sequence of stop IDs.
5. [generate.py](generate.py) provides the module CLI. [test_generation.py](test_generation.py)
   contains offline examples, including a complete Task 04 training-to-decoding test.

### Run one prompt offline

Run from the project root with an existing local causal LM directory, its
matching tokenizer and a compatible Probe. The CLI defaults to CPU float32,
plain text and DESCAPE. Use `--chat` for a tokenizer with a user chat template.
The following commands use the same prompt, chat formatting and length limits.

```bash
python -B -m reimplementation.generate --method greedy \
  --model-path /path/to/local-model --device cpu --chat \
  --prompt "What is the capital of France?" --max-new-tokens 16

python -B -m reimplementation.generate --method beam \
  --model-path /path/to/local-model --device cpu --chat \
  --prompt "What is the capital of France?" --max-new-tokens 16 \
  --beam-width 5 --top-k 12 --length-penalty 0.6

python -B -m reimplementation.generate --method descape \
  --model-path /path/to/local-model --checkpoint runs/debug/best.pt --device cpu --chat \
  --prompt "What is the capital of France?" --max-new-tokens 16 \
  --beam-width 5 --top-k 12 --length-penalty 0.6
```

Replace both paths with a matching pair. A head trained on the tiny model
cannot be used with Qwen2.5-7B. To inspect all flags use
`python -B -m reimplementation.generate --help`. Baselines take no checkpoint.
The model loader uses `local_files_only=True`. By default the CLI loads the
LLM in float32 on CPU or float16 on CUDA. The optional `--dtype` accepts
`float32`, `float16` or `bfloat16`. Use `--device cuda` only on an allocated
CUDA device with sufficient memory. All model parameters must share one
device and dtype. Input embeddings, hidden states and logits are converted
to float32 for feature construction or scoring. The Probe runs in float32 on
the model's device. Both modules use evaluation mode and gradients are disabled.

Each CLI call prints one JSON object. `method` identifies the decoder.
`token_ids` contains only generated IDs, including the first accepted EOS.
`text` decodes the continuation with the terminal ID removed and special
tokens skipped. `score` is the raw cumulative search score. `normalized_score`
is the value used to select the winner. `finished` indicates EOS, so a
length-capped continuation may have `finished=false`. An immediate EOS may
produce an empty string. Only the baseline raw score equals the sum of the
original LM log probabilities by construction.

For repeated comparisons the Python API reuses model weights:

```python
from reimplementation.generation import Decoder
from reimplementation.inference import load_model
from reimplementation.scoring import DecoderConfig

model, tokenizer = load_model("/path/to/local-model")
decoder = Decoder(model, tokenizer, "runs/debug/best.pt")
config = DecoderConfig(beam_width=2, candidates_per_beam=4)
for method in ("greedy", "beam", "descape"):
    result = decoder.generate("What is the capital of France?", method=method,
                              config=config, min_length=1, max_length=16, chat=True)
    print(method, result.text, result.token_ids, result.score, result.normalized_score)
```

### Checkpoint compatibility

Use Task 04's `best.pt` or `last.pt`. The loader reads the inclusive
zero-based span, hidden size, dropout and strict Probe state dictionary
with `weights_only=True`. The block at `span.end` supplies the hidden state.
The loader checks the span against the actual number of blocks, embedding
width, hidden size, state keys, tensor shapes and finite weights. The model
must expose `model.model.layers` and a matching input embedding table.
Dimensions alone cannot verify the identity or revision of the LLM or tokenizer.
Check which model produced the training data before comparing results.

A second reader accepts the released three-linear-layer concatenation heads.
It translates the parameter names at load time without changing the file or
importing the official implementation. The input width must be 2D and the
recorded Probe block must end the contiguous span. Hidden-only heads and
arbitrary MLP widths are outside this interface.

### One active prefix, step by step

The equations refer to [Sections 4.1–4.2](https://arxiv.org/pdf/2609.15745#page=5)
and [Appendices D–E](https://arxiv.org/pdf/2609.15745#page=15). Let T include
the prompt and generated prefix, D be the hidden width, V the output vocabulary
size and K the number of eligible candidates retained for this prefix.

| Computation | Tensor shape | Interpretation |
| --- | --- | --- |
| Append generated IDs to the prompt | [1,T] | The prefix excludes the token about to be scored |
| One causal LM forward | [1,T,V] → [1,V] | Last-position logits and natural log-softmax over the full vocabulary |
| Read the selected block output | [1,T,D] → [1,D] | Last input position before the next block or final model norm |
| Select by model probability | [1,K] IDs and [1,K] log probabilities | One shared ordering for all subsequent lookups |
| Look up and concatenate | [1,K,D] + [1,K,D] → [1,K,2D] | The same prefix state paired with each candidate's input embedding |
| Probe forward | [1,K,2D] → [1,K,256] → [1,K,128] → [1,K] | One signed attribution estimate per candidate |
| Provider output | Two dictionaries with K matching keys | Token ID → log probability and token ID → predicted signal |
| Beam search | Up to B × K children per step | Keep at most B unique survivors across all parents |

The forward hook is temporary and removed even if the model raises an
exception. **Decoding uses predicted signals only.** Equation (2) supplied
training labels in Task 04. Generation uses no weak view or MLP ablation.

- Eqs. (4), (8) and (9): for candidate v, predict
  `s = Probe([h_t, e(v)])`. The K candidates of a prefix share one Probe call.
- Eqs. (5)–(7): subtract `alpha * max(0, s - tau)` from log p and add
  `gamma` when `tau_fact <= s < tau`. The default thresholds are 0.5 and 3.0.
  At exactly 3.0 both adjustments are zero. Task 01 adds the increment to
  the parent's raw cumulative score, then ranks and deduplicates globally.
- Eq. (10): compare final candidates by
  `score / (((5 + L) / 6) ** length_penalty)`. L counts generated IDs only,
  including EOS if present. This follows the repository's constant denominator
  convention described in Task 01.

### Fair baseline comparisons and limits

| Method | Search | Attribution |
| --- | --- | --- |
| greedy | B=1, K=1 | No Probe |
| beam | Configured B and K, raw log p | No Probe |
| descape | Same B and K as beam, with Eq. (7) | Trained Probe |

The two beam methods share tokenization, eligibility, tie handling, pruning,
EOS handling and length normalization. At equal settings, `--alpha 0 --gamma 0`
still evaluates the Probe in DESCAPE and gives the same scores and IDs as
standard beam search. For the default B=5 and K=12 the initial prefix has
up to 12 candidates. Later steps can compare up to 60. B and K are
independent limits. A small K can leave fewer than B unique extensions.

Use `--min-new-tokens` and `--max-new-tokens` to control generated length
(defaults 1 and 64). Tokenizer EOS and additional generation-config EOS IDs
are blocked before top-K when the resulting length would be below the minimum.
They become eligible at the minimum. Masking does not renormalize log p.
Unused output rows past the tokenizer vocabulary are excluded from ranking.
Equal model probabilities favor smaller IDs. Completed sequences retain
their score and are never forwarded again. Search ends when all surviving
beams finish or the length cap is reached. Archived completions and remaining
active sequences compete at final selection.

Compared with the [released decoder](../descape/decoder.py), this version
recomputes one full prefix at a time, with no KV cache or cross-beam batching.
It uses a stable vocabulary sort, a full deduplication pool and Task 01's
EOS policy. It omits the official repetition penalty and heuristic early
stopping. It accepts one prompt at a time and expects a single-device model.
Long prefixes can be expensive because the model may materialize [1,T,V]
logits. The raw DESCAPE score includes bonuses and penalties, so it does not
represent a sequence log probability or an answer-quality metric.

### Offline CPU verification

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false python -B -m unittest reimplementation.test_generation -v
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false python -B -m unittest discover -s reimplementation -t . -v
```

The tests use random CPU Qwen2 weights, a local tokenizer, synthetic Probe
weights, and controlled next-token distributions. One test collects tiny
attribution examples, calls the Task 04 training loop and generates with
its selected best.pt. Other tests independently inspect the selected block
and embedding rows, verify signals and signed score changes, count forwards,
check hook cleanup, test multiple EOS IDs, and construct a case where length
normalization reverses the winner. The offline CLI test saves and reloads
a temporary tiny model and checks JSON output.

**Result: 79/79 tests passed on offline CPU**, including 61 regression tests
and 18 Task 05 integration tests. The zero-weight DESCAPE run matched beam
search exactly in generated IDs, text, EOS status and both scores. In a
controlled one-step case, standard beam chose the 0.6-probability token and
DESCAPE chose the 0.4-probability token after the Probe adjustments. These
probabilities were set by the test to check the arithmetic.

The three small Probe files already in `checkpoints/` also passed a separate
CPU check of metadata conversion and strict parameter loading. The check used
only the heads. It provides no evidence about fitted prediction quality or
pretrained model outputs. CUDA, CHTC execution, real-model memory use, benchmark
scores and decoding latency remain unverified. The next experiment can be a
short single-prompt smoke test on an allocated GPU with matching staged
weights. Start with a small width and length cap, then check EOS, finite
scores and agreement with the zero-weight baseline before scaling up.

## Task 06.2 — Scalable attribution collection and storage

### Pilot evidence and initial audit

The previous user-reported CHTC pilot used 10 Dolly prompts, a 16-step cap and
three epochs on Qwen2.5-7B-Instruct. These are historical measurements.

| Epoch | Training Loss | Validation Loss | Spearman Correlation |
|---|---:|---:|---:|
| 1 | 2.7762 | 5.0773 | -0.1872 |
| 2 | 1.8777 | 5.4495 | -0.1612 |
| 3 | 2.1032 | 5.0858 | -0.1578 |

The highest observed validation rank correlation was in epoch 3 and remains
negative. Epoch 1 had the lowest validation loss. Answering the same question
correctly with all three decoders does not establish Probe accuracy. The
original pilot files and weights are independent of these runs.

I checked the [paper, Sections 3 and 4](https://arxiv.org/pdf/2609.15745#page=4),
[Appendices C–E](https://arxiv.org/pdf/2609.15745#page=15) and
[Appendices F–G](https://arxiv.org/pdf/2609.15745#page=16) against the local
[collector](../collect_labels.py) and [trainer](../train_probe.py).

- Eq. (2) uses **strong minus weak** natural log probabilities for the same
  candidate under the same prefix. A positive value means removing the selected
  MLP contributions lowered its probability. The eligible candidate ranking
  comes from the strong view. The official code ranks logits. Task 02 ranks
  float32 log probabilities, which may give different ties.
- Eqs. (4) and (8) pair the original last-position block output with the
  candidate's frozen **input** embedding. The forward hook captures the
  whole output of zero-based block 18 before the next block. Collection zeros
  MLPs in blocks 12 through 18 inclusive in the weak view. The published Qwen
  span is a fixed assumption here. The local pilot has not reselected it on
  TriviaQA. The two views recompute the same greedy prefix without KV caches.
- Eq. (3) weights per-candidate Huber errors by the mini-batch softmax of
  2 × max(0, measured attribution). Negative targets keep their sign in the
  loss. Check the largest normalized weight and effective batch size
  1 / sum(p_i²) because a single extreme positive target can dominate a batch.
  A lower weighted training loss need not improve unweighted Huber or ranks.
- The Task 04 trainer still uses AdamW, gradient norm clipping at 1, ordinary
  validation Huber, and tie-aware Spearman across **all** validation pairs
  in eval mode. It selects the highest defined rho, including negative values,
  retaining the earliest tie. When all ranks are constant, rho is null and
  lower validation Huber is the fallback. Each epoch is retained. The official
  trainer averages batch means equally and splits individual candidate pairs.
  The independent trainer weights means by batch size and keeps groups intact.
- These checks did not identify a sign or indexing bug. Numerical agreement
  with the original implementation of Tasks 02–04 cannot establish real-model
  label quality. Check the Qwen chat template, actual frozen weights and span,
  long-input behavior, precision, sample mix, rank and label tails before
  attributing a negative rho to data volume. The official collector uses two
  KV caches and logs entropy flags. This implementation recomputes prefixes
  and reports **all-pair** and separate top-1 diagnostics. Top-1 here is
  distinct from the paper's entropy-triggered subset.

### Lossless compact records

Read [compact.py](compact.py), [diagnostics.py](diagnostics.py),
[worker.py](../chtc/worker.py), [train_probe.py](train_probe.py) and the
[CHTC instructions](../chtc/README.md) in that order. Task 04 caches still
work through the original CandidateDataset path. A flat legacy cache without
source IDs or revision metadata cannot safely join a compact experiment.
No pilot artifacts are converted automatically.

For S decoding steps, K candidates, hidden width D and input table size V:

| File | Shape and type | Contents |
| --- | --- | --- |
| embeddings.bin | [V,D] float32 | One table per revision, exported once from the loaded input embeddings |
| hidden.bin | [S,D] float32 | Original last-position block output once per step |
| token_ids.bin | [S,K] int64 | Strong top-K vocabulary IDs |
| targets.bin | [S,K] float32 | Signed measured labels aligned with those IDs |
| indices.bin | [S,3] int64 | Global prompt ID, source group ID and zero-based generation step |
| manifest.json | per shard | Plan ID, ordered prompt hashes, candidate counts, EOS status, file and alignment hashes |

For row i within a shard, (t,j) = divmod(i,K). The reader returns
`x_i = cat(hidden[t], embeddings[token_ids[t,j]])` and `y_i = targets[t,j]`.
This exactly recovers [h_t ; e(v)] with the same 2D columns. The frozen table
uses the original post-load embedding weight cast to float32, even when the
model loaded in float16. Each prefix state is already float32 in the Task 04
features. There is no additional rounding, quantization, or model reload in
training. Memory mapping keeps arrays on CPU and reconstructs features on demand.
The new optional dataset argument to train() lets both formats share the
same optimizer, shuffling, loss, validation and checkpoint logic.

Preparation filters the local Dolly QA records with Task 04 rules and samples
once with Python seed 42. It records the ordered questions, their hashes and
global IDs before partitioning. Case and whitespace normalized equal
instructions or shared nonempty contexts merge transitively. Each shard
receives a disjoint slice. Splitting is global after assembly, using the Task
04 seeded group shuffle. The validation ratio is by group, so prompt and
pair ratios may vary. Groups can cross shard boundaries but never cross
the two splits. Semantic paraphrases without matching text remain possible.
Avoid comparing separately selected validation groups as if they were a paired
held-out test.

The manifest binds a shard to the frozen run, model tree and data SHA-256,
actual embedding SHA-256, tokenizer files, software versions and settings.
These local fingerprints identify the bytes when a Hub commit is unavailable.
They cannot prove a particular upstream commit or verify the archive's origin.
The worker fingerprints the original prompt's **ordered concatenated features,
IDs and labels** before discarding the full vectors. Validation checks every
reconstructed prompt against that fingerprint, then checks sizes, IDs, step
order, finite values, group identities, prompt coverage and file hashes. A
separate training job rechecks the hashes and split against the validation
receipt. Incomplete or stale inputs fail closed. This protects transfer and
alignment, not malicious replacement of both data and trusted manifests.

### Experiments and disk limits

| Profile | Prompts | Cap | Shards | Maximum steps | Maximum candidate pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Intermediate](../chtc/intermediate.json) | 100 | 64 | 4 × 25 prompts | 6,400 | 64,000 |
| [Full, review gated](../chtc/full.json) | 3,000 | 128 | 60 × 50 prompts | 384,000 | 3,840,000 |

Both profiles use Qwen2.5-7B-Instruct, Dolly-15k, greedy strong prefixes,
minimum 5 steps, K=10, span 12–18, seed 42, AdamW, learning rate 3e-4,
512 candidate pairs per batch, dropout 0.1, delta 1, beta 2, 30 epochs and
a validation fraction of 0.2. A single factual prompt with a 16-token cap
is a generation smoke test, not a benchmark.

Use decimal GB, D=3584 and V=152064. The old payload is S × K × (8D + 12)
bytes. The new shard payload is S × (4D + 24 + 12K) bytes, with an additional
4VD bytes for one shared input table. The optimizer and training logs are
separate. The disk calculations assume every prompt reaches the cap.

| Worst-case payload (GB) | 100 prompts | 3,000 prompts |
| --- | ---: | ---: |
| Legacy cache | 1.835776 | 110.146560 |
| Compact shards only | 0.092672 | 5.560320 |
| Frozen table | 2.179990 | 2.179990 shared |
| Including a cold table | 2.272662 | 7.740310 |
| Largest single shard | 0.023168 | 0.092672 |
| Home allowance per run including 1 GB reserve | 1.093 | 6.560 |
| Staging including the existing 15.26 GB input tar | 17.440 | 17.440 |
| Prepare scratch allowance | 45.440 | 45.440 |
| Collection scratch allowance per job | 43.306 | 43.445 |
| Validation or training scratch allowance per job | 10.365 | 21.301 |
| Generation scratch allowance per job | 44.260 | 44.260 |

At maximum length the full run saves **92.97%**, about 102.41 GB, including
the shared table. The first intermediate cache costs **0.437 GB more** than
legacy if it pays for the whole table. Once the table exists the incremental
shard payload is about 94.95% smaller than legacy. Shorter answers increase
the table's relative cost. Home holds run-specific shards and small outputs.
Staging holds the existing input archive and the table shared between scales.
Do not add the staging archive again for each shard or keep extra permanent
copies of the table. These figures exclude existing unrelated files.

Scratch budgets include a 20 GB upper bound for expanded inputs, an 8 GB
working allowance and both tar and extracted copies when relevant.
Check tar size, actual quotas, image accounting and scratch headroom before
every run. The AP preflight and job-side expansion check are planning guards,
not measurements of site quotas. Filesystem allocation, container dependencies
and log growth can vary. See [chtc/storage.py](../chtc/storage.py).

### Review before increasing scale

The validation report includes candidate counts, unique groups, split counts,
generation lengths, cap and EOS counts, label percentiles, zeros, signs, values
over 3, top-1 labels, and first-epoch weight concentration. The baseline
estimates one mean training label per candidate rank and evaluates those means
on the held-out ranks. Read every epoch, the selected checkpoint's reloaded
rho, its top-1 rho, and the warnings alongside this baseline. Undefined rho
must be reported separately from a negative rho. The saved validation receipt
and logs bind observations to the exact collection.

Compare epoch 3 with the pilot first, then inspect epoch 30 and the validation
winner separately. Document the changed length cap, independent groups,
pair counts, number of updates and possible hardware differences. A positive
peak alone can reflect validation selection. A single seed and correlated
candidates cannot establish significance or attribute the change to sample
size alone. If ranks stay poor, check group size concentration, ties, extreme
weights, label variance, rank effects, prompt truncation and prefix alignment
before increasing scale. A correct answer to one question cannot validate a Probe.

The CPU suite compares each reconstructed row and target to Task 04 at zero
tolerance, including a half-precision round trip. It tests out-of-order shards,
transitive grouping, missing and corrupt data, mismatched revisions, label
permutations, and the archive → validation → CPU training → best checkpoint →
three-decoder path with random tiny Qwen weights. See [test_compact.py](test_compact.py)
and [test_workflow.py](test_workflow.py). No pretrained-model, scheduler, or GPU results are
inferred from these tests. Completed results are in the
[results report](../reports/reproduction_results.md).

The local offline suite passed all 96 CPU tests (79 existing and 17 new).
Run it from the repository root with the project environment active.

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false python -B -m unittest discover -s reimplementation -t . -v
```

The selected checkpoint report also lists Spearman for each validation group.
A group with constant predictions or targets has an undefined correlation.
See the [CHTC operator guide](../chtc/README.md) for upload, per-stage submit
commands, recovery, table reuse and the manual review before the full profile.
