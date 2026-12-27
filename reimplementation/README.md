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
