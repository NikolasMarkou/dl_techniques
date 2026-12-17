# Neural HMM: Hidden Markov Models with Neural Transitions and Emissions

![Keras 3](https://img.shields.io/badge/Keras-3.x-red.svg) ![Python 3.11](https://img.shields.io/badge/Python-3.11+-blue.svg) ![TF 2.18](https://img.shields.io/badge/TF-2.18-orange.svg)

A Keras 3 **Neural Hidden Markov Model**: a `K`-state HMM whose initial distribution, transition matrices and emission densities are produced by neural layers, trained by exact maximum likelihood through the forward algorithm, and decoded exactly by Viterbi and forward-backward.

> **Identity, up front.** `NeuralHMM` scores and decodes sequences; it is not a forecaster and does not implement the `time_series` family's `ForecastMixin`, which is why it lives in the `probabilistic` family. Its forward pass returns the HMM's three log-potentials as a dict, `{"log_pi": (B, K), "log_A": (B, T, K, K), "log_emit": (B, T, K)}`; the loss, the likelihood, the most likely state path and the state posteriors are all computed from that dict by one exact inference module. No pretrained weights are distributed: asking `from_variant` / `create_neural_hmm` for pretrained weights raises `NotImplementedError`.

---

## 1. Overview

`NeuralHMM` is a `keras.Model` over right-padded sequences, `{"obs": ..., "mask": ...}`. Four knobs decide what it is:

| Knob | Values | What it changes |
|------|--------|-----------------|
| `mode` | `generative` (default), `discriminative` | unsupervised `log p(x)`, or a linear-chain CRF `log p(y \| x)` trained on state labels |
| `transition` | `static` (default), `input_dependent` | one learned matrix, or per-step matrices driven by the encoder |
| `input_dim` | `None` (default), a positive int | the encoder reads the observations, or an exogenous input `u`, which makes the model `p(x \| u)`, an input-output HMM |
| `emission_context` | `none` (default), `autoregressive` | the generative emission reads only the state, or also the encoder's summary of `x_{<t}` |
| `obs_type` | `gaussian` (default), `poisson`, `categorical` | diagonal Gaussian over `obs_dim` reals, Poisson over `obs_dim` counts, or one symbol in `[0, vocab_size)` |

The sequence encoder (`mlp`, `transformer`, `lstm`, `gru` or `conv`) is built **only when something reads its output**: an autoregressive emission, input-dependent transitions, or the discriminative mode. The default configuration has no encoder at all.

---

## 2. The Problem It Solves

A classical HMM has exact, cheap inference (likelihood, decoding, posteriors in `O(T K^2)`), but its emission and transition distributions are tables or fixed parametric families. A neural sequence model is flexible but gives no discrete latent state and no exact posterior over it. A neural HMM keeps the HMM's exact inference and lets neural layers parametrize the distributions:

```
┌─────────────────────────────────────────────────────────────┐
│  1. Discrete latent states with exact inference: the        │
│     likelihood, the Viterbi path and the posteriors are     │
│     computed exactly, never sampled or approximated.        │
│                                                             │
│  2. Neural parametrization: emissions come from learned     │
│     state embeddings through a feed-forward head (Tran et   │
│     al., 2016), optionally conditioned on the history;      │
│     transitions can depend on the history (Tran et al.) or  │
│     on an exogenous input (Bengio and Frasconi, 1995).      │
│                                                             │
│  3. One model, two regimes: unsupervised (segment and       │
│     cluster sequences) or supervised (a CRF tagger, Lample  │
│     et al., 2016).                                          │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. How It Works: Core Concepts

**Log-potentials.** The model emits three tensors (shapes with batch `B`, time `T`, states `K`):

- `log_pi[b, k]`: log-probability of starting in state `k`;
- `log_A[b, t, i, j]`: log-probability of moving from state `i` at step `t - 1` INTO state `j` at step `t`. Rows are the source, columns the destination, and every row of `exp(log_A)` sums to 1. The `t = 0` slot is never read;
- `log_emit[b, t, k]`: `log p(x_t | z_t = k)` in generative mode (a normalized density), or an unnormalized CRF potential in discriminative mode.

**Forward algorithm** (Rabiner, 1989), in log space:
`alpha_0 = log_pi + log_emit[0]`, `alpha_t[j] = logsumexp_i(alpha_{t-1}[i] + log_A[t, i, j]) + log_emit[t, j]`, `log Z = logsumexp(alpha_last)`. In generative mode `log Z = log p(x)`.

**Padding.** The mask marks a contiguous valid PREFIX (right padding). A padded step contributes no emission and no transition: the recursion freezes. So the log-likelihood of a padded sequence equals that of the truncated sequence, Viterbi paths hold `-1` at padded steps, and posteriors are 0 there. A sequence with no valid step has `log Z = 0`.

**Causality.** In generative mode the encoder is causal and reads the input shifted right by one step, so `h_t` summarizes `x_{<t}` only and `p(x_t | z_t, x_{<t})` stays a proper factorization of `p(x)`. Categorical symbols are shifted after the embedding, so symbol 0 stays a real symbol. A model without the shift once passed every package and trainer test while `sum_x p(x)` reached 1.174, so the shift is checked directly: for every generative preset and every encoder type, with randomized weights, `sum_x p(x) = 1` by exact enumeration over every sequence up to length 6, step `t`'s potentials read `x_{<t}` only, and they do read `x_{t-1}`, so the shift is exactly one step. The last two are checked by perturbation at every step of a 6-step sequence and at steps 6, 9, 11 and 15 of a 16-step one, since the `lstm` and `gru` encoders have an unbounded receptive field; a leak that first appears after step 5 is seen only if it persists to one of those steps (`tests/test_models/test_neural_hmm/test_model.py`, `test_the_generative_model_is_a_normalized_distribution`, `test_the_generative_potentials_read_only_the_past` and `test_the_generative_potentials_read_the_previous_step`).

**Arbitrary sequence length.** Every recursion runs on `keras.ops.while_loop`, so `predict` and `evaluate` work at any sequence length in one process (Keras retraces them with an unknown time axis from the second length on), and the loss differentiates under XLA.

**Long sequences.** Every forward, backward and Viterbi message is shifted to a row maximum of 0 at each step, and the shifts are restored where a total is needed, so float32 keeps its precision however long the sequence is. The loss runs a forward pass that keeps no history; `viterbi` and `posteriors` keep one (L-8).

---

## 4. Architecture Deep Dive

```
Input:  {"obs": (B, T, obs_dim) | (B, T) int,  "mask": (B, T)}
                     │
     padded steps neutralized (floats -> 0, symbols -> -1)
                     │
     ┌───────────────┴───────────────── only when an encoder is built ──┐
     │  categorical: Embedding(vocab_size, hidden_dim)                  │
     │  generative:  shift right one step (step t sees x_{<t})          │
     │  NeuralHMMEncoder: mlp | transformer | lstm | gru | conv         │
     │     causal in generative mode, non-causal in discriminative      │
     └───────────────┬──────────────────────────────────────────────────┘
                     │  h (B, T, hidden_dim)
          ┌──────────┴───────────┐
          ▼                      ▼
   transition                 emission
   StaticTransition           GenerativeEmission: state embedding e_k
   (reads B and T only)         [+ h_t if autoregressive] -> FFN head
   or InputDependentTransition  -> Gaussian / Poisson / categorical log-density
   (static logits + W h_t)    or DiscriminativeEmission: Dense(K)(h_t)
          │                      │
          ▼                      ▼
   log_pi (B, K)              log_emit (B, T, K)
   log_A  (B, T, K, K)
          └──────────┬───────────┘
                     ▼
   inference.py: forward_log_likelihood, path_log_score, viterbi_decode,
                 filtering_beliefs, state_posteriors
```

All three outputs are float32 under both `float32` and `mixed_float16` (float64 under a float64 policy). Under mixed precision the encoder and the emission head run in float16 and the log-space math does not: a float16 Gaussian log-density overflows once `|x - mu| / sd` exceeds about 362, and the forward recursion accumulates.

Topology masks are applied by selection (`keras.ops.where` with a finite sentinel), never by adding `-1e9`, so a forbidden transition has probability exactly 0 under every policy.

---

## 5. Modes (Generative vs Discriminative)

| Mode | `y` passed to `fit` | Loss per valid step | Encoder | Emission |
|------|---------------------|---------------------|---------|----------|
| `generative` | `None` (labels raise `ValueError`) | `-log p(x)` | causal, optional | normalized density `log p(x_t \| z_t)` |
| `discriminative` | `(B, T)` int states; padded values ignored | `log Z - score(y)` = `-log p(y \| x)` | non-causal, always built | `Dense(K)` potentials |

Both are trained by stock `fit()`: the loss is `NeuralHMM.compute_loss`, so `compile(loss=...)` is ignored. The reduction is `sum_b w_b nll_b / sum_b w_b len_b`, where `w` is the optional per-sequence `sample_weight`; a batch of empty sequences has loss 0. `discriminative` refuses `emission_context="autoregressive"`.

---

## 6. Quick Start

```python
import numpy as np
from dl_techniques.models.probabilistic.neural_hmm import create_neural_hmm

rng = np.random.default_rng(0)
obs = rng.normal(size=(8, 20, 2)).astype("float32")
mask = np.ones((8, 20), dtype="float32")
mask[4:, 15:] = 0.0  # the last four sequences have 15 valid steps
inputs = {"obs": obs, "mask": mask}

model = create_neural_hmm("neural-hmm", n_states=3, obs_type="gaussian", obs_dim=2)
model.compile(optimizer="adam")
model.fit(inputs, None, batch_size=4, epochs=1, verbose=0)

path, score = model.viterbi(inputs)    # (8, 20) int32 with -1 at padding, (8,)
log_px = model.log_likelihood(inputs)  # (8,) log p(x)
gamma = model.posteriors(inputs)       # (8, 20, 3); rows sum to 1 at valid steps
```

---

## 7. Component Reference

### `NeuralHMM` (`model.py`)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_states` | `int` | required | Number of hidden states `K`; at least 2 in every configuration (`ValueError` at one state, L-4). |
| `mode` | `str` | `"generative"` | `generative` or `discriminative` (§5). |
| `obs_type` | `str` | `"gaussian"` | `gaussian`, `poisson` or `categorical`. |
| `obs_dim` | `Optional[int]` | `None` | Features of a `gaussian`/`poisson` observation; required for those, must be `None` for `categorical`. |
| `vocab_size` | `Optional[int]` | `None` | Symbols of a `categorical` observation; required for it, must be `None` otherwise. |
| `emission_context` | `str` | `"none"` | `autoregressive` makes the generative emission also read `h_t`. |
| `transition` | `str` | `"static"` | `input_dependent` adds a per-step offset `W h_t` (zero-initialized). |
| `topology` | `str` | `"ergodic"` | `ergodic`, `left_to_right` or `banded`. |
| `band_width` | `int` | `1` | Largest forward skip under `banded`. |
| `self_loop_init` | `float` | `2.0` | Initial diagonal of the transition logits (sticky start). |
| `min_scale` | `float` | `1e-3` | Floor of the Gaussian scale and the Poisson rate. |
| `hidden_dim` | `int` | `64` | Encoder, symbol-embedding and emission-head width. |
| `state_emb_dim` | `int` | `16` | Width of the learned state embeddings. |
| `encoder_type` | `str` | `"lstm"` | `mlp`, `transformer`, `lstm`, `gru` or `conv`; read only when an encoder is built. |
| `num_layers` | `int` | `2` | Encoder blocks or stacked recurrent layers. |
| `num_heads` | `int` | `4` | Attention heads (`transformer`); must divide `hidden_dim`. |
| `intermediate_size` | `int` | `128` | Feed-forward width inside the `mlp`/`transformer` encoder. |
| `max_seq_len` | `int` | `512` | Rows of the `transformer` encoder's learned position table. |
| `kernel_size` | `int` | `3` | Convolution width (`conv`). |
| `ffn_type` | `str` | `"mlp"` | Feed-forward type of the `transformer` encoder's blocks (`create_ffn_layer`); read only when that encoder is built. The emission head is always an `mlp` block. |
| `normalization_type` | `str` | `"layer_norm"` | Normalization inside the encoder (`create_normalization_layer`). |
| `dropout_rate` | `float` | `0.0` | Encoder dropout, `[0, 1)`; active only with `training=True`. |
| `attention_dropout_rate` | `float` | `0.0` | Attention-probability dropout (`transformer`), `[0, 1)`. |
| `input_dim` | `Optional[int]` | `None` | Features of an exogenous input `inputs` `(B, T, input_dim)`, which the encoder reads instead of the observations, without the one-step shift. Generative mode with an encoder only. |
| `allowed_transitions` | `Optional[Sequence]` | `None` | `(K, K)` booleans, rows the source, ANDed with `topology`, for constraints such as BIO. Every state needs an allowed destination. |
| `allowed_starts` | `Optional[Sequence]` | `None` | `(K,)` booleans, ANDed with the start states of `topology`. |
| `allowed_ends` | `Optional[Sequence]` | `None` | `(K,)` booleans: the states a sequence may end in. Adds `log_end` to the outputs. |
| `end_potential` | `bool` | `False` | Learn a logit per end state, a CRF's END tag. Discriminative mode only. Adds `log_end` to the outputs. |
| `transition_parameterization` | `str` | `"softmax"` | How the start distribution and the transition rows are stored: `softmax` (logits) or `square_root` (square-root simplex coordinates `u`, read as `p = u**2 / sum(u**2)`). Both start at the same distributions. `square_root` needs `transition="static"` and is refused with `input_dependent`, so with `context-transition-hmm` and `io-hmm`. |
| `transition_coordinate_radius` | `float` | `2.0` | L2 norm of every row of coordinates under `square_root`, restored after each optimizer step; finite and positive. It is the learning rate of these weights: under Adam, radius `r` at learning rate `lr` behaves as radius 2 at `lr * 2 / r` (up to Adam's epsilon), under SGD as radius 2 at `lr * 4 / r**2`. Read only under `square_root`. |

**An argument the configuration does not read must keep its default.** A non-default value for one raises `ValueError` naming the argument, its value and why it is not read, instead of being silently ignored. The rule lives in one place, `NeuralHMM.unread_arguments(config) -> {name: reason}`, whose encoder half is the table `ARGUMENT_READERS` in `encoders.py`:

| Configuration | Arguments it does not read |
|:---|:---|
| no encoder (`emission_context="none"`, `transition="static"`, `mode="generative"`) | `input_dim`, `encoder_type`, `num_layers`, `num_heads`, `intermediate_size`, `max_seq_len`, `kernel_size`, `ffn_type`, `normalization_type`, `dropout_rate`, `attention_dropout_rate` |
| encoder `lstm` or `gru` | `num_heads`, `intermediate_size`, `max_seq_len`, `ffn_type`, `attention_dropout_rate`, `kernel_size` |
| encoder `mlp` | `num_heads`, `max_seq_len`, `ffn_type`, `attention_dropout_rate`, `kernel_size` |
| encoder `conv` | `num_heads`, `intermediate_size`, `max_seq_len`, `ffn_type`, `attention_dropout_rate` |
| encoder `transformer` | `kernel_size` |
| `topology` other than `banded` | `band_width` |
| `obs_type="categorical"` (generative) | `min_scale` |
| `mode="discriminative"` | `min_scale`, `state_emb_dim`, `input_dim` |
| `transition_parameterization="softmax"` (the default) | `transition_coordinate_radius` |

The same argument at its default is accepted, because `get_config` returns every argument. `from_config` resets a stale non-default value of an unread argument to its default, with a warning, so an archive saved before this rule (the trainer used to pass `max_seq_len` to every model) still loads into the same model. `hidden_dim`, `topology`, `self_loop_init` and the data shape are read by every configuration; `obs_dim`/`vocab_size` and `emission_context` have their own checks. `n_states` below 2 is refused outright (L-4), so no configuration has a one-state transition whose knobs would change nothing.

Methods: `call(inputs, training=None) -> dict`; `compute_loss(x, y, y_pred, sample_weight, training)`; `log_likelihood(inputs, states=None) -> (B,)` (`log p(x)`, or `log p(states | x)` in discriminative mode); `viterbi(inputs) -> (path, score)`; `posteriors(inputs) -> (B, T, K)`; `emission_parameters(inputs) -> dict` (generative only: the per-step, per-state parameters `log_emit` is computed from, `(B, T, K, ...)`: `probs`, or `mean` and `scale`, or `rate`); `compute_output_shape` (valid before `build`); `from_variant(variant, pretrained=False, **kwargs)`; `unread_arguments(config)` (class method, above). Module-level `create_neural_hmm(variant="neural-hmm", pretrained=False, **kwargs)` delegates to `from_variant`.

### `NeuralHMMEncoder` (`encoders.py`)

`(B, T, F) -> (B, T, hidden_dim)`, with a `(B, T)` mask. Padded inputs are replaced by zeros before anything reads them, and the output passes through a final `create_normalization_layer`. Paths: `mlp` (residual FFN blocks, per step), `transformer` (learned positions + pre-norm `TransformerLayer`s, causal through `create_causal_attend_mask`), `lstm`/`gru` (stock Keras layers, `Bidirectional(merge_mode="sum")` when non-causal), `conv` (`Conv1D` with `causal` or `same` padding, padded steps re-zeroed before every convolution).

### Transitions (`transitions.py`)

`StaticTransition(n_states, topology="ergodic", band_width=1, self_loop_init=2.0, allowed_transitions=None, allowed_starts=None, allowed_ends=None, end_potential=False, parameterization="softmax", coordinate_radius=2.0)` returns `(log_pi (B, K), log_A (B, T, K, K))` broadcast from one learned matrix (plus `log_end (B, K)` with `allowed_ends` or `end_potential`). Under `parameterization="square_root"` its two weights are named `pi_coordinates` and `transition_coordinates` and hold square-root simplex coordinates instead of logits; a forbidden entry is a coordinate of exactly 0. `end_logits` are logits in both modes. A weights file saved under one parameterization is refused by a model of the other. `InputDependentTransition` (same arguments, `softmax` only) adds a zero-initialized, bias-free `Dense(K * K)` of a `(B, T, H)` context. `topology_masks(n_states, topology, band_width)` returns the allowed start states and transitions.

### Emissions (`emissions.py`)

`GenerativeEmission(n_states, obs_type, obs_dim=None, vocab_size=None, state_emb_dim=16, hidden_dim=64, context_dim=0, min_scale=1e-3)`: a fixed `create_ffn_layer("mlp")` head (`hidden_dim` wide) maps each state embedding, with `h_t` appended when `context_dim > 0`, to the distribution's parameters. Gaussian (`sd = softplus(raw) + min_scale`), Poisson (`rate = softplus(raw) + min_scale`, including `-log x!`) or categorical (`log_softmax`; any symbol outside `[0, V)`, `-1` padding included, scores 0 in every state, an uninformative step; `NeuralHMM` makes one at a valid step loud by a penalty outside the forward pass, §13). `DiscriminativeEmission(n_states)`: one `Dense(K)`.

### Inference functions (`inference.py`)

All take `log_pi (B, K)`, `log_A (B, T, K, K)`, `log_emit (B, T, K)` and `mask (B, T)`, and compute in float32 (float64 for float64 input):

| Function | Returns |
|----------|---------|
| `forward_log_likelihood(log_pi, log_A, log_emit, mask)` | `(B,)` `log Z` |
| `path_log_score(log_pi, log_A, log_emit, states, mask)` | `(B,)` score of a given path; padded state values are ignored, and a state outside `[0, K)` at a valid step adds `-1e9` (float32) per step |
| `viterbi_decode(log_pi, log_A, log_emit, mask)` | `(path (B, T) int32, score (B,))`, `-1` at padding |
| `filtering_beliefs(log_pi, log_A, log_emit, mask)` | `(B, T, K)` `p(z_t \| x_0..x_t)`; rows sum to 1 at every step, a padded step holds the last valid belief, a sequence with no valid step holds the normalized start distribution |
| `state_posteriors(log_pi, log_A, log_emit, mask)` | `(B, T, K)` `p(z_t \| x)` over the whole sequence, 0 at padding |

`filtering_beliefs` reads no observation after step `t` and `state_posteriors` reads them all; the two agree at a sequence's last valid step when no `log_end` is given. Both are differentiable. Padded rows of `filtering_beliefs` are not zero, so apply the mask before averaging beliefs over steps.

The package `__init__.py` exports `NeuralHMM` and `create_neural_hmm`. The `probabilistic` family package re-exports nothing, so import from the leaf: `from dl_techniques.models.probabilistic.neural_hmm import NeuralHMM, create_neural_hmm`.

---

### Diagnostics (`diagnostics.py`)

| Function | Returns |
|----------|---------|
| `decode(model, inputs, batch_size=32)` | `(path (N, T), score (N,))` of a whole split, in compiled batches |
| `score(model, inputs, states=None, batch_size=32)` | `(N,)` log-likelihood of a whole split, in compiled batches |
| `state_diagnostics(model, inputs, batch_size=32, seed=0)` | `occupancy`, `occupancy_entropy`, `mean_posterior_entropy`, and `state_shuffled_gap` (`None` in discriminative mode). A gap near 0 means the states carry no information |
| `validate_inputs(model, inputs, states=None)` | raises `ValueError` naming a non-prefix mask, a bad symbol or label, a negative count, or a non-finite value at a valid step |

`decode` over 64 sequences of 800 steps at `batch_size=16`, on the CPU, took 2.13 s including its trace; the same batches through the eager `viterbi` took 26.41 s. Each call traces once, so pass a whole split rather than one batch at a time.

### Initialization (`initialization.py`)

`initialize_emissions_from_kmeans(model, inputs, seed=0)`: fits the last layer of the emission head in closed form so that each state starts at a k-means cluster with its spread. Generative Gaussian models with `emission_context="none"` only; any other is refused. Call it before `fit`, on the training split.

## 8. Configuration & Presets

`NeuralHMM.MODEL_VARIANTS` holds the structural choices only; `n_states` and the observation shape (`obs_type` with `obs_dim` or `vocab_size`) come from the caller, and any argument overrides the preset. Every component a preset builds is read by the forward pass, so every built weight receives a gradient.

| variant | mode | transition | emission | encoder | source |
|:---|:---|:---|:---|:---|:---|
| `neural-hmm` | generative | static, ergodic | state embedding -> FFN head | none | Tran et al., 2016 |
| `autoregressive-neural-hmm` | generative | static, ergodic | head also reads `h_t` from `x_{<t}` | causal `lstm` | this package's extension of Tran et al., 2016, whose context drives transitions |
| `context-transition-hmm` | generative | input-dependent, ergodic | state embedding -> FFN head | causal `conv` over `x_{<t}` | Tran et al., 2016, section 6 (the paper's encoder is an LSTM, `encoder_type="lstm"`) |
| `io-hmm` | generative, `p(x \| u)` | input-dependent, ergodic | state embedding -> FFN head | causal `conv` over `u_{<=t}`; needs `input_dim` | Bengio and Frasconi, 1995 |
| `left-to-right-segmenter` | generative | static, `banded` (`band_width=1`) | head also reads `h_t` | causal `transformer` | Rabiner, 1989 (left-to-right models) |
| `neural-crf-tagger` | discriminative | static, ergodic | `Dense(K)` potentials from `h` | non-causal `transformer` | Lample et al., 2016 |

`neural-crf-tagger` uses a non-causal transformer; the reference encoder is a BiLSTM, which `encoder_type="lstm"` gives in discriminative mode.

---

## 9. Comprehensive Usage Examples

### Example 1 — A CRF tagger trained on state labels

```python
states = rng.integers(0, 3, size=(8, 20)).astype("int32")

tagger = create_neural_hmm(
    "neural-crf-tagger", n_states=3, obs_type="gaussian", obs_dim=2,
    hidden_dim=16, num_heads=2, intermediate_size=32, num_layers=1,
)
tagger.compile(optimizer="adam")
tagger.fit(inputs, states, batch_size=4, epochs=1, verbose=0)
log_p_y = tagger.log_likelihood(inputs, states)  # (8,) log p(y | x)
tagged, _ = tagger.viterbi(inputs)               # (8, 20)
```

### Example 2 — Categorical symbols with input-dependent transitions

```python
symbols = rng.integers(0, 6, size=(8, 20)).astype("int32")
symbols[mask == 0] = -1  # padding may hold anything; -1 is conventional

context = create_neural_hmm(
    "context-transition-hmm", n_states=3, obs_type="categorical", vocab_size=6,
    hidden_dim=16, num_layers=1,
)
context.compile(optimizer="adam")
context.fit({"obs": symbols, "mask": mask}, None, batch_size=4, epochs=1, verbose=0)
per_step_nll = -context.log_likelihood({"obs": symbols, "mask": mask}) / mask.sum(axis=1)

# An input-output HMM: p(x | u), with transitions driven by an exogenous input.
covariates = rng.normal(size=(8, 20, 3)).astype("float32")
io_hmm = create_neural_hmm(
    "io-hmm", n_states=3, obs_type="categorical", vocab_size=6, input_dim=3,
    hidden_dim=16, num_layers=1,
)
io_hmm.compile(optimizer="adam")
io_hmm.fit({"obs": symbols, "inputs": covariates, "mask": mask}, None, batch_size=4, epochs=1, verbose=0)
```

### Example 3 — A left-to-right segmenter on Poisson counts

```python
counts = rng.poisson(3.0, size=(8, 20, 2)).astype("float32")

segmenter = create_neural_hmm(
    "left-to-right-segmenter", n_states=4, obs_type="poisson", obs_dim=2,
    hidden_dim=16, num_heads=2, intermediate_size=32, num_layers=1, max_seq_len=64,
)
segments, _ = segmenter.viterbi({"obs": counts, "mask": mask})  # never decreases along valid steps
```

### Example 4 — Per-sequence weights, and the inference module directly

```python
from dl_techniques.models.probabilistic.neural_hmm import inference

weights = np.array([1, 1, 1, 1, 2, 2, 2, 2], dtype="float32")
model.fit(inputs, None, sample_weight=weights, batch_size=4, epochs=1, verbose=0)

out = model(inputs, training=False)
log_z = inference.forward_log_likelihood(out["log_pi"], out["log_A"], out["log_emit"], mask)
```

---

## 10. Training & Best Practices

The trainer lives in [`src/train/neural_hmm/`](../../../../train/neural_hmm/): it samples sequences from a known ground-truth HMM, trains with stock `fit()`, and scores the learned model against the true model. Run it with `MPLBACKEND=Agg .venv/bin/python -m train.neural_hmm.train_neural_hmm --help` for its flags; measured results are recorded in that directory's README, not here.

- **Standardize Gaussian data, or start from k-means.** The default start puts every mean near 0 and every scale near 1. On `5x + 100` data, `neural-hmm` reached 0.42 matched accuracy at K=4 after 60 epochs against Baum-Welch's 0.99; `initialize_emissions_from_kmeans` or standardizing reaches 0.99 ([comparison](../../../../train/neural_hmm/README.md)).
- **Check the states, not only the likelihood.** `state_diagnostics` reads what the likelihood cannot (L-10).
- **Pad on the right.** The mask must be a contiguous valid prefix; interior gaps are not supported and are not checked (§13).
- **Label switching.** Unsupervised states are identifiable only up to a permutation. Compare decoded paths with ground truth after matching states (Hungarian matching on the confusion matrix).
- **Sticky starts.** `self_loop_init` (default `2.0`) makes states sticky at initialization, which keeps early decoding from flickering. Lower it for data whose states switch often.
- **`min_scale`.** The Gaussian scale and Poisson rate never drop below it. A tiny floor lets a state collapse onto a single point (a likelihood spike); raise it if the loss diverges toward minus infinity on real-valued data.
- **XLA.** On a GPU, Keras compiles with XLA by default, except for a model holding an `lstm`/`gru` encoder: Keras' cuDNN recurrent layers report `supports_jit=False`, and an explicit `jit_compile=True` warns ("Model doesn't support `jit_compile=True`") and trains without XLA. Assert `model.jit_compile` after `compile` when the regime matters.

---

## 11. Serialization & Deployment

```python
import os
import tempfile

import keras

with tempfile.TemporaryDirectory() as directory:
    archive = os.path.join(directory, "neural_hmm.keras")
    model.save(archive)
    restored = keras.models.load_model(archive)  # no custom_objects
    assert np.array_equal(
        keras.ops.convert_to_numpy(restored.log_likelihood(inputs)),
        keras.ops.convert_to_numpy(model.log_likelihood(inputs)),
    )
```

Every class registers through `register_dl_technique` under `dl_techniques.models.neural_hmm.<module>`: `model>NeuralHMM`, `encoders>NeuralHMMEncoder`, `transitions>StaticTransition`, `transitions>InputDependentTransition`, `emissions>GenerativeEmission`, `emissions>DiscriminativeEmission`. `NeuralHMM.build` takes the dict of input shapes and builds every sublayer, so `load_model` restores every weight before the first call. `get_config` returns every constructor argument.

---

## 12. Interpretability

The HMM's parameters are readable directly from the forward pass. With static transitions every time step carries the same matrix:

```python
out = model(inputs, training=False)
initial = np.exp(keras.ops.convert_to_numpy(out["log_pi"])[0])        # (K,) start distribution
transition = np.exp(keras.ops.convert_to_numpy(out["log_A"])[0, 1])   # (K, K), rows sum to 1
dwell = 1.0 / (1.0 - np.diag(transition))                              # expected steps per visit
```

- `viterbi(inputs)` gives the single most likely state path (a segmentation of each sequence).
- `posteriors(inputs)` gives `p(z_t = k | x)` per step: the decoder's confidence, and soft boundaries between segments.
- With `transition="input_dependent"`, `log_A[:, t]` varies per step: plotting `exp(log_A[b, t, i, i])` over `t` shows where the model expects to leave state `i`.
- With `emission_context="none"`, the emission parameters of state `k` are a fixed function of its embedding, so the per-state Gaussian means or symbol distributions can be read off by evaluating `log_emit` on a grid of observations.

---

## 13. Limitations, Troubleshooting & FAQs

### Limitations

- **L-1. Right padding only.** A padded step freezes the recursion; a mask with a hole in the middle is treated as a different sequence. This is documented, not checked: XLA drops runtime assertions.
- **L-2. `max_seq_len` bounds the `transformer` encoder.** Its learned position table has `max_seq_len` rows. A statically known `T > max_seq_len` is refused at build time; a longer dynamic `T` fails inside the table slice. The other encoder types have no length limit.
- **L-3. Two cuDNN traps are worked around in the recurrent encoders** (Keras 3.8, visible on a GPU only). (a) `LSTM/GRU(dropout=...)` applies its input-dropout mask on the cuDNN path whatever `training` is, so the encoder never passes `dropout=` to them and runs a separate `Dropout` (one mask per sequence) before each recurrent layer. (b) cuDNN refuses a mask row with no valid step in graph mode (`fit`, `predict`, `tf.function`), so an all-padding row gets step 0 marked valid; that step reads zeroed input and every output of the row is padding.
- **L-4. Constant parameters under constrained topologies, and no one-state model.** Under `banded` or `left_to_right` the chain starts in state 0, so the initial-state logits are constant and never train. With `n_states=1`, `log_pi` and `log_A` are identically 0 whatever `pi_logits` and `transition_logits` hold (or, under `transition_parameterization="square_root"`, whatever `pi_coordinates` and `transition_coordinates` hold), in every configuration: those weights are constants that never train, and the model would be a density model with a constant transition, not an HMM. The constructor therefore refuses `n_states < 2` with `ValueError` for every configuration (measured before the refusal: `transition_logits` gets an exactly-zero gradient at one state, `test_at_one_state_the_transition_is_constant`).
- **L-5. `context-transition-hmm` and `io-hmm` start at the static solution.** Its context projection is zero-initialized, so the encoder receives its first nonzero gradient on the second optimizer step.
- **L-6. Mixed precision rounds the inputs.** Keras casts a model's float inputs to the compute dtype, so under `mixed_float16` the observations are float16 before the float32 density math; values above 65504 overflow.
- **L-7. The key part of a fused attention bias does not train.** The `transformer` encoder's attention projects `qkv` with one biased `Dense`; the key bias adds a per-query constant that the softmax removes, so that part receives no gradient, while the fused variable as a whole does.
- **L-8. Cost grows faster than `T` without XLA.** One loss-and-gradient step of the forward pass, measured on the CPU (`B = 8`, `K = 8`): 202, 274 and 656 us per time step at `T` = 1000, 4000 and 16000 in a plain `tf.function`, and a flat 6 to 9 us per time step with `jit_compile=True`. An `lstm`/`gru` encoder cannot use XLA (§10). Replacing the per-step slices with `keras.ops.take` did not help. `viterbi` and `posteriors` also rewrite a `(B, T, K)` history at each step, about 5 s for 8000 steps of that write alone at `B = 8`, `K = 8`, also on the CPU. Neither has been measured on a GPU.
- **L-9. A generative hard end is a joint, not a conditional.** With `allowed_ends` in generative mode, `log_likelihood` is `log p(x, z_last in ends)`, which sums to `p(z_last in ends)` over `x`, not to 1. Compare such a model's NLL only with another model under the same constraint. A gold path that breaks a constraint scores about `-1e9` per broken move, which is loud on purpose.
- **L-10. Autoregressive emissions can weaken the states.** When history predicts `x_t` strongly, `autoregressive-neural-hmm` reached an NLL gap of 0.026 with matched accuracy 0.606, below the 0.663 of a plain HMM with a gap of 1.60, and against a true model's 0.780 (three seeds). It carried about half the true model's state information (shuffled gap 0.070 against 0.133). The likelihood does not show this; `state_diagnostics` does, read against what the data allows. Nothing warns at runtime.

### Troubleshooting / FAQs

**Q. `ValueError: mode='generative' is trained without labels`.** Pass `y=None` to `fit` in generative mode; labels are for `mode="discriminative"`.

**Q. `ValueError: These arguments would be ignored by this configuration`.** An argument was set to a non-default value that nothing in the chosen configuration reads, e.g. `num_heads` with an `lstm` encoder, or any encoder argument for `neural-hmm`, which builds no encoder (§7 lists every case). Drop it, or choose the configuration that reads it (`encoder_type="transformer"`, a preset with an encoder, `topology="banded"`).

**Q. `compile(loss=...)` seems to have no effect.** It has none: the objective is `compute_loss` (§5).

**Q. Padded steps hold NaN.** That is allowed: padded content is replaced before any layer reads it, so neither the loss nor the gradients change.

**Q. The log-likelihood is near `-1e9` and the loss is enormous.** An input is out of range at a VALID step: a categorical symbol outside `[0, vocab_size)`, or in discriminative mode a gold label outside `[0, n_states)`. Each such step adds `mask_sentinel` (`-1e9` in float32 and float64) to the sequence's log-likelihood instead of passing silently. It is a value, not an assertion, because XLA drops in-graph assertions; the gradients stay finite, and the count is exact (`k` such steps add `k` sentinels, `test_the_out_of_range_penalty_counts_the_bad_steps`). Once it fires, the training loss is dominated by it: it can stay flat to float32 precision across epochs while the in-range likelihood still trains, so the loss curve cannot show progress until the data is fixed. The symbol's penalty is added to the finished log-likelihood, never to `log_emit`: inside the potentials, one `-1e9` step absorbs every float32 forward/backward value of its row. Padded steps may hold any value.

**Q. What do `viterbi` and `posteriors` do with an out-of-range symbol?** They do not flag it. In generative mode decoding treats that step's emission as uninformative (0 in every state). In both modes every encoder reads token 0 in the symbol's place, so in a preset with an encoder the context of the later steps sees token 0 there (of every step in the discriminative mode, whose encoder is non-causal, and whose potentials at that step are those of token 0). The posteriors still sum to 1 at every valid step, and the posteriors, the Viterbi path and its score are exact for that sequence: the step's emission uninformative (generative) and token 0 in the encoder's input. In `neural-hmm`, which has no encoder, that is the sequence with the step missing. `log_likelihood` carries the sentinel for such inputs; call it to detect them (`tests/test_models/test_neural_hmm/test_model.py::test_an_out_of_range_symbol_leaves_viterbi_and_posteriors_exact`).

**Q. A warning about a softmax over an axis of size 1.** A `transformer` encoder called on a sequence of length 1 attends over one key; Keras warns, and the result (weight 1) is correct.

**Q. My decoded states do not match the true labels.** In generative mode the state indices are arbitrary; match them first (§10).

**Q. `model.jit_compile` is `False` on a GPU with `lstm`/`gru`.** Keras disables XLA for cuDNN recurrent layers (§10); the `conv`, `mlp` and `transformer` encoders compile (`tests/test_models/test_neural_hmm/test_model.py::test_jit_compile_true_trains_per_encoder_type`). No speed comparison between the two regimes has been measured.

---

## 14. References

- Tran, K., Bisk, Y., Vaswani, A., Marcu, D. and Knight, K. (2016) — *Unsupervised Neural Hidden Markov Models*. Proceedings of the Workshop on Structured Prediction for NLP. arXiv:1609.09007.
- Bengio, Y. and Frasconi, P. (1995) — *An Input Output HMM Architecture*. Advances in Neural Information Processing Systems 7, pp. 427-434.
- Rabiner, L. R. (1989) — *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition*. Proceedings of the IEEE 77(2), pp. 257-286.
- Lample, G., Ballesteros, M., Subramanian, S., Kawakami, K. and Dyer, C. (2016) — *Neural Architectures for Named Entity Recognition*. NAACL-HLT. arXiv:1603.01360.

**Related code**

- Model: `dl_techniques/models/probabilistic/neural_hmm/model.py`
- Layers: `encoders.py`, `transitions.py`, `emissions.py`; inference: `inference.py`
- Trainer: `train/neural_hmm/`
- Tests: `tests/test_models/test_neural_hmm/`; this README's code blocks run in `tests/test_models/test_readme_examples.py`
