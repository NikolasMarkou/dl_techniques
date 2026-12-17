# Neural Turing Machine: A Recurrent Controller with Differentiable External Memory

![Keras 3](https://img.shields.io/badge/Keras-3.x-red.svg) ![Python 3.11](https://img.shields.io/badge/Python-3.11+-blue.svg) ![TF 2.18](https://img.shields.io/badge/TF-2.18-orange.svg)

A Keras 3 **Neural Turing Machine** (Graves, Wayne and Danihelka, 2014): a small controller network that reads from and writes to an `N x M` memory matrix through differentiable heads, addressed by content (cosine similarity to a key) and by location (a circular shift of the previous position), and trained end to end by ordinary backpropagation.

> **Identity, up front.** `NTMModel` is a sequence model: `(B, T, input_dim)` in, `(B, T, output_dim)` or `(B, output_dim)` out. The memory matrix and the head positions are internal recurrent state: they are created fresh on every call, never carried between calls and never returned by the model (`return_state=False` is fixed, §14 L-3). The output projection is linear, so the outputs are logits. This is the 2014 NTM, not a DNC: there is no usage tracking, no allocation and no temporal linking. No pretrained weights are distributed, and `pretrained` is not an argument: passing it raises `ValueError: Unrecognized keyword arguments passed to NTMModel`.

---

## 1. Overview

The package holds two `keras.Model`s and one factory, all thin wrappers around the layers in [`dl_techniques.layers.memory`](../../../layers/memory/):

| Name | Kind | Module | Purpose |
|------|------|--------|---------|
| `NTMModel` | `keras.Model` | `model.py` | Sequence-to-sequence or sequence-to-vector NTM with `tiny` / `base` / `large` presets |
| `create_ntm_variant` | factory function | `model.py` | One-call construction of an `NTMModel` preset |
| `NTMMultiTask` | `keras.Model` | `model_multitask.py` | One NTM shared across several tasks, conditioned by a one-hot task vector |

These knobs decide what an `NTMModel` is. The first six are `NTMConfig` fields, the last two are model arguments:

| Knob | Values | What it changes |
|------|--------|-----------------|
| `controller_type` | `lstm` (default), `gru`, `feedforward` | the controller core: `LSTMCell`, `GRUCell`, or one `Dense(relu)` with no recurrent state |
| `addressing_mode` | `HYBRID` (default), `CONTENT` | content, interpolation, shift and sharpening, or content lookup alone (§6) |
| `memory_size`, `memory_dim` | positive ints | `N` slots of width `M` |
| `num_read_heads`, `num_write_heads` | positive ints | parallel heads; each read head adds `M` to the cell's output width |
| `shift_range` | positive odd int (default `3`) | the relative moves a head can make per step; `3` means offsets -1, 0, +1 |
| `use_memory_init` | `True` (default), `False` | the starting memory is a learned weight, or a fixed seeded draw |
| `return_sequences` | `True` (default), `False` | one output per timestep, or the last timestep only |
| `use_projection` | `True` (default), `False` | a `Dense(output_dim)` on top, or the raw cell output |

---

## 2. The Problem It Solves

A recurrent network stores everything it remembers in one hidden vector, so memory and computation share the same resource, and an LSTM that needs more memory pays for it with a parameter count that grows with the square of the hidden width. Attention removes the bottleneck by keeping the whole history, at a cost that grows with the history. The NTM takes a third route: a fixed-size memory the network learns to operate.

```
┌─────────────────────────────────────────────────────────────┐
│  1. Capacity is decoupled from computation: memory grows    │
│     by adding slots, not controller width. With             │
│     `use_memory_init=False` a larger memory adds no         │
│     weights at all; with the default it adds only the       │
│     learned initial memory (N * M values).                  │
│                                                             │
│  2. Two ways to find a slot: by content ("the slot that     │
│     looks like this key") and by location ("one slot to     │
│     the right of where I was"). Content gives lookup;       │
│     location gives iteration over data the network has      │
│     never seen.                                             │
│                                                             │
│  3. Differentiable end to end: every read and write is a    │
│     weighted sum over all slots, so stock `fit()` with an   │
│     ordinary loss trains the controller and the heads.      │
│                                                             │
│  4. Persistent storage: a slot written at step 3 is still   │
│     there at step 300 unless a write head erases it.        │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. Use Cases

An NTM earns its place when the task is a **procedure over stored items** (write, find, step, read back) and the test inputs may be longer than the training inputs. It is a poor default for anything else.

| Use case | Why an NTM fits | Configuration here | Starting point in this repo |
|:---|:---|:---|:---|
| **Algorithmic transduction that must extrapolate in length**: copy, repeat copy, reversal, format or protocol conversion | Head movement is learned as a relative step, so the same program runs on a longer input | `HYBRID`, `lstm`, `memory_size` at least the longest sequence (§14 L-5) | `train.ntm.train_ntm` (copy task) |
| **Associative recall**: given one item of a stored list, return the item that follows it | Content lookup finds the item, a `+1` shift moves to its successor | `HYBRID`: the step to the successor is a shift, which `CONTENT` does not have | `AssociativeRecallGenerator` |
| **Priority access and sorting** | Writes are placed by a key, reads walk the memory in order | `HYBRID` | `PriorityAccessGenerator`, `AlgorithmicTaskGenerator("insertion_sort")` |
| **Sequence statistics that need a table**: dynamic N-grams, counts per context | Memory acts as a table keyed by the recent context | `HYBRID` | `DynamicNGramGenerator` |
| **Keyed state tracking over a stream**: last value per key, slot filling | Per-step cost depends on `N`, not on how long the stream has run | `CONTENT` is enough when no ordering is needed | `NTMModel` with `return_sequences=True` |
| **Online few-shot classification**: the label of an example arrives one step later | A write binds example to label immediately, with no gradient step (Santoro et al., 2016) | `CONTENT`, `return_sequences=True` | `create_mann` in `layers.memory`, which builds a standard NTM: the least-recently-used write of that paper is not implemented |
| **One model, several algorithms** | A broadcast task vector lets one controller switch memory discipline | `NTMMultiTask` | `train.ntm.train_multitask` (six tasks) |
| **Research and teaching** | Head weightings are a readable trace of the learned program (§13); a baseline before DNC-style models | `tiny` | `tests/test_train/test_ntm/test_ntm_learnability.py` |

The first four rows are the task families of the original paper: copy, repeat copy, associative recall, priority sort and dynamic N-grams.

**External evidence on length extrapolation.** Faria and Candido Junior (2026) trained a stabilized standard NTM on input lengths 1 to 40 and tested on 41 to 120 across six algorithmic tasks. The best NTM run reached exact-match accuracy 1.00 on all six, against 0.65 for the best Transformer and at most 0.14 for an LSTM. Only 35% of the NTM runs were perfect. Those numbers come from their implementation, not from this one.

**When not to use it.**

- General language modelling or anything a Transformer already fits in its context window: attention is a content-addressed read with far better training behaviour.
- Lookup over a large static corpus: a retrieval index is cheaper and editable.
- Very large memories: every head touches every slot at every step (§14 L-4).
- A training run that must converge on the first try: convergence is seed-dependent (§11).

---

## 4. How It Works: Core Concepts

**State.** Per sequence, the cell carries (batch `B`, slots `N`, slot width `M`):

- the controller state: two `(B, controller_dim)` tensors for `lstm`, one for `gru`, none for `feedforward`;
- the memory `(B, N, M)`;
- one read vector `(B, M)` per read head;
- one weighting `(B, N)` per read head and per write head: where each head is looking.

**One timestep**, in this order:

1. The controller reads `x_t` concatenated with the read vectors of step `t - 1` and emits `controller_dim` features.
2. Every write head computes its weighting `w`, an erase vector `e` (sigmoid) and an add vector `a` (tanh), then updates the memory: `M <- M * (1 - w e^T) + w a^T`. Write heads run one after another, each on the memory the previous one left.
3. Every read head computes its weighting on the memory **after** the writes and reads `r = w^T M`. A read in the same timestep therefore sees what was just written.
4. The cell outputs `controller_output ‖ r`, of width `controller_dim + num_read_heads * M`.

**Addressing** turns the controller output into a weighting over slots, in up to four stages (Graves et al., 2014, section 3.3):

- *Content.* `w_c = softmax(beta * cos(key, M_i))`, with the key strength `beta = softplus(.)`, so it is never negative.
- *Interpolation.* `w_g = g * w_c + (1 - g) * w_prev`, with the gate `g = sigmoid(.)`. A gate of 0 ignores content and keeps the previous position.
- *Circular shift.* `w_s(i) = sum_j w_g(j) * s(i - j mod N)`, with `s = softmax(.)` over `shift_range` offsets centred on 0. With all shift mass on `+1`, a weighting concentrated on slot 0 moves to slot 1. Slots wrap around: slot `N - 1` shifts into slot 0.
- *Sharpening.* `w = (w_s + epsilon)^gamma / (sum + epsilon)`, with `gamma = 1 + softplus(.)`, so it is at least 1. It undoes the blur a soft shift introduces.

`AddressingMode.CONTENT` stops after the first stage. `AddressingMode.HYBRID` runs all four.

**Initial state.** The controller state and the read vectors start at zero. Every head starts on the **uniform** weighting `1 / N`. The memory starts from a learned weight `initial_memory` of shape `(1, N, M)`, initialized `RandomNormal(stddev=1e-3)` and broadcast over the batch, or, with `use_memory_init=False`, from a normal draw of the same scale under the fixed seed `memory_init_seed`.

**Arbitrary sequence length.** The cell is unrolled by `keras.layers.RNN`, and no weight depends on `T`. A model built with `input_shape=(None, input_dim)` runs at any length, including lengths longer than those it was trained on.

**Determinism.** No layer in the stack is stochastic: there is no dropout and no sampling, so `training=True` and `training=False` return identical outputs (`tests/test_models/test_ntm/test_oracle_adoption.py::TestNTMGradientFlow::test_no_layer_is_stochastic`). With `use_memory_init=False` the initial draw is seeded, so two `predict` calls on one model agree (`test_determinism_and_training_flag.py::TestTheRandomInitialMemoryIsDeterministic`).

---

## 5. Architecture Deep Dive

```
Input:  (B, T, input_dim)
                     │
   ┌─────────────────┴────────── ntm_rnn: keras.layers.RNN(NTMCell) ───┐
   │  per timestep t:                                                  │
   │                                                                   │
   │    x_t ‖ r_{t-1}                                                  │
   │         │                                                         │
   │         ▼                                                         │
   │    controller: LSTMCell | GRUCell | Dense(relu)                   │
   │         │  (B, controller_dim)                                    │
   │         ├──────────────────────────────┐                          │
   │         ▼                              ▼                          │
   │    write heads (first)            read heads (second)             │
   │      key, beta                      key, beta                     │
   │      [gate, shift, gamma]           [gate, shift, gamma]          │
   │      erase (sigmoid), add (tanh)                                  │
   │         │ w                            │ w                        │
   │         ▼                              ▼                          │
   │    M <- M * (1 - w e^T) + w a^T ──► r_t = w^T M   (B, M) per head │
   │                                        │                          │
   │    cell output = controller_output ‖ r_t                          │
   │      (B, controller_dim + num_read_heads * M)                     │
   └─────────────────┬─────────────────────────────────────────────────┘
                     │  (B, T, cell width)   or (B, cell width)
                     ▼     when return_sequences=False
   output_projection: Dense(output_dim), linear
     (omitted when use_projection=False)
                     │
                     ▼
Output: (B, T, output_dim) | (B, output_dim)
```

`[gate, shift, gamma]` exist only under `HYBRID`. Every head parameter is one `Dense` of the controller output, so each head costs `controller_dim` times its parameter count plus biases.

`NTMMultiTask` adds one step in front. The one-hot task vector `(B, num_tasks)` is broadcast over time and concatenated onto every timestep, so the inner NTM sees `(B, T, feature_dim + num_tasks)`. Broadcasting, instead of prepending a task token, keeps the task identity out of the controller's recurrent state. The weights are shared across tasks, which is multitask learning in the sense of Caruana (1997).

```
Inputs: [sequence (B, T, feature_dim), task_one_hot (B, num_tasks)]
        │
broadcast task_one_hot over time        -> (B, T, num_tasks)
        │
concatenate                             -> (B, T, feature_dim + num_tasks)
        │
core_ntm: NeuralTuringMachine           -> (B, T, output_dim)
```

---

## 6. Modes (Hybrid vs Content Addressing)

| `addressing_mode` | Stages run | Head projections built | Behaviour |
|-------------------|------------|------------------------|-----------|
| `HYBRID` (default) | content, interpolation, shift, sharpening | `key`, `beta`, `gate`, `shift`, `gamma` | Lookup by key and relative movement from the previous position: the original NTM. |
| `CONTENT` | content only | `key`, `beta` | Lookup by key only. The previous weighting is never read, so a head cannot step to "the next slot". |

A `CONTENT` head never creates the `gate`, `shift` and `gamma` layers, so it has strictly fewer weights. Write heads build `erase` and `add` in both modes.

The controller is the second axis. Measured on the `tiny` preset with `input_dim=8` and `output_dim=8`:

| `controller_type` | Core | State tensors per sequence | Parameters, `HYBRID` | Parameters, `CONTENT` |
|-------------------|------|----------------------------|----------------------|-----------------------|
| `lstm` (default) | `keras.layers.LSTMCell` | 6 | 28,884 | 28,234 |
| `gru` | `keras.layers.GRUCell` | 5 | 23,380 | 22,730 |
| `feedforward` | one `Dense(relu)` | 4 | 7,700 | 7,050 |

A `feedforward` controller has no memory of its own: everything it knows about the past arrives through the read vectors of the previous step.

---

## 7. Quick Start

```python
import keras
import numpy as np

from dl_techniques.models.neural_computer.ntm import create_ntm_variant


def copy_task(n, length, bits=8, seed=0):
    """A payload, one delimiter step, then `length` blank steps where the payload is due."""
    rng = np.random.default_rng(seed)
    steps = 2 * length + 1
    payload = rng.integers(0, 2, size=(n, length, bits)).astype("float32")
    x = np.zeros((n, steps, bits + 1), dtype="float32")
    x[:, :length, :bits] = payload
    x[:, length, bits] = 1.0             # the delimiter has its own channel
    y = np.zeros((n, steps, bits), dtype="float32")
    y[:, length + 1:, :] = payload
    w = np.zeros((n, steps), dtype="float32")
    w[:, length + 1:] = 1.0              # supervise the recall phase only
    return x, y, w


x, y, w = copy_task(n=16, length=5)      # (16, 11, 9), (16, 11, 8), (16, 11)

model = create_ntm_variant("tiny", input_shape=(None, 9), output_dim=8)
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0),
    loss=keras.losses.BinaryCrossentropy(from_logits=True),  # the outputs are logits
)
model.fit(x, y, sample_weight=w, batch_size=8, epochs=1, verbose=0)

logits = model.predict(x, verbose=0)     # (16, 11, 8)
```

One epoch on sixteen sequences does not learn the task. §11 points at the trainer that does.

---

## 8. Component Reference

### `NTMModel` (`model.py`)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `input_shape` | `Tuple[Optional[int], int]` | required | `(seq_len, input_dim)` without the batch axis; `seq_len` may be `None`. Stored for serialization: the layers are built from the shape passed to `build`. |
| `output_dim` | `int` | required | Width of the output. Read only when `use_projection=True`. |
| `config` | `NTMConfig` or `dict` | required | The NTM hyperparameters, live or as the dict `NTMConfig.to_dict()` returns. |
| `return_sequences` | `bool` | `True` | Every timestep's output, or only the last. |
| `use_projection` | `bool` | `True` | Apply `Dense(output_dim)`. With it off, the last dimension is `controller_dim + num_read_heads * memory_dim` and `output_dim` is ignored. |

Methods: `call(inputs, training=None)`; `build(input_shape)`; `compute_output_shape(input_shape)` (covers all four combinations of the two flags); `get_config()`; `from_config(config)`; `from_variant(variant, input_shape, output_dim, return_sequences=True, **kwargs)`. Attributes: `cell` (the `NTMCell`, named `ntm_cell`), `rnn` (the `keras.layers.RNN`, named `ntm_rnn`), `projection` (the `Dense`, or `None`), `config_obj` (the resolved `NTMConfig`), `config_dict` (its dict form). Class tables: `NTM_VARIANTS` and its alias `MODEL_VARIANTS`.

`from_variant` splits `**kwargs` against the fields of `NTMConfig`: a key that names a field (`controller_type`, `num_read_heads`, `shift_range`, `addressing_mode`, ...) overrides the preset, and everything else (`use_projection`, `name`) goes to the constructor. The preset is copied first, so the class table is never mutated.

Module-level `create_ntm_variant(variant, input_shape, output_dim, return_sequences=True, **kwargs)` delegates to `from_variant` and returns an uncompiled model.

### `NTMMultiTask` (`model_multitask.py`)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `ntm_config` | `NTMConfig` or `dict` | required | Configuration of the inner NTM. |
| `output_dim` | `int` | required | Width of the per-timestep output. |
| `num_tasks` | `int` | required | Width of the one-hot task vector, which is also the number of features added to every timestep. |

`call` takes the two-element list `[sequence, task_id]` and raises `ValueError` for anything else; `build` requires a list of two shapes and a statically known feature dimension. The inner layer is a `NeuralTuringMachine` named `core_ntm`, fixed at `return_sequences=True` and `return_state=False`: the output is always `(B, T, output_dim)`. There are no presets for this class.

### `NTMConfig` (`dl_techniques.layers.memory`)

| Field | Default | Constraint |
|-------|---------|------------|
| `memory_size` | `128` | `N`, positive |
| `memory_dim` | `64` | `M`, positive |
| `num_read_heads` | `1` | positive |
| `num_write_heads` | `1` | positive |
| `controller_dim` | `256` | positive |
| `controller_type` | `"lstm"` | `lstm`, `gru` or `feedforward` |
| `addressing_mode` | `AddressingMode.HYBRID` | `HYBRID` or `CONTENT` |
| `shift_range` | `3` | positive odd integer |
| `use_memory_init` | `True` | learn the initial memory |
| `memory_init_seed` | `42` | seed of the initial draw when `use_memory_init=False` |
| `epsilon` | `1e-6` | added inside the cosine norms and the sharpening |

A violated constraint raises `ValueError` in `__post_init__`. `to_dict()` stores `addressing_mode` as its member name; `from_dict()` converts it back, drops a legacy `clip_value` key with a warning, and raises `TypeError` on any other unknown key. The dataclass defaults are not the `base` preset: `memory_dim` defaults to 64 here and to 20 there.

### Layers underneath (`dl_techniques.layers.memory`)

`NTMCell` (one timestep, shaped for `keras.layers.RNN`), `NTMMemory` (read and erase-then-add write), `NTMReadHead`, `NTMWriteHead`, `NTMController`, `NeuralTuringMachine` (the cell in an `RNN` plus a `Dense`), and the helpers `cosine_similarity`, `circular_convolution`, `sharpen_weights`. Their reference is [`layers/memory/README.md`](../../../layers/memory/README.md).

**A duplication worth naming.** `layers.memory` already exposes `create_ntm(...)`, which wraps the same `NTMCell` in the same `keras.layers.RNN` with a `Dense` on top. `NTMModel` does not route through it: it builds the `RNN` itself so it can own the preset table, the optional projection and the model-level `get_config()`. `NTMMultiTask` takes the other route and composes `NeuralTuringMachine`. Two near-identical construction paths is a known, accepted cost; unifying them is a separate change with its own serialization implications.

### Imports

The package `__init__.py` exports `NTMModel`, `NTMMultiTask` and `create_ntm_variant`. The `neural_computer` family package re-exports nothing, so import from the leaf:

```python
from dl_techniques.models.neural_computer.ntm import NTMModel, NTMMultiTask, create_ntm_variant
from dl_techniques.layers.memory import AddressingMode, NTMConfig
```

---

## 9. Configuration & Presets

`NTMModel.NTM_VARIANTS` holds the structural choices; the data shape (`input_shape`, `output_dim`) comes from the caller, and any `NTMConfig` field passed as a keyword overrides the preset. Every preset uses an `lstm` controller, `HYBRID` addressing and `shift_range=3`.

| variant | memory `N x M` | controller | heads (read / write) | cell output width | parameters | source |
|:---|:---|:---|:---|:---|:---|:---|
| `tiny` | 32 x 16 | `lstm`, 64 | 1 / 1 | 80 | 28,884 | this repo |
| `base` | 128 x 20 | `lstm`, 256 | 1 / 1 | 276 | 320,260 | memory shape from Graves et al., 2014, Tables 1 and 2 |
| `large` | 256 x 64 | `lstm`, 512 | 2 / 2 | 640 | 1,625,632 | this repo |

Parameter counts are measured at `input_dim=8`, `output_dim=8`, and include the learned initial memory.

Only `base` has a published counterpart, and only for its memory shape: `128 x 20` is used in every experiment row of the paper's Tables 1 and 2. Its controller width (256) is not from those tables, and `tiny` and `large` are this repo's own tiers. `memory_size` and `memory_dim` of `base` form one quoted pair: do not round `memory_dim` to 32 on its own.

---

## 10. Comprehensive Usage Examples

The examples continue from the Quick Start.

### Example 1: A sequence classifier with content-only addressing

```python
from dl_techniques.layers.memory import AddressingMode

classifier = create_ntm_variant(
    "tiny", input_shape=(None, 9), output_dim=4,
    return_sequences=False,                    # one vector per sequence
    controller_type="gru",
    addressing_mode=AddressingMode.CONTENT,    # lookup only, no head movement
)
classifier.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
)
labels = np.random.default_rng(1).integers(0, 4, size=(16,))
classifier.fit(x, labels, batch_size=8, epochs=1, verbose=0)
class_logits = classifier.predict(x, verbose=0)   # (16, 4)
```

### Example 2: One NTM, several tasks

```python
from dl_techniques.layers.memory import NTMConfig
from dl_techniques.models.neural_computer.ntm import NTMMultiTask

multitask = NTMMultiTask(
    ntm_config=NTMConfig(memory_size=32, memory_dim=16, controller_dim=64),
    output_dim=8,
    num_tasks=3,
)
task_one_hot = np.eye(3, dtype="float32")[np.arange(16) % 3]   # (16, 3)
per_task = multitask([x, task_one_hot])                         # (16, 11, 8)
```

### Example 3: A custom configuration, wrapped in the functional API

```python
from dl_techniques.models.neural_computer.ntm import NTMModel

custom = NTMModel(
    input_shape=(None, 9),
    output_dim=8,
    config=NTMConfig(
        memory_size=64, memory_dim=24, controller_dim=96,
        num_read_heads=2, num_write_heads=1, shift_range=5,   # offsets -2 .. +2
        use_memory_init=False, memory_init_seed=7,            # fixed, not learned, start
    ),
)
sequence = keras.Input(shape=(None, 9))
probabilities = keras.layers.Activation("sigmoid")(custom(sequence))
wrapped = keras.Model(sequence, probabilities)
wrapped.compile(optimizer=keras.optimizers.Adam(1e-3, clipnorm=1.0), loss="binary_crossentropy")
wrapped.fit(x, y, sample_weight=w, batch_size=8, epochs=1, verbose=0)
```

### Example 4: Scoring on sequences longer than the training ones

```python
x_long, y_long, w_long = copy_task(n=4, length=10, seed=1)   # 21 steps; trained on 11
long_logits = model.predict(x_long, verbose=0)                # (4, 21, 8)

correct = ((long_logits > 0) == (y_long > 0.5)) * w_long[..., None]
bit_accuracy = correct.sum() / (w_long.sum() * y_long.shape[-1])
```

`bit_accuracy` counts the recall phase only. `w_long` is per timestep, so it is broadcast over the feature axis before it meets a `(B, T, features)` tensor.

---

## 11. Training & Best Practices

The trainers live in [`src/train/ntm/`](../../../../train/ntm/): `train_ntm.py` (copy task), `train_multitask.py` (six tasks on `NTMMultiTask`) and `run_benchmark_suite.py` (a benchmark CLI over a saved model). Run `MPLBACKEND=Agg python -m train.ntm.train_ntm --help` for the flags; generators, metrics and measured behaviour are documented in that directory's README, not here.

- **Clip gradients.** Both trainers compile Adam with `clipnorm` (default `1.0`). `NTMConfig` once declared a `clip_value` field that nothing read; it was removed, and the optimizer is the place for clipping.
- **Try more than one seed before changing the architecture.** Convergence is seed-dependent in the failing direction. On the copy task with a tiny NTM, seeds 1234 and 99 crossed 0.90 validation bit accuracy at epochs 26 and 22, and seed 7 was still at 0.882 after 250 epochs ([trainer README](../../../../train/ntm/README.md)).
- **Supervise the right steps.** Algorithmic tasks have an input phase and an output phase. Pass a per-timestep `sample_weight` of shape `(B, T)` so the loss reads the output phase only.
- **The outputs are logits.** Use a `from_logits=True` loss, or put a sigmoid or softmax on top (Example 3; `train_ntm.py` adds a sigmoid `Activation`).
- **Size the memory for the longest sequence you will run.** Location addressing wraps around modulo `N`, so a procedure that writes one slot per step starts overwriting its own data once the sequence is longer than `memory_size` (§14 L-5).
- **Keep `shift_range` odd and small.** `3` gives one step either way. A wider range lets a head jump, and gives the sharpening stage more blur to remove.
- **A learned initial memory is the default.** `use_memory_init=False` replaces it with a fixed seeded draw, which removes `N * M` weights and makes the starting memory independent of training.
- **Build with `seq_len=None`** when the model must run at more than one length.

---

## 12. Serialization & Deployment

```python
import os
import tempfile

with tempfile.TemporaryDirectory() as directory:
    archive = os.path.join(directory, "ntm.keras")
    model.save(archive)
    restored = keras.models.load_model(archive)  # no custom_objects
    assert np.array_equal(restored.predict(x, verbose=0), model.predict(x, verbose=0))
```

Both models register through `register_dl_technique` under `dl_techniques.models.ntm.<module>`: `model>NTMModel` and `model_multitask>NTMMultiTask`. The key is the defining module's dotted path with the family directory (`neural_computer`) stripped, since a family under `models/` is a filing decision, not a namespace. The helper also binds a legacy `Custom>ClassName` alias, so older archives still load. The layers underneath register under `dl_techniques.layers.memory.baseline_ntm`.

`get_config` stores the `NTMConfig` as its dict form, so the cell is reconstructed from configuration instead of being serialized as a sub-layer. An archive whose config still carries `clip_value` loads, with a warning.

**Old checkpoints and the shift direction.** The circular convolution shifts as Graves eq. 8 specifies (`w_s(i) = sum_j w_g(j) * s(i - j mod N)`): shift mass on offset `+1` moves a weighting from slot 0 to slot 1. It once shifted in the mirrored direction. A checkpoint trained under that behaviour loads, and does not reproduce its old outputs.

---

## 13. Interpretability

The head weightings are the model's program trace: at each step they say which slots were written and which were read. The model does not return them (§14 L-3), so step the cell directly. `model.cell` is the trained cell, and stepping it reproduces the model's forward pass exactly.

```python
cell = model.cell
cfg = cell.config
n_controller = {"lstm": 2, "gru": 1, "feedforward": 0}[cfg.controller_type]
i_memory = n_controller
i_read_weights = i_memory + 1 + cfg.num_read_heads
i_write_weights = i_read_weights + cfg.num_read_heads

states = cell.get_initial_state(batch_size=x.shape[0])
read_trace, write_trace = [], []
for t in range(x.shape[1]):
    _, states = cell(x[:, t], states)
    read_trace.append(keras.ops.convert_to_numpy(states[i_read_weights]))
    write_trace.append(keras.ops.convert_to_numpy(states[i_write_weights]))

read_trace = np.stack(read_trace, axis=1)                  # (16, 11, 32): batch, time, slot
write_trace = np.stack(write_trace, axis=1)                # (16, 11, 32)
final_memory = keras.ops.convert_to_numpy(states[i_memory])  # (16, 32, 16)
```

- Plot `write_trace[b]` and `read_trace[b]` as time-by-slot images. A model that has learned to copy shows a diagonal of writes during the input phase and the same diagonal of reads during the output phase.
- The state list is ordered: controller tensors, memory, read vectors, read weightings, write weightings. With several heads, `states[i_read_weights + h]` is read head `h`.
- The first `controller_dim` columns of the cell's output are the controller output; the rest are the read vectors of that step.
- A weighting that stays near uniform means the head never committed to a slot: its read is a plain average of the memory.
- Rows of a weighting sum to slightly less than 1 (§14 L-6).

---

## 14. Limitations, Troubleshooting & FAQs

### Limitations

- **L-1. No pretrained weights.** `from_variant` and `create_ntm_variant` take no `pretrained` argument; passing one reaches the `keras.Model` constructor and raises `ValueError: Unrecognized keyword arguments passed to NTMModel`.
- **L-2. No mask argument.** Called on plain tensors, the model processes every timestep: padded steps still drive the heads and can write to memory. The cell is causal, so outputs on the valid prefix of a right-padded sequence equal those of the truncated sequence (measured difference 0.0); exclude the padded steps from the loss with a per-timestep `sample_weight`. A mask attached upstream (a `keras.layers.Masking` in a functional model) does reach the inner `RNN`, which then freezes the state and repeats the last valid output on masked steps, but Keras warns that `NTMModel` "does not support masking" and the mask is not passed to downstream layers.
- **L-3. The state is not an output, and nothing persists between calls.** `return_state=False` is fixed on both models, because the state carries the full `(B, N, M)` memory and would put that tensor in every `fit()` metric path. The `RNN` is not stateful: each call starts from the initial state. To inspect the memory or the heads, step the cell (§13).
- **L-4. Dense addressing.** Every head computes a weighting over all `N` slots at every step, and every write rewrites the whole matrix: time is `O(N * M)` per head per step, and training keeps one `(B, N, M)` memory per timestep for backpropagation. Measured with `predict` on a 2-core CPU (the `tiny` preset with only `memory_size` changed, batch 8, 100 steps): 1.2 ms per timestep at `N = 32` and `N = 128`, 1.7 ms at `N = 512`, 5.1 ms at `N = 2048`. Not measured on a GPU.
- **L-5. The memory is a ring.** Shifts wrap around modulo `N`. A location-based procedure on a sequence longer than `memory_size` runs back over its own first slots, so length extrapolation is bounded by the memory size.
- **L-6. Weightings do not sum to exactly 1.** `sharpen_weights` adds `epsilon` to the base and to the denominator and keeps both. Under `HYBRID`, the read weighting of an untrained `tiny` model summed to about 0.99998 at each sampled step (0, 10, 50 and 199) of a 200-step run. `CONTENT` weightings are a plain softmax.
- **L-7. Heads start uniform and the memory starts near zero.** At step 0 a read returns the average of a memory whose entries have scale `1e-3`. Nothing breaks the symmetry between slots except that small initial memory. Collier and Beel (2018) compared initialization schemes on their NTM and found a small constant memory converged fastest; that scheme is not offered here.
- **L-8. This is not a DNC** (Graves et al., 2016). There is no maintained usage vector, no allocation of free slots and no temporal link between writes: `MemoryState.usage` is carried through and never updated. A head finds an unused slot only by learning to step to one.
- **L-9. `feedforward` means one `Dense(relu)`.** It is not a deeper MLP, and it has no recurrent state.
- **L-10. Only `base` quotes the paper, and only its memory shape.** `tiny` and `large` reproduce nothing published (§9).
- **L-11. Mixed precision is unvalidated.** Nothing casts the addressing math to float32, so under `mixed_float16` the whole cell runs in float16 and the output is float16. One forward pass of 200 steps stayed finite, with the read weighting summing to 1 within `1e-3` at the same sampled steps. Training under mixed precision has not been measured.
- **L-12. The feature dimension must be static.** `seq_len` may be `None`; `input_dim` may not. `NTMMultiTask.build` raises `ValueError` when the sequence's last dimension is undefined; `NTMModel` fails with a `TypeError` from the cell's shape arithmetic.

### Troubleshooting / FAQs

**Q. `ValueError: Unknown variant 'x'. Available: ['tiny', 'base', 'large']`.** `from_variant` knows three presets. For any other shape, pass overrides (`create_ntm_variant("tiny", ..., memory_size=64)`) or construct `NTMModel` with your own `NTMConfig` (Example 3).

**Q. `ValueError: shift_range must be a positive odd integer`.** The shift offsets are symmetric about 0, so the range must be odd: `3` for -1, 0, +1, `5` for -2 to +2.

**Q. `TypeError: NTMConfig.__init__() got an unexpected keyword argument 'controller_units'`.** The field is `controller_dim`. `NTMConfig` rejects unknown keys by design, so a typo cannot be silently ignored.

**Q. `ValueError: NTMMultiTask expects inputs=[sequence, task_id]`.** Pass a two-element list: the `(B, T, feature_dim)` sequence and the `(B, num_tasks)` one-hot task vector.

**Q. The predictions are not between 0 and 1.** The projection is linear. Apply a sigmoid, or compare logits against 0 (Example 4).

**Q. The loss stays flat on an algorithmic task.** Check, in this order: the loss reads logits (`from_logits=True`), the `sample_weight` covers the output phase and only that, `clipnorm` is set, and a second and third seed behave the same way (§11).

**Q. `training=True` and `training=False` give the same output.** They should: no layer in the stack is stochastic (§4).

**Q. How do I read the memory after a sequence?** The model does not return it. Step `model.cell` (§13); `states[i_memory]` is the memory after the last step.

**Q. Can I carry the memory from one batch to the next?** Not through the model. Each call starts from the initial state. Step the cell and keep the `states` list yourself, or use `NeuralTuringMachine(..., return_state=True)` from `layers.memory` and pass the result back as `initial_state`.

**Q. An old checkpoint loads but its outputs changed.** It was trained before the shift direction was corrected (§12).

**Q. Which do I use, `NTMModel` or `layers.memory.create_ntm`?** `NTMModel` when you want a `keras.Model` with presets and an optional projection; `create_ntm` when you want a layer to place inside a larger network. They wrap the same cell (§8).

---

## 15. References

- Graves, A., Wayne, G. and Danihelka, I. (2014). *Neural Turing Machines*. arXiv:1410.5401.
- Graves, A. et al. (2016). *Hybrid computing using a neural network with dynamic external memory*. Nature 538, pp. 471-476.
- Santoro, A., Bartunov, S., Botvinick, M., Wierstra, D. and Lillicrap, T. (2016). *Meta-Learning with Memory-Augmented Neural Networks*. ICML. arXiv:1605.06065.
- Collier, M. and Beel, J. (2018). *Implementing Neural Turing Machines*. ICANN. arXiv:1807.08518.
- Faria, G. and Candido Junior, A. (2026). *Parallelizable Neural Turing Machines*. arXiv:2602.18508.
- Caruana, R. (1997). *Multitask Learning*. Machine Learning 28, pp. 41-75.

**Related code**

- Models: `dl_techniques/models/neural_computer/ntm/model.py`, `model_multitask.py`
- Layers: `dl_techniques/layers/memory/baseline_ntm.py` (`NTMCell`, `NTMMemory`, `NTMReadHead`, `NTMWriteHead`, `NTMController`, `NeuralTuringMachine`, `create_ntm`) and `ntm_interface.py` (`NTMConfig`, `AddressingMode`, the addressing helpers)
- Trainers: `train/ntm/`
- Tests: `tests/test_models/test_ntm/`, `tests/test_layers/test_memory/`, `tests/test_train/test_ntm/`

```bash
CUDA_VISIBLE_DEVICES=1 MPLBACKEND=Agg python -m pytest tests/test_models/test_ntm/ -q
```