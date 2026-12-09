# TabFM: a tabular foundation model that predicts in one forward pass

`model.py`'s module docstring is the long-form reference for the stages and the input
contract; this README is the orientation layer. `official_weights.py` holds the
checkpoint map and the loaders.

## What it is

TabFM is the tabular foundation model of Google Research (`tabfm-1.0.0`). It classifies or
regresses the rows of a table with no gradient step per dataset: the labelled rows and the
rows to predict go through the network together, and the network reads the labelled rows
as in-context examples. It embeds every cell, lets the cells of one feature column attend
to each other over the rows, lets the cells of one row attend to each other over the
columns (with rotary positions), collapses each row to a vector and finally lets every row
attend to the labelled rows.

This package is a Keras 3 reimplementation of the upstream PyTorch network, built so that
the official checkpoints load tensor for tensor. Credit for the model, the architecture and
the checkpoints belongs to Google Research.

- Upstream code: https://github.com/google-research/tabfm
- Model card, weights and license: https://huggingface.co/google/tabfm-1.0.0-pytorch

**The code here is untrained and ships no weights.** No training, benchmark or accuracy
result of this repository is claimed anywhere in this README. The weights are published
under a non-commercial license that forbids distributing them or any work derived from
them; read [License](#license) before you download or load them.

## Input contract

The model takes ONE dict input:

| key | shape and dtype | meaning |
|:---|:---|:---|
| `x` | `[B, T, H]` float, NaN allowed | the table, `T` rows by `H` feature columns (padded) |
| `y` | `[B, T]` float or int | the label of every labelled row, `-100` on every test row |
| `train_size` | `[B]` int | the first `train_size[b]` rows of batch element `b` are labelled |
| `cat_mask` | `[B, H]` bool | `True` for a categorical column (an ordinal code in `x`) |
| `d` | `[B]` int | the number of real feature columns; columns from `d[b]` on are padding |

Conventions that are part of the contract:

- **Train rows first.** Rows `0 .. train_size[b] - 1` are the in-context examples; every
  later row is a test row. A test row never changes another row's output.
- **`y = -100` on test rows**, and `y` must be finite. For `task='classification'` the
  labelled rows hold class ids in `[0, max_classes)`; for `task='regression'` they hold the
  target.
- **At most `max_classes` classes** (10 in every shipped variant). The classification
  output always has `max_classes` logits, the unused classes included.
- **Preprocessing is upstream's and is NOT ported.** The upstream sklearn wrapper
  ordinal-encodes categoricals, imputes missing numbers, drops constant columns, applies
  power transforms, standardises a regression target and ensembles over feature
  permutations and class-label shifts. This package is the network only; you hand it the
  table that wrapper would hand to the network.
- **Categorical columns first, as upstream encodes them.** The model reads `cat_mask` per
  column and does not require this order, but upstream's encoder places the categorical
  columns first; keep that layout if you want to feed the network what upstream feeds it.
- **Column order matters.** Rotary positions run over the columns, so permuting the columns
  changes the output (the upstream ensemble also draws a random feature permutation per
  member).

The output is the pre-softmax logits `[B, T, max_classes]` (classification) or the
prediction `[B, T, 1]` (regression). With `include_top=False` the model returns the normed
in-context representation `[B, T, embed_dim * row_num_cls]` and has no decoder.

## Variants

Parameter counts are `model.count_params()` (trainable and non-trainable variables
together), classification then regression.

| variant | `embed_dim` | column stage (blocks / heads / inducing points) | row stage (blocks / heads / CLS) | in-context stage (blocks / heads) | params (classification) | params (regression) |
|:---|---:|:---|:---|:---|---:|---:|
| `tiny` | 8 | 2 / 2 / 4 | 2 / 2 / 2 | 2 / 2 | 24,486 | 24,593 |
| `v1_0_0` | 256 | 3 / 4 / 256 | 3 / 8 / 8 | 24 / 8 | 1,639,444,522 | 1,647,783,213 |

`tiny` is the size the tests build. `v1_0_0` is the released size; no test builds it at
24 in-context blocks. Its counts are derived: the model built with one in-context block
holds 95,122,218 (classification) and 103,460,909 (regression) variables, and each further
block adds 67,144,448, so 24 blocks give the two totals above, which equal the element
counts of the two official checkpoints (913 and 918 tensors). The check is
`tests/test_models/test_tabfm/test_official_weights.py::TestFullWidthCensus`.

## Usage

```python
import numpy as np
from dl_techniques.models.tabular.tabfm import TabFM, create_tabfm

rng = np.random.default_rng(0)
B, T, H = 1, 12, 5            # one table: 12 rows, 5 feature columns
train_size = 8                # the first 8 rows are labelled

x = rng.normal(size=(B, T, H)).astype("float32")
y = np.full((B, T), -100.0, dtype="float32")         # test rows carry -100
y[0, :train_size] = rng.integers(0, 3, train_size)   # class ids in [0, max_classes)

inputs = {
    "x": x,
    "y": y,
    "train_size": np.array([train_size], dtype="int32"),
    "cat_mask": np.zeros((B, H), dtype="bool"),      # no categorical column
    "d": np.array([H], dtype="int32"),               # all 5 columns are real
}

model = TabFM.from_variant("tiny", task="classification")   # or create_tabfm("tiny")
logits = model(inputs, training=False)                       # (1, 12, 10)
```

`create_tabfm(variant="v1_0_0", task="classification", **overrides)` is the factory; it is
one delegating call to `TabFM.from_variant`, and keyword overrides win over the preset
(`TabFM.from_variant("tiny", embed_dim=16, icl_num_blocks=1)`). Use `task="regression"` for
the regression head, which emits `[B, T, 1]`.

## Loading the official weights

The download is your act, under the license below; nothing in this repository downloads a
checkpoint. Get `classification/model.safetensors` or `regression/model.safetensors` from
the model card and keep it outside the repository.

```python
from dl_techniques.models.tabular.tabfm import TabFM, load_tabfm_safetensors

model = TabFM.from_variant("v1_0_0", task="classification")   # or "regression"
model.build({"x": (None, None, None), "y": (None, None), "train_size": (None,),
             "cat_mask": (None, None), "d": (None,)})
load_tabfm_safetensors(model, "/path/outside/the/repo/classification/model.safetensors")
```

- **RAM.** A float32 `v1_0_0` holds 1,639,444,522 (classification) or 1,647,783,213
  (regression) variables, which is 6,557,778,088 and 6,591,132,852 bytes (about 6.6 GB, 6.1
  GiB) for the weights alone, plus activations. The loader reads the file header first and
  then one tensor at a time, so it never holds a second copy of the checkpoint.
- **Strict.** The loader checks every official tensor name and shape against the model
  before it assigns anything: a missing, unused or wrongly shaped tensor, a variable no
  tensor fills, or a model built with `include_top=False` raises `ValueError` and assigns
  nothing. `load_tabfm_state_dict(model, tensors)` does the same from an in-memory dict.
- **It needs `safetensors`**, declared in the `data` extra (`pip install '.[data]'`).
- **What was run.** The loader is tested on a synthetic safetensors file written from a
  random state dict into the `tiny` model, and the full-width structure is checked with one
  in-context block. The real checkpoint was never downloaded or loaded in this repository.
- **If you save the model**, write it to a path outside the repository (the gitignored
  `results/` directory is inside it). A file saved from a model that holds the official
  weights is a Derivative in the sense of the license: never commit it, upload it or share
  it. Saving a full-width model was not exercised by any test.

`create_tabfm(..., pretrained=<any true value>)` and `TabFM.from_variant(..., pretrained=...)`
with a true value raise `NotImplementedError` before building anything; they never return a
randomly initialised model in place of weights. Use the loader above instead.

## License

The TabFM weights are published under the TabFM Non-Commercial License v1.0
(https://huggingface.co/google/tabfm-1.0.0-pytorch). The text below is quoted from the
`LICENSE` file of that repository as fetched on 2026-12-09; the file there is the authority,
so read all of it before you download or use the weights.

> 2.a ... Company grants you a non-exclusive, worldwide, non-transferable, non-sublicensable,
> revocable, royalty-free and limited license to access, use and create Derivatives of the
> TabFM Model solely for your Non-Commercial Purposes. ... Any restrictions set forth herein
> regarding the TabFM Model also apply to any Derivative you create or that are created on
> your behalf.
>
> 2.b Non-Commercial Use Only. You may only access, use, or create Derivatives of the TabFM
> Model for Non-Commercial Purposes. ...
>
> 3. Restrictions. You will not, and will not permit, assist or cause any third party to:
> a. use, modify, copy, reproduce, create Derivatives of, or Distribute the TabFM Model (or
> any Derivative thereof, or any Outputs and data produced by the TabFM Model), in whole or
> in part for any commercial or production purposes; or b. Distribute the TabFM Model or a
> Derivative.
>
> 1.a "Derivative" means any (i) modified version of the TabFM Model (including but not
> limited to any customized, fine-tuned, retrained, or otherwise adapted version thereof);
> (ii) work that incorporates, utilizes, or is otherwise based on or derived from the TabFM
> Model, its logic, or parameters; or (iii) any other derivative work thereof, in each case
> whether or not such work constitutes a derivative work under applicable copyright law.
>
> 1.b "Distribution," "Distribute," or "Distributing" means providing or making available,
> by any means, a copy of the TabFM Model and/or the Derivatives as the case may be.
>
> 1.c "Non-Commercial Purpose" means use for testing, evaluation, or research not tied to
> commercial gain, production deployment, or revenue generation. ... use (a) for any
> revenue-generating activity, (b) in direct or indirect interactions with end users or
> production systems, or (c) to train, fine-tune, or distill other models for commercial use,
> in each case is not a Non-Commercial Purpose.

What that means for this repository:

- **Non-commercial, non-production use only.** Loading the weights and running the model on
  your own data for research or evaluation is the licensed use; serving it to users or using
  it in a paid product is not.
- **No distribution of the model or a Derivative.** A Keras file written from a model that
  holds the official weights is a Derivative. This repository therefore ships no weights and
  no converted file, and the code, the tests and the docs never create one. Never commit or
  upload a converted file, to this repository or anywhere else.
- **Upstream source code is Apache-2.0** (the model card says so).
  The license text above defines the "TabFM Model" to include source code, defines a
  Derivative broadly and says elements may be offered under a separate license, so read it
  and decide what applies to your own use. Nothing here is legal advice.

## Things that will bite you

1.  **`train_size = 0` is outside the contract.** The attention helper then returns finite
    values, and upstream behaviour for it is not pinned by its source, so the output has no
    meaning. A test (`test_train_size_zero_is_finite_and_isolated_to_its_element`) pins only
    that the output is finite and that the other batch elements are unaffected.
2.  **Memory grows with `B * H * T * E` and with `T^2`, and nothing is chunked.** The column
    and row stages hold tensors of `B * T * (row_num_cls + H) * E` elements: for `v1_0_0`
    with `T = 1000` rows and `H = 50` columns that is 14,848,000 elements (59,392,000 bytes in
    float32) per tensor. One in-context block's attention logits are
    `B * 8 * T * T` elements: 32,000,000 bytes at `T = 1000` and 512,000,000 bytes at
    `T = 4000`. There is no row chunking, no K/V context cache and no int8 path; upstream has
    `prefill`/`decode` and int8 variants and none of them is ported.
3.  **float32 parity only.** The parity tests run in float32 on CPU with TF32 off. The repo's
    mixed-precision arm runs the `tiny` classifier under mixed float16 as a dtype guard (it
    is not a parity check), and bfloat16 is untested.
4.  **Parity is against a transcription, not against upstream.** The reference is an
    independent float64 NumPy transcription of the upstream PyTorch source
    (`tests/test_layers/test_tabular/tabfm_numpy_reference.py`), read at upstream commit
    `dc64ff2caf6c01685fb94fee0e10175615c74628`. Upstream was never executed here, and the
    official checkpoints were never loaded, so agreement with the real network on real
    weights is unmeasured.
5.  **GPU retrace of the full model is not verified.** `jit_compile=True` predict at several
    `(T, H)` sizes agrees with eager on CPU. The per-batch column gather was probed on a GPU
    at several shapes in isolation; the whole model has not been run on a GPU.
6.  **`include_top=False` cannot load a checkpoint directly**, because the decoder tensors
    would be left over and the loader refuses. Load into the full model and copy by name.
7.  **Query and key norm scales are interchangeable in the tests.** Upstream rotates `q` and
    `k` before the two norms, so a checkpoint loaded with the two norm weights swapped gives
    the same output to within the tolerance; no test can tell the two apart.

## Files

- `model.py`: `TabFM`, `MODEL_VARIANTS`, `from_variant`, `create_tabfm`.
- `official_weights.py`: `tabfm_weight_map` (each official tensor name paired with the one
  Keras variable it fills), `load_tabfm_state_dict`, `load_tabfm_safetensors`.
- The five layers it is built from are in `src/dl_techniques/layers/tabular/`:
  `tabfm_attention_block`, `tabfm_induced_block`, `tabfm_column_stage`, `tabfm_row_stage`,
  `tabfm_cell_embedder`.
- Tests: `tests/test_models/test_tabfm/` (model, weight map, loader, parity) and
  `tests/test_layers/test_tabular/test_tabfm_blocks.py`.
