# VAE trainer

Trains [`dl_techniques/models/vision/vae`](../../dl_techniques/models/vision/vae/README.md) on a
labelled-image dataset and writes a figure set built around what an autoencoder is worth looking at:
reconstructions (including the ones it gets wrong), one card per class, prior samples against the
encoder's own posterior, a t-SNE atlas of the latent space, decoded class morphs, the per-dimension
KL, and the decoded manifold of a two-dimensional latent.

```bash
# EMNIST byclass: 697,932 train rows of 62 classes, the largest split of the release
MPLBACKEND=Agg .venv/bin/python -m train.vae.train_vae --dataset emnist --emnist-variant byclass \
    --sampler gaussian --variant small --steps-per-depth 2 --latent-dim 32 \
    --kl-loss-weight 0.001 --epochs 100 --batch-size 256 --gpu 0

# MNIST or CIFAR-10/100 (the datasets the trainer started with)
MPLBACKEND=Agg .venv/bin/python -m train.vae.train_vae --dataset mnist --latent-dim 16 --epochs 10
```

## Flags

| Flag | Default | What it does |
| --- | --- | --- |
| `--dataset` | `mnist` | `mnist`, `cifar10`, `cifar100` or `emnist`. There is no `--image-size`: the trainer is fixed-size (28 or 32) and the flag would do nothing |
| `--emnist-variant` | `byclass` | Which EMNIST split. Read **only** with `--dataset emnist`; giving it beside another dataset is refused, not ignored |
| `--emnist-root` | the library default | Prepared EMNIST root (`/media/arxwn/data0_4tb/datasets/emnist/keras`). Same refusal rule |
| `--latent-dim` | `2` | Width of `z`. `2` also draws the decoded-manifold figure |
| `--variant` | `small` | `micro`…`xlarge`. At 28x28 stay on the depths=2 variants: the model README wants a side divisible by `2**depths` and 28 is not divisible by 8 |
| `--steps-per-depth` | the variant's | Residual blocks per stage: the cheap way to add capacity at a fixed side |
| `--sampler` | `gaussian` | `gaussian`, `hypersphere` or `vmf`. `vmf` cannot use XLA and runs 5–10x slower per epoch |
| `--kl-loss-weight` | `0.01` | The trainer's beta knob. The model's effective beta is `this * 784` (its KL is summed over latents, its BCE averaged over pixels), so 0.001 is an effective 0.784 |
| `--kl-warmup-epochs` | `0` | Ramp the KL from 0 over N epochs (the cure for posterior collapse, and required by `vmf`) |
| `--viz-frequency` | `5` | Per-epoch figure cadence. Epoch 1 is always drawn; with 5 and 100 epochs there are 20 sets |
| `--no-gif` | off | Skip the animated class-morph GIF |
| `--early-stop-monitor` | `val_total_loss` | Use `val_reconstruction_loss` for a KL-warmup run: the total rises during the warmup |
| `--smoke` | off | One epoch on 2,000 train rows. **It forces one epoch**, so a smoke run has exactly one per-epoch figure set |
| `--no-epoch-analyzer` | off | Skip the per-epoch WeightWatcher/ModelAnalyzer pass |

## Data

The protocol of every labelled-image trainer here: the SELECTION split (early stopping, the best
checkpoint) is a held-out slice of TRAIN, and the TEST split only scores the finished model and feeds
the figures. EMNIST is read by
`train.common.classification_data.load_emnist_split_arrays`, which applies the same seeded
three-way cut `dl_techniques.datasets.vision.emnist.load_emnist` serves, so a run either way takes the
same rows for one seed (a test holds them equal). The prepared splits come from
`python -m train convert emnist`; nothing is downloaded.

The whole train split is held in memory: 2.2 GB of `float32` for `byclass`.

## Figures

`<run>/visualizations/`, drawn on the BEST weights from the test split, with a
`figures.json` beside them recording what was written, what failed and every number quoted:

| File | What it answers |
| --- | --- |
| `training_dashboard.png` | The house dashboard: `Loss` (read from the model's `total_loss`), `Loss components` (reconstruction and KL apart), the learning rate, the generalization gap, the epoch-0 baseline |
| `reconstructions.png` | Random rows and the worst rows by per-image BCE, originals above reconstructions |
| `class_cards.png` | One cell per class: the class mean glyph beside its reconstruction, with the class's mean BCE. On byclass this is where `c`/`C`, `i`/`I`, `o`/`O`, `s`/`S` and the other 28x28-confusable pairs show their cost |
| `prior_samples.png` | Draws from the prior, draws from the encoder's own posterior on real rows, the real rows behind them, and one decode per class latent mean |
| `latent_atlas.png` | t-SNE of `z_mean` over a class-balanced sample, coloured by class, with a glyph at each class centroid. The title carries the silhouette in the projection and in the latent space |
| `class_morphs.png` | Decoded strips between two class latent means: `0`→`1`→…→`9`, `A`→`B`→…→`Z`, and the confusable pairs |
| `class_morphs.gif` | One morph animated, out and back |
| `kl_per_dimension.png` | Mean KL per latent dimension, sorted (a bar under the 0.01-nats line is a dimension the model does not use), and the fit's rate/distortion curves |
| `manifold_2d.png` | A `--latent-dim 2` run only: the whole decoded manifold over `[-3, 3]^2` |
| `model_graph.md`, `model_graph.dot`, `model_graph.keras`, `model_graph.json` | Every trainer's shared picture of its own model (`train.common.ModelGraphCallback`): the layer tree as a Mermaid block and a table, the DOT source, the DATAFLOW graph as a functional twin of the model's own layers (the file a viewer like Netron reads as a layer graph, which a subclassed model otherwise does not give it), and the record of what was written and what was not. `model_graph.png` is drawn with matplotlib (no graphviz needed); `model_graph_graphviz.png` needs `pydot` and the `dot` binary, and `saved_model/` needs a model TensorFlow can export (the VAE's sampling layer holds a state TensorFlow refuses, so that one is recorded as not written) |

Per epoch, on the `--viz-frequency` cadence: `visualizations/per_epoch/epoch_NNN.png`,
`per_epoch/class_cards_NNN.png` and `kl_per_epoch/epoch_NNN.png`, beside the trainer's older
`reconstructions_per_epoch/`, `latent_space_per_epoch/` and `interpolations_per_epoch/`.

A figure that raises is logged, collected in `figures.json`'s `failed` and never fails the run: a
plot is an optional artifact. Read `failed` before reading a figure set.

Glyphs are drawn ink-dark-on-white (`gray_r`): the model's pixels are 0 for paper and 1 for ink, so
the reversed map shows a character the way every EMNIST figure does.

## Measured: the recipe probe (2026-12-16)

Three 10-epoch arms on byclass, `small` at 549,410 parameters, batch 256, seed 42, on an RTX 4090.
`test BCE` is nats per pixel over the test split; `active` counts dimensions carrying at least 0.01
nats of mean KL; the two MMD columns are the directory's own `evaluate_samplers.mmd_to_real`
(lower is closer to real data) of prior draws and of aggregate-posterior decodes.

| arm | sampler | effective beta | best val recon | test BCE | active | silhouette | MMD prior | MMD posterior |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | gaussian | 7.84 | 0.2154 | 0.2297 | 7/32 | -0.033 | 0.01421 | 0.01096 |
| B | hypersphere | 7.84 | 0.1332 | 0.1380 | 32/32 | 0.016 | 0.01515 | 0.01368 |
| **C** | **gaussian** | **0.784** | **0.1427** | **0.1484** | **24/32** | **0.013** | **0.00571** | **0.00067** |

Arm C won on the two things the figures are about. It reconstructs almost as well as the
hypersphere arm (7% worse) while using 24 of its 32 dimensions, and its PRIOR draws are 2.5x closer
to the real split than either alternative's, which is what the `prior_samples` figure shows: at an
effective beta of 7.84 the gaussian latent collapses to 7 dimensions and its prior is a poor match,
and the hypersphere arm, whose KL regularises only the radius, draws prior samples the decoder was
never trained to render (its prior row comes out blank).

### Two arms with a KL warmup, and the defect that measured it

The probe above changed one knob per arm and left `--kl-warmup-epochs` at its 0 default, which was a
gap: arm A's collapse to 7 of 32 dimensions is exactly what a warmup cures. Measured the same way
(the warmup ramps `model.kl_weight` from 0 to the target, then the run holds the full beta, so the
epochs AT full beta are noted):

| arm | sampler | effective beta | warmup | epochs (at full beta) | test BCE | active | MMD prior | MMD posterior |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **D** | **gaussian** | **0.784** | **5 of 15** | 10 | **0.1352** | 20/32 | **0.00438** | **0.00033** |
| E | gaussian | 7.84 | 10 of 20 | 10 | 0.1486 | 32/32 | 0.07400 | 0.00131 |

**D dominates every arm measured**: the best reconstruction of the set AND the best prior match, on
the same beta the main runs use (BCE 0.1352 against C's 0.1484, MMD prior 0.00438 against 0.00512).
A warmup is worth having at this beta.

**E is the cautionary arm, and it exposed a defect in THIS trainer.** E logged 11 of its 20 epochs:
its best `val_reconstruction_loss` was at **epoch 1** — where the KL weight is one tenth of the
target — so `EarlyStopping(patience=10)` stopped it there and `best_model.keras` held a one-epoch
model. Nothing was wrong with the loop; the SELECTION was. A monitor that can see the ramp picks the
least-regularized epoch it is offered, because that epoch reconstructs best by construction. So every
warmup run now passes `selection_start_epoch=kl_warmup_start(args)` (with the `atomic_best_checkpoint`
that parameter requires) to `create_callbacks`: the checkpoint and the early stopper both start at the
first FULL-BETA epoch, and `kl_warmup_start` is `0` for a run without a warmup, so nothing else moved.
Read E's other numbers with that in mind: they describe an epoch-1 model, not "warmup at beta 7.84".

### The 100-epoch pair, and what the warmup bought

Two full runs of the headline recipe on byclass (`small`, `steps_per_depth=2`, 549,410 parameters,
gaussian, effective beta 0.784, `--viz-frequency 5`, seed 42, 100 epochs, one per RTX 4090, about
1.2 min an epoch, 7 figures and 0 failures each):

| run | best `val_reconstruction_loss` | test BCE | active dimensions | total KL | silhouette |
| --- | --- | --- | --- | --- | --- |
| no warmup | 0.1352 at epoch 100 | 0.1350 | **12/32** | 24.99 | 0.025 |
| **warmup 10 of 100** | **0.1298 at epoch 97** | **0.1296** | **22/32** | 29.02 | 0.000 |

The warmup run is better on both axes: it reconstructs 4% better (0.1296 against 0.1350 nats per
pixel) AND it uses 22 of its 32 dimensions against the other run's 12. That collapse is not a memory
of the 10-epoch probe, it is what beta 0.784 WITHOUT a ramp does over a long run: the model keeps
handing dimensions back to the KL as it converges, which `kl_per_dimension.png` shows as bars
dropping under the 0.01-nats line. The warmup lets the decoder learn to use `z` before the
regularizer is at full strength, and it keeps them.

The selection fix is visible in the same table: the warmup run's best epoch is **97**, far outside
its 10-epoch ramp, so the checkpoint its figures were drawn from is a full-beta model. Before the fix
that run's best epoch would have been inside the ramp (as arm E's was at epoch 1) and the figures
would have described a barely-trained model.

### The 2-D run, and why its warmup buys almost nothing

A `--latent-dim 2` run exists for ONE figure: `manifold_2d.png` decodes the whole latent plane. Same
recipe otherwise, 100 epochs, `--viz-frequency 5`, 94 layers and 451,430 parameters, 8 figures and 0
failures each:

| run | best `val_reconstruction_loss` | test BCE | active dimensions | total KL |
| --- | --- | --- | --- | --- |
| no warmup | 0.2249 at epoch 100 | 0.2246 | 2/2 | 8.58 |
| **warmup 10 of 100** | **0.2241 at epoch 100** | **0.2237** | 2/2 | 8.73 |

Read against the 32-dimensional pair above, this is the interesting part: at a two-dimensional latent
there is nothing to collapse, so both runs use both dimensions and the warmup moves the
reconstruction by 0.0009 nats. The warmup's value appears only where a latent has dimensions the
model can afford to abandon: at 32 dimensions it is the difference between 22 active dimensions and
12. A 2-D latent has no such choice to make, and a 2-D VAE is therefore a poor way to compare recipes
and a good way to draw a manifold.

## Measured: what the figures say on byclass

Read from the runs of the recipe above:

- **The atlas is a continuum, not 62 islands.** The silhouette of `z_mean` by class is ~0.01–0.02.
  That is what an unconditional VAE does: it is trained to reconstruct, not to classify, so classes
  overlap in `z` and the atlas shows class REGIONS. The class-separated pictures are the class cards
  and the morphs, which decode one class mean each.
- **The class cards are the honest per-class measure.** The confusable pairs cost the most: `c`/`C`,
  `i`/`I`, `j`/`J`, `o`/`O`, `p`/`P`, `s`/`S`, `u`/`U`, `v`/`V`, `w`/`W`, `x`/`X`, `y`/`Y`, `z`/`Z` and
  the `0`/`O`, `1`/`l` neighbourhoods are near-identical at 28x28, so a mean image of them is a blur
  in every class that shares a shape. Read the per-class BCE column, not the visual similarity.
- **The KL-per-dimension bar is the collapse detector.** A recipe whose bars sit under the 0.01-nats
  line is a recipe whose decoder ignores those dimensions; A above is the measured example (25 of 32
  dimensions inactive).
- **Prior against posterior is the generative verdict.** The MMD columns above are the number behind
  the three top rows of `prior_samples.png`: the closer row 1 to row 3, the more the model can be
  sampled from at all.

## Refusals

- `--emnist-variant` or `--emnist-root` with another `--dataset`: `ValueError` naming the flag,
  before anything loads.
- An EMNIST split that is not prepared: `FileNotFoundError` naming
  `python -m train convert emnist`.
- `plot_manifold_2d` on a latent that is not 2-D: `ValueError` naming the width (the run collects it
  in `failed` and writes the other figures).
- A bad option (a split outside `(0, 1)`, an unknown sampler): the model's or the loader's own
  refusal, raised before `fit`.

## Reproduce

```bash
# the two main runs (about 2.5 h each on an RTX 4090, one per GPU, in parallel)
COMMON="--dataset emnist --emnist-variant byclass --variant small --steps-per-depth 2 \
        --sampler gaussian --kl-loss-weight 0.001 --epochs 100 --batch-size 256 \
        --early-stop-monitor val_reconstruction_loss --patience 20 --viz-frequency 5"
MPLBACKEND=Agg .venv/bin/python -m train.vae.train_vae $COMMON --latent-dim 32 --gpu 0
MPLBACKEND=Agg .venv/bin/python -m train.vae.train_vae $COMMON --latent-dim 2  --gpu 1

# the same metric the probe used, on a run: MMD-to-real of prior samples, and a table down the arms
MPLBACKEND=Agg .venv/bin/python -m train.vae.evaluate_samplers --dataset emnist \
    --emnist-variant byclass --runs results/vae_vae_emnist_byclass_gaussian_<ts> \
    --out results/vae_sampler_compare_emnist_byclass
```

`run_sampler_comparison.py` drives two arms end to end and compares them (`compare_runs`), and
`evaluate_samplers.py` reads any trained arms and reports reconstruction, MMD-to-real, active units
and per-class diagnostics in one table.

## Tests

`tests/test_train/test_vae/test_train_vae.py`: the flags and the two refusals, the EMNIST split
against the handler's own for one seed, the whole figure suite on a tiny untrained model (every file,
the GIF's frames and duration, the diagnostics against the model's own numbers), a colour-shaped
input, and the collection of a figure that raises. The figure suite's numbers are checked against the
model's own forward pass, and the suite is measured once per run (`latent_diagnostics` is handed to
the figures, because a VAE's forward samples its latent and two passes are two slightly different
numbers).
