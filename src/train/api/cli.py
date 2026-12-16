"""Command line entry of ``python -m train``.

Interface contract
------------------
``main(argv)`` takes the arguments after the program name and returns the
process exit code: 0 on success, 2 when a :class:`~train.api.errors.DLTrainError`
was raised. Any other exception propagates, so Python exits 1 with a
traceback. Help text goes to stdout, error text to stderr.

Commands are the rows of ``COMMANDS`` (``help``, ``list_tasks``,
``list_models``, ``export``, ``predict``, ``convert``), then the tasks in
:data:`train.api.registry.TASKS`. A task command with no arguments, or with a lone
help word, prints its config keys; any other arguments go to ``run_task``.
``list_*`` commands list instead of printing help, even when given ``help``.

``export model= out= format=``
    Load the run (a run directory, or a ``.keras`` file beside its record) and write it with
    :func:`train.api.exporting.export`; the input shape comes from ``task.json``. ``format``
    is one of ``train.api.exporting.FORMATS``. Every check that needs no model runs before
    the model is loaded and before TensorFlow is imported: the keys (none empty), that
    ``model`` exists, ``format``, the suffix of ``out``, and that ``out`` and
    ``<out>.task.json`` are free. The exported model takes inputs standardized with the run's
    mean and std and returns raw logits (D-068); a denoising model takes ``[0, 1]`` pixels at any size
    and returns the raw denoised image (``EXPORT_RULES`` of ``train.api.predictor``, which also
    refuses the cells of its table that do not hold); a forecasting model takes RAW windows ``(batch, lookback, channels)``
    and returns the forecast in the series' units (``ExportRule.served``, :func:`train.api.forecast_predictor.served`); a language
    model takes float32 token ids ``(batch, seq_len)`` and returns the next-token logits (:func:`train.api.text_predictor.export_note`),
    a text classifier the same ids and returns its class logits (:func:`train.api.text_predictor.classifier_export_note`);
    ``<out>.task.json`` is written beside it and
    the log says so. Exit 0 and ONLY the written path on stdout (whatever Keras prints while
    exporting goes to stderr, failed runs too), else 2.

``predict model= data= out=``
    ``data`` is an image file or a directory of images (searched recursively, hidden
    entries skipped, by the suffixes the folder loader reads, sorted by path). ``out`` is a
    new JSON file holding a list with one ``{"path", "labels", "scores"}`` object per image:
    every class, best first, the :class:`~train.api.predictor.Predictor`'s answer. An
    existing ``out`` (a dangling symlink included), or one under a file, is refused before
    the model is loaded. Exit 0, else 2.

    For a SEGMENTATION run (the record's ``task``) ``out`` is a new DIRECTORY instead: one
    ``<stem>.png`` per image (the class id of every pixel, at the size of that image after its EXIF
    orientation; 8 bit, 16 bit above 255 classes) and, written last, ``index.json`` with the class
    names and one ``{"path", "mask", "size"}`` per image
    (:func:`train.api.segmentation_predictor.write_predictions`). Two images with one stem are
    refused before the model is loaded, naming both; so is a record whose ``output`` is ``logits``.

    For a DENOISING run ``out`` is a new DIRECTORY too: one ``<stem>.png`` per image, at the size of that
    image (8 bit, grey or RGB as the model's channels), the raw denoised output clipped to ``[0, 1]`` and
    rounded to a byte (the one place it is clipped), and, written last, ``index.json`` with one
    ``{"path", "image", "size"}`` per image (:func:`train.api.denoising_predictor.write_predictions`). The
    whole image goes through the model in one pass; tiling (``tile``, ``tile_overlap``) is an argument of
    ``DenoisingPredictor.predict`` from Python, and a pass that runs out of memory says so.

    For a FORECASTING run ``data`` is one csv file (the last ``lookback`` rows of the record's value columns are one
    window), or a ``.npy`` or ``.npz`` file holding windows ``(L, C)`` or ``(N, L, C)`` in the series' own units, and
    ``out`` is a new JSON file with the lookback, the horizon, the channels, the ``point`` forecast ``(N, horizon,
    channels)``, the per-window ``flat`` flag (a flat window is forecast in the series' raw units) and, for a quantile head,
    the ``quantile_levels`` and the ``quantiles`` (:func:`train.api.forecast_predictor.write_predictions`). The record is read BEFORE the data is listed
    (``DATA_LISTERS``, D-012).

    For a DEPTH run ``out`` is a new DIRECTORY: one ``<stem>.npy`` per image, the float32 relative-disparity map at the
    size of that image (the image is resized to the trained size, standardized as in training, and the map resized back),
    and, written last, ``index.json`` with one ``{"path", "file", "size"}`` per image
    (:func:`train.api.depth_predictor.write_predictions`). Two images with one stem are refused before the model is loaded.

    For a PRETRAIN run ``out`` is a new DIRECTORY: one ``<stem>.npy`` per image, the float32 ``(N, width)``
    patch-token embeddings of the backbone (``N = (side / patch_size)^2``, BEiT's class-token row dropped; the image
    is resized to the trained side and standardized as the evaluation stream does), and, written last, ``index.json``
    with one ``{"path", "file", "shape"}`` per image (:func:`train.api.pretrain_predictor.write_predictions`). Two
    images with one stem are refused before the model is loaded.

    For a BEIT_TOKENIZER run ``out`` is a new DIRECTORY: one ``<stem>.npy`` per image, the int32 ``(grid, grid)`` code grid
    (``grid = side / patch_size``: the index of the nearest codebook entry of each patch cell, row-major; the image is resized to the
    trained side and standardized as the evaluation stream does), and, written last, ``index.json`` with one
    ``{"path", "file", "shape"}`` per image (:func:`train.api.tokenizer_predictor.write_predictions`). Two images with one stem are
    refused before the model is loaded.

    For a DINO run ``out`` is a new DIRECTORY: one ``<stem>.npy`` per image, the float32 ``(embedding_dim,)`` CLS embedding of the student
    (the post-final-norm token the k-NN probe scores, never the projection head's output; the image is resized to the trained side and
    standardized as the evaluation stream does), and, written last, ``index.json`` with one ``{"path", "file", "shape"}`` per image
    (:func:`train.api.dino_predictor.write_predictions`). Two images with one stem are refused before the model is loaded.

    For an OBJECT_DETECTION run ``out`` is a new DIRECTORY: one ``<stem>.npy`` per image, the float32 ``(n, 6)`` detections ``x1, y1, x2, y2, score, class``
    in the ORIGINAL pixels of that image (the image is stretched onto the trained square, run through the model one image at a time, decoded with the
    record's score threshold and non-maximum suppression, and mapped back), and, written last, ``index.json`` with the columns, the class names and one
    ``{"path", "file", "shape", "count"}`` per image (:func:`train.api.detection_predictor.write_predictions`). Two images with one stem are refused
    before the model is loaded.

    For a LANGUAGE-MODEL run ``data`` is one ``.txt`` file (one document per line) or one ``.jsonl`` file (a ``{"text": ...}``
    object per line), and ``out`` is a new JSON file with one ``{"index", "n_tokens", "mean_nll", "perplexity", "next_tokens"}``
    per document (:func:`train.api.text_predictor.write_predictions`); a file that cannot be read as documents is refused before the
    model is loaded. For a TEXT-CLASSIFICATION run ``data`` is the same file and ``out`` is a new JSON list with one
    ``{"index", "labels", "scores"}`` per document, the class names best first and their probabilities, as for an image
    (:func:`train.api.text_predictor.write_labels`).

``convert <dataset> key=value ...``
    Writes a source dataset as index masks and CSV listings the segmentation task reads, outside the
    source tree, resumably and without deleting (:mod:`train.api.convert`; ``ade20k``, ``coco``). Exit 0 and ONLY
    the output directory on stdout, else 2.

``export`` and ``predict`` take exactly their keys (no ``config=``, no nested key), a bare command or
a lone help word prints them, and the help path imports no TensorFlow.

``parse_dotlist(tokens)``
    :param tokens: ``key=value`` tokens; dots nest, ``config=path.yaml`` is special.
    :return: ``(config_path or None, nested dict of raw strings)``.
    :raises ConfigValidationError: one line per bad token (no ``=``, empty key,
        empty segment, repeated key, a key that is both a value and a prefix).

``coerce(annotation, text, dotted_path)``
    :return: ``text`` converted by ``annotation``.
    :raises ConfigError: when the text does not fit; the message is the same
        line :func:`~train.api.config.validate` writes.

``coerce_mapping(cls, raw)``
    :param cls: a :class:`~train.api.config.StrictConfig` subclass.
    :param raw: the nested dict from :func:`parse_dotlist`.
    :return: a nested dict of typed values, ready for ``validate``.
    :raises ConfigValidationError: every unknown key and every bad value at once.

``run_task(config_class, function, args)``
    Parse, coerce, merge over ``config=``, run ``validate`` on the merged
    mapping, call ``function(**mapping)`` and return 0 when ``result.success``
    else 1. ``function`` is the keyword-only function a Python caller uses
    (D-008); it validates again, but a bad file or a missing key is refused
    here with exit 2 before any signature can raise a ``TypeError``.

Coercion rules (the text is the whole token after the first ``=``):

* ``float``: decimal or exponent form (``3e-4``, ``1E-3``, ``.5``), finite.
* ``int``: ``-?[0-9]+`` only (the YAML loader reads the same pattern); ``5.0``,
  ``1_000`` and a digit string past the interpreter's limit are refused.
* ``bool``: ``true`` or ``false`` only.
* ``str``: verbatim, so ``no`` stays ``"no"``.
* ``Optional``: ``null`` or ``none`` (any case) gives ``None``.
* list, tuple, dict, group: JSON text; NaN and Infinity are refused.
* a path-form group (``data``, marked with ``PATH_FORM`` in its field metadata):
  text that does not open a JSON object is the path of a YAML file holding the
  group, from the command line and from a ``config=`` file alike (the Python
  function accepts the same form); ``run_task`` reads the file, and an
  unreadable file or a bad key in it is a ``ConfigError``. The file and dotted
  keys are LAYERS of the one group (``layer_command_line``, one rule for every task):
  ``data=data.yaml data.max_samples=100`` takes the file and puts the dotted keys
  over it, key by key; the file's ``format`` reads the keys when they state none;
  a ``config=`` file's ``data: path`` layers the same way, and a command-line file
  replaces the config file's group. A key given twice on the command line, a file
  twice, or a file with a JSON object for the group, is a repeated key.
* untyped (``Any``) values: JSON, then ``null`` or ``none`` (any case) as
  ``None``, then a finite float (``.5``, ``010``), else the text. Write
  ``'"none"'`` for the string.

Import rule
-----------
This module is on the help path, which must stay under one second. Its
module scope therefore imports only the standard library and
``dl_techniques.utils.logger``. Anything heavy (TensorFlow, Keras,
``train.common``, ``dl_techniques.models``, ``yaml``) is imported inside the
function that needs it.
"""

# DECISION plan-2026-10-30T132432-a865fa08/D-012: module scope stays stdlib plus
# the logger. Do NOT import train.common, dl_techniques.models, keras,
# tensorflow or yaml here: train.common's eager __init__ loads TensorFlow
# (about 4.2 s) and the help path must finish in under 1 s.
import collections.abc
import contextlib
import dataclasses
import difflib
import json
import logging
import math
import re
import sys
import textwrap
import typing
from pathlib import Path
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    List,
    Literal,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)

from dl_techniques.utils.logger import logger

from . import registry
from .config import (
    PATH_FORM,
    TAG,
    StrictConfig,
    candidate_groups,
    describe_annotation,
    invalid_value_message,
    load_yaml_mapping,
    merge,
    parse_int,
    parse_json,
    unknown_key_message,
    unknown_tag_message,
    validate,
)
from .errors import ConfigError, ConfigValidationError, DLTrainError
from .forecast_predictor import FLAT_WINDOW_EXPORT_NOTE
from .predictor import (
    BEIT_TOKENIZER, CLASSIFICATION, CLASSIFICATION_EXPORT_REFUSALS, DENOISING, DEPTH, DETECTION, DINO, FORECASTING, LANGUAGE_MODEL, PRETRAIN,
    SEGMENTATION, TEXT_CLASSIFICATION, known_tasks_line, record_beside,
)
from .pretrain_predictor import EXPORT_REFUSALS as PRETRAIN_EXPORT_REFUSALS

# ---------------------------------------------------------------------

PROGRAM = "python -m train"
HELP_WORDS = ("help", "-h", "--help")
VERBOSE_FLAGS = ("-v", "--verbose")

# ---------------------------------------------------------------------


class Command(NamedTuple):
    """One row of the command table.

    :param name: the word typed after ``python -m train``.
    :param summary: the one-line description shown in the help text.
    :param run: called with the arguments after the command name; returns an exit code.
    """

    name: str
    summary: str
    run: Callable[[List[str]], int]


def _write_help(_args: List[str]) -> int:
    """Print the help text derived from :data:`COMMANDS` and the task registry."""
    lines = [
        f"usage: {PROGRAM} <command> [key=value ...]",
        f"       {PROGRAM} <command> help",
        "",
        "commands:",
    ]
    width = max(len(name) for name in COMMANDS)
    for command in COMMANDS.values():
        lines.append(f"  {command.name.ljust(width)}  {command.summary}")
    tasks = registry.list_tasks()
    if tasks:
        width = max(len(spec.name) for spec in tasks)
        lines += ["", "tasks:"]
        lines += [f"  {spec.name.ljust(width)}  {spec.summary}" for spec in tasks]
    lines += [
        "",
        "options:",
        "  -v, --verbose  log at DEBUG level",
        "  -h, --help     show this help",
        "",
    ]
    sys.stdout.write("\n".join(lines))
    return 0


def _is_help_request(args: List[str]) -> bool:
    """Return whether ``args`` is empty or one help word (``help``, ``-h``, ``--help``)."""
    return not args or (len(args) == 1 and args[0] in HELP_WORDS)


def _list_tasks(args: List[str]) -> int:
    """Print the registered tasks, one ``name  summary`` line each."""
    if not _is_help_request(args):
        raise ConfigError(
            f"list_tasks takes no arguments, got: {' '.join(args)}"
        )
    tasks = registry.list_tasks()
    if not tasks:
        sys.stdout.write("no tasks are registered\n")
        return 0
    width = max(len(spec.name) for spec in tasks)
    sys.stdout.write(
        "".join(f"{spec.name.ljust(width)}  {spec.summary}\n" for spec in tasks)
    )
    return 0


def _list_models(args: List[str]) -> int:
    """Print ``family/variant`` names, one per line; ``task=<name>`` filters.

    This imports the model families' variant tables, so it is not on the help
    path. ``list_models`` with a help word lists, like ``list_tasks``.
    """
    task = None
    if not (len(args) == 1 and args[0] in HELP_WORDS):
        config_path, raw = parse_dotlist(args)
        if config_path is not None:
            raise ConfigError("list_models takes only task=<name>, not config=")
        for key in raw:
            if key != "task":
                raise ConfigError(unknown_key_message("", key, ["task"]))
        task = raw.get("task")
        if task is not None and not isinstance(task, str):
            raise ConfigError("list_models: 'task' takes one name, not a nested key")
    names = registry.list_models(task)
    if not names:
        scope = f" for task {task!r}" if task else ""
        sys.stdout.write(f"no models are registered{scope}\n")
        return 0
    sys.stdout.write("".join(f"{name}\n" for name in names))
    return 0


class Option(NamedTuple):
    """One key of a command that is not a task: its name and its help text."""

    key: str
    help: str


EXPORT_OPTIONS = (
    Option("model", "a run directory (its best_model.keras) or a .keras file beside its task.json"),
    Option("out", "the file or directory to write; it must not exist (<out>.task.json is written beside it)"),
    Option("format", "keras, saved_model, tflite or onnx"),
)
EXPORT_NOTES = (
    "input contract: the exported model takes float32 images (batch, height, width, channels)",
    "with pixels scaled to [0, 1] and then standardized, (x - mean) / std, using the mean and",
    "std in <out>.task.json; it returns raw logits (no softmax). A classification model gives one",
    "score per class name in that file for each image: (batch, classes). A segmentation model gives",
    "one score per class per pixel: (batch, height, width, classes), at the input_size in that file",
    "(height and width are fixed to it, the batch is free); the mask is the argmax over the last",
    "axis, after the caller resizes the scores to the picture. mixed_float16 runs differ from Keras",
    "by up to about 1e-4 in onnx. Refused with the reason: "
    + ", ".join(f"{fmt} of {family}" for family, fmt in CLASSIFICATION_EXPORT_REFUSALS) + ".",
    "",
    "a denoising model takes float32 images (batch, height, width, channels) with pixels in [0, 1]:",
    "no mean, no std and no sigma input (it is blind to the noise level), and the file's height and width",
    "are free. It returns the denoised image RAW, at the input's size, NOT clipped to [0, 1] (clip it",
    "yourself where a picture is made). Pad each side to a multiple of size_multiple (in <out>.task.json;",
    "reflect padding) before calling and crop the result after: a U-Net family fails on another size.",
    "Refused with the reason: a tflite file of a U-Net family (a fixed-shape file is silently wrong at",
    "another size), and an onnx file of scunet with a free height and width (it runs only at multiples of 64).",
    "",
    "a forecasting model takes RAW float32 windows (batch, lookback, channels) in the series' own units",
    "(lookback and channels are in <out>.task.json; there is no standardization to do) and returns the forecast",
    "(batch, horizon, channels) in the same units. A quantile head gives {point, quantiles} from keras and",
    "saved_model and the point alone from tflite and onnx. A timestral file takes ONE window per call. Refused with",
    "the reason: tflite of timestral, and onnx of xlstm, ets and timestral. A tflite of tirex, xlstm or ets needs the",
    "Flex delegate (select TF operators). A window whose std is not above max(1.18e-38, scale_floor * mean|x|) is flat: it has no",
    "scale and is forecast in the raw units (the model's output at about zero input added to the last level, which means little",
    "where the series' unit is far from 1), in the file and in predict alike; both",
    *textwrap.wrap(
        f"{FLAT_WINDOW_EXPORT_NOTE}. The exported .keras file is not a run: predict takes the run directory.",
        width=120, break_on_hyphens=False, break_long_words=False,
    ),
    "The forecaster's .keras file names ServedForecaster, a class of the train package, which the wheel does not ship:",
    "it loads only where the train package is importable (the source tree on the path, or an editable install).",
    "",
    "a depth model takes float32 images (batch, height, width, 3) at the input_size in <out>.task.json only: the",
    "file is written at the size the model trained at, another size is refused in saved_model, tflite and onnx (a keras",
    "file is the trained model itself and ignores input_shape; the batch is free). Scale the pixels",
    "to [0, 1] and standardize them with the ImageNet mean and std, (x - mean) / std, after resizing the picture to",
    "that size. It returns (batch, height, width, 1) relative disparity: larger is nearer, defined up to scale and",
    "shift per image, not metric depth; resize the map back to the picture yourself (predict does both resizes).",
    "Every format is written; measured against Keras on a vit_s at 252 px, the files differ by at most 1.3e-5 of",
    "the map's largest value (tflite; saved_model and onnx less).",
    "",
    "a pretrain model takes float32 images (batch, height, width, 3) at the input_size in <out>.task.json only",
    "(another size is refused in every format, keras included; the batch is free), scaled to [0, 1] and standardized",
    "with the mean and std there, (x - mean) / std, after a bilinear resize of the picture to that size. It returns",
    "the backbone's patch-token embeddings (batch, N, width), N = (height / patch_size) x (width / patch_size) rows",
    "in row-major order, BEiT's class-token row dropped. Refused with the reason: "
    + ", ".join(f"{fmt} of {family}" for family, fmt in PRETRAIN_EXPORT_REFUSALS) + ".",
    "",
    "a language model takes float32 token ids (batch, seq_len) at the seq_len in <out>.task.json only (another length is refused in",
    "every format, keras included; the batch is free): each id a whole number written as a float (3.0, not 3; the model casts in",
    "its graph, so ids below 2^24 are exact) from the tokenizer of the run (its encoding, vocab_size and pad_id are in <out>.task.json).",
    "It returns the raw next-token logits (batch, seq_len, vocab_size): the row at position i scores the id after the i-th. Right-pad",
    "a shorter text with the pad id and read the real positions only (the model is causal, so the padding cannot change them).",
    "Every format is written; measured on valid ids against the model (untrained: a tiny one, and one at the 50,261-id vocabulary) the",
    "files differ by at most 5e-7 of the largest logit (tflite is written with built-in operators, keras is exact).",
    "",
    "a text classifier takes float32 token ids (batch, seq_len) at the seq_len in <out>.task.json only, as a language model does (each id a",
    "whole number written as a float, from the tokenizer in that file): a row is the [CLS] id, the first seq_len - 1 ids of the text and the pad",
    "id up to the length, and the model derives its padding mask from the pad id. It returns the raw logits (batch, classes), one per class",
    "name in that file, in that order (no softmax). Every format is written; measured on valid rows against the model (untrained, bert and gpt2",
    "at the tiny scale and at the 50,261-id vocabulary, logits of 0.05 to 0.4) the files differ by at most 2e-7 (tflite: built-in operators).",
    "",
    "a tokenizer takes float32 images (batch, height, width, 3) at the input_size in <out>.task.json only (another size is refused in every",
    "format, keras included; the batch is free), scaled to [0, 1] and standardized with the mean and std there, (x - mean) / std, after a",
    "bilinear resize of the picture to that size. It returns int32 code ids (batch, height / patch_size, width / patch_size): for each patch",
    "cell, in row-major order, the index of the nearest entry of its codebook (num_embeddings in that file). Every format is written, and each",
    "gave Keras's code at every position measured; a position whose two nearest codes are within float32 rounding of each other can take the",
    "other one in a file, which is the limit of an argmin, not of a format. The .keras file holds a layer of the train package (the wheel does",
    "not ship it), so it loads only where train is importable.",
    "",
    "a dino model takes float32 images (batch, height, width, 3) at the input_size in <out>.task.json only (another size is refused in every",
    "format, keras included; the batch is free), scaled to [0, 1] and standardized with the mean and std there, (x - mean) / std, after a",
    "bilinear resize of the picture to that size. It returns the student's CLS embedding (batch, embedding_dim), the vector the k-NN probe scores:",
    "not the projection head's output, and no teacher. Every format is written, and each file differs from Keras by at most 1e-4 of the larger of 1",
    "and the largest embedding value on the images the export checks. The .keras file holds library layers only, so it loads without the train",
    "package; a SavedModel (and the directory beside a tflite file) also holds the training model's weights, the teacher's and the heads', so it is",
    "several times the size of the other files.",
    "",
    "a detector takes float32 images (batch, height, width, 3) at the input_size in <out>.task.json only (another size is refused in every format, keras",
    "included; the batch is free), with pixels scaled to [0, 1] and nothing else. It returns (batch, anchors, 4 + classes): per anchor the box x1, y1, x2, y2",
    "normalized to [0, 1] of the image side (not clipped) and one sigmoid score per class name in that file. It is NOT a list of detections: the score",
    "threshold, non-maximum suppression (decode in that file), the clip and the multiply by the picture's own width and height are the caller's (predict does",
    "them). keras and saved_model are written, each equal to Keras on the check batch; tflite is written only when its own check against the served",
    "function passes (built-in operators; a refused cell exits 2, writes no .tflite and no record, and leaves the SavedModel it was converted from beside",
    "it); onnx is refused with the reason (Keras 3.8 lowers every grouped convolution to an XLA function that tf2onnx cannot convert, so the file would not",
    "load). The .keras file names ServedDecode, a class of the train package, so it loads only where train is importable.",
)
PREDICT_OPTIONS = (
    Option("model", "a run directory (its best_model.keras) or a .keras file beside its task.json"),
    Option("data", "an image file, or a directory of images (searched recursively); a forecasting model takes a csv file or a .npy or .npz array of windows; a language model or a text-classification model a .txt file (one document per line) or a .jsonl file (a {\"text\": ...} object per line)"),
    Option("out", "a new .json file; it must not exist (a segmentation model writes a new directory of PNG masks and an index.json there; a denoising model a directory of PNG images and an index.json; a forecasting model one JSON file of forecasts; a depth model a directory of float32 .npy relative-disparity maps and an index.json; a pretrain model a directory of float32 .npy patch-token embeddings (N, width) and an index.json; a tokenizer a directory of int32 .npy code grids (the code of each patch cell, row-major) and an index.json; a dino model a directory of float32 .npy CLS embeddings (width,) and an index.json; a detection model a directory of float32 .npy arrays (n, 6) of x1, y1, x2, y2, score, class in the original pixels of each image and an index.json; a language model one JSON file with n_tokens, mean_nll, perplexity and the five most likely next tokens of each document; a text-classification model one JSON list of the class names and scores of each document)"),
)


def _write_command_help(
    name: str, summary: str, options: Sequence[Option], notes: Sequence[str] = ()
) -> int:
    """Print the usage and the keys of an ``export`` or ``predict`` command."""
    width = max(len(o.key) for o in options)
    lines = [
        f"usage: {PROGRAM} {name} " + " ".join(f"{o.key}=<{o.key}>" for o in options),
        "",
        summary,
        "",
        "keys (all required):",
        *[f"  {o.key.ljust(width)}  {o.help}" for o in options],
        "",
        *([*notes, ""] if notes else []),
    ]
    sys.stdout.write("\n".join(lines))
    return 0


def _command_values(
    name: str, args: List[str], options: Sequence[Option]
) -> Dict[str, str]:
    """Return the text of each of ``options`` given in ``args``.

    :raises ConfigValidationError: naming every unknown or nested key and every missing key.
    :raises ConfigError: for ``config=``, which these commands do not read.
    """
    config_path, raw = parse_dotlist(args)
    if config_path is not None:
        raise ConfigError(f"{name} takes no config=; give {', '.join(o.key for o in options)}")
    names = [o.key for o in options]
    errors: List[str] = []
    for key, value in raw.items():
        if key not in names:
            errors.append(unknown_key_message("", key, names))
        elif not isinstance(value, str):
            errors.append(f"{key!r} takes one value, not sub-keys.")
    errors += [f"Missing required key {key!r}." for key in names if key not in raw]
    errors += [f"Invalid value for {key!r}: it is empty." for key in names if raw.get(key) == ""]
    if errors:
        raise ConfigValidationError(errors)
    return {key: raw[key] for key in names}


def _existing_model_path(text: str) -> Path:
    """Return the path ``text`` names, which must exist (checked before TensorFlow is imported)."""
    path = Path(text)
    if not path.exists():
        raise ConfigError(
            f"Invalid value for 'model': {path} does not exist; give a run directory, or a "
            ".keras file beside a task.json"
        )
    return path


def _export(args: List[str]) -> int:
    """Run ``export model= out= format=``; see the module docstring."""
    if _is_help_request(args):
        return _write_command_help(
            "export", COMMANDS["export"].summary, EXPORT_OPTIONS, EXPORT_NOTES
        )
    values = _command_values("export", args, EXPORT_OPTIONS)
    from .exporting import check_target, export

    # DECISION plan-2026-10-30T132432-a865fa08/D-064: the model path and the target are checked
    # BEFORE ``load_model``, and the traced shape is ``task.json``'s ``input_shape``. Do NOT load
    # first and let ``export`` refuse (a bad ``out`` would cost a TensorFlow import and a model
    # load), and do NOT ask the model for its shape (a ViT has no ``inputs``). The model path
    # comes first: ``check_target`` imports tf2onnx (and so TensorFlow) for ``onnx``.
    model_path = _existing_model_path(values["model"])
    target = check_target(values["out"], values["format"], with_record=True)
    from .predictor import EXPORT_RULES, load_model

    # DECISION plan-2026-10-30T132432-a865fa08/D-068: stdout carries ONLY the written path, so
    # ``OUT=$(python -m train export ...)`` works. Keras prints "Saved artifact at ..." and the
    # endpoint list to stdout whatever ``verbose`` says; do NOT filter those lines, send the
    # whole call's stdout to stderr (an exception included, the context restores it).
    with contextlib.redirect_stdout(sys.stderr):
        loaded = load_model(model_path)
        written = export(
            model=loaded.model,
            out=target,
            format=values["format"],
            input_shape=EXPORT_RULES[loaded.record["task"]].shape_of(loaded.record),
            record=loaded.record,
        )
    sys.stdout.write(f"{written}\n")
    return 0


def _convert(args: List[str]) -> int:
    """Run ``convert <dataset> key=value ...``; see :mod:`train.api.convert`."""
    # The module is imported here so the help path loads none of it (D-012).
    from .convert import run_convert

    return run_convert(args)


def _image_files(data: Path) -> List[Path]:
    """Return the image files ``data`` names: the file itself, or a directory's, sorted.

    :raises ConfigError: for a path that is neither, or a directory holding no image.
    """
    from train.common.classification_data import IMAGE_SUFFIXES

    # DECISION plan-2026-10-30T132432-a865fa08/D-064: a directory is searched RECURSIVELY. Do NOT
    # list only its top level: a folder of class directories (the layout the folder loader reads)
    # would then hold "no image". The suffixes are the loader's own, not a second list.
    if data.is_file():
        return [data]
    found = sorted(
        item
        for item in data.rglob("*")
        if item.is_file()
        and item.suffix.lower() in IMAGE_SUFFIXES
        and not any(part.startswith(".") for part in item.relative_to(data).parts)
    )
    if not found:
        raise ConfigError(
            f"Invalid value for 'data': {data} holds no image ({', '.join(IMAGE_SUFFIXES)})"
        )
    return found


def _predict(args: List[str]) -> int:
    """Run ``predict model= data= out=``; see the module docstring."""
    if _is_help_request(args):
        return _write_command_help("predict", COMMANDS["predict"].summary, PREDICT_OPTIONS)
    values = _command_values("predict", args, PREDICT_OPTIONS)
    from .exporting import check_free

    out = Path(values["out"])
    check_free(out, "out", "predict")
    model_path = _existing_model_path(values["model"])
    data = Path(values["data"])
    if not data.exists():
        raise ConfigError(f"Invalid value for 'data': {data} does not exist")
    # The task is read from the record alone, so what only the files and the record decide is refused
    # before the model is loaded (D-064): a stem two images share, an output a PNG cannot hold.
    # DECISION plan-2026-11-13T105600-3a8319ef/D-012
    # The record is read BEFORE the data is listed, and the data is listed by the TASK's lister (DATA_LISTERS), not by
    # ``_image_files``: a forecasting run must not be told "holds no image". Do NOT list images first "because the image tasks
    # always did" (the one corner that changes is a missing record together with an empty image directory: the record is said
    # first now), and do NOT branch on the task here.
    record = record_beside(model_path)
    # DECISION plan-2026-11-10T095307-d483ffab/D-006: one writer per task, found in PREDICT_WRITERS.
    # Do NOT branch on the task here (``if task == SEGMENTATION``): a third task is one more row.
    writer = PREDICT_WRITERS.get(record["task"])
    if writer is None:
        raise ConfigError(known_tasks_line(record["task"], PREDICT_WRITERS, "predict"))
    lister = DATA_LISTERS.get(record["task"])
    if lister is None:
        raise ConfigError(known_tasks_line(record["task"], DATA_LISTERS, "the data lister of predict"))
    return writer(model_path, record, lister(data), out)


def _predict_labels(model_path: Path, record: Mapping[str, Any], files: List[Path], out: Path) -> int:
    """Write the class names and scores of ``files`` as one JSON list into the new file ``out``."""
    from .predictor import CHUNK, load_model

    predictor = load_model(model_path)
    entries: List[Dict[str, Any]] = []
    for start in range(0, len(files), CHUNK):
        chunk = files[start : start + CHUNK]
        answer = predictor.predict([str(file) for file in chunk])
        entries += [
            {"path": str(file), "labels": labels, "scores": scores}
            for file, labels, scores in zip(chunk, answer["labels"], answer["scores"])
        ]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x") as handle:
        json.dump(entries, handle, indent=2)
        handle.write("\n")
    sys.stdout.write(f"{out}\n")
    return 0


def _predict_masks(model_path: Path, record: Mapping[str, Any], files: List[Path], out: Path) -> int:
    """Write the masks of ``files`` as PNGs and an index into the new directory ``out``."""
    from .predictor import load_model
    from .segmentation_predictor import check_png_output, mask_names, write_predictions

    check_png_output(record)
    mask_names(files)
    write_predictions(load_model(model_path), files, out)
    sys.stdout.write(f"{out}\n")
    return 0


def _predict_images(model_path: Path, record: Mapping[str, Any], files: List[Path], out: Path) -> int:
    """Write the denoised images of ``files`` as PNGs and an index into the new directory ``out``."""
    from .denoising_predictor import check_png_output, write_predictions
    from .predictor import load_model
    from .segmentation_predictor import mask_names

    check_png_output(record)
    mask_names(files)
    write_predictions(load_model(model_path), files, out)
    sys.stdout.write(f"{out}\n")
    return 0


def _forecast_files(data: Path) -> List[Path]:
    """Return ``[data]``: a csv, a ``.npy`` or a ``.npz`` file; a directory or another suffix is refused by name."""
    from .forecast_predictor import list_data

    return list_data(data)


def _predict_forecasts(model_path: Path, record: Mapping[str, Any], files: List[Path], out: Path) -> int:
    """Write the forecasts of the one file ``files`` holds as one JSON file into the new path ``out``."""
    from .forecast_predictor import read_data, write_predictions
    from .predictor import load_model

    source = read_data(files[0])  # a file that cannot be read is refused before the model is loaded
    write_predictions(load_model(model_path), files[0], source, out)
    sys.stdout.write(f"{out}\n")
    return 0


def _predict_disparity(model_path: Path, record: Mapping[str, Any], files: List[Path], out: Path) -> int:
    """Write the relative-disparity maps of ``files`` as ``.npy`` arrays and an index into the new directory ``out``."""
    from .depth_predictor import ARRAY_SUFFIX, write_predictions
    from .predictor import load_model
    from .segmentation_predictor import mask_names

    mask_names(files, ARRAY_SUFFIX)  # two images with one stem are refused before the model is loaded
    write_predictions(load_model(model_path), files, out)
    sys.stdout.write(f"{out}\n")
    return 0


def _predict_embeddings(model_path: Path, record: Mapping[str, Any], files: List[Path], out: Path) -> int:
    """Write the patch-token embeddings of ``files`` as ``.npy`` arrays and an index into the new directory ``out``."""
    from .depth_predictor import ARRAY_SUFFIX
    from .predictor import load_model
    from .pretrain_predictor import write_predictions
    from .segmentation_predictor import mask_names

    mask_names(files, ARRAY_SUFFIX)  # two images with one stem are refused before the model is loaded
    write_predictions(load_model(model_path), files, out)
    sys.stdout.write(f"{out}\n")
    return 0


def _predict_codes(model_path: Path, record: Mapping[str, Any], files: List[Path], out: Path) -> int:
    """Write the code grids of ``files`` as ``.npy`` arrays and an index into the new directory ``out``."""
    from .depth_predictor import ARRAY_SUFFIX
    from .predictor import load_model
    from .segmentation_predictor import mask_names
    from .tokenizer_predictor import write_predictions

    mask_names(files, ARRAY_SUFFIX)  # two images with one stem are refused before the model is loaded
    write_predictions(load_model(model_path), files, out)
    sys.stdout.write(f"{out}\n")
    return 0


def _predict_features(model_path: Path, record: Mapping[str, Any], files: List[Path], out: Path) -> int:
    """Write the CLS embeddings of ``files`` as ``.npy`` arrays and an index into the new directory ``out``."""
    from .depth_predictor import ARRAY_SUFFIX
    from .dino_predictor import write_predictions
    from .predictor import load_model
    from .segmentation_predictor import mask_names

    mask_names(files, ARRAY_SUFFIX)  # two images with one stem are refused before the model is loaded
    write_predictions(load_model(model_path), files, out)
    sys.stdout.write(f"{out}\n")
    return 0


def _predict_detections(model_path: Path, record: Mapping[str, Any], files: List[Path], out: Path) -> int:
    """Write the detections of ``files`` as ``(n, 6)`` ``.npy`` arrays and an index into the new directory ``out``."""
    from .depth_predictor import ARRAY_SUFFIX
    from .detection_predictor import write_predictions
    from .predictor import load_model
    from .segmentation_predictor import mask_names

    mask_names(files, ARRAY_SUFFIX)  # two images with one stem are refused before the model is loaded
    write_predictions(load_model(model_path), files, out)
    sys.stdout.write(f"{out}\n")
    return 0


def _text_files(data: Path) -> List[Path]:
    """Return ``[data]``: a ``.txt`` or a ``.jsonl`` file; a directory or another suffix is refused by name."""
    from .text_predictor import list_data

    return list_data(data)


def _predict_documents(model_path: Path, record: Mapping[str, Any], files: List[Path], out: Path) -> int:
    """Write the answers for the documents of the one file ``files`` holds as one JSON file into the new path ``out``."""
    from .predictor import load_model
    from .text_predictor import read_documents, write_predictions

    documents = read_documents(files[0])  # a file that cannot be read is refused before the model is loaded
    write_predictions(load_model(model_path), files[0], documents, out)
    sys.stdout.write(f"{out}\n")
    return 0


def _predict_labelled_documents(model_path: Path, record: Mapping[str, Any], files: List[Path], out: Path) -> int:
    """Write the class names and scores of the documents of the one file ``files`` holds as one JSON list into the new path ``out``."""
    from .predictor import load_model
    from .text_predictor import read_documents, write_labels

    documents = read_documents(files[0])  # a file that cannot be read is refused before the model is loaded
    write_labels(load_model(model_path), documents, out)
    sys.stdout.write(f"{out}\n")
    return 0


#: What ``predict`` lists from ``data=``, per task: ``lister(data) -> files``. The image tasks list images (recursively); a
#: forecasting run takes one csv or numpy file and a language or text-classification run one ``.txt`` or ``.jsonl`` file. The keys are those of
#: :data:`PREDICT_WRITERS`.
DATA_LISTERS: Dict[str, Callable[[Path], List[Path]]] = {
    CLASSIFICATION: _image_files,
    SEGMENTATION: _image_files,
    DENOISING: _image_files,
    FORECASTING: _forecast_files,
    DEPTH: _image_files,
    PRETRAIN: _image_files,
    LANGUAGE_MODEL: _text_files,
    TEXT_CLASSIFICATION: _text_files,
    BEIT_TOKENIZER: _image_files,
    DINO: _image_files,
    DETECTION: _image_files,
}

#: What ``predict`` writes, per task: ``writer(model_path, record, files, out) -> exit code``. A task
#: that can be loaded (a row in every table of ``train.api.predictor.TASK_TABLES``) and predicted
#: with has one row here; the keys are the task words of ``train.api.predictor``, which imports no
#: TensorFlow at module scope.
PREDICT_WRITERS: Dict[str, Callable[[Path, Mapping[str, Any], List[Path], Path], int]] = {
    CLASSIFICATION: _predict_labels,
    SEGMENTATION: _predict_masks,
    DENOISING: _predict_images,
    FORECASTING: _predict_forecasts,
    DEPTH: _predict_disparity,
    PRETRAIN: _predict_embeddings,
    LANGUAGE_MODEL: _predict_documents,
    TEXT_CLASSIFICATION: _predict_labelled_documents,
    BEIT_TOKENIZER: _predict_codes,
    DINO: _predict_features,
    DETECTION: _predict_detections,
}


def _field_help_lines(cls: Type[StrictConfig], prefix: str = "", overrides: Optional[Mapping[str, str]] = None) -> List[str]:
    """Return one ``key  type  help [default]`` line per leaf key of ``cls``.

    ``overrides`` maps a dotted key to the help its task gives it in place of its group's; ``None`` reads the config class's
    ``HELP_OVERRIDES`` (a task has none unless its stream says something a shared group's help cannot, D-050).
    """
    if overrides is None:
        overrides = getattr(cls, "HELP_OVERRIDES", {})
    hints = typing.get_type_hints(cls)
    lines: List[str] = []
    for item in dataclasses.fields(cls):
        if not item.init:
            continue
        key = f"{prefix}.{item.name}" if prefix else item.name
        annotation = hints[item.name]
        if isinstance(annotation, type) and issubclass(annotation, StrictConfig):
            lines += _field_help_lines(annotation, key, overrides)
            continue
        members = typing.get_args(annotation) if typing.get_origin(annotation) is Union else ()
        if members and all(isinstance(m, type) and issubclass(m, StrictConfig) for m in members):
            # A union of groups (``data``): the keys of each member, told apart by ``format``.
            for member in members:
                lines += _field_help_lines(member, key, overrides)
            continue
        if item.default is not dataclasses.MISSING:
            default = f" [default: {item.default!r}]"
        elif item.default_factory is not dataclasses.MISSING:
            default = f" [default: {item.default_factory()!r}]"
        else:
            default = " [required]"
        text = overrides.get(key, item.metadata.get("help", ""))
        lines.append(f"  {key}  ({describe_annotation(annotation)})  {text}{default}")
    return lines


def _write_task_help(spec: registry.TaskSpec) -> int:
    """Print the keys of a task's config, nested keys written with dots."""
    lines = [
        f"usage: {PROGRAM} {spec.name} [config=path.yaml] [key=value ...]",
        "",
        spec.summary,
        "",
        "keys (dots reach a group, as in optim_args.lr=3e-4):",
        *_field_help_lines(spec.load_config_class()),
        "",
        "A mapping given on the command line is merged into the one in config=,",
        "so model_args={} adds nothing and does not clear a file's model_args;",
        "edit the file to drop a key.",
        "",
    ]
    sys.stdout.write("\n".join(lines))
    return 0


def _run_registered_task(spec: registry.TaskSpec, args: List[str]) -> int:
    """Run a registered task; a bare command or a lone help word prints its keys."""
    if not args or (len(args) == 1 and args[0] in HELP_WORDS):
        return _write_task_help(spec)
    return run_task(spec.load_config_class(), spec.load_function(), args)


# One table drives dispatch and the help text, so help never lists a command
# that does not exist (D-007). Registered tasks are looked up after it (D-029).
COMMANDS: Dict[str, Command] = {
    command.name: command
    for command in (
        Command("help", "show this help", _write_help),
        Command("list_tasks", "list the registered tasks", _list_tasks),
        Command("list_models", "list family/variant names, task=<name> filters", _list_models),
        Command("export", "write a trained run as keras, saved_model, tflite or onnx", _export),
        Command("predict", "label the images in a file or directory with a trained run", _predict),
        Command("convert", "write a source dataset (ade20k, coco as index masks and CSV listings; emnist as one .npz per split)", _convert),
    )
}


def main(argv: Sequence[str]) -> int:
    """Run one command line and return the exit code.

    :param argv: the arguments after the program name.
    :return: 0 on success, 2 on a :class:`DLTrainError`.
    """
    args = [token for token in argv if token not in VERBOSE_FLAGS]
    if len(args) != len(argv):
        logger.setLevel(logging.DEBUG)
    # DECISION plan-2026-10-30T132432-a865fa08/D-009: catch DLTrainError only.
    # Do NOT widen this to ``except Exception: return 2``: the failed-run
    # censuses reject a broad handler in a ``main`` that has no
    # ``if __name__`` block, and an unexpected failure must reach the user as
    # a traceback with exit code 1, Ctrl-C included.
    try:
        _register_builtins()
        return _dispatch(args)
    except DLTrainError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2


def _register_builtins() -> None:
    """Register the built-in families and tasks (idempotent, imports no TensorFlow).

    ``main`` does this itself, so ``train.api.main([...])`` from Python lists and
    dispatches exactly what ``python -m train`` does (review-iter-3 concern 22): both
    registrations hold ``"module:attr"`` text and import no model or task code, which
    ``test_cli_help_allocates_nothing`` pins for the help path. A row already in
    the registry is left alone.
    """
    # DECISION plan-2026-10-30T132432-a865fa08/D-071: `main` registers, not `__main__`. Do NOT
    # move this back into `__main__.py` (a Python caller of `train.api.main` then gets
    # "unknown command 'image_classification'" for the only task there is), and do NOT make
    # it a module-level call in this file (the registries are swapped by tests and must stay
    # empty at import).
    from .recipes import register_builtin_models
    from .tasks import register_builtin_tasks

    register_builtin_models()
    register_builtin_tasks()


# DECISION plan-2026-11-24T073336-98c9aac5/D-013: `train.api.list_tasks`/`list_models` are these
# two, not the registry's. Do NOT point the `_LAZY` rows back at `.registry` (a fresh Python
# caller then gets [] and "none registered"), and do NOT register inside `registry.list_*` (its
# empty-registry tests swap the tables and must see them empty).
def list_tasks() -> List[registry.TaskSpec]:
    """Register the built-ins, then return :func:`train.api.registry.list_tasks`."""
    _register_builtins()
    return registry.list_tasks()


def list_models(task: Optional[str] = None) -> List[str]:
    """Register the built-ins, then return :func:`train.api.registry.list_models` for ``task``."""
    _register_builtins()
    return registry.list_models(task)


def _dispatch(args: List[str]) -> int:
    """Pick the command named by ``args[0]`` and run it."""
    if not args or args[0] in HELP_WORDS:
        if args[1:]:
            raise ConfigError(
                f"{args[0]} takes no arguments, got: {' '.join(args[1:])}"
            )
        return COMMANDS["help"].run([])
    command = COMMANDS.get(args[0])
    if command is not None:
        return command.run(args[1:])
    # DECISION plan-2026-10-30T132432-a865fa08/D-029: a task is a registry row,
    # not a COMMANDS row. Do NOT add one hand-written Command per task: the
    # exit-code tests inject a TaskSpec and expect __main__ to dispatch it.
    task = registry.TASKS.get(args[0])
    if task is None:
        raise ConfigError(_unknown_command_message(args[0]))
    return _run_registered_task(task, args[1:])


def _unknown_command_message(name: str) -> str:
    """Build the unknown-command text, with a suggestion when one is close."""
    message = f"unknown command {name!r}."
    close = difflib.get_close_matches(name, [*COMMANDS, *registry.TASKS], n=1)
    if close:
        message += f" Did you mean {close[0]!r}?"
    return message + f" Run '{PROGRAM} help' for the list."


# ---------------------------------------------------------------------
# Dotlist parsing
# ---------------------------------------------------------------------

CONFIG_KEY = "config"


class FileLayer(dict):
    """The raw tree of a path-form group given as a FILE and, perhaps, with dotted keys.

    ``data=data.yaml data.max_samples=100`` is one group in two layers: the file (``.file``, its
    path as typed) is the base and the items (the dotted keys, raw text) are what the command line
    puts over it. :func:`parse_dotlist` builds it only for the names it is given in ``file_keys``;
    :func:`layer_command_line` unwraps it and nothing else ever sees one.
    """

    file: str = ""


def _insert(
    tree: Dict[str, Any], key: str, text: str, errors: List[str]
) -> None:
    """Place ``text`` at the nested position ``key`` names, or append to ``errors``."""
    segments = key.split(".")
    node = tree
    for depth, segment in enumerate(segments[:-1]):
        child = node.get(segment)
        if child is None:
            child = node[segment] = {}
        elif not isinstance(child, dict):
            prefix = ".".join(segments[: depth + 1])
            errors.append(
                f"Repeated key {prefix!r}: it is given a value and also as "
                f"{key!r}."
            )
            return
        node = child
    last = segments[-1]
    existing = node.get(last)
    if existing is None:
        node[last] = text
    elif isinstance(existing, FileLayer):
        errors.append(
            f"Repeated key {key!r}: it is given as a file and also as a JSON object."
        )
    elif isinstance(existing, dict):
        errors.append(
            f"Repeated key {key!r}: it is given a value and also with "
            f"sub-keys (as '{key}.<name>')."
        )
    else:
        errors.append(f"Repeated key {key!r}: give each key once.")


def _is_file_text(text: str) -> bool:
    """Whether the text of a path-form key names a file: it does not open a JSON object."""
    return not text.lstrip().startswith("{")


def _insert_file(tree: Dict[str, Any], key: str, text: str, errors: List[str]) -> None:
    """Place the file ``text`` of the path-form ``key`` under its dotted keys, or append to ``errors``."""
    existing = tree.get(key)
    if existing is None or (isinstance(existing, dict) and not isinstance(existing, FileLayer)):
        layer = FileLayer(existing or {})
        layer.file = text
        tree[key] = layer
    elif isinstance(existing, FileLayer):
        errors.append(f"Repeated key {key!r}: give each key once.")
    else:
        errors.append(f"Repeated key {key!r}: it is given as a JSON object and also as a file.")


def parse_dotlist(
    tokens: Sequence[str], file_keys: Collection[str] = ()
) -> Tuple[Optional[str], Dict[str, Any]]:
    """Split ``key=value`` tokens into a ``config=`` path and a nested dict.

    A token is split at its first ``=``, so a value may hold further ``=``.
    Every value stays a raw string; :func:`coerce_mapping` types them.

    A key named in ``file_keys`` (a path-form group such as ``data``) may be given a FILE (a value
    that does not open a JSON object) AND dotted keys (``data=data.yaml data.max_samples=100``):
    its entry is then a :class:`FileLayer`. Without ``file_keys`` every such pair is a repeated key,
    which is what a caller that has no file groups wants.

    :param tokens: the arguments after the command name.
    :param file_keys: the top-level keys that take a file as well as dotted keys.
    :return: ``(config_path or None, nested dict of raw strings)``.
    :raises ConfigValidationError: naming every bad token.
    """
    errors: List[str] = []
    config_path: Optional[str] = None
    tree: Dict[str, Any] = {}
    for token in tokens:
        key, separator, text = token.partition("=")
        if not separator:
            errors.append(f"Argument {token!r} is not key=value.")
        elif not key:
            errors.append(f"Argument {token!r} has an empty key.")
        elif "" in key.split("."):
            errors.append(f"Key {key!r} has an empty segment.")
        elif key == CONFIG_KEY:
            if config_path is not None:
                errors.append(f"Repeated key {CONFIG_KEY!r}: give each key once.")
            elif not text:
                errors.append(f"{CONFIG_KEY!r} needs a file path.")
            else:
                config_path = text
        elif key in file_keys and _is_file_text(text):
            _insert_file(tree, key, text, errors)
        else:
            _insert(tree, key, text, errors)
    if errors:
        raise ConfigValidationError(errors)
    return config_path, tree


# ---------------------------------------------------------------------
# Coercion
# ---------------------------------------------------------------------

_NONE_TYPE = type(None)
_NULL_WORDS = ("null", "none")
_FLOAT = re.compile(r"[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?")

#: ``_convert`` returns ``(value, None)`` on success and ``(None, note)`` on
#: failure, where ``note`` is text appended to the error line (often empty).
#: A tuple, not an exception, because ``cli.py`` holds no handler but
#: ``DLTrainError`` and a Union tries several members in turn.
_Converted = Tuple[Any, Optional[str]]


def _json_container(text: str, container: type) -> _Converted:
    value, reason = parse_json(text)
    if reason is not None:
        return None, f": {reason}"
    if not isinstance(value, container):
        return None, f": the JSON text is not a {container.__name__}"
    return value, None


def _untyped(text: str) -> Any:
    """Type a value nothing declares: JSON, then a finite float, else the text."""
    value, reason = parse_json(text)
    if reason is None:
        return value
    if text.lower() in _NULL_WORDS:
        return None
    if _FLOAT.fullmatch(text):
        number = float(text)
        if math.isfinite(number):
            return number
    return text


def _convert(annotation: Any, text: str) -> _Converted:
    """Convert ``text`` by ``annotation``; see :data:`_Converted` for the return shape."""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if annotation is Any:
        return _untyped(text), None
    if annotation is _NONE_TYPE or annotation is None:
        if text.lower() in _NULL_WORDS:
            return None, None
        return None, ""
    if origin is Literal:
        for choice in args:
            if isinstance(choice, str):
                if text == choice:
                    return choice, None
                continue
            value, note = _convert(type(choice), text)
            if note is None and value == choice:
                return choice, None
        return None, ""
    if origin is Union:
        for member in args:
            if typing.get_origin(member) is Literal:
                value, note = _convert(member, text)
                if note is None:
                    return value, None
        if _NONE_TYPE in args and text.lower() in _NULL_WORDS:
            return None, None
        for member in args:
            if member is _NONE_TYPE or typing.get_origin(member) is Literal:
                continue
            value, note = _convert(member, text)
            if note is None:
                return value, None
        return None, ""
    if annotation is bool:
        if text in ("true", "false"):
            return text == "true", None
        return None, ""
    # DECISION plan-2026-10-30T132432-a865fa08/D-002: int and float are read
    # by their own pattern, never one through the other. Do NOT write
    # ``int(float(text))`` or ``float(text)`` bare: ``epochs=5.0`` and
    # ``epochs=1_000`` must be refused for an int field, and ``float("1_000")``,
    # ``float("nan")`` and ``float("inf")`` would all be accepted.
    if annotation is int:
        number, note = parse_int(text)
        return (number, None) if note is None else (None, note)
    if annotation is float:
        if not _FLOAT.fullmatch(text):
            return None, ""
        number = float(text)
        if not math.isfinite(number):
            return None, ": not a finite number"
        return number, None
    if annotation is str:
        return text, None
    if isinstance(annotation, type) and issubclass(annotation, StrictConfig):
        return _json_container(text, dict)
    if origin in (list, tuple, collections.abc.Sequence):
        return _json_container(text, list)
    if origin in (dict, collections.abc.Mapping):
        return _json_container(text, dict)
    raise TypeError(
        f"train.api.cli cannot coerce the annotation {annotation!r}; "
        "add a case to _convert"
    )


def _takes_json(annotation: Any) -> bool:
    """Whether some member of ``annotation`` is a list, mapping or group, which the command line writes as JSON."""
    return any(
        typing.get_origin(member) in (list, tuple, dict, collections.abc.Sequence, collections.abc.Mapping)
        or (isinstance(member, type) and issubclass(member, StrictConfig))
        for member in _members(annotation)
    )


def _json_hint(annotation: Any, text: str, note: str) -> str:
    """Return ``note`` plus how a list or mapping is written, for a token that looks like one but is not JSON.

    JSON of the wrong shape (a mapping for a list) keeps its own reason and gets no hint.

    ``class_names=[pet,background]`` is the usual attempt: the list is JSON (``'["pet","background"]'``,
    quoted for the shell) for every key of every task, a string inside it is quoted.
    """
    # DECISION plan-2026-10-31T180033-2faf890a/D-087
    # The rule stays "a list is JSON" for every key of every task; classification has no list-of-text
    # key at all. Do NOT teach the coercer to read `[a,b]` as a list of text: `[1,2]` and `[a,b]` would
    # follow different rules and a text that holds a comma could not be written. The message says how
    # (review-iter-3 concern 8: step 32 lost an attempt to it).
    if text.lstrip()[:1] in ("[", "{") and _takes_json(annotation) and parse_json(text)[1] is not None:
        return (
            f"{note}; a list or a mapping is written as JSON, with every text quoted, e.g. "
            "'[\"a\",\"b\"]' (single quotes around it for the shell)"
        )
    return note


def coerce(annotation: Any, text: str, dotted_path: str) -> Any:
    """Convert ``text`` as ``annotation`` demands.

    :param annotation: a field annotation.
    :param text: the raw command line text.
    :param dotted_path: the key, for the error line.
    :raises ConfigError: when the text does not fit.
    """
    value, note = _convert(annotation, text)
    if note is not None:
        raise ConfigError(
            invalid_value_message(dotted_path, annotation, text, _json_hint(annotation, text, note))
        )
    return value


def _members(annotation: Any) -> List[Any]:
    if typing.get_origin(annotation) is Union:
        return list(typing.get_args(annotation))
    return [annotation]


def _coerce_value(
    annotation: Any, raw: Any, path: str, errors: List[str]
) -> Any:
    """Coerce one node of the raw tree: a leaf string or a nested dict."""
    if isinstance(raw, str):
        value, note = _convert(annotation, raw)
        if note is not None:
            errors.append(
                invalid_value_message(path, annotation, raw, _json_hint(annotation, raw, note))
            )
        return value
    groups = [
        member
        for member in _members(annotation)
        if isinstance(member, type) and issubclass(member, StrictConfig)
    ]
    if groups:
        # A union of groups (``data``) is told apart by its ``format`` key.
        candidates = candidate_groups(groups, raw)
        if not candidates:
            errors.append(unknown_tag_message(path, groups, raw))
            return None
        return _coerce_group(candidates[0], raw, path, errors)
    if annotation is Any:
        return {
            key: _coerce_value(Any, value, f"{path}.{key}", errors)
            for key, value in raw.items()
        }
    for member in _members(annotation):
        if typing.get_origin(member) in (dict, collections.abc.Mapping):
            member_args = typing.get_args(member)
            value_type = member_args[1] if len(member_args) == 2 else Any
            return {
                key: _coerce_value(value_type, value, f"{path}.{key}", errors)
                for key, value in raw.items()
            }
    errors.append(invalid_value_message(path, annotation, raw))
    return None


def _coerce_group(
    cls: Type[StrictConfig], raw: Mapping[str, Any], prefix: str, errors: List[str]
) -> Dict[str, Any]:
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls) if f.init}
    names = list(fields)
    result: Dict[str, Any] = {}
    for key, value in raw.items():
        if key not in names:
            errors.append(unknown_key_message(prefix, key, names))
            continue
        path = f"{prefix}.{key}" if prefix else key
        if _is_path_text(fields[key], value):
            # A group that also takes a file path (``data=data.yaml``) keeps the text
            # as a path: run_task loads the file, as the Python function does.
            result[key] = value
            continue
        result[key] = _coerce_value(hints[key], value, path, errors)
    return result


def _is_path_text(field: dataclasses.Field, value: Any) -> bool:
    """Return whether ``value`` is the path form of a ``path_form`` group field.

    :param field: the field being coerced.
    :param value: its raw token: text, or a nested dict.
    :return: ``True`` for text that does not open a JSON object, on a field whose
        metadata carries :data:`~train.api.config.PATH_FORM`.
    """
    return (
        bool(field.metadata.get(PATH_FORM))
        and isinstance(value, str)
        and not value.lstrip().startswith("{")
    )


def _expand_path_forms(cls: Type[StrictConfig], mapping: Mapping[str, Any]) -> Dict[str, Any]:
    """Return ``mapping`` with each path-form field's text replaced by the file's mapping.

    :raises ConfigError: for a file that cannot be read, from ``load_yaml_mapping``.
    """
    expanded = dict(mapping)
    for field in path_form_fields(cls):
        value = expanded.get(field.name)
        if isinstance(value, str):
            expanded[field.name] = _read_path_form(field, value)
    return expanded


def coerce_mapping(cls: Type[StrictConfig], raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Type a raw dotlist tree by the fields of ``cls``.

    :param cls: the config class the tree is meant for.
    :param raw: the nested dict from :func:`parse_dotlist`.
    :return: a nested dict of typed values; ``validate`` still has the last word.
    :raises ConfigValidationError: naming every unknown key and bad value.
    """
    errors: List[str] = []
    result = _coerce_group(cls, raw, "", errors)
    if errors:
        raise ConfigValidationError(errors)
    return result


# ---------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------


def path_form_fields(cls: Type[StrictConfig]) -> List[dataclasses.Field]:
    """Return the fields of ``cls`` that take a file as well as dotted keys (``data``)."""
    return [field for field in dataclasses.fields(cls) if field.metadata.get(PATH_FORM)]


def _read_path_form(field: dataclasses.Field, path: str) -> Dict[str, Any]:
    """Return the mapping in ``path``, read as ``field`` says (its own reader, or plain YAML)."""
    reader = field.metadata[PATH_FORM]
    return reader(path) if callable(reader) else load_yaml_mapping(path)


def layer_command_line(
    cls: Type[StrictConfig], config_path: Optional[str], raw: Mapping[str, Any]
) -> Dict[str, Any]:
    """Put the command line over the ``config=`` file, one rule for every group that takes a file.

    The layers, lowest first: the ``config=`` file; a group's FILE (``data: data.yaml`` in the
    config file, then ``data=data.yaml`` on the command line, which replaces the config file's
    whole group); the command line's dotted keys (``data.max_samples=100``), which win key by
    key. A group's ``format`` that the dotted keys do not state is the one the lower layers
    have, so ``data=data.yaml data.max_samples=100`` reads the ``100`` as the file's format does; a
    ``format`` the dotted keys state that differs from the lower layer's is refused, naming both.
    A key given twice on the command line is already refused by :func:`parse_dotlist`.

    :param cls: the task's config class.
    :param config_path: the ``config=`` path or ``None``.
    :param raw: the nested dict of :func:`parse_task_arguments`.
    :return: the typed mapping, still to be validated.
    :raises ConfigError: for an unreadable file, an unknown key, a value of the wrong type, or a dotted
        ``format`` that differs from the one a lower layer states.
    """
    # DECISION plan-2026-11-03T221936-98b866fb/D-021
    # One merge for the config file, a group's file and the dotted keys, here and nowhere else.
    # Do NOT make parse_dotlist read the file (it is the help path's parser and does no I/O), do
    # NOT coerce the dotted keys before the lower layers are read (a group that is a tagged union is
    # told apart by its `format`, and a coercion that does not know the file's format reads the keys
    # as the FIRST member and refuses `data.train_csv` as unknown), and do NOT let the command line's
    # text replace the file's mapping (the pre-D-021 merge dropped a config file's `data: path` for
    # any dotted key).
    mapping = load_yaml_mapping(config_path) if config_path is not None else {}
    overrides = dict(raw)
    fields = path_form_fields(cls)
    for field in fields:
        if isinstance(overrides.get(field.name), FileLayer):
            mapping.pop(field.name, None)  # replaced as a whole: its file is never read
    mapping = _expand_path_forms(cls, mapping)
    for field in fields:
        layer = overrides.get(field.name)
        if isinstance(layer, FileLayer):
            mapping[field.name] = _read_path_form(field, layer.file)
            overrides[field.name] = dict(layer)
        below = mapping.get(field.name)
        keys = overrides.get(field.name)
        if isinstance(keys, dict) and isinstance(below, Mapping) and isinstance(below.get(TAG), str):
            if TAG not in keys:
                overrides[field.name] = {TAG: below[TAG], **keys}
            elif keys[TAG] != below[TAG]:
                # DECISION plan-2026-11-03T221936-98b866fb/D-025
                # A format stated over a lower layer that states another one is refused HERE, naming
                # both formats. Do NOT let the merge run: the lower layer's keys (`train_csv`) stay in
                # the group, validation then refuses one of them as unknown, and the message names a
                # key the user never typed.
                raise ConfigError(
                    f"Invalid value for '{field.name}.{TAG}': {field.name}.{TAG}={keys[TAG]} is given over a "
                    f"{below[TAG]} {field.name} (the file or the config= file), whose keys would stay in "
                    f"the group; give a {keys[TAG]} {field.name} file, or drop the file and give every "
                    f"{field.name} key on the command line"
                )
    return merge(mapping, coerce_mapping(cls, overrides))


def parse_task_arguments(
    config_class: Type[StrictConfig], args: Sequence[str]
) -> Tuple[Optional[str], Dict[str, Any]]:
    """Split the arguments of a task command: :func:`parse_dotlist` with the file groups of ``config_class``.

    This is the ONE parser of a task's command line: :func:`run_task` calls it, and so does the guard
    that holds every README command to the same rule (``test_the_knob_docs_name_real_keys``).

    :param config_class: the task's config class; its path-form groups take a file and dotted keys.
    :param args: the arguments after the command name.
    :return: ``(config_path or None, nested dict of raw strings)``, to :func:`layer_command_line`.
    :raises ConfigValidationError: naming every bad token and every key given twice.
    """
    return parse_dotlist(args, [field.name for field in path_form_fields(config_class)])


def run_task(
    config_class: Type[StrictConfig],
    function: Callable[..., Any],
    args: List[str],
) -> int:
    """Run one task command line.

    ``config=path.yaml`` loads first and the command line merges on top
    (:func:`layer_command_line`: a group's file, then its dotted keys).

    :param config_class: the task's config class; it types the dotlist.
    :param function: the keyword-only task function, called with the merged mapping.
    :param args: the arguments after the command name.
    :return: 0 when ``result.success`` is true, else 1.
    :raises ConfigError: for a bad token, key, value or config file.
    """
    config_path, raw = parse_task_arguments(config_class, args)
    # DECISION plan-2026-10-30T132432-a865fa08/D-034: a file is not coerced, so
    # it can hold an unknown key, a missing required key or a non-string key.
    # Do NOT leave that to the keyword-only signature: it raises TypeError,
    # which exits 1, the code for a failed run.
    # A path-form field (``data=data.yaml``, or ``data: data.yaml`` in a config file) is
    # read in `layer_command_line`, so a bad file or key is refused with exit 2 like any other.
    mapping = layer_command_line(config_class, config_path, raw)
    validate(config_class, mapping)
    result = function(**mapping)
    return 0 if result.success else 1
