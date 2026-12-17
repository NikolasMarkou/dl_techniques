"""The figures of a finished square-root against softmax run, drawn from its saved fits.

``compare_parameterizations --figures`` is the only caller. Three figures, each with its measured
numbers in its titles and in ``figures.json``:

- ``room_maps.png``: what graph did each arm learn? The clones in use on walk 0, placed from
  their most likely transitions alone.
- ``room_errors.png``: where in the room are the wrong transitions? Per pose and action, the
  number of walks in which it is fully recovered.
- ``per_walk.png``: does the difference hold on every walk? The paired scores of the two arms,
  from ``summary.json``.

Nothing here trains, and nothing outside ``<run>/visualizations/`` is written. There are no
exception handlers: the caller passes the runner that keeps one failing figure from the others.
"""

import functools
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import matplotlib.collections
import matplotlib.colors
import matplotlib.lines
import matplotlib.patches
import numpy as np

from dl_techniques.utils.logger import logger
from train.neural_hmm import compare_parameterizations as cp
from train.neural_hmm import hmm_figures as hf

#: Layout length of a left or right turn; a forward move has length 1.
TURN_LENGTH: float = 0.5
#: The walk whose clone graphs ``room_maps.png`` draws.
MAP_WALK: int = 0

SYMBOL_NAMES = ("NW", "NE", "SW", "SE", "N wall", "S wall", "W wall", "E wall", "interior")
#: One color per symbol, none of them grey: the edges of the clone graphs are.
SYMBOL_COLORS = hf.state_colors(len(SYMBOL_NAMES))
_CORNER_COLORS = np.array([[0.85, 0.10, 0.10], [0.95, 0.80, 0.05], [0.10, 0.25, 0.85], [0.05, 0.70, 0.35]])


def cell_colors(cells: np.ndarray) -> np.ndarray:
    """Return the RGB of room cells ``row * COLS + col``: a blend of one color per room corner."""
    row = (np.asarray(cells) // cp.COLS / (cp.ROWS - 1))[..., None]
    col = (np.asarray(cells) % cp.COLS / (cp.COLS - 1))[..., None]
    nw, ne, sw, se = _CORNER_COLORS
    return (1 - row) * ((1 - col) * nw + col * ne) + row * ((1 - col) * sw + col * se)


def percent(part: int, whole: int) -> str:
    """Return ``part / whole`` in percent with one decimal, rounded down: 430/432 is 99.5%."""
    tenths = 1000 * part // whole if whole else 0
    return f"{tenths // 10}.{tenths % 10}%"


def columns(summary: Mapping[str, Any]) -> List[Tuple[str, str, Tuple[str, str, float, float]]]:
    """Return the compared fits as ``(key, title, (phase, arm, rate, lambda))``.

    :param summary: The run's ``summary.json``.
    :return: Softmax and square root at their selected rates, then square root plus consolidation.
    :raises ValueError: If the summary has no selected rate for an arm, or no consolidation phase.
    """
    rates = {arm: summary["selection"][arm]["rate"] for arm in cp.ARMS}
    if None in rates.values() or "consolidation" not in summary:
        raise ValueError(f"summary.json selects the rates {rates} and "
                         f"{'holds a' if 'consolidation' in summary else 'has no'} consolidation phase; "
                         "the room figures compare all three fits.")
    lam = cp.CONSOLIDATION_LAMBDAS[0]
    return [
        ("softmax", f"softmax, rate {rates['softmax']:g}", ("grid", "softmax", rates["softmax"], 0.0)),
        ("square_root", f"square root, rate {rates['square_root']:g}",
         ("grid", "square_root", rates["square_root"], 0.0)),
        ("consolidated", f"square root + consolidation {lam:g}",
         ("consolidation", cp.CONSOLIDATION_ARM, summary["consolidation"]["rate"], lam)),
    ]


def read_scores(directory: Path) -> Dict[Tuple[str, int, str, float, float], Dict[str, Any]]:
    """Return the complete lines of ``rows.jsonl`` by :func:`cp.row_key`, without touching the file.

    :param directory: The run directory.
    :return: The rows. A last line without its newline is ignored.
    """
    # DECISION plan-2026-12-16T123229-904e59a9/D-028
    # Do NOT read this file with cp.read_rows: that function TRUNCATES an unfinished last line,
    # which is right for resuming a run and wrong for drawing one. See decisions.md D-028.
    text = (directory / "rows.jsonl").read_text()
    rows = (json.loads(line) for line in text[:text.rfind("\n") + 1].splitlines())
    return {cp.row_key(row): row for row in rows}


def measure_fits(
        directory: Path, config: Mapping[str, Any], summary: Mapping[str, Any],
) -> Dict[str, List[Dict[str, np.ndarray]]]:
    """Reload every compared fit and diagnose its clones on the test walk.

    :param directory: The run directory.
    :param config: The run's ``config.json``, already checked against this code.
    :param summary: The run's ``summary.json``.
    :return: Per column key, one dict per walk: :func:`cp.clone_diagnostics` plus ``lengths``,
        the :func:`clone_graph` of the fit.
    :raises ValueError: If a reloaded fit does not count what its row in ``rows.jsonl`` counts.
    """
    rows = read_scores(directory)
    walks = cp.prepare_walks(config["seed"], config["walks"])
    clones = config["clones_per_symbol"]
    measured: Dict[str, List[Dict[str, np.ndarray]]] = {}
    for key, _, (phase, arm, rate, lam) in columns(summary):
        measured[key] = []
        for walk in range(config["walks"]):
            spec = cp.FitSpec(phase, walk, arm, rate, lam, 0, None)
            keep, supported = cp.clone_masks(walks.support[walk], clones)
            model = cp.CloneHMM(keep, clones, arm)
            model.build((None, cp.CHUNK_STEPS + 1))
            model.load_weights(directory / "fits" / spec.filename)
            p = cp.probabilities_of(model, keep)
            found = cp.clone_diagnostics(p, supported, walks.room, walks.test)
            row = rows[spec.key]
            counted = (int((found["status"] == 1).sum()), len(found["in_use"]))
            recorded = (row["pairs_recovered"], row["active_clones"])
            if counted != recorded:
                raise ValueError(
                    f"{spec.filename} reloads with {counted[0]} recovered transitions and {counted[1]} clones in "
                    f"use, but its row in rows.jsonl records {recorded[0]} and {recorded[1]}; nothing is drawn from it."
                )
            measured[key].append({**found, "lengths": clone_graph(p, supported, found["in_use"])})
        logger.info(f"{key}: {config['walks']} fits reloaded, counts equal to rows.jsonl")
    return measured


# ---------------------------------------------------------------------
# room_maps.png
# ---------------------------------------------------------------------


def clone_graph(p: np.ndarray, supported: np.ndarray, in_use: np.ndarray) -> np.ndarray:
    """Return the edge lengths of the graph of most likely transitions among the clones in use.

    :param p: ``(actions, K, K)`` transition probabilities.
    :param supported: ``(actions, K)``; a clone has no edge for an action it has no support for.
    :param in_use: ``(n,)`` ids of the clones that are nodes.
    :return: ``(n, n)`` symmetric lengths: ``TURN_LENGTH`` for a turn, 1 for a forward move (the
        shorter if both join two nodes), ``inf`` for no edge and on the diagonal.
    """
    node = np.full(p.shape[1], -1)
    node[in_use] = np.arange(len(in_use))
    lengths = np.full((len(in_use), len(in_use)), np.inf)
    for action, name in enumerate(cp.ACTIONS):
        source = np.flatnonzero(supported[action, in_use])
        target = node[p[action, in_use[source]].argmax(axis=1)]
        source, target = source[target >= 0], target[target >= 0]
        length = 1.0 if name == "forward" else TURN_LENGTH
        for i, j in ((source, target), (target, source)):
            np.minimum.at(lengths, (i, j), length)
    np.fill_diagonal(lengths, np.inf)
    return lengths


def cell_centres(poses: np.ndarray) -> np.ndarray:
    """Return the ``(n, 2)`` drawing position of each pose's cell, north up."""
    cells = np.asarray(poses) // 4
    return np.stack([cells % cp.COLS, -(cells // cp.COLS)], axis=1).astype(np.float64)


def room_maps_numbers(
        summary: Mapping[str, Any], measured: Mapping[str, Sequence[Mapping[str, np.ndarray]]],
) -> Dict[str, Any]:
    """The numbers of ``room_maps.png``: per column, the counts on walk ``MAP_WALK``."""
    out: Dict[str, Any] = {"walk": MAP_WALK, "columns": {}}
    for key, label, _ in columns(summary):
        fit = measured[key][MAP_WALK]
        out["columns"][key] = {
            "label": label, "pairs_recovered": int((fit["status"] == 1).sum()), "pairs": int(fit["status"].size),
            "clones_in_use": len(fit["in_use"]),
        }
    return out


def room_maps_titles(numbers: Mapping[str, Any]) -> Dict[str, str]:
    """The suptitle and, under each column key, that column's title."""
    titles = {"suptitle": (f"Walk {numbers['walk']}: the clones in use and their most likely transitions\n"
                           "laid out from the transitions alone; the clones' pose labels choose the orientation only")}
    for key, n in numbers["columns"].items():
        titles[key] = (f"{n['label']}\n{n['pairs_recovered']} of {n['pairs']} transitions recovered "
                       f"({percent(n['pairs_recovered'], n['pairs'])})\n{n['clones_in_use']} clones in use")
    return titles


def plot_room_maps(
        out_path: Path, titles: Mapping[str, str], summary: Mapping[str, Any],
        measured: Mapping[str, Sequence[Mapping[str, np.ndarray]]],
) -> None:
    """Draw the three clone graphs twice: colored by symbol, then by true cell."""
    symbol_of = cp.Room().symbol_of
    with hf._figure(out_path, titles["suptitle"], figsize=(20.0, 10.6)) as fig:
        fig.get_layout_engine().set(rect=(0, 0, 0.91, 1))
        axes = fig.subplots(2, 3)
        for column, (key, _, _) in enumerate(columns(summary)):
            fit = measured[key][MAP_WALK]
            pose = fit["label"][fit["in_use"]]
            points = hf.align_layout(hf.kamada_kawai_layout(fit["lengths"]), cell_centres(pose))
            i, j = np.nonzero(np.triu(np.isfinite(fit["lengths"]), k=1))
            forward = fit["lengths"][i, j] == 1.0
            mass = fit["occupancy"][fit["in_use"]]
            size = 14 + 70 * mass / mass.max(initial=1.0)
            for row, colors in enumerate((SYMBOL_COLORS[symbol_of[pose]], cell_colors(pose // 4))):
                ax = axes[row, column]
                for chosen, style in ((~forward, dict(colors="0.66", linewidths=0.5, alpha=0.55)),
                                      (forward, dict(colors="0.2", linewidths=0.75, alpha=0.6))):
                    ax.add_collection(matplotlib.collections.LineCollection(
                        np.stack([points[i[chosen]], points[j[chosen]]], axis=1), zorder=1, **style))
                ax.scatter(points[:, 0], points[:, 1], s=size, c=colors, edgecolors="black", linewidths=0.3, zorder=2)
                if row == 0:
                    ax.set_title(titles[key], fontsize=11)
                # "datalim" keeps the six axes one size, so the column titles share one height.
                ax.set_aspect("equal", adjustable="datalim")
                ax.axis("off")
                ax.margins(0.05)
        handles = [matplotlib.lines.Line2D([], [], marker="o", linestyle="", color=color, label=name)
                   for color, name in zip(SYMBOL_COLORS, SYMBOL_NAMES)]
        handles += [matplotlib.lines.Line2D([], [], color="0.2", label="forward"),
                    matplotlib.lines.Line2D([], [], color="0.66", label="turn")]
        axes[0, -1].legend(handles=handles, title="symbol of the cell", loc="upper left", bbox_to_anchor=(1.01, 1.0),
                           frameon=False, fontsize=9)
        key_ax = axes[1, -1].inset_axes((1.03, 0.62, 0.27, 0.27))
        key_ax.imshow(cell_colors(np.arange(cp.ROWS * cp.COLS).reshape(cp.ROWS, cp.COLS)))
        key_ax.set_xticks([])
        key_ax.set_yticks([])
        key_ax.set_title("true cell\n(north up)", fontsize=9)


# ---------------------------------------------------------------------
# room_errors.png
# ---------------------------------------------------------------------


def fully_recovered(fit: Mapping[str, np.ndarray], n_poses: int) -> Tuple[np.ndarray, np.ndarray]:
    """Read one fit's clone statuses per pose and action.

    :param fit: :func:`cp.clone_diagnostics` of the fit.
    :param n_poses: Poses of the room.
    :return: ``(full, covered)``. ``covered`` is ``(n_poses,)``: some clone in use has the pose as
        its label. ``full`` is ``(actions, n_poses)``: the pose is covered and EVERY such clone
        has the action recovered.
    """
    pose = fit["label"][fit["in_use"]]
    covered = np.bincount(pose, minlength=n_poses) > 0
    missed = np.stack([np.bincount(pose, weights=status != 1, minlength=n_poses) for status in fit["status"]])
    return covered[None] & (missed == 0), covered


def room_errors_numbers(
        summary: Mapping[str, Any], measured: Mapping[str, Sequence[Mapping[str, np.ndarray]]],
) -> Dict[str, Any]:
    """The numbers of ``room_errors.png``: per column, the walks behind every pose and action."""
    n_poses = cp.Room().n_poses
    out: Dict[str, Any] = {"columns": {}}
    for key, label, _ in columns(summary):
        full, covered = zip(*(fully_recovered(fit, n_poses) for fit in measured[key]))
        walks = np.sum(full, axis=0)
        never = ~np.any(covered, axis=0)
        out["walks"] = len(full)
        out["columns"][key] = {
            "label": label, "walks_recovered": walks.tolist(), "cells": int(walks.size),
            "cells_recovered_in_all_walks": int((walks == len(full)).sum()),
            "poses_never_in_use": np.flatnonzero(never).tolist(),
        }
    return out


def room_errors_titles(numbers: Mapping[str, Any]) -> Dict[str, str]:
    walks = numbers["walks"]
    scope = f"all {walks} walks" if walks > 1 else "the 1 walk"
    titles = {"suptitle": "Which transitions of the room are right? One wedge per pose and action"}
    for key, n in numbers["columns"].items():
        titles[key] = f"{n['label']}\nfully recovered in {scope}: {n['cells_recovered_in_all_walks']} of {n['cells']}"
        never = len(n["poses_never_in_use"])
        if never:
            titles[key] += f"\n{never} {'poses' if never > 1 else 'pose'} with no clone in use in any walk (hatched)"
    return titles


#: Corners of a cell, clockwise from north-west. Side ``h`` runs from corner ``h`` to ``h + 1``,
#: which for an agent facing heading ``h`` is from its left to its right.
_CORNERS = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
#: Actions in the order they lie along a side, from the agent's left to its right.
_ALONG_SIDE = ("left", "forward", "right")


def wedge(pose: int, action: int) -> np.ndarray:
    """Return the ``(3, 2)`` triangle of one pose and action in the room drawing.

    A cell is cut into four triangles, one per heading, on the side the agent faces; each is cut
    into three along that side: turn left, forward, turn right, as the agent sees them.
    """
    cell, heading = divmod(pose, 4)
    start, end = _CORNERS[heading], _CORNERS[(heading + 1) % 4]
    k = _ALONG_SIDE.index(cp.ACTIONS[action])
    triangle = np.array([[0.5, 0.5], start + (end - start) * k / 3, start + (end - start) * (k + 1) / 3])
    return triangle + [cell % cp.COLS, cp.ROWS - 1 - cell // cp.COLS]


def plot_room_errors(out_path: Path, titles: Mapping[str, str], numbers: Mapping[str, Any]) -> None:
    """Draw the room once per column, every wedge colored by its number of recovered walks."""
    walks = numbers["walks"]
    cmap = matplotlib.colors.ListedColormap(matplotlib.colormaps["RdYlBu"](np.linspace(0.04, 0.93, walks + 1)))
    norm = matplotlib.colors.BoundaryNorm(np.arange(walks + 2) - 0.5, walks + 1)
    with hf._figure(out_path, titles["suptitle"], figsize=(19.5, 6.0)) as fig:
        axes = fig.subplots(1, len(numbers["columns"]) + 1, width_ratios=[5] * len(numbers["columns"]) + [2.3])
        for ax, (key, column) in zip(axes, numbers["columns"].items()):
            counts = np.asarray(column["walks_recovered"])
            actions, poses = np.indices(counts.shape).reshape(2, -1)
            wedges = matplotlib.collections.PolyCollection(
                [wedge(q, a) for q, a in zip(poses, actions)], cmap=cmap, norm=norm, edgecolors="white", linewidths=0.4)
            wedges.set_array(counts.reshape(-1))
            ax.add_collection(wedges)
            for cell in range(cp.ROWS * cp.COLS):
                corner = (cell % cp.COLS, cp.ROWS - 1 - cell // cp.COLS)
                ax.add_patch(matplotlib.patches.Rectangle(corner, 1, 1, fill=False, edgecolor="0.25", linewidth=1.0))
            for pose in column["poses_never_in_use"]:
                for action in range(len(cp.ACTIONS)):
                    ax.add_patch(matplotlib.patches.Polygon(
                        wedge(pose, action), facecolor="white", edgecolor="0.45", hatch="////", linewidth=0.3))
            ax.set(xlim=(-0.03, cp.COLS + 0.03), ylim=(-0.03, cp.ROWS + 0.03))
            ax.set_title(titles[key], fontsize=10.5)
            ax.set_aspect("equal")
            ax.axis("off")
        legend = axes[-1]
        legend.axis("off")
        legend.set(xlim=(0, 1), ylim=(0, 2.6))
        legend.set_aspect("equal")
        legend.add_patch(matplotlib.patches.Rectangle((0.05, 1.55), 0.9, 0.9, fill=False, edgecolor="0.25"))
        for heading in range(4):
            for action in range(len(cp.ACTIONS)):
                triangle = (wedge(heading, action) - [0, cp.ROWS - 1]) * 0.9 + [0.05, 1.55]
                legend.add_patch(matplotlib.patches.Polygon(triangle, facecolor="0.95", edgecolor="0.6", linewidth=0.5))
                x, y = 0.2 * triangle[0] + 0.4 * triangle[1] + 0.4 * triangle[2]
                legend.text(x, y, cp.ACTIONS[action][0].upper(), ha="center", va="center", fontsize=8)
        legend.text(0.5, 1.45, "one cell: the triangle on a side\nis the agent facing that way (N up);\n"
                    "L turn left, F forward, R turn right", ha="center", va="top", fontsize=8.5)
        handles = [matplotlib.patches.Patch(color=cmap(n), label=f"{n} of {walks}") for n in range(walks, -1, -1)]
        handles.append(matplotlib.patches.Patch(facecolor="white", edgecolor="0.45", hatch="////",
                                                label="no clone in use"))
        legend.legend(handles=handles, title="walks in which it is\nfully recovered", loc="lower center",
                      bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=8.5, title_fontsize=9)


# ---------------------------------------------------------------------
# per_walk.png
# ---------------------------------------------------------------------

_PAIRED = ("softmax", "square_root")
_PANELS = (  # summary.json key, panel title, how its mean is printed
    ("recovered", "transitions recovered", lambda v: percent(int(v * 1e9), 10 ** 9)),
    ("test_nll_bits", "test NLL, bits per observation (log scale)", lambda v: f"{v:.4f}"),
    ("active_clones", "clones in use", lambda v: f"{v:.1f}"),
)


def per_walk_numbers(summary: Mapping[str, Any]) -> Dict[str, Any]:
    """The numbers of ``per_walk.png``, all of them read from ``summary.json``."""
    arms = summary["arms"]
    return {
        "bar": {key: summary["bar"].get(key) for key in ("outcome", "walks_with_more", "reason")},
        "walks": summary["walks"], "test_floor_bits": summary["floor"]["test_bits"],
        "values": {key: {arm: [fit[key] for fit in arms[arm]["walks"]] for arm in _PAIRED} for key, _, _ in _PANELS},
        "means": {key: {arm: arms[arm]["mean"].get(key) for arm in _PAIRED} for key, _, _ in _PANELS},
    }


def per_walk_titles(numbers: Mapping[str, Any]) -> Dict[str, str]:
    bar = numbers["bar"]
    if bar["walks_with_more"] is None:
        outcome = f"pre-registered bar {bar['outcome']}: {bar['reason']}"
    else:
        outcome = (f"pre-registered bar {bar['outcome']}: square root recovers more transitions than softmax "
                   f"on {bar['walks_with_more']} of {numbers['walks']} walks")
    titles = {"suptitle": f"Softmax against square root, walk by walk, each at its selected rate\n{outcome}"}
    for key, name, form in _PANELS:
        means = [numbers["means"][key][arm] for arm in _PAIRED]
        titles[key] = f"{name}\nmean {' to '.join('not finite' if m is None else form(m) for m in means)}"
    return titles


def plot_per_walk(out_path: Path, titles: Mapping[str, str], numbers: Mapping[str, Any]) -> None:
    """Draw one panel per score, each walk as one line from its softmax fit to its square-root fit."""
    walks = numbers["walks"]
    colors = hf.state_colors(walks)
    dodge = np.linspace(-0.07, 0.07, walks) if walks > 1 else np.zeros(1)
    with hf._figure(out_path, titles["suptitle"], figsize=(15.5, 5.4)) as fig:
        axes = fig.subplots(1, len(_PANELS))
        for ax, (key, _, _) in zip(axes, _PANELS):
            values = numbers["values"][key]
            scale = 100.0 if key == "recovered" else 1.0
            for walk in range(walks):
                pair = [np.nan if values[arm][walk] is None else scale * values[arm][walk] for arm in _PAIRED]
                ax.plot(np.arange(2) + dodge[walk], pair, color=colors[walk], marker="o", markersize=6.5,
                        linewidth=1.2, alpha=0.9, label=f"walk {walk}")
            ax.set_xticks([0, 1], ["softmax", "square root"])
            ax.set_xlim(-0.35, 1.35)
            ax.set_title(titles[key], fontsize=10.5)
            ax.grid(axis="y", alpha=0.3)
        axes[0].set_ylabel("% of the transitions of the clones in use")
        axes[0].axhline(100.0, color="0.5", linestyle=":", linewidth=0.9)
        floor = numbers["test_floor_bits"]
        axes[1].set_yscale("log")
        axes[1].axhline(floor, color="0.3", linestyle="--", linewidth=0.9, label=f"true model, {floor:.4f}")
        finite = [v for arm in _PAIRED for v in numbers["values"]["test_nll_bits"][arm] if v is not None]
        low, high = min(finite + [floor]), max(finite + [floor])
        axes[1].set_ylim(low / 1.25, high * 1.25)
        ticks = [t for t in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0) if low / 1.25 <= t <= high * 1.25]
        axes[1].set_yticks(ticks, [f"{t:g}" for t in ticks])
        axes[1].minorticks_off()
        axes[1].legend(handles=axes[1].lines[-1:], loc="center left", frameon=False, fontsize=9)
        axes[2].set_ylim(bottom=0)
        axes[2].legend(loc="lower left", frameon=False, fontsize=9)


# ---------------------------------------------------------------------
# The run's figures
# ---------------------------------------------------------------------


def write_room_figures(
        directory: Path, config: Mapping[str, Any], summary: Mapping[str, Any],
        runner: Callable[..., Dict[str, List[str]]],
) -> Dict[str, Any]:
    """Draw the three figures of a finished run and write their ``figures.json``.

    :param directory: The run directory; only its ``visualizations/`` is created or written.
    :param config: The run's ``config.json``, already checked against this code.
    :param summary: The run's ``summary.json``.
    :param runner: ``train_neural_hmm.render_figures``: it calls each renderer, and logs and
        records under its name the ones that raise.
    :return: The payload of ``figures.json``. A figure that failed is under ``failed``.
    """
    viz_dir = directory / "visualizations"
    viz_dir.mkdir(exist_ok=True)
    numbers: Dict[str, Any] = {}
    titles: Dict[str, str] = {}
    failures: Dict[str, str] = {}
    # One reload of the fits for both figures that need them; a reload that raises fails both.
    measured = functools.cache(lambda: measure_fits(directory, config, summary))

    def figure(name: str, measure: Callable[[], Dict[str, Any]], title: Callable[..., Dict[str, str]],
               plot: Callable[[Path, Mapping[str, str], Dict[str, Any]], None]) -> Callable[[], None]:
        def render() -> None:
            found = measure()
            text = title(found)
            plot(viz_dir / f"{name}.png", text, found)
            numbers[name], titles[name] = found, "\n".join(text.values())
        return render

    payload: Dict[str, Any] = {}

    def write_json() -> None:
        payload.update({
            # From what this call drew, not from the directory: an earlier --figures call may
            # have left the PNG of a figure that fails now.
            "written": sorted(f"{name}.png" for name in numbers), "failed": failures, "not_applicable": {},
            "numbers": numbers, "titles": titles,
            "settings": {"map_walk": MAP_WALK, "turn_length": TURN_LENGTH, "in_use_mass": cp.IN_USE_MASS},
        })
        hf.write_figures_json(viz_dir / "figures.json", payload)

    runner({
        "room_maps": figure("room_maps", lambda: room_maps_numbers(summary, measured()), room_maps_titles,
                            lambda out, text, _: plot_room_maps(out, text, summary, measured())),
        "room_errors": figure("room_errors", lambda: room_errors_numbers(summary, measured()), room_errors_titles,
                              plot_room_errors),
        "per_walk": figure("per_walk", lambda: per_walk_numbers(summary), per_walk_titles, plot_per_walk),
        # Last: it records what the renderers above wrote, and why any of them failed.
        "figures.json": write_json,
    }, viz_dir, failures)
    logger.info(f"figures written to {viz_dir}: {payload.get('written')}; failed: {sorted(failures)}")
    return payload
