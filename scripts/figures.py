"""Draw the charts of the README from the results files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from benchmark import load_result
from kadry.settings import DEFAULT, METHODS

IMAGES = Path(__file__).resolve().parents[1] / "images"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, MUTED, LINE = "#191919", "#666666", "#e4e4e4"
PALE_AQUA, PALE_GREY = "#a5e5d6", "#d4d4d4"

NAMES = {
    "bm25": "BM25",
    "ngrams": "Character n-grams",
    "classifier": "Classifier on n-grams",
    "minilm": "MiniLM",
    "e5-small": "E5 small",
    "mmlw-e5-small": "MMLW E5 small",
    "mmlw-roberta-base": "MMLW RoBERTa",
}
NAMES |= {name: f"{NAMES[name[:-7]]} + n-grams" for name in METHODS if name.endswith("+ngrams")}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.edgecolor": "#cccccc",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 150,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def headline(figure: Figure, title: str, subtitle: str) -> None:
    """Title and subtitle above the plot, aligned with the left edge."""
    height = figure.get_figheight()
    figure.text(0.01, 1 + 0.36 / height, title, fontsize=14, fontweight="bold", va="bottom")
    figure.text(0.01, 1 + 0.28 / height, subtitle, color=MUTED, va="top", linespacing=1.4)


def save(figure: Figure, name: str) -> None:
    figure.savefig(IMAGES / name, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)


def percent_axis(axes: Axes, which: str = "x") -> None:
    axis = axes.xaxis if which == "x" else axes.yaxis
    axis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes.grid(axis="x" if which == "x" else "y", color=LINE, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(length=0)


def methods(benchmark: Any) -> None:
    rows = sorted(METHODS, key=lambda name: benchmark["methods"][name]["first"])
    figure, axes = plt.subplots(figsize=(9, 4.6), layout="constrained")
    for y, name in enumerate(rows):
        numbers = benchmark["methods"][name]
        if name == DEFAULT:
            axes.axhspan(y - 0.42, y + 0.42, color=BLUE, alpha=0.08, linewidth=0)
        for key, color, up in (("first", BLUE, 0.0), ("among", AQUA, 0.0)):
            low, high = numbers[f"{key}_interval"]
            axes.plot([low, high], [y + up] * 2, color=color, linewidth=2, alpha=0.45)
            axes.plot(numbers[key], y + up, "o", color=color, markersize=8.5, mec="white", mew=1.4)
    axes.set_yticks(range(len(rows)), [NAMES[name] for name in rows])
    for label, name in zip(axes.get_yticklabels(), rows, strict=True):
        label.set_fontweight("bold" if name == DEFAULT else "normal")
    top = benchmark["methods"][DEFAULT]
    for key, text in (("first", "right entry first"), ("among", "among the first three")):
        axes.annotate(
            f"{text}\n{top[key]:.0%}",
            (top[key], len(rows) - 1),
            (0, 13),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=INK,
            fontsize=9.5,
        )
    axes.set_ylim(-0.6, len(rows) + 0.35)
    axes.set_xlim(0.45, 1)
    axes.spines[["left", "bottom"]].set_visible(False)
    percent_axis(axes)
    count = benchmark["questions"]["splits"]["test"]["kinds"]["entry"]
    headline(
        figure,
        "A Polish embedding model and character n-grams find more together",
        f"Share of the {count} test questions with an answer. Lines: 95% intervals.",
    )
    save(figure, "methods.png")


OUTCOMES = (
    ("right answer", ("right",), AQUA, "white"),
    ("asked back, right entry among the three", ("offered",), PALE_AQUA, INK),
    ("asked back in vain", ("missed", "vain"), PALE_GREY, INK),
    ('"I don\'t know"', ("declined", "honest"), VIOLET, "white"),
    ("wrong answer", ("wrong",), ORANGE, INK),
)


def asking_back(benchmark: Any) -> None:
    counts = benchmark["questions"]["splits"]["test"]["kinds"]
    groups = (
        ("entry", "The base has the answer"),
        ("near", "HR question, but not covered"),
        ("other", "Only the other company has it"),
        ("far", "Not about HR at all"),
    )
    figure, axes = plt.subplots(figsize=(9, 5.0), layout="constrained")
    ticks, labels = [], []
    for g, (kind, title) in enumerate(groups):
        for r, (setting, name) in enumerate(
            (("with", "asks back"), ("without", "never asks back"))
        ):
            y = -(g * 1.4 + r * 0.46)
            left = 0.0
            shares = benchmark["asking_back"][setting]["outcomes"][kind]
            for _, keys, color, ink in OUTCOMES:
                width = sum(shares[key] for key in keys)
                axes.barh(y, width, 0.38, left, color=color, edgecolor="white", linewidth=1.4)
                if width >= 0.035:
                    axes.text(
                        left + width / 2,
                        y,
                        f"{width:.0%}",
                        ha="center",
                        va="center",
                        color=ink,
                        fontsize=9,
                    )
                left += width
            ticks.append(y)
            labels.append(name)
        axes.text(
            0,
            -(g * 1.4) + 0.27,
            f"{title} ({counts[kind]} questions)",
            fontweight="bold",
            fontsize=10,
            va="bottom",
        )
    axes.set_yticks(ticks, labels)
    axes.set_xlim(0, 1)
    axes.set_ylim(min(ticks) - 0.35, 0.75)
    axes.set_xticks([])
    axes.tick_params(length=0)
    axes.spines[["left", "bottom"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color, _ in OUTCOMES]
    figure.legend(
        handles,
        [name for name, *_ in OUTCOMES],
        loc="outside lower center",
        ncols=3,
        frameon=False,
        fontsize=9.5,
        handlelength=1,
        handleheight=1,
    )
    entry = benchmark["asking_back"]["with"]["outcomes"]["entry"]
    alone = benchmark["asking_back"]["without"]["outcomes"]["entry"]
    headline(
        figure,
        f"Asking back brings {entry['right'] + entry['offered']:.0%} of the covered questions "
        f"to their answer, not {alone['right']:.0%}",
        "What the default does with the test questions. The price: it also asks back when "
        "the base has no answer.",
    )
    save(figure, "asking-back.png")


def risk(benchmark: Any) -> None:
    shown = {
        DEFAULT: (BLUE, "Default", -3),
        "mmlw-roberta-base": (VIOLET, "The model alone", 0),
        "classifier": (ORANGE, "Classifier", 5),
    }
    figure, axes = plt.subplots(figsize=(9, 4.6), layout="constrained")
    for name in sorted(METHODS, key=lambda name: name in shown):
        # The first few answers say little: one wrong answer among ten is already 10%.
        points = [point for point in benchmark["methods"][name]["curve"] if point[0] >= 0.04]
        color, label, nudge = shown.get(name, (PALE_GREY, "", 0))
        axes.plot(*zip(*points, strict=True), color=color, linewidth=2 if label else 1.2)
        if label:
            axes.annotate(
                f"{label} {points[-1][1]:.0%}",
                points[-1],
                (8, nudge),
                textcoords="offset points",
                va="center",
            )
    for name, (color, _, _) in shown.items():
        numbers = benchmark["methods"][name]
        chosen = (numbers["answered"], numbers["wrong_of_answered"])
        axes.plot(*chosen, "o", color=color, markersize=10, mec="white", mew=1.6, zorder=5)
    default = benchmark["methods"][DEFAULT]
    axes.annotate(
        f"The thresholds of the default: {default['answered']:.0%} answered\n"
        f"directly, {default['wrong_of_answered']:.0%} of these answers wrong",
        (default["answered"], default["wrong_of_answered"]),
        (22, -6),
        textcoords="offset points",
        va="center",
    )
    axes.set_xlabel("share of all test questions that get a direct answer")
    axes.set_ylabel("wrong answers among them")
    percent_axis(axes)
    percent_axis(axes, "y")
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 0.65)
    counts = benchmark["questions"]["splits"]["test"]
    without = 1 - counts["kinds"]["entry"] / counts["questions"]
    headline(
        figure,
        f"Answer every question and {default['curve'][-1][1]:.0%} of the answers are wrong",
        f"Best scores first; {without:.0%} of the test questions have no answer in the base. "
        "Dots: chosen thresholds. Pale: other methods.",
    )
    save(figure, "risk.png")


def typing(experiments: Any) -> None:
    levels = {
        "correct": "correct\nspelling",
        "no diacritics": "no Polish\ndiacritics",
        "no diacritics, slips in 20% of the words": "and a slip in\n1 of 5 words",
        "no diacritics, slips in 40% of the words": "and a slip in\n2 of 5 words",
    }
    lines = {
        f"{DEFAULT}, repaired": (BLUE, "Default", False),
        "mmlw-roberta-base, raw": (VIOLET, "The model alone", True),
        "ngrams, raw": (AQUA, "N-grams alone", False),
    }
    figure, axes = plt.subplots(figsize=(9, 4.2), layout="constrained")
    lost = {}
    for name, (color, label, below) in lines.items():
        values = [experiments["typing"]["first"][name][level] for level in levels]
        lost[label] = values[0] - values[-1]
        axes.plot(values, color=color, linewidth=2, marker="o", markersize=8, mec="white")
        axes.annotate(
            f"{label} {values[-1]:.0%}",
            (3, values[-1]),
            (10, 0),
            textcoords="offset points",
            va="center",
        )
        axes.annotate(
            f"{values[0]:.0%}",
            (0, values[0]),
            (0, -9 if below else 9),
            textcoords="offset points",
            ha="center",
            va="top" if below else "bottom",
        )
    axes.set_xticks(range(len(levels)), list(levels.values()))
    axes.set_xlim(-0.2, 3.9)
    axes.set_ylim(0.5, 0.88)
    percent_axis(axes, "y")
    axes.spines[["left"]].set_visible(False)
    headline(
        figure,
        f"Heavy typing mistakes cost the model alone {100 * lost['The model alone']:.0f} points, "
        f"the default {100 * lost['Default']:.0f}",
        "Share of the test questions whose right entry comes first. The axis starts at 50%.",
    )
    save(figure, "typing.png")


def examples(experiments: Any) -> None:
    lines = {
        DEFAULT: (BLUE, "Default", 0),
        "mmlw-roberta-base": (VIOLET, "The model alone", 2),
        "classifier": (ORANGE, "Classifier", 1),
        "ngrams": (AQUA, "N-grams alone", -3),
    }
    figure, axes = plt.subplots(figsize=(9, 4.4), layout="constrained")
    for name, (color, label, nudge) in lines.items():
        points = {int(size): row["first"] for size, row in experiments["examples"][name].items()}
        axes.plot(
            list(points),
            list(points.values()),
            color=color,
            linewidth=2,
            marker="o",
            markersize=8,
            mec="white",
        )
        axes.annotate(
            f"{label} {points[8]:.0%}",
            (8, points[8]),
            (10, nudge),
            textcoords="offset points",
            va="center",
        )
    axes.set_xticks([1, 2, 3, 4, 6, 8])
    axes.set_xlim(0.7, 9.9)
    axes.set_ylim(0.2, 0.85)
    axes.set_xlabel("example questions per entry")
    percent_axis(axes, "y")
    axes.spines[["left"]].set_visible(False)
    headline(
        figure,
        "Eight example questions with a simple method beat four with the best model",
        "Share of the test questions whose right entry comes first. Below eight: mean of five "
        "random choices.",
    )
    save(figure, "examples.png")


if __name__ == "__main__":
    scores, trials = load_result("benchmark.json"), load_result("experiments.json")
    methods(scores)
    asking_back(scores)
    risk(scores)
    typing(trials)
    examples(trials)
