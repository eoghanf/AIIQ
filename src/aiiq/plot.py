"""Recreate Artificial Analysis Intelligence Breakdown charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.figure import Figure

from aiiq.evaluations import CREATOR_COLORS, DEFAULT_CREATOR_COLOR, INTELLIGENCE_EVALUATIONS


def load_data(path: Path | str) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def _score_for_model(model: dict[str, Any], field: str) -> float | None:
    value = model.get(field)
    if value is None:
        return None
    return float(value)


def _format_score(value: float) -> str:
    if value >= 1:
        return f"{value:.2f}"
    return f"{value * 100:.1f}%"


def plot_evaluation_chart(
    models: list[dict[str, Any]],
    evaluation_name: str,
    field: str,
    description: str,
    *,
    ax: plt.Axes | None = None,
    show_title: bool = True,
) -> Figure | plt.Axes:
    scored_models = []
    for model in models:
        score = _score_for_model(model, field)
        if score is not None:
            scored_models.append((model, score))

    scored_models.sort(key=lambda item: item[1], reverse=True)

    standalone = ax is None
    if standalone:
        _, ax = plt.subplots(figsize=(8, max(4, len(scored_models) * 0.28)))

    if not scored_models:
        ax.text(0.5, 0.5, "No data available", ha="center", va="center")
        ax.axis("off")
        return ax.figure if standalone else ax

    labels = []
    values = []
    colors = []
    for model, score in scored_models:
        label = model["short_name"]
        if model.get("reasoning_model"):
            label = f"{label} *"
        labels.append(label)
        values.append(score)
        colors.append(CREATOR_COLORS.get(model.get("creator", ""), DEFAULT_CREATOR_COLOR))

    y_positions = range(len(labels))
    bars = ax.barh(
        list(y_positions),
        values,
        color=colors,
        height=0.72,
        edgecolor="none",
    )

    max_value = max(values) if values else 1.0
    axis_max = min(1.0, max_value * 1.12) if max_value <= 1.0 else max_value * 1.08
    ax.set_xlim(0, axis_max)
    ax.set_yticks(list(y_positions))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.xaxis.grid(True, linestyle="-", linewidth=0.6, color="#e5e7eb")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#d1d5db")
    ax.spines["bottom"].set_color("#d1d5db")
    ax.tick_params(axis="x", labelsize=8, colors="#6b7280")
    ax.tick_params(axis="y", colors="#111827")

    if show_title:
        ax.set_title(evaluation_name, loc="left", fontsize=11, fontweight="bold", pad=8)
        ax.text(
            0.0,
            1.04,
            description,
            transform=ax.transAxes,
            fontsize=8,
            color="#6b7280",
            va="bottom",
        )

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_width() + axis_max * 0.01,
            bar.get_y() + bar.get_height() / 2,
            _format_score(value),
            va="center",
            ha="left",
            fontsize=7,
            color="#374151",
        )

    if standalone:
        ax.figure.tight_layout()
        return ax.figure
    return ax


def plot_intelligence_breakdown(
    data: dict[str, Any],
    output_dir: Path | str,
    *,
    combined_filename: str = "intelligence_breakdown.png",
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    models = data["models"]
    evaluations = data.get("evaluations")
    if not evaluations:
        evaluations = [
            {
                "name": evaluation.name,
                "field": evaluation.field,
                "description": evaluation.description,
            }
            for evaluation in INTELLIGENCE_EVALUATIONS
        ]

    n_evals = len(evaluations)
    n_cols = 2
    n_rows = (n_evals + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(16, n_rows * 4.2),
        constrained_layout=True,
    )
    axes_list = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for index, evaluation in enumerate(evaluations):
        plot_evaluation_chart(
            models,
            evaluation["name"],
            evaluation["field"],
            evaluation["description"],
            ax=axes_list[index],
            show_title=True,
        )

    for index in range(n_evals, len(axes_list)):
        axes_list[index].axis("off")

    creators = sorted({model["creator"] for model in models if model.get("creator")})
    legend_handles = [
        mpatches.Patch(
            color=CREATOR_COLORS.get(creator, DEFAULT_CREATOR_COLOR),
            label=creator,
        )
        for creator in creators
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=min(8, len(legend_handles)),
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )

    fig.suptitle(
        "Intelligence Evaluations\n"
        "Intelligence evaluations measured independently by Artificial Analysis · Higher is better",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )

    combined_path = output_path / combined_filename
    fig.savefig(combined_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    for evaluation in evaluations:
        figure = plot_evaluation_chart(
            models,
            evaluation["name"],
            evaluation["field"],
            evaluation["description"],
        )
        slug = evaluation["field"].replace("_", "-")
        chart_path = output_path / f"{slug}.png"
        figure.savefig(chart_path, dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(figure)

    return combined_path


def recreate_charts(
    data_path: Path | str,
    output_dir: Path | str,
) -> Path:
    data = load_data(data_path)
    return plot_intelligence_breakdown(data, output_dir)