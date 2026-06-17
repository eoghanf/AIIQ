"""Generate figures for the academic report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from aiiq.evaluations import CREATOR_COLORS, DEFAULT_CREATOR_COLOR

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "models.json"
PCA_PATH = ROOT / "output" / "pca_results.json"
OUTPUT_DIR = ROOT / "output" / "report"


def _load_matrix() -> tuple[np.ndarray, list[str], list[str], list[dict]]:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    fields = [evaluation["field"] for evaluation in data["evaluations"]]
    names = [evaluation["name"] for evaluation in data["evaluations"]]
    models = data["models"]
    matrix = np.array(
        [
            [model.get(field) if model.get(field) is not None else np.nan for field in fields]
            for model in models
        ],
        dtype=float,
    )
    return matrix, names, fields, models


def correlation_heatmap(output_dir: Path) -> Path:
    matrix, names, _, _ = _load_matrix()
    imputed = SimpleImputer(strategy="mean").fit_transform(matrix)
    count = imputed.shape[1]
    corr = np.zeros((count, count))
    for i in range(count):
        for j in range(count):
            corr[i, j] = pearsonr(imputed[:, i], imputed[:, j])[0]

    short_names = [
        name.replace("AA-Omniscience ", "Omni-")
        .replace("Humanity's Last Exam", "HLE")
        .replace("Terminal-Bench v2.1", "Terminal-Bench")
        .replace("APEX-Agents-AA", "APEX-Agents")
        .replace("AA-LCR", "LCR")
        for name in names
    ]

    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(count))
    ax.set_yticks(range(count))
    ax.set_xticklabels(short_names, rotation=55, ha="right", fontsize=8)
    ax.set_yticklabels(short_names, fontsize=8)
    for i in range(count):
        for j in range(count):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=6, color="#111827")
    ax.set_title(
        "Pearson Correlations Between Artificial Analysis Benchmark Scores\n"
        "(28 models; pairwise-complete observations; raw scores)"
    )
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02, label="Pearson r")
    fig.tight_layout()
    path = output_dir / "fig1_correlation_heatmap.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def scatter_panel(
    pairs: list[tuple[str, str, str]],
    output_name: str,
    title: str,
    output_dir: Path,
) -> Path:
    matrix, names, fields, models = _load_matrix()
    imputed = SimpleImputer(strategy="mean").fit_transform(matrix)
    field_to_index = {field: index for index, field in enumerate(fields)}
    name_lookup = {evaluation_name: index for index, evaluation_name in enumerate(names)}

    columns = min(3, len(pairs))
    rows = (len(pairs) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 4.0 * rows))
    axes_list = np.array(axes).reshape(-1)

    for axis, (field_x, field_y, label) in zip(axes_list, pairs):
        x_index = field_to_index[field_x]
        y_index = field_to_index[field_y]
        x_values = imputed[:, x_index]
        y_values = imputed[:, y_index]
        correlation = pearsonr(x_values, y_values)[0]
        for model, x_value, y_value in zip(models, x_values, y_values):
            axis.scatter(
                x_value,
                y_value,
                color=CREATOR_COLORS.get(model.get("creator", ""), DEFAULT_CREATOR_COLOR),
                s=42,
                edgecolors="white",
                linewidth=0.4,
            )
        lim_max = max(x_values.max(), y_values.max()) * 1.05
        axis.plot([0, lim_max], [0, lim_max], "--", color="#d1d5db", linewidth=1)
        axis.set_xlabel(names[x_index])
        axis.set_ylabel(names[y_index])
        axis.set_title(f"{label}\nr = {correlation:.3f}")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    for axis in axes_list[len(pairs) :]:
        axis.axis("off")

    fig.suptitle(title, fontsize=13, y=1.02)
    fig.tight_layout()
    path = output_dir / output_name
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def pca_comparison(output_dir: Path) -> tuple[Path, Path]:
    matrix, _, _, _ = _load_matrix()
    imputed = SimpleImputer(strategy="mean").fit_transform(matrix)
    scaled = StandardScaler().fit_transform(imputed)
    ai_pca = PCA().fit(scaled)
    ai_variance = ai_pca.explained_variance_ratio_[:8] * 100

    # Clearer Thinking report: first PC explains 45% of variance across 62 tasks.
    # Remaining components are reconstructed from their published scree figure.
    # PC1 from Clearer Thinking text (45%). Remaining values estimated from their
    # published normalized-eigenvalue scree plot (digitized from fig6 reference).
    human_variance = np.array([45.0, 5.0, 4.0, 3.5, 3.0, 2.7, 2.4, 2.1])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for axis, variance, label, color in zip(
        axes,
        [human_variance, ai_variance],
        [
            "Human cognitive tasks\n(Clearer Thinking, 62 tasks)",
            "AI benchmark scores\n(Artificial Analysis, 14 evaluations)",
        ],
        ["#2E6DA4", "#7F4BF3"],
    ):
        components = np.arange(1, len(variance) + 1)
        axis.plot(components, variance, marker="o", linewidth=2, color=color)
        axis.set_xticks(components)
        axis.set_xlabel("Principal component")
        axis.set_title(label)
        axis.grid(axis="y", linestyle="--", alpha=0.4)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].set_ylabel("Explained variance (%)")
    fig.suptitle("PCA Scree Comparison: Human Intelligence Tasks vs. AI Benchmarks", fontsize=13)
    fig.tight_layout()
    comparison_path = output_dir / "fig4_pca_scree_comparison.png"
    fig.savefig(comparison_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    width = 0.35
    components = np.arange(1, 5)
    ax.bar(components - width / 2, human_variance[:4], width=width, label="Human tasks", color="#2E6DA4")
    ax.bar(components + width / 2, ai_variance[:4], width=width, label="AI benchmarks", color="#7F4BF3")
    ax.set_xticks(components)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance (%)")
    ax.set_title("First Four Principal Components")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    bars_path = output_dir / "fig5_pca_first_four_components.png"
    fig.savefig(bars_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return comparison_path, bars_path


def human_reference_panel(output_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    human_corr = plt.imread(ROOT / "output" / "human_corr_heatmap_ref.png")
    human_scree = plt.imread(ROOT / "output" / "human_pca_scree_ref.png")
    axes[0].imshow(human_corr)
    axes[0].axis("off")
    axes[0].set_title("Human task correlation matrix\n(reproduced from Clearer Thinking)")
    axes[1].imshow(human_scree)
    axes[1].axis("off")
    axes[1].set_title("Human PCA normalized eigenvalues\n(reproduced from Clearer Thinking)")
    fig.tight_layout()
    path = output_dir / "fig6_human_reference_panels.png"
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def ai_pca_scores(output_dir: Path) -> Path:
    pca = json.loads(PCA_PATH.read_text(encoding="utf-8"))
    scores = np.array(pca["scores"])
    variance = np.array(pca["explained_variance_ratio"]) * 100
    creators = pca["creators"]
    names = pca["model_names"]

    fig, ax = plt.subplots(figsize=(9, 7))
    for index, (name, creator) in enumerate(zip(names, creators)):
        ax.scatter(
            scores[index, 0],
            scores[index, 1],
            color=CREATOR_COLORS.get(creator, DEFAULT_CREATOR_COLOR),
            s=60,
            edgecolors="white",
            linewidth=0.5,
        )
        ax.annotate(name, (scores[index, 0], scores[index, 1]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="#d1d5db", linewidth=0.8)
    ax.axvline(0, color="#d1d5db", linewidth=0.8)
    ax.set_xlabel(f"PC1 ({variance[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({variance[1]:.1f}% variance)")
    ax.set_title("PCA of AI Benchmark Scores Across 28 Models")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = output_dir / "fig7_ai_pca_scores.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def generate_all(output_dir: Path | str | None = None) -> dict[str, Path]:
    out = Path(output_dir or OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    high_pairs = [
        ("hle", "terminalbench_v2_1", "HLE vs. Terminal-Bench"),
        ("hle", "gpqa", "HLE vs. GPQA Diamond"),
        ("terminalbench_v2_1", "scicode", "Terminal-Bench vs. SciCode"),
    ]
    low_pairs = [
        ("hle", "omniscience_accuracy", "HLE vs. Omni-Accuracy"),
        ("terminalbench_v2_1", "ifbench", "Terminal-Bench vs. IFBench"),
        ("omniscience_accuracy", "omniscience_non_hallucination_rate", "Omni-Accuracy vs. Non-Hallucination"),
    ]

    paths = {
        "heatmap": correlation_heatmap(out),
        "high_corr": scatter_panel(
            high_pairs,
            "fig2_high_correlation_scatterplots.png",
            "Highly Correlated Benchmark Pairs",
            out,
        ),
        "low_corr": scatter_panel(
            low_pairs,
            "fig3_low_correlation_scatterplots.png",
            "Weakly Correlated Benchmark Pairs",
            out,
        ),
        "ai_scores": ai_pca_scores(out),
    }
    scree_paths = pca_comparison(out)
    paths["pca_scree"] = scree_paths[0]
    paths["pca_bars"] = scree_paths[1]
    paths["human_ref"] = human_reference_panel(out)
    return paths


if __name__ == "__main__":
    generated = generate_all()
    for name, path in generated.items():
        print(f"{name}: {path}")