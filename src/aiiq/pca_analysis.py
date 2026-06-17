"""PCA analysis of model performance across intelligence evaluations."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from sklearn.decomposition import PCA, SparsePCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from aiiq.evaluations import CREATOR_COLORS, DEFAULT_CREATOR_COLOR
from aiiq.plot import load_data


@dataclass
class PCAResult:
    model_names: list[str]
    model_slugs: list[str]
    creators: list[str]
    evaluation_names: list[str]
    evaluation_fields: list[str]
    scores: list[list[float]]
    loadings: list[list[float]]
    explained_variance_ratio: list[float]
    cumulative_variance_ratio: list[float]
    imputation_strategy: str
    n_models: int
    n_evaluations: int
    n_complete_cases: int
    method: str = "pca"


@dataclass
class SparsePCAResult:
    model_names: list[str]
    model_slugs: list[str]
    creators: list[str]
    evaluation_names: list[str]
    evaluation_fields: list[str]
    scores: list[list[float]]
    loadings: list[list[float]]
    active_loadings_per_component: list[int]
    score_variance_ratio: list[float]
    cumulative_score_variance_ratio: list[float]
    reconstruction_r2: float
    alpha: float
    imputation_strategy: str
    n_models: int
    n_evaluations: int
    n_complete_cases: int
    method: str = "sparse_pca"


def _build_feature_matrix(
    models: list[dict[str, Any]],
    evaluation_fields: list[str],
) -> tuple[np.ndarray, list[str], list[str], list[str], int]:
    rows: list[list[float]] = []
    names: list[str] = []
    slugs: list[str] = []
    creators: list[str] = []
    complete_cases = 0

    for model in models:
        values = [model.get(field) for field in evaluation_fields]
        if all(value is not None for value in values):
            complete_cases += 1
        rows.append([float(value) if value is not None else np.nan for value in values])
        names.append(model["short_name"])
        slugs.append(model["slug"])
        creators.append(model.get("creator", ""))

    return np.array(rows, dtype=float), names, slugs, creators, complete_cases


def _prepare_scaled_matrix(
    data: dict[str, Any],
    *,
    imputation_strategy: str = "mean",
) -> tuple[np.ndarray, list[str], list[str], list[str], list[str], list[str], int]:
    evaluations = data["evaluations"]
    models = data["models"]
    evaluation_names = [evaluation["name"] for evaluation in evaluations]
    evaluation_fields = [evaluation["field"] for evaluation in evaluations]

    matrix, model_names, model_slugs, creators, complete_cases = _build_feature_matrix(
        models,
        evaluation_fields,
    )

    imputer = SimpleImputer(strategy=imputation_strategy)
    imputed = imputer.fit_transform(matrix)
    scaled = StandardScaler().fit_transform(imputed)

    return (
        scaled,
        model_names,
        model_slugs,
        creators,
        evaluation_names,
        evaluation_fields,
        complete_cases,
    )


def run_pca(
    data: dict[str, Any],
    *,
    n_components: int | None = None,
    imputation_strategy: str = "mean",
) -> PCAResult:
    (
        scaled,
        model_names,
        model_slugs,
        creators,
        evaluation_names,
        evaluation_fields,
        complete_cases,
    ) = _prepare_scaled_matrix(data, imputation_strategy=imputation_strategy)

    max_components = min(len(model_names), len(evaluation_fields))
    component_count = n_components or max_components
    pca = PCA(n_components=component_count)
    scores = pca.fit_transform(scaled)

    return PCAResult(
        model_names=model_names,
        model_slugs=model_slugs,
        creators=creators,
        evaluation_names=evaluation_names,
        evaluation_fields=evaluation_fields,
        scores=scores.tolist(),
        loadings=(pca.components_.T * np.sqrt(pca.explained_variance_)).tolist(),
        explained_variance_ratio=pca.explained_variance_ratio_.tolist(),
        cumulative_variance_ratio=np.cumsum(pca.explained_variance_ratio_).tolist(),
        imputation_strategy=imputation_strategy,
        n_models=len(models),
        n_evaluations=len(evaluation_fields),
        n_complete_cases=complete_cases,
    )


def run_sparse_pca(
    data: dict[str, Any],
    *,
    alpha: float = 10.0,
    n_components: int | None = None,
    imputation_strategy: str = "mean",
    random_state: int = 0,
) -> SparsePCAResult:
    (
        scaled,
        model_names,
        model_slugs,
        creators,
        evaluation_names,
        evaluation_fields,
        complete_cases,
    ) = _prepare_scaled_matrix(data, imputation_strategy=imputation_strategy)

    component_count = n_components or len(evaluation_fields)
    spca = SparsePCA(
        n_components=component_count,
        alpha=alpha,
        random_state=random_state,
        max_iter=2000,
    )
    scores = spca.fit_transform(scaled)
    loadings = spca.components_.T

    reconstructed = scores @ spca.components_
    total_variance = np.sum((scaled - scaled.mean(axis=0)) ** 2)
    reconstruction_r2 = float(
        1.0 - np.sum((scaled - reconstructed) ** 2) / total_variance
    ) if total_variance else 0.0

    score_variances = np.var(scores, axis=0)
    total_score_variance = float(np.sum(score_variances))
    if total_score_variance:
        score_variance_ratio = (score_variances / total_score_variance).tolist()
    else:
        score_variance_ratio = [0.0] * component_count

    active_loadings = [
        int(np.sum(np.abs(spca.components_[index]) > 1e-4))
        for index in range(component_count)
    ]

    return SparsePCAResult(
        model_names=model_names,
        model_slugs=model_slugs,
        creators=creators,
        evaluation_names=evaluation_names,
        evaluation_fields=evaluation_fields,
        scores=scores.tolist(),
        loadings=loadings.tolist(),
        active_loadings_per_component=active_loadings,
        score_variance_ratio=score_variance_ratio,
        cumulative_score_variance_ratio=np.cumsum(score_variance_ratio).tolist(),
        reconstruction_r2=reconstruction_r2,
        alpha=alpha,
        imputation_strategy=imputation_strategy,
        n_models=len(model_names),
        n_evaluations=len(evaluation_fields),
        n_complete_cases=complete_cases,
    )


def plot_scree(result: PCAResult, *, ax: plt.Axes | None = None) -> Figure:
    standalone = ax is None
    if standalone:
        _, ax = plt.subplots(figsize=(8, 4))

    components = np.arange(1, len(result.explained_variance_ratio) + 1)
    ax.bar(components, np.array(result.explained_variance_ratio) * 100, color="#7F4BF3", alpha=0.85)
    ax.plot(
        components,
        np.array(result.cumulative_variance_ratio) * 100,
        color="#1f1f1f",
        marker="o",
        linewidth=1.5,
        label="Cumulative",
    )
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance (%)")
    ax.set_title("PCA Scree Plot — 14 Intelligence Evaluations")
    ax.set_xticks(components)
    ax.grid(axis="y", linestyle="-", linewidth=0.5, color="#e5e7eb")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)

    if standalone:
        ax.figure.tight_layout()
        return ax.figure
    return ax.figure


def plot_sparse_scree(result: SparsePCAResult, *, ax: plt.Axes | None = None) -> Figure:
    standalone = ax is None
    if standalone:
        _, ax = plt.subplots(figsize=(8, 4))

    components = np.arange(1, len(result.score_variance_ratio) + 1)
    ax.bar(
        components,
        np.array(result.score_variance_ratio) * 100,
        color="#7F4BF3",
        alpha=0.85,
    )
    ax.plot(
        components,
        np.array(result.cumulative_score_variance_ratio) * 100,
        color="#1f1f1f",
        marker="o",
        linewidth=1.5,
        label="Cumulative",
    )
    ax.set_xlabel("Sparse Component")
    ax.set_ylabel("Score Variance Share (%)")
    ax.set_title(f"Sparse PCA Scree Plot (alpha={result.alpha:g})")
    ax.set_xticks(components)
    ax.grid(axis="y", linestyle="-", linewidth=0.5, color="#e5e7eb")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)

    if standalone:
        ax.figure.tight_layout()
        return ax.figure
    return ax.figure


def plot_sparse_loadings_heatmap(
    result: SparsePCAResult,
    *,
    n_components: int = 4,
) -> Figure:
    loadings = np.array(result.loadings)[:, :n_components]
    limit = max(0.5, float(np.max(np.abs(loadings))) * 1.1) if np.any(loadings) else 0.5
    component_labels = [
        f"SPC{i + 1} ({result.score_variance_ratio[i] * 100:.1f}%, "
        f"{result.active_loadings_per_component[i]} active)"
        for i in range(n_components)
    ]

    fig, ax = plt.subplots(figsize=(9, 10))
    image = ax.imshow(loadings, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_xticks(range(n_components))
    ax.set_xticklabels(component_labels, rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(len(result.evaluation_names)))
    ax.set_yticklabels(result.evaluation_names, fontsize=8)
    ax.set_title(f"Sparse PCA Loadings (alpha={result.alpha:g})")
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02, label="Loading")
    fig.tight_layout()
    return fig


def plot_scores(
    result: PCAResult | SparsePCAResult,
    *,
    pc_x: int = 0,
    pc_y: int = 1,
    ax: plt.Axes | None = None,
    annotate: bool = True,
) -> Figure:
    standalone = ax is None
    if standalone:
        _, ax = plt.subplots(figsize=(10, 8))

    scores = np.array(result.scores)
    if isinstance(result, SparsePCAResult):
        x_var = result.score_variance_ratio[pc_x] * 100
        y_var = result.score_variance_ratio[pc_y] * 100
        title = f"Sparse PCA of Model Performance (alpha={result.alpha:g})"
        x_label = f"SPC{pc_x + 1} ({x_var:.1f}% score variance)"
        y_label = f"SPC{pc_y + 1} ({y_var:.1f}% score variance)"
    else:
        x_var = result.explained_variance_ratio[pc_x] * 100
        y_var = result.explained_variance_ratio[pc_y] * 100
        title = "PCA of Model Performance Across 14 Evaluations"
        x_label = f"PC{pc_x + 1} ({x_var:.1f}% variance)"
        y_label = f"PC{pc_y + 1} ({y_var:.1f}% variance)"

    for index, (name, creator) in enumerate(zip(result.model_names, result.creators)):
        color = CREATOR_COLORS.get(creator, DEFAULT_CREATOR_COLOR)
        ax.scatter(
            scores[index, pc_x],
            scores[index, pc_y],
            color=color,
            s=70,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        if annotate:
            ax.annotate(
                name,
                (scores[index, pc_x], scores[index, pc_y]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7,
                color="#374151",
            )

    ax.axhline(0, color="#d1d5db", linewidth=0.8)
    ax.axvline(0, color="#d1d5db", linewidth=0.8)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if standalone:
        ax.figure.tight_layout()
        return ax.figure
    return ax.figure


def plot_loadings(
    result: PCAResult,
    *,
    pc_x: int = 0,
    pc_y: int = 1,
    ax: plt.Axes | None = None,
) -> Figure:
    standalone = ax is None
    if standalone:
        _, ax = plt.subplots(figsize=(10, 8))

    loadings = np.array(result.loadings)
    x_var = result.explained_variance_ratio[pc_x] * 100
    y_var = result.explained_variance_ratio[pc_y] * 100

    for index, evaluation_name in enumerate(result.evaluation_names):
        x_value = loadings[index, pc_x]
        y_value = loadings[index, pc_y]
        ax.arrow(
            0,
            0,
            x_value,
            y_value,
            color="#7F4BF3",
            alpha=0.8,
            head_width=0.03,
            length_includes_head=True,
            linewidth=1.2,
        )
        ax.text(
            x_value * 1.08,
            y_value * 1.08,
            evaluation_name,
            fontsize=8,
            color="#111827",
            ha="left" if x_value >= 0 else "right",
            va="bottom" if y_value >= 0 else "top",
        )

    limit = max(
        0.5,
        np.max(np.abs(loadings[:, [pc_x, pc_y]])) * 1.25,
    )
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.axhline(0, color="#d1d5db", linewidth=0.8)
    ax.axvline(0, color="#d1d5db", linewidth=0.8)
    ax.set_xlabel(f"PC{pc_x + 1} ({x_var:.1f}% variance)")
    ax.set_ylabel(f"PC{pc_y + 1} ({y_var:.1f}% variance)")
    ax.set_title("Evaluation Loadings (Biplot Arrows)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if standalone:
        ax.figure.tight_layout()
        return ax.figure
    return ax.figure


def plot_biplot(
    result: PCAResult,
    *,
    pc_x: int = 0,
    pc_y: int = 1,
) -> Figure:
    fig, ax = plt.subplots(figsize=(12, 9))
    plot_scores(result, pc_x=pc_x, pc_y=pc_y, ax=ax, annotate=True)

    loadings = np.array(result.loadings)
    score_scale = np.max(np.abs(np.array(result.scores)[:, [pc_x, pc_y]]))
    loading_scale = np.max(np.abs(loadings[:, [pc_x, pc_y]]))
    scale = (score_scale / loading_scale) * 0.7 if loading_scale else 1.0

    for index, evaluation_name in enumerate(result.evaluation_names):
        x_value = loadings[index, pc_x] * scale
        y_value = loadings[index, pc_y] * scale
        ax.arrow(
            0,
            0,
            x_value,
            y_value,
            color="#7F4BF3",
            alpha=0.55,
            head_width=0.08,
            length_includes_head=True,
            linewidth=1.0,
            zorder=2,
        )
        ax.text(
            x_value * 1.05,
            y_value * 1.05,
            evaluation_name,
            fontsize=7,
            color="#7F4BF3",
            ha="left" if x_value >= 0 else "right",
            va="bottom" if y_value >= 0 else "top",
        )

    fig.tight_layout()
    return fig


def plot_loadings_heatmap(result: PCAResult, *, n_components: int = 4) -> Figure:
    loadings = np.array(result.loadings)[:, :n_components]
    component_labels = [
        f"PC{i + 1} ({result.explained_variance_ratio[i] * 100:.1f}%)"
        for i in range(n_components)
    ]

    fig, ax = plt.subplots(figsize=(8, 10))
    image = ax.imshow(loadings, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n_components))
    ax.set_xticklabels(component_labels, rotation=30, ha="right")
    ax.set_yticks(range(len(result.evaluation_names)))
    ax.set_yticklabels(result.evaluation_names, fontsize=8)
    ax.set_title("PCA Loadings by Evaluation")
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02, label="Loading")
    fig.tight_layout()
    return fig


def save_pca_outputs(
    result: PCAResult,
    output_dir: Path | str,
) -> dict[str, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}

    scree_path = output_path / "pca_scree.png"
    plot_scree(result).savefig(scree_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    paths["scree"] = scree_path

    scores_path = output_path / "pca_scores.png"
    plot_scores(result).savefig(scores_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    paths["scores"] = scores_path

    loadings_path = output_path / "pca_loadings.png"
    plot_loadings(result).savefig(loadings_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    paths["loadings"] = loadings_path

    biplot_path = output_path / "pca_biplot.png"
    plot_biplot(result).savefig(biplot_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    paths["biplot"] = biplot_path

    heatmap_path = output_path / "pca_loadings_heatmap.png"
    plot_loadings_heatmap(result).savefig(heatmap_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    paths["heatmap"] = heatmap_path

    json_path = output_path / "pca_results.json"
    json_path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    paths["results"] = json_path

    return paths


def save_sparse_pca_outputs(
    result: SparsePCAResult,
    output_dir: Path | str,
) -> dict[str, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    scree_path = output_path / "sparse_pca_scree.png"
    plot_sparse_scree(result).savefig(scree_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    paths["scree"] = scree_path

    scores_path = output_path / "sparse_pca_scores.png"
    plot_scores(result).savefig(scores_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    paths["scores"] = scores_path

    heatmap_path = output_path / "sparse_pca_loadings_heatmap.png"
    plot_sparse_loadings_heatmap(result).savefig(
        heatmap_path, dpi=180, bbox_inches="tight", facecolor="white"
    )
    plt.close()
    paths["heatmap"] = heatmap_path

    json_path = output_path / "sparse_pca_results.json"
    json_path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    paths["results"] = json_path

    return paths


def analyze_pca(data_path: Path | str, output_dir: Path | str) -> PCAResult:
    data = load_data(data_path)
    result = run_pca(data)
    save_pca_outputs(result, output_dir)
    return result


def analyze_sparse_pca(
    data_path: Path | str,
    output_dir: Path | str,
    *,
    alpha: float = 10.0,
) -> SparsePCAResult:
    data = load_data(data_path)
    result = run_sparse_pca(data, alpha=alpha)
    save_sparse_pca_outputs(result, output_dir)
    return result