#!/usr/bin/env python3
"""Run PCA analysis on model performance across 14 intelligence evaluations."""

from pathlib import Path

from aiiq.pca_analysis import analyze_pca

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "models.json"
OUTPUT_DIR = ROOT / "output"


def main() -> None:
    print("Running PCA on 14 intelligence evaluations...")
    result = analyze_pca(DATA_PATH, OUTPUT_DIR)

    print(f"Models: {result.n_models} ({result.n_complete_cases} with all 14 scores)")
    print(f"Missing values imputed using column {result.imputation_strategy}")
    print()
    print("Explained variance by component:")
    for index, ratio in enumerate(result.explained_variance_ratio, start=1):
        cumulative = result.cumulative_variance_ratio[index - 1]
        print(f"  PC{index}: {ratio * 100:5.1f}%  (cumulative {cumulative * 100:5.1f}%)")
    print()
    print("Outputs saved to output/:")
    print("  pca_scree.png, pca_scores.png, pca_loadings.png, pca_biplot.png")
    print("  pca_loadings_heatmap.png, pca_results.json")


if __name__ == "__main__":
    main()