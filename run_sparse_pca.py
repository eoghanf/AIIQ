#!/usr/bin/env python3
"""Run Sparse PCA on model performance across 14 intelligence evaluations."""

from pathlib import Path

from aiiq.pca_analysis import analyze_sparse_pca

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "models.json"
OUTPUT_DIR = ROOT / "output"
ALPHA = 10.0


def main() -> None:
    print(f"Running Sparse PCA with alpha={ALPHA:g} (L1 penalty)...")
    result = analyze_sparse_pca(DATA_PATH, OUTPUT_DIR, alpha=ALPHA)

    print(f"Models: {result.n_models} ({result.n_complete_cases} with all 14 scores)")
    print(f"Missing values imputed using column {result.imputation_strategy}")
    print(f"Reconstruction R²: {result.reconstruction_r2:.3f}")
    print()
    print("Active loadings per sparse component:")
    for index, active_count in enumerate(result.active_loadings_per_component, start=1):
        variance = result.score_variance_ratio[index - 1] * 100
        print(f"  SPC{index}: {active_count} active ({variance:.1f}% of score variance)")
        loadings = result.loadings
        ranked = sorted(
            enumerate(loadings),
            key=lambda item: abs(item[1][index - 1]),
            reverse=True,
        )
        for eval_index, _ in ranked[:3]:
            loading_value = loadings[eval_index][index - 1]
            if abs(loading_value) > 1e-4:
                print(
                    f"    {loading_value:+.4f}  {result.evaluation_names[eval_index]}"
                )
    print()
    print("Outputs saved to output/:")
    print("  sparse_pca_scree.png, sparse_pca_scores.png")
    print("  sparse_pca_loadings_heatmap.png, sparse_pca_results.json")


if __name__ == "__main__":
    main()