# AIIQ

Analysis of [Artificial Analysis](https://artificialanalysis.ai) intelligence evaluation data: benchmark correlations, PCA, and comparison with the human cognitive positive manifold reported by [Clearer Thinking (2024)](https://www.clearerthinking.org/post/if-you-are-good-at-one-intelligence-task-does-it-make-you-more-likely-to-be-good-at-most-others-i-e).

[![Paper front page](report/paper_front_page.png)](report/main.pdf)

**[Download the paper (PDF)](report/main.pdf)**

## Report

*A Positive Manifold in AI Benchmark Performance: Evidence for a General Capability Factor from Artificial Analysis Data*  
Eoghan Flanagan & Grok · June 17, 2026

We analyse 28 frontier language models across 14 Artificial Analysis intelligence benchmarks. Key findings:

- Benchmark scores form a **positive manifold** (mean pairwise \(r = 0.35\))
- **HLE** and **Terminal-Bench v2.1** correlate at \(r = 0.88\) despite ostensibly testing very different skills
- **PC1** explains **49.2%** of variance — paralleling the **45%** first component in Clearer Thinking's human cognitive task data

## Reproduce

```bash
# Install dependencies
uv pip install -e .

# Download data and recreate Intelligence Breakdown charts
uv run python main.py

# PCA analysis
uv run python run_pca.py

# Sparse PCA (alpha=10)
uv run python run_sparse_pca.py

# Report figures + LaTeX PDF
uv run python -m aiiq.report_figures
cd report && make pdf
```

## Repository layout

| Path | Description |
|------|-------------|
| `report/main.tex` | LaTeX source for the paper |
| `report/main.pdf` | Compiled paper |
| `data/models.json` | Downloaded Artificial Analysis evaluation data |
| `output/report/` | Figures used in the paper |
| `src/aiiq/` | Download, plotting, PCA, and figure-generation code |

## Citation

If you use this work, please cite Artificial Analysis as the data source and Clearer Thinking (2024) for the human intelligence comparison.